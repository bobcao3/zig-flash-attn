const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const hw_async = @import("hw_async");
const attn = @import("attn");

const Sm80FwdTiling = configs.Sm80FwdTiling;
const ForwardParams = attn.ForwardParams;
const BackwardParams = attn.BackwardParams;
const smem = hw_base.smem;
const elect = hw_base.elect;
const thread = hw_base.thread;
const mbarrier = hw_async.mbarrier;
const tma = hw_async.tma;
const TensorMap = tma.TensorMap;
const Layout = tma.Layout;
const prefetchMaps = tma.prefetchMaps;
const reduceBox = tma.reduceBox;
const commitBulkGroup = tma.commitBulkGroup;

pub fn SharedStorage(
    comptime tiling: Sm80FwdTiling,
    comptime specialization: configs.Specialization,
) type {
    const row_chunks = tiling.rowChunks();
    const block_m = tiling.block_m;
    const block_n = tiling.block_n;
    const stages = tiling.stages;
    const warps = tiling.warps();
    const query_in_stage = tiling.shareQvSmem();
    const Rows = Layout(row_chunks);
    const initial_tiles = if (query_in_stage) stages - 1 else stages;

    return struct {
        pub const Layout = Rows;
        pub const shared_bytes = tiling.sharedBytes();

        pub const Args = struct {
            q: *const TensorMap,
            k: *const TensorMap,
            v: *const TensorMap,
        };

        const Stage = struct {
            k: Rows.Tile(block_n),
            v: Rows.Tile(block_n),
        };
        const Tiles = struct {
            stages: [stages]Stage,
            q: if (query_in_stage) void else Rows.Tile(block_m),
        };

        comptime {
            std.debug.assert(@sizeOf(Tiles) == shared_bytes);
        }

        extern var shared_storage: [0]u8 align(smem.alignment) addrspace(.shared);
        const tiles: *addrspace(.shared) Tiles = @ptrCast(&shared_storage);
        var k_full: [stages]nvptx.Mbarrier addrspace(.shared) = undefined;
        var v_full: [stages]nvptx.Mbarrier addrspace(.shared) = undefined;
        var empty: [stages]nvptx.Mbarrier addrspace(.shared) = undefined;
        var v_empty: [if (tiling.separate_v_empty) stages else 0]nvptx.Mbarrier addrspace(.shared) =
            undefined;
        var query_full: nvptx.Mbarrier addrspace(.shared) = undefined;

        pub fn queryTile() *addrspace(.shared) Rows.Tile(block_m) {
            return if (query_in_stage) @ptrCast(&tiles.stages[stages - 1]) else &tiles.q;
        }

        pub fn kTile(stage: u32) *addrspace(.shared) Rows.Tile(block_n) {
            return &tiles.stages[stage].k;
        }

        pub fn vTile(stage: u32) *addrspace(.shared) Rows.Tile(block_n) {
            return &tiles.stages[stage].v;
        }

        pub const Load = struct {
            maps: Args,
            head: u32,
            kv_head: u32,
            batch: u32,
            offset_q: u32,
            offset_k: u32,
            first_tile: u32,
            tile_count: u32,
            first_row: u32,

            pub fn init(params: ForwardParams, args: Args, work: anytype) Load {
                const tile = work.tile;
                return .{
                    .maps = args,
                    .head = tile.head,
                    .kv_head = tile.kv_head,
                    .batch = if (params.cu_seqlens_q == 0) tile.batch else 0,
                    .offset_q = tile.sequence.offset_q,
                    .offset_k = tile.sequence.offset_k,
                    .first_tile = tile.n_block_min,
                    .tile_count = tile.n_block_max - tile.n_block_min,
                    .first_row = if (specialization.pack_gqa)
                        tile.block_info.first_row
                    else
                        tile.first_row,
                };
            }

            fn copyTile(load: *const Load, n_block: u32, stage: u32) void {
                const row = load.offset_k + n_block * block_n;
                _ = k_full[stage].arriveExpectTx(comptime tiling.tileBytes(block_n));
                Rows.copyTile(
                    kTile(stage),
                    load.maps.k,
                    &k_full[stage],
                    load.kv_head,
                    row,
                    load.batch,
                );
                _ = v_full[stage].arriveExpectTx(comptime tiling.tileBytes(block_n));
                Rows.copyTile(
                    vTile(stage),
                    load.maps.v,
                    &v_full[stage],
                    load.kv_head,
                    row,
                    load.batch,
                );
            }

            pub fn start(load: *const Load) void {
                if (thread.warp() == 0 and elect.oneSync()) {
                    inline for (&k_full, &v_full, &empty) |*k_stage, *v_stage, *empty_stage| {
                        k_stage.init(1);
                        v_stage.init(1);
                        empty_stage.init(warps);
                    }
                    inline for (&v_empty) |*v_empty_stage| v_empty_stage.init(warps);
                    query_full.init(1);
                    mbarrier.pipelineInitFence();
                    prefetchMaps(load.maps);
                    _ = query_full.arriveExpectTx(comptime tiling.queryBytes());
                    const query_row = load.offset_q + load.first_row;
                    Rows.copyTile(
                        queryTile(),
                        load.maps.q,
                        &query_full,
                        load.head,
                        query_row,
                        load.batch,
                    );
                    inline for (0..initial_tiles) |prefetched| {
                        const first: u32 = prefetched;
                        if (first < load.tile_count) load.copyTile(load.first_tile + first, first);
                    }
                }
                nvptx.barWarpSync(.all);
                mbarrier.pipelineInitWait(.cta, warps * 32, .other);
                mbarrier.wait(.cta, &query_full, 0);
            }

            pub fn queryConsumed(load: *const Load) void {
                nvptx.barrierSyncAligned(.work_group, null);
                if (query_in_stage) {
                    if (thread.warp() == 0 and stages - 1 < load.tile_count and elect.oneSync()) {
                        load.copyTile(load.first_tile + stages - 1, stages - 1);
                    }
                    nvptx.barWarpSync(.all);
                }
            }

            pub fn acquireK(_: *const Load, index: u32) u32 {
                const state: mbarrier.PipelineState(stages) = .{ .count = index };
                state.consumerWait(&k_full);
                return state.index();
            }

            pub fn acquireV(_: *const Load, index: u32) void {
                const state: mbarrier.PipelineState(stages) = .{ .count = index };
                state.consumerWait(&v_full);
            }

            fn copyReleased(
                load: *const Load,
                index: u32,
                released: *addrspace(.shared) [stages]nvptx.Mbarrier,
                full: *addrspace(.shared) [stages]nvptx.Mbarrier,
                map: *const TensorMap,
                tile: fn (u32) *addrspace(.shared) Rows.Tile(block_n),
            ) void {
                const state: mbarrier.PipelineState(stages) = .{ .count = index };
                state.consumerRelease(.warp, released);
                const next = index + stages;
                if (thread.warp() == 0 and next < load.tile_count and elect.oneSync()) {
                    mbarrier.wait(.cta, &released[state.index()], state.phase());
                    _ = full[state.index()].arriveExpectTx(comptime tiling.tileBytes(block_n));
                    Rows.copyTile(
                        tile(state.index()),
                        map,
                        &full[state.index()],
                        load.kv_head,
                        load.offset_k + (load.first_tile + next) * block_n,
                        load.batch,
                    );
                }
                nvptx.barWarpSync(.all);
            }

            pub fn releaseKeys(load: *const Load, index: u32) void {
                load.copyReleased(index, &empty, &k_full, load.maps.k, kTile);
            }

            pub fn releaseValues(load: *const Load, index: u32) void {
                load.copyReleased(index, &v_empty, &v_full, load.maps.v, vTile);
            }

            pub fn release(load: *const Load, index: u32) void {
                const state: mbarrier.PipelineState(stages) = .{ .count = index };
                state.consumerRelease(.warp, &empty);
                const refill = index + stages;
                if (thread.warp() == 0 and refill < load.tile_count and elect.oneSync()) {
                    mbarrier.wait(.cta, &empty[state.index()], state.phase());
                    load.copyTile(load.first_tile + refill, state.index());
                }
                nvptx.barWarpSync(.all);
            }
        };
    };
}

pub fn BackwardStorage(comptime tiling: configs.Sm80BwdTiling) type {
    const row_chunks = tiling.rowPitchChunks();
    const block_m = tiling.block_m;
    const block_n = tiling.block_n;
    const stages = tiling.stages;
    const threads = tiling.threads();
    const warps = tiling.warps;
    const dq_accum_warps = if (tiling.bulk_reduce) warps else 0;
    const dq_accum_box_columns = tiling.dqAccumBoxColumns();
    const Rows = Layout(row_chunks);
    const PdS = smem.Layout(block_n / Sm80FwdTiling.chunk_elements);

    return struct {
        pub const Layout = Rows;
        pub const PdSLayout = PdS;
        pub const shared_bytes = tiling.sharedBytes();

        pub const Args = struct {
            q: *const TensorMap,
            k: *const TensorMap,
            v: *const TensorMap,
            do: *const TensorMap,
            dq_accum: if (tiling.bulk_reduce) *const TensorMap else void,
        };

        const DqAccumBox = struct { values: [
            configs.Sm80BwdTiling.dq_accum_box_rows *
                dq_accum_box_columns
        ]f32 align(smem.alignment) };

        const Tiles = struct {
            k: Rows.Tile(block_n),
            v: Rows.Tile(block_n),
            q: [stages]Rows.Tile(block_m),
            do: [stages]Rows.Tile(block_m),
            p: PdS.Tile(block_m),
            ds: PdS.Tile(block_m),
            dq_accum: [dq_accum_warps]DqAccumBox,
        };

        comptime {
            std.debug.assert(@sizeOf(Tiles) == shared_bytes);
        }

        extern var shared_storage: [0]u8 align(smem.alignment) addrspace(.shared);
        const tiles: *addrspace(.shared) Tiles = @ptrCast(&shared_storage);
        var q_full: [stages]nvptx.Mbarrier addrspace(.shared) = undefined;
        var do_full: [stages]nvptx.Mbarrier addrspace(.shared) = undefined;

        pub fn kTile() *addrspace(.shared) Rows.Tile(block_n) {
            return &tiles.k;
        }

        pub fn vTile() *addrspace(.shared) Rows.Tile(block_n) {
            return &tiles.v;
        }

        pub fn qTile(buffer: u32) *addrspace(.shared) Rows.Tile(block_m) {
            return &tiles.q[buffer];
        }

        pub fn doTile(buffer: u32) *addrspace(.shared) Rows.Tile(block_m) {
            return &tiles.do[buffer];
        }

        pub fn pTile() *addrspace(.shared) PdS.Tile(block_m) {
            return &tiles.p;
        }

        pub fn dsTile() *addrspace(.shared) PdS.Tile(block_m) {
            return &tiles.ds;
        }

        pub const DqAccum = struct {
            pub const box_columns = dq_accum_box_columns;

            fn box() *addrspace(.shared) DqAccumBox {
                return &tiles.dq_accum[thread.warp()];
            }

            pub fn waitFree() void {
                if (elect.oneSync()) nvptx.cp_async_bulk.waitGroup(0, true);
                nvptx.barWarpSync(.all);
            }

            pub fn store(row: u32, column: u32, pair: @Vector(2, f32)) void {
                const chunk = smem.swizzledColumn(box_columns * 4, column / 4, row);
                const index = row * box_columns + (chunk % (box_columns / 4)) * 4 + column % 4;
                const words: *align(8) addrspace(.shared) @Vector(2, f32) =
                    @ptrCast(@alignCast(&box().values[index]));
                words.* = pair;
            }

            pub fn publish(load: *const Load, column: u32, head: u32, row: u32) void {
                nvptx.fenceProxyAsync(.shared);
                nvptx.barWarpSync(.all);
                if (elect.oneSync()) {
                    reduceBox(load.maps.dq_accum, @ptrCast(&box().values[0]), column, head, row, 0);
                    commitBulkGroup();
                }
                nvptx.barWarpSync(.all);
            }
        };

        pub const Load = struct {
            maps: Args,
            batch: u32,
            varlen: bool,

            pub fn init(params: BackwardParams, args: Args, work: anytype) Load {
                const varlen = params.cu_seqlens_k != 0;
                return .{
                    .maps = args,
                    .batch = if (varlen) 0 else work.batch,
                    .varlen = varlen,
                };
            }

            fn issues() bool {
                return thread.warp() == 0 and elect.oneSync();
            }

            fn copyQuery(
                load: *const Load,
                work: anytype,
                iteration: u32,
                comptime key_rows: u32,
            ) void {
                const step = work.step(iteration);
                const buffer = iteration % stages;
                const row = work.sequence.offset_q + step.block_info.first_row;
                const key_row = work.sequence.offset_k + work.first_key;
                const bytes = comptime tiling.tileBytes(key_rows) + tiling.tileBytes(block_m);
                _ = q_full[buffer].arriveExpectTx(bytes);
                if (key_rows > 0) Rows.copyTile(
                    kTile(),
                    load.maps.k,
                    &q_full[buffer],
                    work.kv_head,
                    key_row,
                    load.batch,
                );
                Rows.copyTile(
                    qTile(buffer),
                    load.maps.q,
                    &q_full[buffer],
                    step.head,
                    row,
                    load.batch,
                );
                _ = do_full[buffer].arriveExpectTx(bytes);
                if (key_rows > 0) Rows.copyTile(
                    vTile(),
                    load.maps.v,
                    &do_full[buffer],
                    work.kv_head,
                    key_row,
                    load.batch,
                );
                Rows.copyTile(
                    doTile(buffer),
                    load.maps.do,
                    &do_full[buffer],
                    step.head,
                    row,
                    load.batch,
                );
            }

            pub fn start(load: *const Load, work: anytype) void {
                if (issues()) {
                    inline for (&q_full, &do_full) |*q_stage, *do_stage| {
                        q_stage.init(1);
                        do_stage.init(1);
                    }
                    mbarrier.pipelineInitFence();
                    prefetchMaps(load.maps);
                    if (work.iterations() > 0) load.copyQuery(work, 0, block_n);
                }
                nvptx.barWarpSync(.all);
                mbarrier.pipelineInitWait(.cta, threads, .other);
                if (work.iterations() == 0) return;
                mbarrier.wait(.cta, &q_full[0], 0);
                if (load.varlen) {
                    Rows.clearRows(kTile(), work.key_count, threads, thread.id());
                    Rows.clearRows(
                        qTile(0),
                        work.step(0).block_info.row_count,
                        threads,
                        thread.id(),
                    );
                    nvptx.fenceProxyAsync(.shared);
                }
                nvptx.barrierSyncAligned(.work_group, null);
            }

            pub fn acquireDo(load: *const Load, iteration: u32, work: anytype) void {
                if (iteration > 0) return;
                mbarrier.wait(.cta, &do_full[0], 0);
                if (load.varlen) {
                    Rows.clearRows(vTile(), work.key_count, threads, thread.id());
                    Rows.clearRows(
                        doTile(0),
                        work.step(0).block_info.row_count,
                        threads,
                        thread.id(),
                    );
                    nvptx.fenceProxyAsync(.shared);
                    nvptx.barrierSyncAligned(.work_group, null);
                }
            }

            pub fn prefetch(load: *const Load, next: u32, count: u32, work: anytype) void {
                if (stages == 2 and next < count and issues()) load.copyQuery(work, next, 0);
                nvptx.barWarpSync(.all);
            }

            pub fn release(load: *const Load, iteration: u32, count: u32, work: anytype) void {
                const next = iteration + 1;
                if (stages == 1 and next < count) {
                    nvptx.barrierSyncAligned(.work_group, null);
                    if (issues()) load.copyQuery(work, next, 0);
                    nvptx.barWarpSync(.all);
                }
            }

            pub fn finish(load: *const Load, iteration: u32, count: u32, work: anytype) void {
                const next = iteration + 1;
                if (next < count) {
                    const state: mbarrier.PipelineState(stages) = .{ .count = next };
                    state.consumerWait(&q_full);
                    state.consumerWait(&do_full);
                    if (load.varlen) {
                        const valid_rows = work.step(next).block_info.row_count;
                        Rows.clearRows(qTile(state.index()), valid_rows, threads, thread.id());
                        Rows.clearRows(doTile(state.index()), valid_rows, threads, thread.id());
                        nvptx.fenceProxyAsync(.shared);
                    }
                }
                nvptx.barrierSyncAligned(.work_group, null);
            }
        };
    };
}
