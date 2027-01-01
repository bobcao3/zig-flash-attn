const std = @import("std");
const nvptx = std.nvptx;
const cp_async = nvptx.cp_async;
const configurations = @import("configs");
const hw_base = @import("hw_base");
const hw_async = @import("hw_async");
const attn = @import("attn");

const fragments = hw_base.fragments;
const smem = hw_base.smem;
const thread = hw_base.thread;
const mbarrier = hw_async.mbarrier;
const common = @import("attn_inter_seq").common;

const Chunk = fragments.Chunk;
const Accumulator = fragments.Accumulator;
const persistent = configurations.inter_sequence_persistent;
const block_n = persistent.block_n;
const chunk_elements = configurations.Sm80FwdTiling.chunk_elements;
const cta_threads = persistent.cta_warps * nvptx.warp_size;

pub const Params = common.Params;
pub const Args = common.Args;
pub const names = common.names;
const Trace = common.Trace;
const TileCountSemaphore = common.TileCountSemaphore;
const NextWork = common.NextWork;
const Work = common.Work;
const TileScheduler = common.TileScheduler;
const NBlockCursor = common.NBlockCursor;
const maskScores = common.maskScores;
const storeHalfRows = common.storeHalfRows;
const combineSplits = common.combineSplits;

extern var shared_storage: [0]u8 align(smem.alignment) addrspace(.shared);
var next_tile_idx: [2][2]u32 addrspace(.shared) = undefined;
var arrived_splits: u32 addrspace(.shared) = undefined;
var tile_scheduler: TileScheduler addrspace(.shared) = undefined;
const warp_group_barriers = [2]nvptx.NamedBarrier{ @fromBackingInt(1), @fromBackingInt(2) };

pub fn Pipeline(comptime stages: u32) type {
    return struct {
        write: State = .{},
        read: State = .{},

        pub var k_full: [stages]nvptx.Mbarrier addrspace(.shared) = undefined;
        pub var v_full: [stages]nvptx.Mbarrier addrspace(.shared) = undefined;
        pub var empty: [stages]nvptx.Mbarrier addrspace(.shared) = undefined;

        pub const State = struct {
            index: u32 = 0,
            phase: u32 = 0,

            pub fn advance(state: *State) void {
                const wraps = state.index + 1 == stages;
                state.index = if (wraps) 0 else state.index + 1;
                state.phase ^= @intFromBool(wraps);
            }
        };

        pub fn initBarriers(threads: u32, warps: u32) void {
            if (thread.id() == 0) {
                for (&k_full, &v_full, &empty) |*k, *v, *stage_empty| {
                    k.init(threads);
                    v.init(threads);
                    stage_empty.init(warps);
                }
                mbarrier.pipelineInitFence();
            }
            nvptx.barrierSyncAligned(.work_group, null);
        }
    };
}

const KvPipeline = Pipeline(persistent.stages);

pub fn Kernel(comptime head_dim: u32, comptime packs: bool) type {
    return struct {
        const CtaWorker = TileWorker(head_dim, persistent.cta_warps, packs);
        const WarpGroupWorker = TileWorker(head_dim, configurations.warps_per_warp_group, packs);

        pub const threads = cta_threads;
        pub const shared_bytes = persistent.sharedBytes(head_dim);

        comptime {
            std.debug.assert(shared_bytes == CtaWorker.shared_bytes);
            std.debug.assert(shared_bytes == 2 * WarpGroupWorker.shared_bytes);
            std.debug.assert(CtaWorker.threads == threads);
            std.debug.assert(2 * WarpGroupWorker.threads == threads);
        }

        pub fn run(params: Params, _: Args) void {
            var trace: Trace = .init(params.profiling_buf);
            defer trace.finish();
            trace.begin(.setup);
            if (thread.warp() == 0) {
                const scheduler: TileScheduler =
                    .init(params, packs, TileScheduler.cta_block_m, true);
                if (thread.lane() == 0) tile_scheduler = scheduler;
            }
            KvPipeline.initBarriers(threads, threads);
            trace.end(.setup);
            const cta: CtaWorker = .{ .index = 0 };
            cta.processTiles(params, &trace);
            nvptx.barrierSyncAligned(.work_group, null);
            const warp_group: WarpGroupWorker = .{ .index = thread.warp() / WarpGroupWorker.warps };
            warp_group.processTiles(params, &trace);
            nvptx.barrierSyncAligned(.work_group, null);
            if (thread.id() == 0) TileCountSemaphore.finishCta(params);
        }
    };
}

const Span = struct {
    first: u32,
    end: u32,

    const all: Span = .{ .first = 0, .end = block_n / 16 };

    inline fn holds(span: Span, index: u32) bool {
        return index >= span.first and index < span.end;
    }
};

fn TileWorker(comptime head_dim: u32, comptime worker_warps: u32, comptime packs: bool) type {
    const row_chunks = head_dim / chunk_elements;
    const Rows = smem.Layout(row_chunks);
    const KvTile = Rows.Tile(block_n);
    const KvAddresses = Rows.PairAddresses(block_n);
    const Online = fragments.Softmax(block_n);
    const Query = [head_dim / 16]@Vector(4, u32);
    const Output = [row_chunks]Accumulator;
    const Cursor = NBlockCursor(block_n);
    return struct {
        index: u32,

        const Worker = @This();
        pub const warps = worker_warps;
        pub const threads = warps * nvptx.warp_size;
        pub const block_m = warps * 16;
        const tile_buffers = persistent.tile_buffers * warps / persistent.cta_warps;
        const whole_cta = warps == persistent.cta_warps;
        const stages = persistent.stages;
        const QueryTile = Rows.Tile(block_m);
        pub const shared_bytes = tile_buffers * @sizeOf(KvTile);
        const slices_small_blocks = whole_cta and !persistent.capsRegisters(head_dim);
        const skips_key_groups = !persistent.capsRegisters(head_dim);
        const queue: TileScheduler.Queue = if (whole_cta) .cta else .warp_group;

        comptime {
            std.debug.assert(tile_buffers == stages * @as(u32, if (whole_cta) 2 else 1));
        }

        fn threadId(worker: Worker) u32 {
            return thread.id() - worker.index * threads;
        }

        fn warp(worker: Worker) u32 {
            return thread.warp() - worker.index * warps;
        }

        fn tileBuffer(worker: Worker, buffer: u32) *addrspace(.shared) KvTile {
            const tiles: [*]addrspace(.shared) KvTile = @ptrCast(@alignCast(&shared_storage));
            return &tiles[worker.index * tile_buffers + buffer];
        }

        fn kTile(worker: Worker, stage: u32) *addrspace(.shared) KvTile {
            return worker.tileBuffer(2 * stage);
        }

        fn vTile(worker: Worker, stage: u32) *addrspace(.shared) KvTile {
            return worker.tileBuffer(2 * stage + 1);
        }

        fn queryTile(worker: Worker, buffer: u32) *addrspace(.shared) QueryTile {
            return @ptrCast(worker.tileBuffer(buffer));
        }

        const Load = struct {
            cursor: Cursor,
            copier: RowCopy,
            keys: RowSource,
            values: RowSource,
            next: NextWork,

            fn advance(load: *Load, params: Params) void {
                load.cursor.advance(params);
                if (!load.cursor.valid()) load.next.prefetch(params, &tile_scheduler, queue);
            }

            fn copyRows(
                load: *Load,
                comptime kind: enum { keys, values },
                destination: *addrspace(.shared) KvTile,
            ) void {
                if (!load.cursor.valid()) return;
                const source = if (kind == .keys) load.keys else load.values;
                const first_key = load.cursor.firstKey();
                load.copier.copy(destination, source, first_key, load.cursor.keysLeft());
            }

            fn copyTile(
                load: *Load,
                worker: Worker,
                params: Params,
                write: *KvPipeline.State,
            ) void {
                if (!load.cursor.valid()) return;
                const first_key = load.cursor.firstKey();
                const keys_left = load.cursor.keysLeft();
                const stage = write.index;
                mbarrier.wait(.cta, &KvPipeline.empty[stage], write.phase ^ 1);
                load.copier.copy(worker.kTile(stage), load.keys, first_key, keys_left);
                mbarrier.arrive(.cp_async, &KvPipeline.k_full[stage]);
                load.copier.copy(worker.vTile(stage), load.values, first_key, keys_left);
                mbarrier.arrive(.cp_async, &KvPipeline.v_full[stage]);
                load.advance(params);
                write.advance();
            }
        };

        fn processTiles(worker: Worker, params: Params, trace: *Trace) void {
            const tile_count = tile_scheduler.tileCount(queue);
            const leader = worker.threadId() == 0;
            var parity: u1 = 0;
            var pipeline: KvPipeline = .{};
            trace.begin(.get_next_work);
            const first: NextWork = .{
                .leader = leader,
                .tile_idx = &next_tile_idx[worker.index][parity],
            };
            first.prefetch(params, &tile_scheduler, queue);
            worker.sync();
            var tile_idx = first.tile_idx.*;
            trace.end(.get_next_work);
            while (tile_idx < tile_count) {
                parity +%= 1;
                const next: NextWork = .{
                    .leader = leader,
                    .tile_idx = &next_tile_idx[worker.index][parity],
                };
                var published = false;
                trace.begin(.tile);
                trace.begin(.locate);
                const located = tile_scheduler.locate(params, queue, tile_idx);
                trace.end(.locate);
                if (located) |work| {
                    published = worker.process(params, work, &pipeline, next, trace);
                } else next.prefetch(params, &tile_scheduler, queue);
                trace.end(.tile);
                trace.begin(.get_next_work);
                if (!published) worker.sync();
                trace.end(.get_next_work);
                tile_idx = next.tile_idx.*;
            }
        }

        fn sync(worker: Worker) void {
            if (whole_cta) return nvptx.barrierSyncAligned(.work_group, null);
            switch (worker.index) {
                0 => nvptx.barrierSyncAligned(warp_group_barriers[0], threads),
                else => nvptx.barrierSyncAligned(warp_group_barriers[1], threads),
            }
        }

        const RowCopy = struct {
            slot: u32,
            row: u32,
            column: u32,

            const row_threads = Rows.swizzle_columns;
            const rows_per_pass = threads / row_threads;
            const thread_columns = row_chunks / row_threads;

            comptime {
                std.debug.assert(row_chunks % row_threads == 0 and rows_per_pass % 8 == 0);
                std.debug.assert(block_n % rows_per_pass == 0);
            }

            fn init(worker: Worker) RowCopy {
                const row = worker.threadId() / row_threads;
                const column = worker.threadId() % row_threads;
                return .{ .slot = Rows.slot(row, column), .row = row, .column = column };
            }

            fn copy(
                copier: RowCopy,
                destination: *addrspace(.shared) KvTile,
                source: RowSource,
                first_row: u32,
                valid_rows: u32,
            ) void {
                const rows_left = @as(i32, @bitCast(valid_rows)) - @as(i32, @bitCast(copier.row));
                var address = source.first + first_row * source.row_bytes;
                inline for (0..block_n / rows_per_pass) |pass| {
                    const pass_row: u32 = pass * rows_per_pass;
                    const size: u32 = if (pass_row < rows_left) @sizeOf(Chunk) else 0;
                    inline for (0..thread_columns) |thread_column| {
                        const column: u32 = thread_column * row_threads;
                        const chunk: *addrspace(.global) const Chunk =
                            @ptrFromInt(address + column * @sizeOf(Chunk));
                        cp_async.copyZeroFill(
                            .cache_global_level,
                            &destination[copier.slot + comptime Rows.slot(pass_row, column)],
                            chunk,
                            size,
                        );
                    }
                    address += source.pass_bytes;
                }
            }
        };

        fn copyQueries(
            copier: RowCopy,
            params: Params,
            destination: *addrspace(.shared) QueryTile,
            rows: common.QueryRows(packs, &tile_scheduler),
        ) void {
            const element_bytes = @sizeOf(Chunk) / chunk_elements;
            inline for (0..block_m / RowCopy.rows_per_pass) |pass| {
                const pass_row: u32 = pass * RowCopy.rows_per_pass;
                const row = copier.row + pass_row;
                const valid = row < rows.count;
                const source_row = if (valid) row else 0;
                const offset = rows.offset(source_row, params.q_row_stride, params.q_head_stride);
                const address = params.q + element_bytes * offset + copier.column * @sizeOf(Chunk);
                inline for (0..RowCopy.thread_columns) |thread_column| {
                    const column: u32 = thread_column * RowCopy.row_threads;
                    const slot = copier.slot + comptime Rows.slot(pass_row, column);
                    const chunk: *addrspace(.global) const Chunk =
                        @ptrFromInt(address + column * @sizeOf(Chunk));
                    cp_async.copyZeroFill(
                        .cache_global_level,
                        &destination[slot],
                        chunk,
                        if (valid) @sizeOf(Chunk) else 0,
                    );
                }
            }
        }

        const RowSource = struct {
            first: u64,
            row_bytes: u64,
            pass_bytes: u64,

            fn init(copier: RowCopy, address: u64, offset: u64, stride: u64) RowSource {
                const element_bytes = @sizeOf(Chunk) / chunk_elements;
                const row_bytes = stride * element_bytes;
                return .{
                    .first = address + offset * element_bytes + copier.row * row_bytes +
                        copier.column * @sizeOf(Chunk),
                    .row_bytes = row_bytes,
                    .pass_bytes = RowCopy.rows_per_pass * row_bytes,
                };
            }
        };

        const Lanes = struct {
            k: KvAddresses,
            v: KvAddresses,

            fn init() Lanes {
                const lane = thread.lane();
                return .{
                    .k = .init(lane % 8 + lane / 16 * 8, (lane / 8) % 2),
                    .v = .init(lane % 8 + ((lane / 8) % 2) * 8, lane / 16),
                };
            }
        };

        fn loadQuery(tile: *addrspace(.shared) QueryTile, first_row: u32) Query {
            const lane = thread.lane();
            const addresses = Rows.PairAddresses(block_m).init(first_row + lane % 16, lane / 16);
            var query: Query = undefined;
            inline for (&query, 0..) |*fragment, k_step| {
                fragment.* = nvptx.ldmatrix(.x4, false, addresses.chunk(tile, 0, k_step * 2));
            }
            return query;
        }

        inline fn qkScores(
            query: Query,
            k_tile: *addrspace(.shared) KvTile,
            k_addresses: KvAddresses,
            visible: Span,
        ) Online.Scores {
            @setEvalBranchQuota(100_000);
            var scores: Online.Scores = @splat(@splat(0));
            inline for (query, 0..) |fragment, k_step| {
                inline for (0..block_n / 16) |j| {
                    if (visible.holds(j)) {
                        const b = nvptx.ldmatrix(
                            .x4,
                            false,
                            k_addresses.chunk(k_tile, j * 16, k_step * 2),
                        );
                        scores[2 * j] = nvptx.mmaSync(
                            fragments.mma_m16n8k16,
                            fragment,
                            @Vector(2, u32){ b[0], b[1] },
                            scores[2 * j],
                        );
                        scores[2 * j + 1] = nvptx.mmaSync(
                            fragments.mma_m16n8k16,
                            fragment,
                            @Vector(2, u32){ b[2], b[3] },
                            scores[2 * j + 1],
                        );
                    }
                }
            }
            return scores;
        }

        fn visibleGroups(worker: Worker, cursor: *const Cursor, rows: common.QueryRows(packs, &tile_scheduler)) Span {
            const row = worker.warp() * 16;
            if (row >= rows.count) return .{ .first = 0, .end = 0 };
            const first_key: i32 = @intCast(cursor.n_block * block_n);
            const last_row = @min(row + 15, rows.count - 1);
            const col_limit_left = cursor.block_info.colLimitLeft(@intCast(rows.token(row)));
            const col_limit_right =
                cursor.block_info.colLimitRight(@intCast(rows.token(last_row)));
            const first = @max(0, @divFloor(col_limit_left - first_key, 16));
            const end = @min(block_n / 16, @divFloor(col_limit_right - first_key + 15, 16));
            return .{ .first = @intCast(first), .end = @intCast(@max(first, end)) };
        }

        inline fn accumulateOutput(
            output: *Output,
            step: Online.Step,
            v_tile: *addrspace(.shared) KvTile,
            v_addresses: KvAddresses,
            visible: Span,
        ) void {
            @setEvalBranchQuota(100_000);
            if (step.should_rescale) {
                inline for (output) |*fragment| fragment.* *= step.row_scale;
            }
            inline for (0..block_n / 16) |k_step| {
                if (visible.holds(k_step)) inline for (0..row_chunks / 2) |column_pair| {
                    const b = nvptx.ldmatrix(
                        .x4,
                        true,
                        v_addresses.chunk(v_tile, k_step * 16, column_pair * 2),
                    );
                    const probabilities = step.probabilities[k_step];
                    output[2 * column_pair] = nvptx.mmaSync(
                        fragments.mma_m16n8k16,
                        probabilities,
                        @Vector(2, u32){ b[0], b[1] },
                        output[2 * column_pair],
                    );
                    output[2 * column_pair + 1] = nvptx.mmaSync(
                        fragments.mma_m16n8k16,
                        probabilities,
                        @Vector(2, u32){ b[2], b[3] },
                        output[2 * column_pair + 1],
                    );
                };
            }
        }

        const SliceOnline = fragments.Softmax(16);
        const SliceOutput = [row_chunks / 2]Accumulator;
        const SliceStates = [warps][row_chunks / 2 + 1][nvptx.warp_size]Accumulator;

        fn processSlicedK(
            worker: Worker,
            params: Params,
            rows: common.QueryRows(packs, &tile_scheduler),
            pipeline: *KvPipeline,
            load: *Load,
            cursor: *Cursor,
            query_tile: *addrspace(.shared) QueryTile,
            trace: *Trace,
        ) void {
            // Issue only the first K/V tile (stage W) before `worker.sync()`. The previous tile's
            // `storeOutput` may still be staging in stage `(W + 1) % 3` across other warps, so the
            // second prefetch must wait until after `worker.sync()`.
            load.copyTile(worker, params, &pipeline.write);
            cp_async.commitGroup();
            cp_async.waitGroup(1);
            worker.sync();
            load.copyTile(worker, params, &pipeline.write);
            const query = loadQuery(query_tile, 0);
            worker.sync();
            trace.end(.load_q);
            const lane = thread.lane();
            const key_slice = worker.warp() % 4;
            const hdim_half = worker.warp() / 4;
            const key_row = key_slice * 16 + lane % 8;
            const k_addresses: KvAddresses = .init(key_row + lane / 16 * 8, (lane / 8) % 2);
            const v_addresses: KvAddresses =
                .init(key_row + ((lane / 8) % 2) * 8, hdim_half * (row_chunks / 2) + lane / 16);
            var softmax = SliceOnline.init();
            var output: SliceOutput = @splat(@splat(0));
            while (cursor.valid()) {
                load.copyTile(worker, params, &pipeline.write);
                const stage = pipeline.read.index;
                const phase = pipeline.read.phase;
                trace.begin(.scores);
                trace.begin(.wait_k);
                mbarrier.wait(.cta, &KvPipeline.k_full[stage], phase);
                trace.end(.wait_k);
                trace.begin(.qk_mma);
                var scores: SliceOnline.Scores = @splat(@splat(0));
                const k_tile = worker.kTile(stage);
                inline for (query, 0..) |fragment, k_step| {
                    const b = nvptx.ldmatrix(
                        .x4,
                        false,
                        k_addresses.chunk(k_tile, 0, k_step * 2),
                    );
                    scores[0] = nvptx.mmaSync(
                        fragments.mma_m16n8k16,
                        fragment,
                        @Vector(2, u32){ b[0], b[1] },
                        scores[0],
                    );
                    scores[1] = nvptx.mmaSync(
                        fragments.mma_m16n8k16,
                        fragment,
                        @Vector(2, u32){ b[2], b[3] },
                        scores[1],
                    );
                }
                trace.end(.qk_mma);
                if (cursor.needsMask()) {
                    const first_column = cursor.n_block * block_n + key_slice * 16;
                    maskScores(&scores, cursor.block_info, first_column, rows, lane / 4);
                }
                trace.end(.scores);
                trace.begin(.softmax);
                const step = SliceOnline.orderedStep(
                    &softmax,
                    .in_branch,
                    scores,
                    params.softmax_scale_log2,
                );
                trace.end(.softmax);
                trace.begin(.output);
                trace.begin(.wait_v);
                mbarrier.wait(.cta, &KvPipeline.v_full[stage], phase);
                trace.end(.wait_v);
                trace.begin(.pv_mma);
                if (step.should_rescale) {
                    inline for (&output) |*fragment| fragment.* *= step.row_scale;
                }
                const v_tile = worker.vTile(stage);
                inline for (0..row_chunks / 4) |column_pair| {
                    const b = nvptx.ldmatrix(
                        .x4,
                        true,
                        v_addresses.chunk(v_tile, 0, column_pair * 2),
                    );
                    output[2 * column_pair] = nvptx.mmaSync(
                        fragments.mma_m16n8k16,
                        step.probabilities[0],
                        @Vector(2, u32){ b[0], b[1] },
                        output[2 * column_pair],
                    );
                    output[2 * column_pair + 1] = nvptx.mmaSync(
                        fragments.mma_m16n8k16,
                        step.probabilities[0],
                        @Vector(2, u32){ b[2], b[3] },
                        output[2 * column_pair + 1],
                    );
                }
                trace.end(.pv_mma);
                trace.end(.output);
                _ = KvPipeline.empty[stage].arrive();
                pipeline.read.advance();
                cursor.advance(params);
            }
            trace.begin(.get_next_work);
            worker.sync();
            trace.end(.get_next_work);
            trace.begin(.store);
            const states: *addrspace(.shared) SliceStates =
                @ptrCast(@alignCast(worker.tileBuffer(0)));
            const own = &states[worker.warp()];
            inline for (output, 0..) |fragment, chunk| own[chunk][lane] = fragment;
            own[row_chunks / 2][lane] = .{
                softmax.row_max[0], softmax.row_max[1], softmax.rest_sum[0], softmax.rest_sum[1],
            };
            worker.sync();
            if (key_slice == 0) {
                for (1..4) |other_slice| {
                    const other = &states[worker.warp() + other_slice];
                    const state = other[row_chunks / 2][lane];
                    const own_scale, const other_scale = softmax.combine(.{
                        .row_max = .{ state[0], state[1] },
                        .rest_sum = .{ state[2], state[3] },
                    }, params.softmax_scale_log2);
                    inline for (&output, 0..) |*fragment, chunk| {
                        fragment.* = fragment.* * own_scale + other[chunk][lane] * other_scale;
                    }
                }
                storeHalfRows(head_dim, params, softmax, output, rows, 0, hdim_half);
            }
            worker.sync();
            trace.end(.store);
        }

        fn storeOutput(
            worker: Worker,
            params: Params,
            softmax: Online,
            output: Output,
            rows: common.QueryRows(packs, &tile_scheduler),
            tile: *addrspace(.shared) QueryTile,
        ) void {
            const finalized = Online.finalize(softmax, params.softmax_scale_log2);
            const lane = thread.lane();
            const warp_row = worker.warp() * 16;
            inline for (output, 0..) |fragment, n_tile| {
                inline for (.{ 0, 1 }) |row_half| {
                    const words: [*]addrspace(.shared) u32 = @ptrCast(Rows.chunk(
                        tile,
                        warp_row + lane / 4 + row_half * 8,
                        n_tile,
                        lane / 4,
                    ));
                    words[lane % 4] = @backingInt(nvptx.Bf16x2.fromF32(
                        fragment[row_half * 2] * finalized.row_scale[row_half],
                        fragment[row_half * 2 + 1] * finalized.row_scale[row_half],
                    ));
                }
            }
            nvptx.barWarpSync(.all);
            const o: [*]addrspace(.global) Chunk = @ptrFromInt(params.o);
            inline for (0..16 * row_chunks / nvptx.warp_size) |pass| {
                const pass_first: u32 = pass * nvptx.warp_size;
                const index = pass_first + lane;
                const tile_row = index / row_chunks;
                const column = index % row_chunks;
                const row = warp_row + tile_row;
                if (row < rows.count) {
                    const offset = rows.offset(row, params.o_row_stride, params.o_head_stride);
                    o[offset / chunk_elements + column] =
                        Rows.chunk(tile, row, column, tile_row).*;
                }
            }
            if (lane % 4 == 0) {
                const lse: [*]addrspace(.global) f32 = @ptrFromInt(params.lse);
                inline for (.{ 0, 1 }) |row_half| {
                    const row = warp_row + lane / 4 + row_half * 8;
                    if (row < rows.count) {
                        const index = rows.headOf(row) * params.lse_head_stride +
                            rows.first_query + rows.token(row);
                        lse[index] = finalized.lse[row_half];
                    }
                }
            }
        }

        fn process(
            worker: Worker,
            params: Params,
            work: Work,
            pipeline: *KvPipeline,
            next: NextWork,
            trace: *Trace,
        ) bool {
            const rows: common.QueryRows(packs, &tile_scheduler) = .init(work, block_m);
            const kv_head = tile_scheduler.qhead_per_kvhead.divide(rows.head);
            const copier: RowCopy = .init(worker);
            const free_stage = (pipeline.read.index + stages - 1) % stages;
            const query_buffer = if (whole_cta) 2 * free_stage else tile_buffers - 1;
            const query_tile = worker.queryTile(query_buffer);
            trace.begin(.load_q);
            copyQueries(copier, params, query_tile, rows);
            cp_async.commitGroup();
            trace.begin(.locate);
            var cursor: Cursor = .init(params, work, rows.token(0), rows.tokenCount());
            trace.end(.locate);
            if (whole_cta and work.num_splits > 1) {
                const first_n_block, const n_blocks = work.splitNBlocks(block_m, block_n);
                cursor.skip(params, first_n_block);
                cursor.limit(n_blocks);
            }
            var load: Load = .{
                .cursor = cursor,
                .copier = copier,
                .keys = .init(
                    copier,
                    params.k,
                    kv_head * params.k_head_stride,
                    params.k_row_stride,
                ),
                .values = .init(
                    copier,
                    params.v,
                    kv_head * params.v_head_stride,
                    params.v_row_stride,
                ),
                .next = next,
            };
            if (!load.cursor.valid()) next.prefetch(params, &tile_scheduler, queue);
            const lanes: Lanes = .init();
            const has_rows = worker.warp() * 16 < rows.count;
            var softmax = Online.init();
            var output: Output = @splat(@splat(0));
            if (whole_cta) {
                if (slices_small_blocks and rows.count <= 16 and work.num_splits == 1) {
                    worker.processSlicedK(
                        params,
                        rows,
                        pipeline,
                        &load,
                        &cursor,
                        query_tile,
                        trace,
                    );
                    return true;
                }
                load.copyTile(worker, params, &pipeline.write);
                cp_async.commitGroup();
                cp_async.waitGroup(1);
                worker.sync();
                const query = loadQuery(query_tile, worker.warp() * 16);
                worker.sync();
                trace.end(.load_q);
                while (cursor.valid()) {
                    load.copyTile(worker, params, &pipeline.write);
                    const stage = pipeline.read.index;
                    const phase = pipeline.read.phase;
                    trace.begin(.scores);
                    trace.begin(.wait_k);
                    mbarrier.wait(.cta, &KvPipeline.k_full[stage], phase);
                    trace.end(.wait_k);
                    const masked = cursor.needsMask();
                    if (has_rows and (!masked or sees: {
                        const visible = worker.visibleGroups(&cursor, rows);
                        break :sees visible.first < visible.end;
                    })) {
                        trace.begin(.qk_mma);
                        var scores = qkScores(query, worker.kTile(stage), lanes.k, .all);
                        trace.end(.qk_mma);
                        if (masked) {
                            const first_column = cursor.n_block * block_n;
                            const row = worker.warp() * 16 + thread.lane() / 4;
                            maskScores(&scores, cursor.block_info, first_column, rows, row);
                        }
                        trace.end(.scores);
                        trace.begin(.softmax);
                        const step = Online.orderedStep(
                            &softmax,
                            .in_branch,
                            scores,
                            params.softmax_scale_log2,
                        );
                        trace.end(.softmax);
                        trace.begin(.output);
                        trace.begin(.wait_v);
                        mbarrier.wait(.cta, &KvPipeline.v_full[stage], phase);
                        trace.end(.wait_v);
                        trace.begin(.pv_mma);
                        accumulateOutput(&output, step, worker.vTile(stage), lanes.v, .all);
                        trace.end(.pv_mma);
                        trace.end(.output);
                    } else {
                        trace.end(.scores);
                        trace.begin(.wait_v);
                        mbarrier.wait(.cta, &KvPipeline.v_full[stage], phase);
                        trace.end(.wait_v);
                    }
                    _ = KvPipeline.empty[stage].arrive();
                    pipeline.read.advance();
                    cursor.advance(params);
                }
                trace.begin(.get_next_work);
                worker.sync();
                trace.end(.get_next_work);
                if (work.num_splits > 1) {
                    if (!combineSplits(params, &softmax, &output, work, trace, &arrived_splits)) return true;
                }
                trace.begin(.store);
                const staging = worker.queryTile(2 * ((pipeline.write.index + 1) % stages));
                worker.storeOutput(params, softmax, output, rows, staging);
                trace.end(.store);
                return true;
            }
            load.copyRows(.keys, worker.tileBuffer(0));
            cp_async.commitGroup();
            load.copyRows(.values, worker.tileBuffer(1));
            cp_async.commitGroup();
            if (load.cursor.valid()) load.advance(params);
            cp_async.waitGroup(2);
            worker.sync();
            const query = loadQuery(query_tile, worker.warp() * 16);
            trace.end(.load_q);
            var k_buffer: u32 = 0;
            while (cursor.valid()) {
                const v_buffer = if (k_buffer == tile_buffers - 1) 0 else k_buffer + 1;
                const next_k_buffer = if (k_buffer == 0) tile_buffers - 1 else k_buffer - 1;
                trace.begin(.scores);
                trace.begin(.wait_k);
                cp_async.waitGroup(1);
                worker.sync();
                trace.end(.wait_k);
                load.copyRows(.keys, worker.tileBuffer(next_k_buffer));
                cp_async.commitGroup();
                const masked = cursor.needsMask();
                const partial = skips_key_groups and (masked or !has_rows);
                const visible = if (partial) worker.visibleGroups(&cursor, rows) else Span.all;
                trace.begin(.qk_mma);
                const k_tile = worker.tileBuffer(k_buffer);
                var scores = if (partial)
                    qkScores(query, k_tile, lanes.k, visible)
                else
                    qkScores(query, k_tile, lanes.k, .all);
                trace.end(.qk_mma);
                if (masked) {
                    const first_column = cursor.n_block * block_n;
                    const row = worker.warp() * 16 + thread.lane() / 4;
                    maskScores(&scores, cursor.block_info, first_column, rows, row);
                }
                trace.end(.scores);
                trace.begin(.wait_v);
                cp_async.waitGroup(1);
                worker.sync();
                trace.end(.wait_v);
                load.copyRows(.values, worker.tileBuffer(k_buffer));
                cp_async.commitGroup();
                const next_cursor = load.cursor;
                if (load.cursor.valid()) load.advance(params);
                trace.begin(.softmax);
                const step =
                    Online.orderedStep(&softmax, .in_branch, scores, params.softmax_scale_log2);
                trace.end(.softmax);
                trace.begin(.output);
                trace.begin(.pv_mma);
                const v_tile = worker.tileBuffer(v_buffer);
                if (partial) {
                    accumulateOutput(&output, step, v_tile, lanes.v, visible);
                } else accumulateOutput(&output, step, v_tile, lanes.v, .all);
                trace.end(.pv_mma);
                trace.end(.output);
                cursor = next_cursor;
                k_buffer = next_k_buffer;
            }
            cp_async.waitGroup(0);
            worker.sync();
            trace.begin(.store);
            worker.storeOutput(params, softmax, output, rows, query_tile);
            trace.end(.store);
            return false;
        }
    };
}
