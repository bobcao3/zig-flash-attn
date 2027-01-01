//! Grouped MXFP8 matrix multiplication `A_e B_eᵀ -> BF16` on compute capability 12.x.
//! Segments are 128-row aligned in device-resident `offsets[0..experts]`. Two-dimensional TMA
//! loads `A` tiles and three-dimensional TMA loads per-expert `B` tiles into a shared-memory ring
//! buffer; eight consumer warps multiply with block-scaled `mma.sync.m16n8k32` (`QMMA.SF`) and
//! store strided BF16 outputs directly from registers.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const hw_async = @import("hw_async");
const mma = @import("hw_mma_sm120");
const fp8 = @import("hw_fp8");
const quad_transpose = @import("quad_transpose");
const segments = @import("segments");

const configurations = configs.gemm_fp8_sm120;
const moe_sm120 = configs.sm120;
const raster = configs.tile_order;
const cluster = hw_async.cluster;
const tma = hw_async.tma_nd;
const pipeline = hw_async.pipeline;
const mbarrier = hw_async.mbarrier;
const bf16 = hw_base.bf16;
const fp8_swizzled = fp8.swizzled;

const Tile = configurations.Tile;
const Chunk = bf16.Chunk;
const zero: mma.Accumulator = @splat(0);

extern var storage: [0]u8 align(16) addrspace(.shared);

pub fn GroupedStore(comptime tile: Tile) type {
    return struct {
        const Ring = pipeline.Pipeline(tile.stages, .cta);
        const tile_m = tile.m;
        const tile_n = tile.n;
        const tile_k = tile.k;
        const stage_bytes = tile.stageBytes();
        const warp_m = tile_m / tile.warps_m;
        const warp_n = tile_n / tile.warps_n;
        const m_tiles = warp_m / 16;
        const n_tiles = warp_n / 8;
        const k_steps = tile_k / 32;
        const a_bytes = tile_m * tile_k;
        const warpgroup_reg_split = tile_n > 128 and tile.producer_warp;
        const use_clc = tile.stages == 2 and warpgroup_reg_split;
        const work_slots = 2;
        const no_tile = std.math.maxInt(u32);
        const Accumulators = [m_tiles][n_tiles]mma.Accumulator;

        const WorkItem = extern struct {
            tile_row: u32,
            tile_column: u32,
            expert: u32,
            /// Packed tile-local active row range `row_begin | (row_end << 8)` with
            /// `0 <= row_begin < row_end <= tile_m`, or `0` for the end-of-stream sentinel.
            row_bounds: u32,
        };

        var ring: Ring addrspace(.shared) = undefined;
        var work_full: if (use_clc) [work_slots]nvptx.Mbarrier else [0]u8 addrspace(.shared) = undefined;
        var work_empty: if (use_clc) [work_slots]nvptx.Mbarrier else [0]u8 addrspace(.shared) = undefined;
        var work_item: if (use_clc) [work_slots]WorkItem else [0]u32 align(16) addrspace(.shared) = undefined;
        var cancel_response: if (use_clc) cluster.CancelResponse else [0]u32 align(16) addrspace(.shared) = undefined;
        var cancel_full: if (use_clc) nvptx.Mbarrier else [0]u8 addrspace(.shared) = undefined;

        comptime {
            std.debug.assert(tile_m == 128 and tile_k == 128);
            std.debug.assert(m_tiles == 4);
            std.debug.assert(n_tiles == 4 or n_tiles == 8);
            std.debug.assert(tile.producer_warp);
            std.debug.assert(tile.warps_m * tile.warps_n == configurations.consumer_warps);
            std.debug.assert(@sizeOf(Ring) == tile.ringBytes());
            std.debug.assert(@sizeOf(WorkItem) == 16);
            if (warpgroup_reg_split) {
                const max_regs = moe_sm120.storeMaxRegisters(tile).?;
                const total_regs = (configurations.consumer_warps * moe_sm120.store_wide_consumer_registers +
                    moe_sm120.store_wide_producer_warps * moe_sm120.store_wide_producer_registers) * 32;
                std.debug.assert(total_regs <= max_regs * moe_sm120.storeThreads(tile));
                std.debug.assert(total_regs <= 65536);
            }
        }

        const Problem = struct {
            out: u64,
            scale_a: u64,
            scale_b: u64,
            out_stride: u32,
            seg_start: u32,
            seg_end: u32,
            n: u32,
            weight_n: u32,
            k_blocks: u32,
        };

        const Loader = struct {
            map_a: *const tma.TensorMap,
            map_b: *const tma.TensorMap,
            base: u32,
            tile_row: u32,
            tile_column: u32,
            expert: u32,

            fn load(loader: Loader, slot: Ring.Slot, block: u32) void {
                mbarrier.waitPhaseBounded(
                    ring.emptyBarrier(slot),
                    ~slot.phase,
                    null,
                    configurations.wait_limit_ns,
                );
                ring.producerExpect(slot, stage_bytes);
                const stage = loader.base + slot.index * stage_bytes;
                const k: i32 = @intCast(block * tile_k);
                const full = ring.fullBarrier(slot);
                tma.load(2, stage, loader.map_a, .{ k, @intCast(loader.tile_row) }, full, null);
                tma.load(
                    3,
                    stage + a_bytes,
                    loader.map_b,
                    .{ k, @intCast(loader.tile_column), @intCast(loader.expert) },
                    full,
                    null,
                );
            }

            fn loadStage(
                loader: Loader,
                comptime stage_idx: u32,
                block: u32,
                comptime wait_empty: bool,
                empty_phase: u32,
            ) void {
                if (comptime wait_empty) {
                    mbarrier.waitPhaseBounded(
                        &ring.empty[stage_idx],
                        empty_phase,
                        null,
                        configurations.wait_limit_ns,
                    );
                }
                const full = &ring.full[stage_idx];
                _ = full.arriveExpectTx(stage_bytes);
                const stage = loader.base + stage_idx * stage_bytes;
                const k: i32 = @intCast(block * tile_k);
                tma.load(2, stage, loader.map_a, .{ k, @intCast(loader.tile_row) }, full, null);
                tma.load(
                    3,
                    stage + a_bytes,
                    loader.map_b,
                    .{ k, @intCast(loader.tile_column), @intCast(loader.expert) },
                    full,
                    null,
                );
            }
        };

        const ConsumerParams = struct {
            out: u64,
            scale_a: u64,
            scale_b: u64,
            scale_b_stride: u64,
            out_stride: u32,
            n: u32,
            weight_n: u32,
            k_blocks: u32,
            /// Runtime zero (`k & 1`, always 0 since `k % 128 == 0`) forming a 1-op RAW dependency
            /// from `mmaStep(0)` to next-stage scale loads so `ptxas` never hoists an `LDG` above
            /// the current stage's `W5` wait.
            zero_mask: u32,
        };

        fn requestCancel(requests: *u32) void {
            if (requests.* > 0) nvptx.fenceProxyAsync(.shared);
            _ = cancel_full.arriveExpectTx(@sizeOf(cluster.CancelResponse));
            cluster.tryCancel(&cancel_response, &cancel_full, false);
            requests.* += 1;
        }

        fn publishWork(work_step: *u32, item: WorkItem) void {
            const step = work_step.*;
            const slot = step & 1;
            const phase = (step >> 1) & 1;
            mbarrier.waitPhaseBounded(
                &work_empty[slot],
                phase ^ 1,
                null,
                configurations.wait_limit_ns,
            );
            work_item[slot] = item;
            _ = work_full[slot].arrive();
            work_step.* = step + 1;
        }

        inline fn popWork(work_step: *u32, is_lane0: bool) WorkItem {
            const step = work_step.*;
            const slot = step & 1;
            const phase = (step >> 1) & 1;
            mbarrier.waitPhaseBounded(
                &work_full[slot],
                phase,
                null,
                configurations.wait_limit_ns,
            );
            const item = work_item[slot];
            nvptx.barWarpSync(.all);
            if (is_lane0) _ = work_empty[slot].arrive();
            work_step.* = step + 1;
            return item;
        }

        fn produceClc(
            map_a: *const tma.TensorMap,
            map_b: *const tma.TensorMap,
            offsets: [*]addrspace(.global) const u32,
            experts: u32,
            live_rows: u32,
            base: u32,
            tiles_n: u32,
            panel: u32,
            k_blocks: u32,
        ) void {
            const live_tiles_m = (live_rows + tile_m - 1) / tile_m;
            const total_live_tiles = live_tiles_m * tiles_n;
            var work_step: u32 = 0;
            var requests: u32 = 0;
            var ring_phase: u32 = 0;
            var cur_expert: u32 = 0;
            var cur_cta_start: u32 = 0;
            var cur_cta_end: u32 = 0;
            var cur_seg_start_m: u32 = 0;
            var cur_seg_m: u32 = 0;
            while (true) {
                var cta_id: u32 = if (requests == 0)
                    @workGroupId(0)
                else blk: {
                    mbarrier.waitPhaseBounded(
                        &cancel_full,
                        requests - 1,
                        null,
                        configurations.wait_limit_ns,
                    );
                    break :blk cluster.firstCtaid(&cancel_response, 0);
                };
                while (cta_id != no_tile and cta_id >= total_live_tiles) {
                    requestCancel(&requests);
                    mbarrier.waitPhaseBounded(
                        &cancel_full,
                        requests - 1,
                        null,
                        configurations.wait_limit_ns,
                    );
                    cta_id = cluster.firstCtaid(&cancel_response, 0);
                }
                if (cta_id == no_tile) {
                    publishWork(&work_step, .{
                        .tile_row = 0,
                        .tile_column = 0,
                        .expert = 0,
                        .row_bounds = 0,
                    });
                    return;
                }
                if (cta_id < cur_cta_start or cta_id >= cur_cta_end) {
                    const m_idx = cta_id / tiles_n;
                    const row_key = m_idx * tile_m;
                    cur_expert = segments.ownerForRow(offsets, experts, row_key);
                    const seg_start_m = @min(m_idx, (offsets[cur_expert] + tile_m - 1) / tile_m);
                    const seg_end_m = @max(m_idx + 1, (@min(offsets[cur_expert + 1], live_rows) + tile_m - 1) / tile_m);
                    cur_seg_start_m = seg_start_m;
                    cur_seg_m = seg_end_m - seg_start_m;
                    cur_cta_start = seg_start_m * tiles_n;
                    cur_cta_end = seg_end_m * tiles_n;
                }
                const local_id = cta_id - cur_cta_start;
                const pos: raster.Tile = if (cur_seg_m == 1)
                    .{ .m = 0, .n = local_id }
                else if (cur_seg_m <= panel)
                    .{ .m = local_id % cur_seg_m, .n = local_id / cur_seg_m }
                else
                    raster.serpentineTile(local_id, cur_seg_m, tiles_n, panel, false);
                const tile_row = (cur_seg_start_m + pos.m) * tile_m;
                const tile_column = pos.n * tile_n;
                const tile_end = @min(tile_row + tile_m, live_rows);
                var expert = cur_expert;
                while (expert < experts) : (expert += 1) {
                    const seg_start = @max(tile_row, offsets[expert]);
                    const seg_end = @min(tile_end, offsets[expert + 1]);
                    if (seg_start >= seg_end) {
                        if (offsets[expert] >= tile_end) break;
                        continue;
                    }
                    const row_bounds = (seg_start - tile_row) | ((seg_end - tile_row) << 8);
                    publishWork(&work_step, .{
                        .tile_row = tile_row,
                        .tile_column = tile_column,
                        .expert = expert,
                        .row_bounds = row_bounds,
                    });
                    const loader: Loader = .{
                        .map_a = map_a,
                        .map_b = map_b,
                        .base = base,
                        .tile_row = tile_row,
                        .tile_column = tile_column,
                        .expert = expert,
                    };
                    var block: u32 = 0;
                    while (block + 2 <= k_blocks) : (block += 2) {
                        loader.loadStage(0, block, true, ring_phase ^ 1);
                        loader.loadStage(1, block + 1, true, ring_phase ^ 1);
                        ring_phase ^= 1;
                    }
                    if (block < k_blocks) {
                        loader.loadStage(0, block, true, ring_phase ^ 1);
                        mbarrier.waitPhaseBounded(
                            &ring.empty[1],
                            ring_phase ^ 1,
                            null,
                            configurations.wait_limit_ns,
                        );
                        _ = ring.full[1].arrive();
                        ring_phase ^= 1;
                    }
                    if (seg_end >= tile_end) break;
                }
                requestCancel(&requests);
            }
        }

        fn produce(loader: Loader, k_blocks: u32, slot: *Ring.Slot) void {
            var block: u32 = 0;
            while (block < k_blocks) : (block += 1) {
                loader.load(slot.*, block);
                slot.* = slot.*.next();
            }
        }

        /// Work item `lane` holds rows `lane / 4` and `lane / 4 + 8` of each accumulator fragment
        /// (PTX ISA 9.7.16.5.10).
        inline fn fragmentRow(warp_row: u32, comptime i: u32, comptime h: u32, lane: u32) u32 {
            return warp_row + i * 16 + lane / 4 + h * 8;
        }

        const BlockScales = struct {
            a: [m_tiles / 2]u32,
            b: [n_tiles / 4]u32,
        };

        /// With thread selectors `i % 2` for `A` and `j % 4` for `B` (PTX ISA 9.7.16.3), rows `r0`
        /// and `r0 + 32` (for `row0 % 64 == 0`) are adjacent `u32` words at an 8-byte-aligned
        /// offset inside each `128x4` scale atom, allowing one 64-bit load stepping 512 bytes per
        /// K-block. The same pairing holds for `B` on `wide` tiles (`warp_n = 64`), clamped to
        /// `weight_n - 64` so out-of-bounds warps remain within the physical weight scale tensor.
        const ScalePtrs = struct {
            a: [*]addrspace(.global) const u8,
            b: [*]addrspace(.global) const u8,

            inline fn init(p: Problem, row0: u32, tile_column0: u32, lane: u32) ScalePtrs {
                const r0 = row0 + ((lane / 2) % 2) * 16 + lane / 4 + (lane % 2) * 8;
                const a_off = fp8_swizzled.atomIndex(r0, 0, p.k_blocks);
                const column0 = if (comptime tile_n > 128)
                    @min(tile_column0, p.weight_n - warp_n)
                else
                    tile_column0;
                const c0 = column0 + (lane % 4) * 8 + lane / 4;
                const b_off = fp8_swizzled.atomIndex(c0, 0, p.k_blocks);
                return .{
                    .a = @ptrFromInt(p.scale_a + a_off),
                    .b = @ptrFromInt(p.scale_b + b_off),
                };
            }

            inline fn advance(ptrs: *ScalePtrs) void {
                ptrs.a += fp8_swizzled.atom_bytes;
                ptrs.b += fp8_swizzled.atom_bytes;
            }

            /// Predicates both 64-bit scale loads on `((sb ^ last_b) & zero_mask) == 0` (always
            /// true since `zero_mask = k & 1 == 0`). Reading `cur.b[0]` retires the prior stage's
            /// `W5` barrier with zero `QMMA.SF` latency; reading `last_b` (loaded by the final
            /// prefetched `LDSM` of the previous stage) keeps the `LDG`s anchored at the start of
            /// the current stage (`~1410c` before use) instead of hoisting into `s = 0`.
            inline fn loadAfterScales(
                ptrs: ScalePtrs,
                cur: BlockScales,
                last_b_word: u32,
                zero_mask: u32,
            ) BlockScales {
                var a0: u32 = undefined;
                var a1: u32 = undefined;
                var b0: u32 = undefined;
                var b1: u32 = undefined;
                asm volatile (
                    \\{
                    \\  .reg .u32 %z;
                    \\  .reg .pred %p;
                    \\  xor.b32 %z, %[sb], %[lb];
                    \\  and.b32 %z, %z, %[mask];
                    \\  setp.eq.u32 %p, %z, 0;
                    \\  @%p ld.global.v2.u32 {%[a0], %[a1]}, [%[pa]];
                    \\  @%p ld.global.v2.u32 {%[b0], %[b1]}, [%[pb]];
                    \\}
                    : [a0] "=r" (a0),
                      [a1] "=r" (a1),
                      [b0] "=r" (b0),
                      [b1] "=r" (b1),
                    : [sb] "r" (cur.b[0]),
                      [lb] "r" (last_b_word),
                      [mask] "r" (zero_mask),
                      [pa] "l" (ptrs.a),
                      [pb] "l" (ptrs.b),
                );
                return .{ .a = .{ a0, a1 }, .b = .{ b0, b1 } };
            }

            inline fn load(ptrs: ScalePtrs) BlockScales {
                const a_pair_ptr: *addrspace(.global) const @Vector(2, u32) =
                    @ptrCast(@alignCast(ptrs.a));
                const a_pair = a_pair_ptr.*;
                var scales: BlockScales = undefined;
                scales.a = .{ a_pair[0], a_pair[1] };
                if (comptime n_tiles / 4 == 2) {
                    const b_pair_ptr: *addrspace(.global) const @Vector(2, u32) =
                        @ptrCast(@alignCast(ptrs.b));
                    const b_pair = b_pair_ptr.*;
                    scales.b = .{ b_pair[0], b_pair[1] };
                } else {
                    const b_ptr: *addrspace(.global) const u32 =
                        @ptrCast(@alignCast(ptrs.b));
                    scales.b = .{b_ptr.*};
                }
                return scales;
            }
        };

        /// Reads `%tid.x` via `asm volatile` so LICM does not hoist epilogue/scale lane offsets
        /// (`lane / 4`, `lane % 4`, `a_intra`, `b_lane`) out of the persistent loop and inflate
        /// K-loop register pressure.
        inline fn volatileLane() u32 {
            return asm volatile ("mov.u32 %[d], %%tid.x;"
                : [d] "=r" (-> u32),
            ) % 32;
        }

        const ScaleBase = struct {
            inline fn ptrsFor(
                base_p: ConsumerParams,
                warp_row: u32,
                lane: u32,
                tile_row: u32,
                column0: u32,
                expert: u32,
            ) ScalePtrs {
                const lane_a = ((lane / 2) % 2) * 16 + lane / 4 + (lane % 2) * 8;
                const a_intra: u32 = @intCast(fp8_swizzled.atomIndex(warp_row + lane_a, 0, 1));
                const lane_b = (lane % 4) * 8 + lane / 4;
                const atom_row_stride = @as(u64, base_p.k_blocks) * fp8_swizzled.atom_bytes;
                const a_off = @as(u64, tile_row / 128) * atom_row_stride + a_intra;
                const col0 = @min(column0, base_p.weight_n - warp_n);
                const b_off = @as(u64, expert) * base_p.scale_b_stride +
                    @as(u64, col0 / 128) * atom_row_stride +
                    ((col0 >> 3) & 8) +
                    lane_b * 16;
                return .{
                    .a = @ptrFromInt(base_p.scale_a + a_off),
                    .b = @ptrFromInt(base_p.scale_b + b_off),
                };
            }
        };

        const StageAddrs = struct {
            a1: u32,
            b1: u32,

            inline fn init(base: u32, a_lane: u32, b_lane: u32) StageAddrs {
                return .{
                    .a1 = (base + a_lane * 16) ^ 32,
                    .b1 = (base + a_bytes + b_lane * 16) ^ 32,
                };
            }

            inline fn aPtr(addrs: StageAddrs, comptime stage_idx: u32, comptime s: u32) [*]addrspace(.shared) Chunk {
                return @ptrFromInt((addrs.a1 ^ ((s ^ 1) * 32)) + stage_idx * stage_bytes);
            }

            inline fn bPtr(addrs: StageAddrs, comptime stage_idx: u32, comptime s: u32) [*]addrspace(.shared) Chunk {
                return @ptrFromInt((addrs.b1 ^ ((s ^ 1) * 32)) + stage_idx * stage_bytes);
            }
        };

        const LoopAddrs = struct {
            a: [k_steps]u32,
            b: [k_steps]u32,

            inline fn init(addrs: StageAddrs) LoopAddrs {
                return .{
                    .a = .{
                        addrs.a1 ^ 32,
                        addrs.a1,
                        addrs.a1 ^ 96,
                        addrs.a1 ^ 64,
                    },
                    .b = .{
                        addrs.b1 ^ 32,
                        addrs.b1,
                        addrs.b1 ^ 96,
                        addrs.b1 ^ 64,
                    },
                };
            }

            inline fn aPtr(addrs: LoopAddrs, comptime stage_idx: u32, comptime s: u32) [*]addrspace(.shared) Chunk {
                return @ptrFromInt(addrs.a[s] + stage_idx * stage_bytes);
            }

            inline fn bPtr(addrs: LoopAddrs, comptime stage_idx: u32, comptime s: u32) [*]addrspace(.shared) Chunk {
                return @ptrFromInt(addrs.b[s] + stage_idx * stage_bytes);
            }
        };

        const Fragments = struct {
            a: [m_tiles]mma.A,
            b: [n_tiles]mma.B,

            inline fn load(addrs: anytype, comptime stage_idx: u32, comptime s: u32) Fragments {
                const a_ptr = addrs.aPtr(stage_idx, s);
                const b_ptr = addrs.bPtr(stage_idx, s);
                var a: [m_tiles]mma.A = undefined;
                inline for (&a, 0..) |*fragment, i| {
                    fragment.* = nvptx.ldmatrix(.x4, false, &a_ptr[i * 16 * 8]);
                }
                var b: [n_tiles]mma.B = undefined;
                inline for (0..n_tiles / 2) |pair| {
                    const words = nvptx.ldmatrix(.x4, false, &b_ptr[pair * 16 * 8]);
                    b[pair * 2] = .{ words[0], words[1] };
                    b[pair * 2 + 1] = .{ words[2], words[3] };
                }
                return .{ .a = a, .b = b };
            }
        };

        inline fn mmaStep(
            comptime s: u32,
            frags: Fragments,
            scales: BlockScales,
            sums: *Accumulators,
        ) void {
            inline for (0..m_tiles) |i| {
                inline for (0..n_tiles) |j| {
                    sums[i][j] = mma.mmaBlockScaled(
                        .{
                            .a_byte = s,
                            .a_thread = i % 2,
                            .b_byte = s,
                            .b_thread = j % 4,
                        },
                        frags.a[i],
                        frags.b[j],
                        sums[i][j],
                        scales.a[i / 2],
                        scales.b[j / 4],
                    );
                }
            }
        }

        /// Executes `s = 0` right after `ring.full[next_stage]` wait while prefetching `s = 1` of
        /// `next_stage`. Front-loading all four `URZ` QMMAs `(0,0),(0,4),(2,0),(2,4)` gives `33`
        /// cycles before any `UMOV` selector is needed while finishing `i = 0` at `ord = 9` and
        /// `i = 2` at `ord = 15` so `frags.a` register liveness stays identical to row-major.
        inline fn mmaStepWithPrefetchS0(
            frags: Fragments,
            scales: BlockScales,
            sums: *Accumulators,
            addrs: LoopAddrs,
            comptime prefetch_stage: u32,
            comptime prefetch_s: u32,
            comptime start_ord: u32,
        ) Fragments {
            comptime std.debug.assert(start_ord + (m_tiles + n_tiles / 2 - 1) * 3 < m_tiles * n_tiles);
            const a_ptr = addrs.aPtr(prefetch_stage, prefetch_s);
            const b_ptr = addrs.bPtr(prefetch_stage, prefetch_s);
            var next_frags: Fragments = undefined;
            const Pair = struct { i: u32, j: u32 };
            const schedule: [m_tiles * n_tiles]Pair = comptime blk: {
                var arr: [m_tiles * n_tiles]Pair = undefined;
                var idx: usize = 0;
                if (n_tiles == 8) {
                    const urz_pairs = [_]Pair{
                        .{ .i = 0, .j = 0 }, .{ .i = 0, .j = 4 },
                        .{ .i = 2, .j = 0 }, .{ .i = 2, .j = 4 },
                    };
                    for (urz_pairs) |p| {
                        arr[idx] = p;
                        idx += 1;
                    }
                    const rest_j = [_]u32{ 1, 2, 3, 5, 6, 7 };
                    for ([_]u32{ 0, 2 }) |ii| {
                        for (rest_j) |jj| {
                            arr[idx] = .{ .i = ii, .j = jj };
                            idx += 1;
                        }
                    }
                    for ([_]u32{ 1, 3 }) |ii| {
                        for (0..8) |jj| {
                            arr[idx] = .{ .i = ii, .j = @intCast(jj) };
                            idx += 1;
                        }
                    }
                } else {
                    for (0..m_tiles) |ii| {
                        for (0..n_tiles) |jj| {
                            arr[idx] = .{ .i = @intCast(ii), .j = @intCast(jj) };
                            idx += 1;
                        }
                    }
                }
                std.debug.assert(idx == m_tiles * n_tiles);
                break :blk arr;
            };
            inline for (schedule, 0..) |pair, ord| {
                if (comptime ord >= start_ord and (ord - start_ord) % 3 == 0) {
                    const slot = (ord - start_ord) / 3;
                    if (comptime slot < m_tiles) {
                        next_frags.a[slot] = nvptx.ldmatrix(.x4, false, &a_ptr[slot * 16 * 8]);
                    } else if (comptime slot < m_tiles + n_tiles / 2) {
                        const bp = slot - m_tiles;
                        const words = nvptx.ldmatrix(.x4, false, &b_ptr[bp * 16 * 8]);
                        next_frags.b[bp * 2] = .{ words[0], words[1] };
                        next_frags.b[bp * 2 + 1] = .{ words[2], words[3] };
                    }
                }
                sums[pair.i][pair.j] = mma.mmaBlockScaled(
                    .{
                        .a_byte = 0,
                        .a_thread = pair.i % 2,
                        .b_byte = 0,
                        .b_thread = pair.j % 4,
                    },
                    frags.a[pair.i],
                    frags.b[pair.j],
                    sums[pair.i][pair.j],
                    scales.a[pair.i / 2],
                    scales.b[pair.j / 4],
                );
            }
            return next_frags;
        }

        const AnchorMode = enum { none, single, all_b };

        inline fn stepStage(
            comptime stage_idx: u32,
            ring_ptr: *addrspace(.shared) Ring,
            addrs: LoopAddrs,
            frags1: Fragments,
            scales: BlockScales,
            sums: *Accumulators,
            is_lane0: bool,
            comptime has_next: bool,
            comptime anchor_mode: AnchorMode,
            next_phase: u32,
            scale_ptrs: *ScalePtrs,
            next_scales_out: *BlockScales,
            zero_mask: u32,
        ) Fragments {
            @setEvalBranchQuota(100_000);
            if (comptime has_next and anchor_mode != .none) {
                scale_ptrs.advance();
                const anchor_word: u32 = switch (anchor_mode) {
                    .single => frags1.b[2][0],
                    .all_b => (frags1.b[0][0] ^ frags1.b[2][0]) ^ (frags1.b[4][0] ^ frags1.b[6][0]),
                    .none => unreachable,
                };
                next_scales_out.* = scale_ptrs.loadAfterScales(scales, anchor_word, zero_mask);
            }
            mmaStep(1, frags1, scales, sums);
            if (comptime has_next and anchor_mode == .none) {
                scale_ptrs.advance();
                next_scales_out.* = scale_ptrs.load();
            }
            const frags2 = Fragments.load(addrs, stage_idx, 2);
            mmaStep(2, frags2, scales, sums);
            const frags3 = Fragments.load(addrs, stage_idx, 3);
            mmaStep(3, frags3, scales, sums);
            const frags0 = Fragments.load(addrs, stage_idx, 0);
            nvptx.barWarpSync(.all);
            if (is_lane0) _ = ring_ptr.empty[stage_idx].arrive();
            if (comptime has_next) {
                const next_stage = stage_idx ^ 1;
                mbarrier.waitPhaseBounded(
                    &ring_ptr.full[next_stage],
                    next_phase,
                    null,
                    configurations.wait_limit_ns,
                );
                return mmaStepWithPrefetchS0(frags0, scales, sums, addrs, next_stage, 1, 6);
            }
            mmaStep(0, frags0, scales, sums);
            return undefined;
        }

        inline fn multiply(
            stage: [*]addrspace(.shared) Chunk,
            a_lane: u32,
            b_lane: u32,
            scales: BlockScales,
            sums: *Accumulators,
        ) void {
            @setEvalBranchQuota(100_000);
            const b_stage = stage + a_bytes / 16;
            inline for (0..k_steps) |s| {
                var a: [m_tiles]mma.A = undefined;
                inline for (&a, 0..) |*fragment, i| {
                    fragment.* = mma.loadA(stage, a_lane, s, i);
                }
                const b = mma.loadB(b_stage, b_lane, s, n_tiles);
                inline for (0..m_tiles) |i| {
                    inline for (0..n_tiles) |j| {
                        sums[i][j] = mma.mmaBlockScaled(
                            .{
                                .a_byte = s,
                                .a_thread = i % 2,
                                .b_byte = s,
                                .b_thread = j % 4,
                            },
                            a[i],
                            b[j],
                            sums[i][j],
                            scales.a[i / 2],
                            scales.b[j / 4],
                        );
                    }
                }
            }
        }

        inline fn packQuadChunk(
            sums: *const Accumulators,
            comptime i: u32,
            comptime h: u32,
            comptime g: u32,
            quad: u32,
        ) Chunk {
            var words: [4]u32 = undefined;
            inline for (0..4) |c| {
                const sum = sums[i][g * 4 + c];
                words[c] = bf16.pack(sum[h * 2], sum[h * 2 + 1]);
            }
            return quad_transpose.transposeQuad(words, quad);
        }

        inline fn storeBf16(
            p: Problem,
            row0: u32,
            column0: u32,
            lane: u32,
            sums: *const Accumulators,
        ) void {
            const quad = lane % 4;
            const out_chunks: [*]addrspace(.global) Chunk = @ptrFromInt(p.out);
            const stride_aligned = p.out_stride % 8 == 0;
            const fast_path = stride_aligned and
                (row0 >= p.seg_start) and
                (row0 + warp_m <= p.seg_end) and
                (column0 + warp_n <= p.n);
            if (fast_path) {
                const stride_chunks: u64 = p.out_stride / 8;
                const row_step = stride_chunks * 8;
                var row_ptr = out_chunks +
                    @as(u64, row0 + lane / 4) * stride_chunks +
                    (column0 / 8 + quad);
                inline for (0..m_tiles) |i| {
                    inline for (0..2) |h| {
                        inline for (0..n_tiles / 4) |g| {
                            const chunk = packQuadChunk(sums, i, h, g, quad);
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &row_ptr[g * 4],
                                chunk,
                            );
                        }
                        if (i + 1 < m_tiles or h == 0) row_ptr += row_step;
                    }
                }
                return;
            }
            const out_u16: [*]addrspace(.global) u16 = @ptrFromInt(p.out);
            inline for (0..n_tiles / 4) |g| {
                const out_column = column0 + (@as(u32, g * 4) + quad) * 8;
                var col_chunks: [m_tiles][2]Chunk = undefined;
                inline for (0..m_tiles) |i| {
                    inline for (0..2) |h| {
                        col_chunks[i][h] = packQuadChunk(sums, i, h, g, quad);
                    }
                }
                if (out_column < p.n) {
                    if (stride_aligned and out_column + 8 <= p.n) {
                        inline for (0..m_tiles) |i| {
                            inline for (0..2) |h| {
                                const row = fragmentRow(row0, i, h, lane);
                                if (row >= p.seg_start and row < p.seg_end) {
                                    nvptx.cache.store(
                                        .{ .operator = .cache_streaming },
                                        &out_chunks[(@as(u64, row) * p.out_stride + out_column) / 8],
                                        col_chunks[i][h],
                                    );
                                }
                            }
                        }
                    } else {
                        var bits: [m_tiles][2]u128 = undefined;
                        inline for (0..m_tiles) |i| {
                            inline for (0..2) |h| {
                                bits[i][h] = @bitCast(col_chunks[i][h]);
                            }
                        }
                        const n_rem = @min(@as(u32, 8), p.n - out_column);
                        var c: u32 = 0;
                        while (c < n_rem) : (c += 1) {
                            inline for (0..m_tiles) |i| {
                                inline for (0..2) |h| {
                                    const row = fragmentRow(row0, i, h, lane);
                                    if (row >= p.seg_start and row < p.seg_end) {
                                        out_u16[@as(u64, row) * p.out_stride + out_column + c] =
                                            @truncate(bits[i][h]);
                                    }
                                    bits[i][h] >>= 16;
                                }
                            }
                        }
                    }
                }
            }
            // Reconverge lanes before the persistent loop back-edge so ptxas preserves uniform
            // control flow across the K-loop (ptxas elides this barrier itself to zero WARPSYNCs).
            if (comptime use_clc) nvptx.barWarpSync(.all);
        }

        inline fn storeBf16Clc(
            p: ConsumerParams,
            ring_ptr: *addrspace(.shared) Ring,
            row0: u32,
            column0: u32,
            row_bounds: u32,
            lane: u32,
            sums: *const Accumulators,
            has_next: bool,
            addrs: StageAddrs,
            ring_phase: u32,
        ) Fragments {
            const quad = lane % 4;
            const out_chunks: [*]addrspace(.global) Chunk = @ptrFromInt(p.out);
            const stride_aligned = p.out_stride % 8 == 0;
            const tile_row = row0 & ~@as(u32, tile_m - 1);
            const seg_start = tile_row + (row_bounds & 0xff);
            const seg_end = tile_row + (row_bounds >> 8);
            const fast_path = stride_aligned and
                (row0 >= seg_start) and
                (row0 + warp_m <= seg_end) and
                (column0 + warp_n <= p.n);
            if (fast_path) {
                const stride_chunks: u64 = p.out_stride / 8;
                const row_step = stride_chunks * 8;
                var row_ptr = out_chunks +
                    @as(u64, row0 + lane / 4) * stride_chunks +
                    (column0 / 8 + quad);
                inline for (0..2) |i| {
                    inline for (0..2) |h| {
                        inline for (0..n_tiles / 4) |g| {
                            const chunk = packQuadChunk(sums, i, h, g, quad);
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &row_ptr[g * 4],
                                chunk,
                            );
                        }
                        row_ptr += row_step;
                    }
                }
                if (has_next and p.k_blocks > 0) {
                    mbarrier.waitPhaseBounded(
                        &ring_ptr.full[0],
                        ring_phase,
                        null,
                        configurations.wait_limit_ns,
                    );
                    const a_ptr = addrs.aPtr(0, 1);
                    const b_ptr = addrs.bPtr(0, 1);
                    var next_frags1: Fragments = undefined;
                    inline for (2..m_tiles) |i| {
                        inline for (0..2) |h| {
                            const pair_idx = (i - 2) * 2 + h;
                            if (comptime i == 2) {
                                const a0 = pair_idx * 2;
                                next_frags1.a[a0] = nvptx.ldmatrix(.x4, false, &a_ptr[a0 * 16 * 8]);
                                next_frags1.a[a0 + 1] = nvptx.ldmatrix(.x4, false, &a_ptr[(a0 + 1) * 16 * 8]);
                            } else {
                                const bp0 = (pair_idx - 2) * 2;
                                inline for (0..2) |k| {
                                    const bp = bp0 + k;
                                    const words = nvptx.ldmatrix(.x4, false, &b_ptr[bp * 16 * 8]);
                                    next_frags1.b[bp * 2] = .{ words[0], words[1] };
                                    next_frags1.b[bp * 2 + 1] = .{ words[2], words[3] };
                                }
                            }
                            inline for (0..n_tiles / 4) |g| {
                                const chunk = packQuadChunk(sums, i, h, g, quad);
                                nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &row_ptr[g * 4],
                                    chunk,
                                );
                            }
                            if (i + 1 < m_tiles or h == 0) row_ptr += row_step;
                        }
                    }
                    return next_frags1;
                }
                inline for (2..m_tiles) |i| {
                    inline for (0..2) |h| {
                        inline for (0..n_tiles / 4) |g| {
                            const chunk = packQuadChunk(sums, i, h, g, quad);
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &row_ptr[g * 4],
                                chunk,
                            );
                        }
                        if (i + 1 < m_tiles or h == 0) row_ptr += row_step;
                    }
                }
                return undefined;
            }
            const out_u16: [*]addrspace(.global) u16 = @ptrFromInt(p.out);
            inline for (0..n_tiles / 4) |g| {
                const out_column = column0 + (@as(u32, g * 4) + quad) * 8;
                var col_chunks: [m_tiles][2]Chunk = undefined;
                inline for (0..m_tiles) |i| {
                    inline for (0..2) |h| {
                        col_chunks[i][h] = packQuadChunk(sums, i, h, g, quad);
                    }
                }
                if (out_column < p.n) {
                    if (stride_aligned and out_column + 8 <= p.n) {
                        inline for (0..m_tiles) |i| {
                            inline for (0..2) |h| {
                                const row = fragmentRow(row0, i, h, lane);
                                if (row >= seg_start and row < seg_end) {
                                    nvptx.cache.store(
                                        .{ .operator = .cache_streaming },
                                        &out_chunks[(@as(u64, row) * p.out_stride + out_column) / 8],
                                        col_chunks[i][h],
                                    );
                                }
                            }
                        }
                    } else {
                        var bits: [m_tiles][2]u128 = undefined;
                        inline for (0..m_tiles) |i| {
                            inline for (0..2) |h| {
                                bits[i][h] = @bitCast(col_chunks[i][h]);
                            }
                        }
                        const n_rem = @min(@as(u32, 8), p.n - out_column);
                        var c: u32 = 0;
                        while (c < n_rem) : (c += 1) {
                            inline for (0..m_tiles) |i| {
                                inline for (0..2) |h| {
                                    const row = fragmentRow(row0, i, h, lane);
                                    if (row >= seg_start and row < seg_end) {
                                        out_u16[@as(u64, row) * p.out_stride + out_column + c] =
                                            @truncate(bits[i][h]);
                                    }
                                    bits[i][h] >>= 16;
                                }
                            }
                        }
                    }
                }
            }
            // Reconverge lanes before the persistent loop back-edge so ptxas preserves uniform
            // control flow across the K-loop (ptxas elides this barrier itself to zero WARPSYNCs).
            nvptx.barWarpSync(.all);
            if (has_next and p.k_blocks > 0) {
                mbarrier.waitPhaseBounded(
                    &ring_ptr.full[0],
                    ring_phase,
                    null,
                    configurations.wait_limit_ns,
                );
                return Fragments.load(addrs, 0, 1);
            }
            return undefined;
        }

        fn consumeClc(
            base_p: ConsumerParams,
            base: u32,
            warp: u32,
            lane: u32,
        ) void {
            @setEvalBranchQuota(100_000);
            const warp_row = warp / tile.warps_n * warp_m;
            const warp_column = (warp % tile.warps_n) * warp_n;
            const a_lane = tma.swizzle128(warp_row + lane % 16, lane / 16);
            const b_lane = tma.swizzle128(
                warp_column + lane % 8 + lane / 16 * 8,
                (lane / 8) % 2,
            );
            const addrs: StageAddrs = .init(base, a_lane, b_lane);
            const ring_ptr: *addrspace(.shared) Ring = @ptrFromInt(tma.sharedAddress(&ring));
            const is_lane0 = lane == 0;
            var work_step: u32 = 0;
            var ring_phase: u32 = 0;

            const init_item = popWork(&work_step, is_lane0);
            if (init_item.row_bounds == 0) return;

            var row0 = init_item.tile_row + warp_row;
            var column0 = init_item.tile_column + warp_column;
            var row_bounds = init_item.row_bounds;
            var scale_ptrs = ScaleBase.ptrsFor(base_p, warp_row, lane, init_item.tile_row, column0, init_item.expert);
            var scales: BlockScales = if (base_p.k_blocks > 0) scale_ptrs.load() else undefined;
            var frags0: Fragments = undefined;
            if (base_p.k_blocks > 0) {
                mbarrier.waitPhaseBounded(
                    &ring_ptr.full[0],
                    ring_phase,
                    null,
                    configurations.wait_limit_ns,
                );
                frags0 = Fragments.load(addrs, 0, 1);
            }

            while (true) {
                var sums: Accumulators = @splat(@splat(zero));
                if (base_p.k_blocks > 0) {
                    const k_addrs: LoopAddrs = .init(addrs);
                    var phase = ring_phase;
                    const alt_phase = phase ^ 1;
                    var block: u32 = 0;
                    while (block + 4 < base_p.k_blocks) : (block += 4) {
                        var scales1: BlockScales = undefined;
                        const frags1 = stepStage(0, ring_ptr, k_addrs, frags0, scales, &sums, is_lane0, true, .single, phase, &scale_ptrs, &scales1, base_p.zero_mask);
                        const frags2 = stepStage(1, ring_ptr, k_addrs, frags1, scales1, &sums, is_lane0, true, .all_b, alt_phase, &scale_ptrs, &scales, base_p.zero_mask);
                        const frags3 = stepStage(0, ring_ptr, k_addrs, frags2, scales, &sums, is_lane0, true, .single, alt_phase, &scale_ptrs, &scales1, base_p.zero_mask);
                        frags0 = stepStage(1, ring_ptr, k_addrs, frags3, scales1, &sums, is_lane0, true, .single, phase, &scale_ptrs, &scales, base_p.zero_mask);
                    }
                    if (block + 2 < base_p.k_blocks) {
                        var scales1: BlockScales = undefined;
                        const frags1 = stepStage(0, ring_ptr, k_addrs, frags0, scales, &sums, is_lane0, true, .none, phase, &scale_ptrs, &scales1, base_p.zero_mask);
                        frags0 = stepStage(1, ring_ptr, k_addrs, frags1, scales1, &sums, is_lane0, true, .single, alt_phase, &scale_ptrs, &scales, base_p.zero_mask);
                        phase = alt_phase;
                        block += 2;
                    }
                    if (block + 2 == base_p.k_blocks) {
                        var scales1: BlockScales = undefined;
                        const frags1 = stepStage(0, ring_ptr, k_addrs, frags0, scales, &sums, is_lane0, true, .none, phase, &scale_ptrs, &scales1, base_p.zero_mask);
                        var unused_scales: BlockScales = undefined;
                        _ = stepStage(1, ring_ptr, k_addrs, frags1, scales1, &sums, is_lane0, false, .none, 0, &scale_ptrs, &unused_scales, base_p.zero_mask);
                        phase ^= 1;
                    } else {
                        var unused_scales: BlockScales = undefined;
                        _ = stepStage(0, ring_ptr, k_addrs, frags0, scales, &sums, is_lane0, false, .none, 0, &scale_ptrs, &unused_scales, base_p.zero_mask);
                        mbarrier.waitPhaseBounded(
                            &ring_ptr.full[1],
                            phase,
                            null,
                            configurations.wait_limit_ns,
                        );
                        nvptx.barWarpSync(.all);
                        if (is_lane0) _ = ring_ptr.empty[1].arrive();
                        phase ^= 1;
                    }
                    ring_phase = phase;
                }

                const next_item = popWork(&work_step, is_lane0);
                const ep_lane = volatileLane();
                const has_next = next_item.row_bounds != 0;
                const next_row0 = next_item.tile_row + warp_row;
                const next_column0 = next_item.tile_column + warp_column;
                if (has_next and base_p.k_blocks > 0) {
                    scale_ptrs = ScaleBase.ptrsFor(base_p, warp_row, ep_lane, next_item.tile_row, next_column0, next_item.expert);
                    scales = scale_ptrs.load();
                }

                frags0 = storeBf16Clc(
                    base_p,
                    ring_ptr,
                    row0,
                    column0,
                    row_bounds,
                    ep_lane,
                    &sums,
                    has_next,
                    addrs,
                    ring_phase,
                );

                if (!has_next) break;
                row0 = next_row0;
                column0 = next_column0;
                row_bounds = next_item.row_bounds;
            }
        }

        fn consume(
            p: Problem,
            base: u32,
            tile_row: u32,
            tile_column: u32,
            warp: u32,
            lane: u32,
            slot: *Ring.Slot,
        ) void {
            @setEvalBranchQuota(100_000);
            const warp_row = warp / tile.warps_n * warp_m;
            const warp_column = (warp % tile.warps_n) * warp_n;
            const a_lane = tma.swizzle128(warp_row + lane % 16, lane / 16);
            const b_lane = tma.swizzle128(
                warp_column + lane % 8 + lane / 16 * 8,
                (lane / 8) % 2,
            );
            const row0 = tile_row + warp_row;
            const column0 = tile_column + warp_column;
            var sums: Accumulators = @splat(@splat(zero));
            var scale_ptrs: ScalePtrs = .init(p, row0, column0, lane);
            var scales = scale_ptrs.load();
            var block: u32 = 0;
            while (block < p.k_blocks) : (block += 1) {
                var next_scales: BlockScales = undefined;
                if (block + 1 < p.k_blocks) {
                    scale_ptrs.advance();
                    next_scales = scale_ptrs.load();
                }
                mbarrier.waitPhaseBounded(
                    ring.fullBarrier(slot.*),
                    slot.*.phase,
                    null,
                    configurations.wait_limit_ns,
                );
                const stage: [*]addrspace(.shared) Chunk =
                    @ptrFromInt(base + slot.*.index * stage_bytes);
                multiply(stage, a_lane, b_lane, scales, &sums);
                nvptx.barWarpSync(.all);
                if (lane == 0) ring.consumerRelease(slot.*);
                slot.* = slot.*.next();
                scales = next_scales;
            }
            storeBf16(p, row0, column0, lane, &sums);
        }

        pub fn kernelStore(args_wire: anytype) void {
            const thread = @workItemId(0);
            const warp = thread / 32;
            const lane = thread % 32;
            const base = std.mem.alignForward(
                u32,
                tma.sharedAddress(&storage),
                configurations.swizzle_alignment,
            );
            if (thread == 0) {
                nvptx.cache.prefetchTensormap(args_wire.a_map);
                nvptx.cache.prefetchTensormap(args_wire.b_map);
                if (comptime use_clc) {
                    inline for (0..work_slots) |s| {
                        work_full[s].init(1);
                        work_empty[s].init(configurations.consumer_warps);
                    }
                    cancel_full.init(1);
                }
                ring.init(1, configurations.consumer_warps);
            }
            nvptx.barrierSyncAligned(.work_group, null);
            // PDL Archetype E (PTX ISA 9.7.13.4): zero global loads (including `offsets`) before
            // ACQBULK, and uniform PREEXIT across all warps before any segment-dependent early exit.
            nvptx.griddepcontrol(.wait);
            nvptx.griddepcontrol(.launch_dependents);
            const live_rows = @min(args_wire.offsets[args_wire.experts], args_wire.m);
            if (live_rows == 0) return;
            const k_blocks = args_wire.k / tile_k;
            if (comptime use_clc) {
                // On `wide` (`tile_n = 256`), 4 sub-partitions cap a 9-warp block at 168 regs/thread;
                // launch a 3rd warpgroup (384 threads) and use `setmaxnreg` (PTX ISA 9.7.17) so warps
                // 8..11 release to 40 regs while the 8 consumer warps expand to 232 regs.
                if (warp >= configurations.consumer_warps) {
                    cluster.setMaxRegisters(.dec, moe_sm120.store_wide_producer_registers);
                    if (warp == configurations.consumer_warps) {
                        if (nvptx.electSync(.all)) {
                            const tiles_n = (args_wire.n + tile_n - 1) / tile_n;
                            produceClc(
                                args_wire.a_map,
                                args_wire.b_map,
                                args_wire.offsets,
                                args_wire.experts,
                                live_rows,
                                base,
                                tiles_n,
                                args_wire.panel,
                                k_blocks,
                            );
                        }
                    }
                    return;
                }
                cluster.setMaxRegisters(.inc, moe_sm120.store_wide_consumer_registers);
                const base_p: ConsumerParams = .{
                    .out = @intFromPtr(args_wire.out),
                    .scale_a = @intFromPtr(args_wire.scale_a),
                    .scale_b = @intFromPtr(args_wire.scale_b),
                    .scale_b_stride = args_wire.scale_b_stride,
                    .out_stride = args_wire.out_stride,
                    .n = args_wire.n,
                    .weight_n = args_wire.weight_n,
                    .k_blocks = k_blocks,
                    .zero_mask = args_wire.k & 1,
                };
                consumeClc(base_p, base, warp, lane);
                return;
            }
            const tiles_m = (args_wire.m + tile_m - 1) / tile_m;
            const tiles_n = (args_wire.n + tile_n - 1) / tile_n;
            const pos = raster.serpentineTile(@workGroupId(0), tiles_m, tiles_n, args_wire.panel, false);
            const tile_row = pos.m * tile_m;
            const tile_column = pos.n * tile_n;
            if (tile_row >= live_rows) return;
            const tile_end = @min(tile_row + tile_m, live_rows);
            const first_expert = segments.ownerForRow(args_wire.offsets, args_wire.experts, tile_row);
            var slot: Ring.Slot = .{};
            if (warp >= configurations.consumer_warps) {
                if (nvptx.electSync(.all)) {
                    var expert = first_expert;
                    while (expert < args_wire.experts) : (expert += 1) {
                        const seg_start = @max(tile_row, args_wire.offsets[expert]);
                        const seg_end = @min(tile_end, args_wire.offsets[expert + 1]);
                        if (seg_start >= seg_end) {
                            if (args_wire.offsets[expert] >= tile_end) break;
                            continue;
                        }
                        const loader: Loader = .{
                            .map_a = args_wire.a_map,
                            .map_b = args_wire.b_map,
                            .base = base,
                            .tile_row = tile_row,
                            .tile_column = tile_column,
                            .expert = expert,
                        };
                        produce(loader, k_blocks, &slot);
                        if (seg_end >= tile_end) break;
                    }
                }
                return;
            }
            var expert = first_expert;
            while (expert < args_wire.experts) : (expert += 1) {
                const seg_start = @max(tile_row, args_wire.offsets[expert]);
                const seg_end = @min(tile_end, args_wire.offsets[expert + 1]);
                if (seg_start >= seg_end) {
                    if (args_wire.offsets[expert] >= tile_end) break;
                    continue;
                }
                const p: Problem = .{
                    .out = @intFromPtr(args_wire.out),
                    .scale_a = @intFromPtr(args_wire.scale_a),
                    .scale_b = @intFromPtr(args_wire.scale_b) + @as(u64, expert) * args_wire.scale_b_stride,
                    .out_stride = args_wire.out_stride,
                    .seg_start = seg_start,
                    .seg_end = seg_end,
                    .n = args_wire.n,
                    .weight_n = args_wire.weight_n,
                    .k_blocks = k_blocks,
                };
                consume(p, base, tile_row, tile_column, warp, lane, &slot);
                if (seg_end >= tile_end) break;
            }
        }
    };
}
