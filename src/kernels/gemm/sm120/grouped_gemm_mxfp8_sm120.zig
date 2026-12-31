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
        const Accumulators = [m_tiles][n_tiles]mma.Accumulator;

        var ring: Ring addrspace(.shared) = undefined;

        comptime {
            std.debug.assert(tile_m == 128 and tile_k == 128);
            std.debug.assert(m_tiles == 4);
            std.debug.assert(n_tiles == 4 or n_tiles == 8);
            std.debug.assert(tile.producer_warp);
            std.debug.assert(tile.warps_m * tile.warps_n == configurations.consumer_warps);
            std.debug.assert(@sizeOf(Ring) == tile.ringBytes());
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
            live_rows: u32,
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

        fn produce(loader: Loader, k_blocks: u32) void {
            if (comptime tile.stages == 2) {
                if (k_blocks == 0) return;
                loader.loadStage(0, 0, false, 0);
                if (k_blocks == 1) return;
                loader.loadStage(1, 1, false, 0);
                var block: u32 = 2;
                var empty_phase: u32 = 0;
                while (block + 2 <= k_blocks) : (block += 2) {
                    loader.loadStage(0, block, true, empty_phase);
                    loader.loadStage(1, block + 1, true, empty_phase);
                    empty_phase ^= 1;
                }
                if (block < k_blocks) {
                    loader.loadStage(0, block, true, empty_phase);
                }
                return;
            }
            var slot: Ring.Slot = .{};
            var block: u32 = 0;
            while (block < k_blocks) : (block += 1) {
                loader.load(slot, block);
                slot = slot.next();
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

        const StageAddrs = struct {
            a: [k_steps][*]addrspace(.shared) Chunk,
            b: [k_steps][*]addrspace(.shared) Chunk,

            inline fn init(base: u32, a_lane: u32, b_lane: u32) StageAddrs {
                var addrs: StageAddrs = undefined;
                inline for (0..k_steps) |s| {
                    addrs.a[s] = @ptrFromInt(base + (a_lane ^ (s * 2)) * 16);
                    addrs.b[s] = @ptrFromInt(base + a_bytes + (b_lane ^ (s * 2)) * 16);
                }
                return addrs;
            }
        };

        const Fragments = struct {
            a: [m_tiles]mma.A,
            b: [n_tiles]mma.B,

            inline fn load(addrs: StageAddrs, comptime stage_idx: u32, comptime s: u32) Fragments {
                const stage_chunks = stage_idx * (stage_bytes / 16);
                const a_ptr = addrs.a[s] + stage_chunks;
                const b_ptr = addrs.b[s] + stage_chunks;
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

        inline fn mmaStepWithPrefetch(
            comptime s: u32,
            frags: Fragments,
            scales: BlockScales,
            sums: *Accumulators,
            addrs: StageAddrs,
            comptime next_stage: u32,
        ) Fragments {
            comptime std.debug.assert((m_tiles + n_tiles / 2 - 1) * 3 < m_tiles * n_tiles);
            const stage_chunks = next_stage * (stage_bytes / 16);
            const a_ptr = addrs.a[0] + stage_chunks;
            const b_ptr = addrs.b[0] + stage_chunks;
            var next_frags0: Fragments = undefined;
            inline for (0..m_tiles) |i| {
                inline for (0..n_tiles) |j| {
                    const ord = i * n_tiles + j;
                    if (comptime ord % 3 == 0) {
                        const slot = ord / 3;
                        if (comptime slot < m_tiles) {
                            next_frags0.a[slot] = nvptx.ldmatrix(.x4, false, &a_ptr[slot * 16 * 8]);
                        } else if (comptime slot < m_tiles + n_tiles / 2) {
                            const bp = slot - m_tiles;
                            const words = nvptx.ldmatrix(.x4, false, &b_ptr[bp * 16 * 8]);
                            next_frags0.b[bp * 2] = .{ words[0], words[1] };
                            next_frags0.b[bp * 2 + 1] = .{ words[2], words[3] };
                        }
                    }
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
            return next_frags0;
        }

        inline fn stepStage(
            comptime stage_idx: u32,
            addrs: StageAddrs,
            frags0: Fragments,
            scales: BlockScales,
            sums: *Accumulators,
            lane: u32,
            comptime has_next: bool,
            next_phase: u32,
        ) Fragments {
            @setEvalBranchQuota(100_000);
            mmaStep(0, frags0, scales, sums);
            const frags1 = Fragments.load(addrs, stage_idx, 1);
            mmaStep(1, frags1, scales, sums);
            const frags2 = Fragments.load(addrs, stage_idx, 2);
            mmaStep(2, frags2, scales, sums);
            const frags3 = Fragments.load(addrs, stage_idx, 3);
            nvptx.barWarpSync(.all);
            if (lane == 0) _ = ring.empty[stage_idx].arrive();
            if (comptime has_next) {
                const next_stage = stage_idx ^ 1;
                mbarrier.waitPhaseBounded(
                    &ring.full[next_stage],
                    next_phase,
                    null,
                    configurations.wait_limit_ns,
                );
                return mmaStepWithPrefetch(3, frags3, scales, sums, addrs, next_stage);
            }
            mmaStep(3, frags3, scales, sums);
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
                (row0 + warp_m <= p.live_rows) and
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
            inline for (0..m_tiles) |i| {
                inline for (0..2) |h| {
                    const row = fragmentRow(row0, i, h, lane);
                    const row64: u64 = row;
                    inline for (0..n_tiles / 4) |g| {
                        const chunk = packQuadChunk(sums, i, h, g, quad);
                        const out_column = column0 + (@as(u32, g * 4) + quad) * 8;
                        if (row < p.live_rows and out_column < p.n) {
                            if (stride_aligned and out_column + 8 <= p.n) {
                                nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &out_chunks[(row64 * p.out_stride + out_column) / 8],
                                    chunk,
                                );
                            } else {
                                var bits: u128 = @bitCast(chunk);
                                const row_base = row64 * p.out_stride + out_column;
                                var c: u32 = 0;
                                while (c < 8 and out_column + c < p.n) : (c += 1) {
                                    out_u16[row_base + c] = @truncate(bits);
                                    bits >>= 16;
                                }
                            }
                        }
                    }
                }
            }
        }

        fn consume(
            p: Problem,
            base: u32,
            tile_row: u32,
            tile_column: u32,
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
            const row0 = tile_row + warp_row;
            const column0 = tile_column + warp_column;
            var sums: Accumulators = @splat(@splat(zero));
            var scale_ptrs: ScalePtrs = .init(p, row0, column0, lane);
            if (comptime tile.stages == 2) {
                if (p.k_blocks > 0) {
                    const addrs: StageAddrs = .init(base, a_lane, b_lane);
                    var scales = scale_ptrs.load();
                    mbarrier.waitPhaseBounded(&ring.full[0], 0, null, configurations.wait_limit_ns);
                    var frags0 = Fragments.load(addrs, 0, 0);

                    var block: u32 = 0;
                    var phase: u32 = 0;
                    while (block + 2 < p.k_blocks) : (block += 2) {
                        scale_ptrs.advance();
                        const scales1 = scale_ptrs.load();
                        const frags1 = stepStage(0, addrs, frags0, scales, &sums, lane, true, phase);

                        const next_phase = phase ^ 1;
                        scale_ptrs.advance();
                        scales = scale_ptrs.load();
                        frags0 = stepStage(1, addrs, frags1, scales1, &sums, lane, true, next_phase);

                        phase = next_phase;
                    }
                    if (block + 2 == p.k_blocks) {
                        scale_ptrs.advance();
                        const scales1 = scale_ptrs.load();
                        const frags1 = stepStage(0, addrs, frags0, scales, &sums, lane, true, phase);
                        _ = stepStage(1, addrs, frags1, scales1, &sums, lane, false, 0);
                    } else {
                        _ = stepStage(0, addrs, frags0, scales, &sums, lane, false, 0);
                    }
                }
                storeBf16(p, row0, column0, lane, &sums);
                return;
            }
            var scales = scale_ptrs.load();
            var slot: Ring.Slot = .{};
            var block: u32 = 0;
            while (block < p.k_blocks) : (block += 1) {
                var next_scales: BlockScales = undefined;
                if (block + 1 < p.k_blocks) {
                    scale_ptrs.advance();
                    next_scales = scale_ptrs.load();
                }
                mbarrier.waitPhaseBounded(
                    ring.fullBarrier(slot),
                    slot.phase,
                    null,
                    configurations.wait_limit_ns,
                );
                const stage: [*]addrspace(.shared) Chunk =
                    @ptrFromInt(base + slot.index * stage_bytes);
                multiply(stage, a_lane, b_lane, scales, &sums);
                nvptx.barWarpSync(.all);
                if (lane == 0) ring.consumerRelease(slot);
                slot = slot.next();
                scales = next_scales;
            }
            storeBf16(p, row0, column0, lane, &sums);
        }

        pub fn kernelStore(args_wire: anytype) void {
            const thread = @workItemId(0);
            const warp = thread / 32;
            const lane = thread % 32;
            const tiles_m = (args_wire.m + tile_m - 1) / tile_m;
            const tiles_n = (args_wire.n + tile_n - 1) / tile_n;
            const pos = raster.serpentineTile(@workGroupId(0), tiles_m, tiles_n, args_wire.panel, false);
            const tile_row = pos.m * tile_m;
            const tile_column = pos.n * tile_n;
            const base = std.mem.alignForward(
                u32,
                tma.sharedAddress(&storage),
                configurations.swizzle_alignment,
            );
            if (thread == 0) {
                nvptx.cache.prefetchTensormap(args_wire.a_map);
                nvptx.cache.prefetchTensormap(args_wire.b_map);
                ring.init(1, configurations.consumer_warps);
            }
            nvptx.barrierSyncAligned(.work_group, null);
            // PDL Archetype E (PTX ISA 9.7.13.4): zero global loads (including `offsets`) before
            // ACQBULK, and uniform PREEXIT across all warps before any segment-dependent early exit.
            nvptx.griddepcontrol(.wait);
            nvptx.griddepcontrol(.launch_dependents);
            const live_rows = @min(args_wire.offsets[args_wire.experts], args_wire.m);
            if (tile_row >= live_rows) return;
            const k_blocks = args_wire.k / tile_k;
            // On `wide` (`tile_n = 256`), 4 sub-partitions cap a 9-warp block at 168 regs/thread;
            // launch a 3rd warpgroup (384 threads) and use `setmaxnreg` (PTX ISA 9.7.17) so warps
            // 8..11 release to 40 regs while the 8 consumer warps expand to 232 regs.
            if (warp >= configurations.consumer_warps) {
                if (comptime warpgroup_reg_split) {
                    cluster.setMaxRegisters(.dec, moe_sm120.store_wide_producer_registers);
                }
                if ((comptime !warpgroup_reg_split) or warp == configurations.consumer_warps) {
                    if (nvptx.electSync(.all)) {
                        const expert = segments.ownerForRow(args_wire.offsets, args_wire.experts, tile_row);
                        const loader: Loader = .{
                            .map_a = args_wire.a_map,
                            .map_b = args_wire.b_map,
                            .base = base,
                            .tile_row = tile_row,
                            .tile_column = tile_column,
                            .expert = expert,
                        };
                        produce(loader, k_blocks);
                    }
                }
                return;
            }
            if (comptime warpgroup_reg_split) {
                cluster.setMaxRegisters(.inc, moe_sm120.store_wide_consumer_registers);
            }
            const expert = segments.ownerForRow(args_wire.offsets, args_wire.experts, tile_row);
            const p: Problem = .{
                .out = @intFromPtr(args_wire.out),
                .scale_a = @intFromPtr(args_wire.scale_a),
                .scale_b = @intFromPtr(args_wire.scale_b) + @as(u64, expert) * args_wire.scale_b_stride,
                .out_stride = args_wire.out_stride,
                .live_rows = live_rows,
                .n = args_wire.n,
                .weight_n = args_wire.weight_n,
                .k_blocks = k_blocks,
            };
            consume(p, base, tile_row, tile_column, warp, lane);
        }
    };
}
