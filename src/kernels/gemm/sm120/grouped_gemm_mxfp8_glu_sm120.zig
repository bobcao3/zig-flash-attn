//! Grouped MXFP8 fused GLU + MXFP8 requantization (`swiglu` / `geglu_tanh`) on compute capability
//! 12.x. Segments are 128-row aligned in device-resident `offsets[0..experts]`. One producer
//! warpgroup (40 registers via `setmaxnreg`) steals live tiles with Blackwell CLC
//! (`clusterlaunchcontrol.try_cancel`) and issues 2D TMA loads of `A` and two contiguous 128-row
//! 3D TMA loads of per-expert `w_gate` and `w_up` into a two-stage shared-memory ring buffer;
//! eight consumer warps (232 registers via `setmaxnreg`) multiply with block-scaled
//! `mma.sync.m16n8k32` (`QMMA.SF`), overlap next-tile TMA and scale loads with the epilogue,
//! apply GLU activation with hidden tail masking, and write quantized MXFP8 codes and swizzled
//! E8M0 scales directly from registers.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const hw_async = @import("hw_async");
const mma = @import("hw_mma_sm120");
const fp8 = @import("hw_fp8");
const glu_math = @import("glu");
const quad_transpose = @import("quad_transpose");
const segments = @import("segments");

const configurations = configs.gemm_fp8_sm120;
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

pub const Activation = enum { swiglu, geglu_tanh };

extern var storage: [0]u8 align(16) addrspace(.shared);

pub fn GroupedGlu(comptime tile: Tile, comptime activation: Activation) type {
    return struct {
        const Ring = pipeline.Pipeline(tile.stages, .cta);
        const tile_m = tile.m;
        const tile_n = tile.n;
        const tile_k = tile.k;
        const glu_columns = tile_n / 2;
        const stage_bytes = tile.stageBytes();
        const row_chunks = tile_k / 16;
        const warp_m = tile_m / tile.warps_m;
        const warp_n = tile_n / tile.warps_n;
        const m_tiles = warp_m / 16;
        const n_tiles = warp_n / 8;
        const k_steps = tile_k / 32;
        const a_bytes = tile_m * tile_k;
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
        var work_full: nvptx.Mbarrier addrspace(.shared) = undefined;
        var work_empty: nvptx.Mbarrier addrspace(.shared) = undefined;
        var work_item: WorkItem align(16) addrspace(.shared) = undefined;
        var cancel_response: cluster.CancelResponse align(16) addrspace(.shared) = undefined;
        var cancel_full: nvptx.Mbarrier addrspace(.shared) = undefined;

        comptime {
            std.debug.assert(tile_m == 128 and tile_n == 256 and tile_k == 128);
            std.debug.assert(tile.stages == 2);
            std.debug.assert(m_tiles == 4 and n_tiles == 8 and row_chunks == 8);
            std.debug.assert(tile.producer_warp and tile.producerWarpCount() == 4);
            std.debug.assert(tile.warps_m * tile.warps_n == configurations.consumer_warps);
            std.debug.assert(glu_columns == configurations.dense_glu_box_rows);
            std.debug.assert(@sizeOf(Ring) == tile.ringBytes());
            std.debug.assert(@sizeOf(WorkItem) == 16);
            const max_regs = tile.entryMaxRegisters().?;
            const total_regs = (configurations.consumer_warps * tile.consumer_registers +
                tile.producerWarpCount() * tile.producer_registers) * 32;
            std.debug.assert(total_regs <= max_regs * tile.threads());
            std.debug.assert(total_regs <= 65_536);
        }

        const ConsumerParams = struct {
            out: u64,
            scales_out: u64,
            scale_a: u64,
            scale_gate: u64,
            scale_up: u64,
            scale_gate_stride: u64,
            scale_up_stride: u64,
            live_rows: u32,
            n: u32,
            hidden: u32,
            k_blocks: u32,
            /// Runtime zero (`k & 1`, always 0 since `k % 128 == 0`) used to predicate
            /// `scale_ptrs.loadAfter` on `mmaStep(0)`'s output so `ptxas` cannot hoist
            /// `next_scales` above the current stage's `W`-barrier wait.
            zero_mask: u32,
            limit: f32,
        };

        const Loader = struct {
            map_a: *const tma.TensorMap,
            map_gate: *const tma.TensorMap,
            map_up: *const tma.TensorMap,
            base: u32,
            tile_row: u32,
            tile_column: u32,
            expert: u32,

            fn loadStage(
                loader: Loader,
                comptime stage_idx: u32,
                block: u32,
                empty_phase: u32,
            ) void {
                mbarrier.waitPhaseBounded(
                    &ring.empty[stage_idx],
                    empty_phase,
                    null,
                    configurations.wait_limit_ns,
                );
                const full = &ring.full[stage_idx];
                _ = full.arriveExpectTx(stage_bytes);
                const stage = loader.base + stage_idx * stage_bytes;
                const k: i32 = @intCast(block * tile_k);
                const col: i32 = @intCast(loader.tile_column);
                const expert: i32 = @intCast(loader.expert);
                tma.load(2, stage, loader.map_a, .{ k, @intCast(loader.tile_row) }, full, null);
                tma.load(3, stage + a_bytes, loader.map_gate, .{ k, col, expert }, full, null);
                tma.load(
                    3,
                    stage + a_bytes + glu_columns * tile_k,
                    loader.map_up,
                    .{ k, col, expert },
                    full,
                    null,
                );
            }
        };

        fn requestCancel(requests: *u32) void {
            if (requests.* > 0) nvptx.fenceProxyAsync(.shared);
            _ = cancel_full.arriveExpectTx(@sizeOf(cluster.CancelResponse));
            cluster.tryCancel(&cancel_response, &cancel_full, false);
            requests.* += 1;
        }

        fn publishWork(work_phase: *u32, item: WorkItem) void {
            mbarrier.waitPhaseBounded(
                &work_empty,
                work_phase.* ^ 1,
                null,
                configurations.wait_limit_ns,
            );
            work_item = item;
            _ = work_full.arrive();
            work_phase.* ^= 1;
        }

        fn produceClc(
            map_a: *const tma.TensorMap,
            map_gate: *const tma.TensorMap,
            map_up: *const tma.TensorMap,
            offsets: [*]addrspace(.global) const u32,
            experts: u32,
            m: u32,
            base: u32,
            tiles_m: u32,
            tiles_n: u32,
            panel: u32,
            k_blocks: u32,
        ) void {
            const live_rows = @min(offsets[experts], m);
            var work_phase: u32 = 0;
            if (live_rows == 0) {
                publishWork(&work_phase, .{
                    .tile_row = 0,
                    .tile_column = 0,
                    .expert = 0,
                    .row_bounds = 0,
                });
                return;
            }
            var requests: u32 = 0;
            var ring_phase: u32 = 0;
            var cached_expert: u32 = 0;
            var seg_start: u32 = 0;
            var seg_end: u32 = 0;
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
                var tile_row: u32 = 0;
                var tile_column: u32 = 0;
                while (cta_id != no_tile) {
                    const pos = raster.serpentineTile(cta_id, tiles_m, tiles_n, panel, false);
                    tile_row = pos.m * tile_m;
                    if (tile_row < live_rows) {
                        tile_column = pos.n * glu_columns;
                        break;
                    }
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
                    publishWork(&work_phase, .{
                        .tile_row = 0,
                        .tile_column = 0,
                        .expert = 0,
                        .row_bounds = 0,
                    });
                    return;
                }
                const first_expert = if (tile_row >= seg_start and tile_row < seg_end)
                    cached_expert
                else blk: {
                    const e = segments.ownerForRow(offsets, experts, tile_row);
                    cached_expert = e;
                    seg_start = offsets[e];
                    seg_end = offsets[e + 1];
                    break :blk e;
                };
                const tile_end = @min(tile_row + tile_m, live_rows);
                var expert = first_expert;
                while (expert < experts) : (expert += 1) {
                    const e_start = @max(tile_row, offsets[expert]);
                    const e_end = @min(tile_end, offsets[expert + 1]);
                    if (e_start >= e_end) {
                        if (offsets[expert] >= tile_end) break;
                        continue;
                    }
                    const row_bounds = (e_start - tile_row) | ((e_end - tile_row) << 8);
                    publishWork(&work_phase, .{
                        .tile_row = tile_row,
                        .tile_column = tile_column,
                        .expert = expert,
                        .row_bounds = row_bounds,
                    });
                    const loader: Loader = .{
                        .map_a = map_a,
                        .map_gate = map_gate,
                        .map_up = map_up,
                        .base = base,
                        .tile_row = tile_row,
                        .tile_column = tile_column,
                        .expert = expert,
                    };
                    var block: u32 = 0;
                    while (block + 2 <= k_blocks) : (block += 2) {
                        loader.loadStage(0, block, ring_phase ^ 1);
                        loader.loadStage(1, block + 1, ring_phase ^ 1);
                        ring_phase ^= 1;
                    }
                    if (block < k_blocks) {
                        loader.loadStage(0, block, ring_phase ^ 1);
                        mbarrier.waitPhaseBounded(
                            &ring.empty[1],
                            ring_phase ^ 1,
                            null,
                            configurations.wait_limit_ns,
                        );
                        _ = ring.full[1].arrive();
                        ring_phase ^= 1;
                    }
                    if (e_end >= tile_end) break;
                }
                requestCancel(&requests);
            }
        }

        /// Work item `lane` holds rows `lane / 4` and `lane / 4 + 8` of each accumulator fragment
        /// (PTX ISA 9.7.16.5.10).
        inline fn fragmentRow(warp_row: u32, comptime i: u32, comptime h: u32, lane: u32) u32 {
            return warp_row + i * 16 + lane / 4 + h * 8;
        }

        const BlockScales = struct {
            a: [m_tiles / 2]u32,
            b: [2]u32,
        };

        /// Pairs `A` scale rows `r0` and `r0 + 32` into one 8-byte-aligned 64-bit load (PTX ISA
        /// 9.7.16.3) and steps all three swizzled scale pointers by 512 bytes per K-block.
        const ScalePtrs = struct {
            a: [*]addrspace(.global) const u8,
            gate: [*]addrspace(.global) const u8,
            up: [*]addrspace(.global) const u8,

            inline fn init(p: ConsumerParams, expert: u32, row0: u32, column0: u32, lane: u32) ScalePtrs {
                const r0 = row0 + ((lane / 2) % 2) * 16 + lane / 4 + (lane % 2) * 8;
                const a_off = fp8_swizzled.atomIndex(r0, 0, p.k_blocks);
                const c0 = column0 + (lane % 4) * 8 + lane / 4;
                const b_off = fp8_swizzled.atomIndex(c0, 0, p.k_blocks);
                const e: u64 = expert;
                return .{
                    .a = @ptrFromInt(p.scale_a + a_off),
                    .gate = @ptrFromInt(p.scale_gate + e * p.scale_gate_stride + b_off),
                    .up = @ptrFromInt(p.scale_up + e * p.scale_up_stride + b_off),
                };
            }

            inline fn advance(ptrs: *ScalePtrs) void {
                ptrs.a += fp8_swizzled.atom_bytes;
                ptrs.gate += fp8_swizzled.atom_bytes;
                ptrs.up += fp8_swizzled.atom_bytes;
            }

            inline fn load(ptrs: ScalePtrs) BlockScales {
                const a_pair_ptr: *addrspace(.global) const @Vector(2, u32) =
                    @ptrCast(@alignCast(ptrs.a));
                const g_ptr: *addrspace(.global) const u32 =
                    @ptrCast(@alignCast(ptrs.gate));
                const u_ptr: *addrspace(.global) const u32 =
                    @ptrCast(@alignCast(ptrs.up));
                const a_pair = a_pair_ptr.*;
                return .{
                    .a = .{ a_pair[0], a_pair[1] },
                    .b = .{ g_ptr.*, u_ptr.* },
                };
            }

            /// Predicates all three scale loads on `(bitCast(anchor) & zero_mask) == 0` (always
            /// true since `zero_mask = k & 1 == 0`) so `ptxas` cannot hoist any `LDG` above the
            /// `QMMA.SF` that produced `anchor` and retired the current stage's `W`-barrier.
            inline fn loadAfter(ptrs: ScalePtrs, anchor: f32, zero_mask: u32) BlockScales {
                var a0: u32 = undefined;
                var a1: u32 = undefined;
                var g: u32 = undefined;
                var u: u32 = undefined;
                const bits: u32 = @bitCast(anchor);
                asm volatile (
                    \\{
                    \\  .reg .u32 %z;
                    \\  .reg .pred %p;
                    \\  and.b32 %z, %[bits], %[mask];
                    \\  setp.eq.u32 %p, %z, 0;
                    \\  @%p ld.global.v2.u32 {%[a0], %[a1]}, [%[pa]];
                    \\  @%p ld.global.u32 %[g], [%[pg]];
                    \\  @%p ld.global.u32 %[u], [%[pu]];
                    \\}
                    : [a0] "=r" (a0),
                      [a1] "=r" (a1),
                      [g] "=r" (g),
                      [u] "=r" (u),
                    : [bits] "r" (bits),
                      [mask] "r" (zero_mask),
                      [pa] "l" (ptrs.a),
                      [pg] "l" (ptrs.gate),
                      [pu] "l" (ptrs.up),
                );
                return .{ .a = .{ a0, a1 }, .b = .{ g, u } };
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

        inline fn bChunkOffset(comptime stage_idx: u32, comptime pair: u32) u32 {
            const stage_chunks = stage_idx * (stage_bytes / 16);
            const half_chunks = (pair / (n_tiles / 4)) * (glu_columns * row_chunks);
            const local_pair = pair % (n_tiles / 4);
            return stage_chunks + half_chunks + local_pair * 16 * row_chunks;
        }

        const Fragments = struct {
            a: [m_tiles]mma.A,
            b: [n_tiles]mma.B,

            inline fn load(addrs: StageAddrs, comptime stage_idx: u32, comptime s: u32) Fragments {
                const stage_chunks = stage_idx * (stage_bytes / 16);
                const a_ptr = addrs.a[s] + stage_chunks;
                const b_ptr = addrs.b[s];
                var a: [m_tiles]mma.A = undefined;
                inline for (&a, 0..) |*fragment, i| {
                    fragment.* = nvptx.ldmatrix(.x4, false, &a_ptr[i * 16 * row_chunks]);
                }
                var b: [n_tiles]mma.B = undefined;
                inline for (0..n_tiles / 2) |pair| {
                    const words = nvptx.ldmatrix(.x4, false, &b_ptr[bChunkOffset(stage_idx, pair)]);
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
            const b_ptr = addrs.b[0];
            var next_frags0: Fragments = undefined;
            inline for (0..m_tiles) |i| {
                inline for (0..n_tiles) |j| {
                    const ord = i * n_tiles + j;
                    if (comptime ord % 3 == 0) {
                        const slot = ord / 3;
                        if (comptime slot < m_tiles) {
                            next_frags0.a[slot] = nvptx.ldmatrix(.x4, false, &a_ptr[slot * 16 * row_chunks]);
                        } else if (comptime slot < m_tiles + n_tiles / 2) {
                            const bp = slot - m_tiles;
                            const words = nvptx.ldmatrix(.x4, false, &b_ptr[bChunkOffset(next_stage, bp)]);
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

        const StageResult = struct {
            frags: Fragments,
            scales: BlockScales,
        };

        inline fn stepStage(
            comptime stage_idx: u32,
            addrs: StageAddrs,
            frags0: Fragments,
            scales: BlockScales,
            sums: *Accumulators,
            lane: u32,
            comptime has_next: bool,
            next_phase: u32,
            scale_ptrs: *ScalePtrs,
            zero_mask: u32,
        ) StageResult {
            @setEvalBranchQuota(100_000);
            mmaStep(0, frags0, scales, sums);
            var next_scales: BlockScales = undefined;
            if (comptime has_next) {
                scale_ptrs.advance();
                next_scales = scale_ptrs.loadAfter(sums[0][0][0], zero_mask);
            }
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
                const next_frags = mmaStepWithPrefetch(3, frags3, scales, sums, addrs, next_stage);
                return .{ .frags = next_frags, .scales = next_scales };
            }
            mmaStep(3, frags3, scales, sums);
            return .{ .frags = undefined, .scales = undefined };
        }

        inline fn gluRowChunks(
            p: ConsumerParams,
            quad: u32,
            sums: *const Accumulators,
        ) [m_tiles * 2]Chunk {
            const block_values = n_tiles / 2;
            var chunks: [m_tiles * 2]Chunk = undefined;
            inline for (0..m_tiles) |i| {
                inline for (0..2) |h| {
                    var gate_pairs: [block_values]u32 = undefined;
                    var up_pairs: [block_values]u32 = undefined;
                    inline for (0..block_values) |j| {
                        const g_sum = sums[i][j];
                        const u_sum = sums[i][j + block_values];
                        gate_pairs[j] = bf16.pack(g_sum[h * 2], g_sum[h * 2 + 1]);
                        up_pairs[j] = bf16.pack(u_sum[h * 2], u_sum[h * 2 + 1]);
                    }
                    const gate_chunk = quad_transpose.transposeQuad(gate_pairs, quad);
                    const up_chunk = quad_transpose.transposeQuad(up_pairs, quad);
                    var chunk: Chunk = undefined;
                    inline for (0..4) |w| {
                        const gate_pair = bf16.unpack(gate_chunk[w]);
                        const up_pair = bf16.unpack(up_chunk[w]);
                        chunk[w] = switch (comptime activation) {
                            .swiglu => glu_math.swiglu2(up_pair, gate_pair, p.limit),
                            .geglu_tanh => glu_math.gegluTanh2(up_pair, gate_pair),
                        };
                    }
                    chunks[i * 2 + h] = chunk;
                }
            }
            return chunks;
        }

        inline fn storeGlu(
            p: ConsumerParams,
            row0: u32,
            column0: u32,
            seg_start: u32,
            seg_end: u32,
            lane: u32,
            sums: *const Accumulators,
        ) void {
            const quad = lane % 4;
            const column = column0 + quad * 8;
            const scales: [*]addrspace(.global) u8 = @ptrFromInt(p.scales_out);
            const scale_base = scales +
                fp8_swizzled.atomIndex(row0 + lane / 4, column0 / 32, p.n / 128);
            const chunks = gluRowChunks(p, quad, sums);
            const full_row = row0 >= seg_start and row0 + warp_m <= seg_end;
            const full_col = column0 + warp_n / 2 <= p.hidden;
            if (full_row and full_col) {
                const row_step = @as(u64, p.n) * 8;
                var codes_addr = p.out + @as(u64, row0 + lane / 4) * p.n + column;
                inline for (0..m_tiles * 2) |r| {
                    const amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(chunks[r]), 4);
                    const scaling: fp8_swizzled.Scaling(.e8m0) = .init(amax);
                    const codes = fp8_swizzled.quantizeBf16Chunk(.e8m0, chunks[r], scaling);
                    const codes_ptr: *addrspace(.global) fp8.Codes = @ptrFromInt(codes_addr);
                    nvptx.cache.store(.{ .operator = .cache_streaming }, codes_ptr, codes);
                    if (quad == 0) {
                        nvptx.cache.store(
                            .{ .operator = .cache_streaming },
                            &scale_base[(r % 4) * 128 + (r / 4) * 4],
                            scaling.scale,
                        );
                    }
                    if (r + 1 < m_tiles * 2) codes_addr += row_step;
                }
                return;
            }
            const pad_tail = seg_end == p.live_rows;
            inline for (0..m_tiles * 2) |r| {
                const row = fragmentRow(row0, r / 2, r % 2, lane);
                const in_seg = row >= seg_start and row < seg_end;
                var chunk = chunks[r];
                inline for (0..4) |w| {
                    const col = column + @as(u32, w) * 2;
                    if (!in_seg or col >= p.hidden) {
                        chunk[w] = 0;
                    } else if (col + 1 >= p.hidden) {
                        chunk[w] &= 0x0000_ffff;
                    }
                }
                const amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(chunk), 4);
                const scaling: fp8_swizzled.Scaling(.e8m0) = .init(amax);
                if (in_seg) {
                    const codes = fp8_swizzled.quantizeBf16Chunk(.e8m0, chunk, scaling);
                    const codes_ptr: *addrspace(.global) fp8.Codes =
                        @ptrFromInt(p.out + @as(u64, row) * p.n + column);
                    nvptx.cache.store(.{ .operator = .cache_streaming }, codes_ptr, codes);
                }
                if (quad == 0 and (in_seg or (pad_tail and row >= p.live_rows))) {
                    nvptx.cache.store(
                        .{ .operator = .cache_streaming },
                        &scale_base[(r % 4) * 128 + (r / 4) * 4],
                        scaling.scale,
                    );
                }
            }
            // Reconverge lanes before the persistent loop back-edge so ptxas preserves uniform
            // control flow across the K-loop (ptxas elides this barrier itself to zero WARPSYNCs).
            nvptx.barWarpSync(.all);
        }

        inline fn popWork(work_phase: *u32, lane: u32) WorkItem {
            mbarrier.waitPhaseBounded(
                &work_full,
                work_phase.*,
                null,
                configurations.wait_limit_ns,
            );
            const item = work_item;
            nvptx.barWarpSync(.all);
            if (lane == 0) _ = work_empty.arrive();
            work_phase.* ^= 1;
            return item;
        }

        fn consumeClc(
            p: ConsumerParams,
            base: u32,
            warp: u32,
            lane: u32,
        ) void {
            @setEvalBranchQuota(100_000);
            const warp_row = warp / tile.warps_n * warp_m;
            const warp_column = (warp % tile.warps_n) * warp_n;
            const warp_b_column = warp_column / 2;
            const a_lane = tma.swizzle128(warp_row + lane % 16, lane / 16);
            const b_lane = tma.swizzle128(
                warp_b_column + lane % 8 + lane / 16 * 8,
                (lane / 8) % 2,
            );
            const addrs: StageAddrs = .init(base, a_lane, b_lane);
            var work_phase: u32 = 0;
            var ring_phase: u32 = 0;

            const init_item = popWork(&work_phase, lane);
            if (init_item.row_bounds == 0) return;

            var row0 = init_item.tile_row + warp_row;
            var column0 = init_item.tile_column + warp_b_column;
            var row_bounds = init_item.row_bounds;
            var scale_ptrs: ScalePtrs = .init(p, init_item.expert, row0, column0, lane);
            var scales: BlockScales = if (p.k_blocks > 0) scale_ptrs.load() else undefined;

            while (true) {
                var sums: Accumulators = @splat(@splat(zero));
                if (p.k_blocks > 0) {
                    var phase = ring_phase;
                    mbarrier.waitPhaseBounded(
                        &ring.full[0],
                        phase,
                        null,
                        configurations.wait_limit_ns,
                    );
                    var frags0 = Fragments.load(addrs, 0, 0);

                    var block: u32 = 0;
                    while (block + 2 < p.k_blocks) : (block += 2) {
                        const r0 = stepStage(0, addrs, frags0, scales, &sums, lane, true, phase, &scale_ptrs, p.zero_mask);
                        const next_phase = phase ^ 1;
                        const r1 = stepStage(1, addrs, r0.frags, r0.scales, &sums, lane, true, next_phase, &scale_ptrs, p.zero_mask);
                        frags0 = r1.frags;
                        scales = r1.scales;
                        phase = next_phase;
                    }
                    if (block + 2 == p.k_blocks) {
                        const r0 = stepStage(0, addrs, frags0, scales, &sums, lane, true, phase, &scale_ptrs, p.zero_mask);
                        _ = stepStage(1, addrs, r0.frags, r0.scales, &sums, lane, false, 0, &scale_ptrs, p.zero_mask);
                        phase ^= 1;
                    } else {
                        _ = stepStage(0, addrs, frags0, scales, &sums, lane, false, 0, &scale_ptrs, p.zero_mask);
                        mbarrier.waitPhaseBounded(
                            &ring.full[1],
                            phase,
                            null,
                            configurations.wait_limit_ns,
                        );
                        nvptx.barWarpSync(.all);
                        if (lane == 0) _ = ring.empty[1].arrive();
                        phase ^= 1;
                    }
                    ring_phase = phase;
                }

                const next_item = popWork(&work_phase, lane);
                const next_row0 = next_item.tile_row + warp_row;
                const next_column0 = next_item.tile_column + warp_b_column;
                var next_scale_ptrs: ScalePtrs = undefined;
                var next_scales: BlockScales = undefined;
                if (next_item.row_bounds != 0 and p.k_blocks > 0) {
                    next_scale_ptrs = .init(p, next_item.expert, next_row0, next_column0, lane);
                    next_scales = next_scale_ptrs.load();
                }

                const tile_row = row0 - warp_row;
                storeGlu(p, row0, column0, tile_row + (row_bounds & 0xff), tile_row + (row_bounds >> 8), lane, &sums);

                if (next_item.row_bounds == 0) break;
                row0 = next_row0;
                column0 = next_column0;
                row_bounds = next_item.row_bounds;
                scale_ptrs = next_scale_ptrs;
                scales = next_scales;
            }
        }

        pub fn kernelGlu(args_wire: anytype) void {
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
                nvptx.cache.prefetchTensormap(args_wire.gate_map);
                nvptx.cache.prefetchTensormap(args_wire.up_map);
                work_full.init(1);
                work_empty.init(configurations.consumer_warps);
                cancel_full.init(1);
                ring.init(1, configurations.consumer_warps);
            }
            nvptx.barrierSyncAligned(.work_group, null);
            // PDL Archetype E (PTX ISA 9.7.13.4): zero global loads (including `offsets`) before
            // ACQBULK, and uniform PREEXIT across all warps before any segment-dependent early exit.
            nvptx.griddepcontrol(.wait);
            nvptx.griddepcontrol(.launch_dependents);
            const k_blocks = args_wire.k / tile_k;
            if (warp >= configurations.consumer_warps) {
                cluster.setMaxRegisters(.dec, tile.producer_registers);
                if (warp == configurations.consumer_warps) {
                    if (nvptx.electSync(.all)) {
                        const tiles_m = (args_wire.m + tile_m - 1) / tile_m;
                        const tiles_n = (args_wire.n + glu_columns - 1) / glu_columns;
                        produceClc(
                            args_wire.a_map,
                            args_wire.gate_map,
                            args_wire.up_map,
                            args_wire.offsets,
                            args_wire.experts,
                            args_wire.m,
                            base,
                            tiles_m,
                            tiles_n,
                            args_wire.panel,
                            k_blocks,
                        );
                    }
                }
                return;
            }
            cluster.setMaxRegisters(.inc, tile.consumer_registers);
            const live_rows = @min(args_wire.offsets[args_wire.experts], args_wire.m);
            const p: ConsumerParams = .{
                .out = @intFromPtr(args_wire.out),
                .scales_out = @intFromPtr(args_wire.scales_out),
                .scale_a = @intFromPtr(args_wire.scale_a),
                .scale_gate = @intFromPtr(args_wire.scale_gate),
                .scale_up = @intFromPtr(args_wire.scale_up),
                .scale_gate_stride = args_wire.scale_gate_stride,
                .scale_up_stride = args_wire.scale_up_stride,
                .live_rows = live_rows,
                .n = args_wire.n,
                .hidden = args_wire.hidden,
                .k_blocks = k_blocks,
                .zero_mask = args_wire.k & 1,
                .limit = args_wire.limit,
            };
            consumeClc(p, base, warp, lane);
        }
    };
}
