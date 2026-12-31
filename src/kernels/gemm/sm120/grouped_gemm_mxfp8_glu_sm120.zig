//! Grouped MXFP8 fused GLU + MXFP8 requantization (`swiglu` / `geglu_tanh`) on compute capability
//! 12.x. Segments are 128-row aligned in device-resident `offsets[0..experts]`. Two-dimensional
//! TMA loads `A` tiles and three-dimensional TMA loads interleaved 32-row boxes of per-expert
//! `w_gate` and `w_up` into a two-stage shared-memory ring buffer; eight consumer warps multiply
//! with block-scaled `mma.sync.m16n8k32` (`QMMA.SF`), apply GLU activation with hidden tail
//! masking, and write quantized MXFP8 codes and swizzled E8M0 scales directly from registers.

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
        const glu_box = configurations.glu_box_rows;
        const stage_bytes = tile.stageBytes();
        const warp_m = tile_m / tile.warps_m;
        const warp_n = tile_n / tile.warps_n;
        const m_tiles = warp_m / 16;
        const n_tiles = warp_n / 8;
        const k_steps = tile_k / 32;
        const a_bytes = tile_m * tile_k;
        const Accumulators = [m_tiles][n_tiles]mma.Accumulator;

        var ring: Ring addrspace(.shared) = undefined;

        comptime {
            std.debug.assert(tile_m == 128 and tile_n == 256 and tile_k == 128);
            std.debug.assert(m_tiles == 4 and n_tiles == 8);
            std.debug.assert(!tile.producer_warp);
            std.debug.assert(tile.warps_m * tile.warps_n == configurations.consumer_warps);
            std.debug.assert(2 * glu_box == warp_n);
            std.debug.assert(@sizeOf(Ring) == tile.ringBytes());
        }

        const Problem = struct {
            out: u64,
            scales_out: u64,
            scale_a: u64,
            scale_gate: u64,
            scale_up: u64,
            live_rows: u32,
            n: u32,
            hidden: u32,
            k_blocks: u32,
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
                const expert: i32 = @intCast(loader.expert);
                const full = ring.fullBarrier(slot);
                tma.load(2, stage, loader.map_a, .{ k, @intCast(loader.tile_row) }, full, null);
                inline for (0..tile_n / glu_box) |box| {
                    const map = if (box % 2 == 0) loader.map_gate else loader.map_up;
                    const row: i32 = @intCast(loader.tile_column + box / 2 * glu_box);
                    const target = stage + a_bytes + @as(u32, box) * glu_box * tile_k;
                    tma.load(3, target, map, .{ k, row, expert }, full, null);
                }
            }
        };

        fn produce(loader: Loader, first: u32, k_blocks: u32) void {
            var slot: Ring.Slot = .{};
            slot = slot.advance(first);
            var block = first;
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
            b: [2]u32,
        };

        /// Pairs `A` scale rows `r0` and `r0 + 32` into one 8-byte-aligned 64-bit load (PTX ISA
        /// 9.7.16.3) and steps all three swizzled scale pointers by 512 bytes per K-block.
        const ScalePtrs = struct {
            a: [*]addrspace(.global) const u8,
            gate: [*]addrspace(.global) const u8,
            up: [*]addrspace(.global) const u8,

            inline fn init(p: Problem, row0: u32, column0: u32, lane: u32) ScalePtrs {
                const r0 = row0 + ((lane / 2) % 2) * 16 + lane / 4 + (lane % 2) * 8;
                const a_off = fp8_swizzled.atomIndex(r0, 0, p.k_blocks);
                const c0 = column0 + (lane % 4) * 8 + lane / 4;
                const b_off = fp8_swizzled.atomIndex(c0, 0, p.k_blocks);
                return .{
                    .a = @ptrFromInt(p.scale_a + a_off),
                    .gate = @ptrFromInt(p.scale_gate + b_off),
                    .up = @ptrFromInt(p.scale_up + b_off),
                };
            }

            inline fn load(ptrs: ScalePtrs, block: u32) BlockScales {
                const byte_step = @as(u64, block) * fp8_swizzled.atom_bytes;
                const a_pair_ptr: *addrspace(.global) const @Vector(2, u32) =
                    @ptrCast(@alignCast(ptrs.a + byte_step));
                const g_ptr: *addrspace(.global) const u32 =
                    @ptrCast(@alignCast(ptrs.gate + byte_step));
                const u_ptr: *addrspace(.global) const u32 =
                    @ptrCast(@alignCast(ptrs.up + byte_step));
                const a_pair = a_pair_ptr.*;
                return .{
                    .a = .{ a_pair[0], a_pair[1] },
                    .b = .{ g_ptr.*, u_ptr.* },
                };
            }
        };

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

        inline fn storeGlu(
            p: Problem,
            row0: u32,
            column0: u32,
            lane: u32,
            sums: *const Accumulators,
        ) void {
            const quad = lane % 4;
            const block_values = n_tiles / 2;
            const column = column0 + quad * 8;
            const scales: [*]addrspace(.global) u8 = @ptrFromInt(p.scales_out);
            const atoms_per_row = p.n / 128;
            inline for (0..m_tiles) |i| {
                inline for (0..2) |h| {
                    const row = fragmentRow(row0, i, h, lane);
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
                        var word = switch (comptime activation) {
                            .swiglu => glu_math.swiglu2(up_pair, gate_pair, p.limit),
                            .geglu_tanh => glu_math.gegluTanh2(up_pair, gate_pair),
                        };
                        const col = column + @as(u32, w) * 2;
                        if (row >= p.live_rows or col >= p.hidden) {
                            word = 0;
                        } else if (col + 1 >= p.hidden) {
                            word &= 0x0000_ffff;
                        }
                        chunk[w] = word;
                    }
                    const amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(chunk), 4);
                    const scaling: fp8_swizzled.Scaling(.e8m0) = .init(amax);
                    if (row < p.live_rows) {
                        const codes = fp8_swizzled.quantizeBf16Chunk(.e8m0, chunk, scaling);
                        const codes_ptr: *addrspace(.global) fp8.Codes =
                            @ptrFromInt(p.out + @as(u64, row) * p.n + column);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, codes_ptr, codes);
                        if (quad == 0) {
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &scales[fp8_swizzled.atomIndex(row, column0 / 32, atoms_per_row)],
                                scaling.scale,
                            );
                        }
                    }
                }
            }
        }

        fn consume(
            p: Problem,
            loader: ?Loader,
            base: u32,
            tile_row: u32,
            tile_column: u32,
            warp: u32,
            lane: u32,
        ) void {
            const warp_row = warp / tile.warps_n * warp_m;
            const warp_column = (warp % tile.warps_n) * warp_n;
            const a_lane = tma.swizzle128(warp_row + lane % 16, lane / 16);
            const b_lane = tma.swizzle128(
                warp_column + lane % 8 + lane / 16 * 8,
                (lane / 8) % 2,
            );
            const row0 = tile_row + warp_row;
            const column0 = tile_column + warp_column / 2;
            var sums: Accumulators = @splat(@splat(zero));
            var slot: Ring.Slot = .{};
            const scale_ptrs: ScalePtrs = .init(p, row0, column0, lane);
            var scales = scale_ptrs.load(0);
            var block: u32 = 0;
            while (block < p.k_blocks) : (block += 1) {
                const next_block = @min(block + 1, p.k_blocks - 1);
                const next_scales = scale_ptrs.load(next_block);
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
                if (loader) |l| {
                    if (block + tile.stages < p.k_blocks) {
                        l.load(slot.advance(tile.stages), block + tile.stages);
                    }
                }
                nvptx.barWarpSync(.all);
                slot = slot.next();
                scales = next_scales;
            }
            storeGlu(p, row0, column0, lane, &sums);
        }

        pub fn kernelGlu(args_wire: anytype) void {
            const thread = @workItemId(0);
            const warp = thread / 32;
            const lane = thread % 32;
            const tiles_m = (args_wire.m + tile_m - 1) / tile_m;
            const tiles_n = (args_wire.n + glu_columns - 1) / glu_columns;
            const pos = raster.serpentineTile(@workGroupId(0), tiles_m, tiles_n, args_wire.panel, false);
            const tile_row = pos.m * tile_m;
            const tile_column = pos.n * glu_columns;
            const base = std.mem.alignForward(
                u32,
                tma.sharedAddress(&storage),
                configurations.swizzle_alignment,
            );
            if (thread == 0) {
                nvptx.cache.prefetchTensormap(args_wire.a_map);
                nvptx.cache.prefetchTensormap(args_wire.gate_map);
                nvptx.cache.prefetchTensormap(args_wire.up_map);
                ring.init(1, configurations.consumer_warps);
            }
            nvptx.barrierSyncAligned(.work_group, null);
            // PDL Archetype E (PTX ISA 9.7.13.4): zero global loads (including `offsets`) before
            // ACQBULK, and uniform PREEXIT across all warps before any segment-dependent early exit.
            nvptx.griddepcontrol(.wait);
            nvptx.griddepcontrol(.launch_dependents);
            const live_rows = @min(args_wire.offsets[args_wire.experts], args_wire.m);
            if (tile_row >= live_rows) return;
            const expert = segments.ownerForRow(args_wire.offsets, args_wire.experts, tile_row);
            const p: Problem = .{
                .out = @intFromPtr(args_wire.out),
                .scales_out = @intFromPtr(args_wire.scales_out),
                .scale_a = @intFromPtr(args_wire.scale_a),
                .scale_gate = @intFromPtr(args_wire.scale_gate) + @as(u64, expert) * args_wire.scale_gate_stride,
                .scale_up = @intFromPtr(args_wire.scale_up) + @as(u64, expert) * args_wire.scale_up_stride,
                .live_rows = live_rows,
                .n = args_wire.n,
                .hidden = args_wire.hidden,
                .k_blocks = args_wire.k / tile_k,
                .limit = args_wire.limit,
            };
            const loader: Loader = .{
                .map_a = args_wire.a_map,
                .map_gate = args_wire.gate_map,
                .map_up = args_wire.up_map,
                .base = base,
                .tile_row = tile_row,
                .tile_column = tile_column,
                .expert = expert,
            };
            if (thread == 0) produce(loader, 0, @min(p.k_blocks, tile.stages));
            const refill_loader: ?Loader = if (thread == 0) loader else null;
            consume(p, refill_loader, base, tile_row, tile_column, warp, lane);
        }
    };
}
