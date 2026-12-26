//! The product `A Bᵀ` of two FP8 packs on compute capability 12.x. One producer warp copies
//! 128-deep K stages of `A` and `B` by TMA into a ring of shared buffers. Eight consumer warps read
//! fragments with `ldmatrix`, multiply with `mma.sync.m16n8k32` and store BF16 results.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const hw_async = @import("hw_async");
const mma = @import("hw_mma_sm120");
const gemm_common = @import("gemm_common");
const configurations = configs.ops.gemm_fp8_sm120;
const raster = configs.ops.raster;
const tma = hw_async.tma_nd;
const pipeline = hw_async.pipeline;
const mbarrier = hw_async.mbarrier;
const bf16 = hw_base.bf16;
const fp8 = hw_base.fp8;
const fp8_swizzled = hw_base.fp8.swizzled;
const warp_ops = hw_base.warp;
const glu_math = @import("activations").glu;
const qk_rope = @import("norm").qk_rms_norm_rope;
const quad_store = gemm_common.quad_store;
const math = nvptx.math;

const Recipe = configurations.Recipe;
const Tile = configurations.Tile;
const Epilogue = configurations.Epilogue;
const Chunk = bf16.Chunk;
const F32x4 = @Vector(4, f32);
const zero: mma.Accumulator = @splat(0);
const unit_e8m0_scale: u32 = 0x7f7f_7f7f;

extern var storage: [0]u8 align(16) addrspace(.shared);

const Problem = struct {
    out: u64,
    bias: u64,
    residual: u64,
    scale_a: u64,
    scale_b: u64,
    m: u32,
    n: u32,
    padded_n: u32,
    k_blocks: u32,
    low: u64 = 0,
    up: u64 = 0,
    rank: u32 = 0,
    h_scales: u64 = 0,
    z: u64 = 0,
    half: u32 = 0,
    hidden: u32 = 0,
    gate_first: bool = false,
    limit: f32 = 0,
    q: u64 = 0,
    kv: u64 = 0,
    qk_scales: u64 = 0,
    scales_bf16: bool = false,
    rope: u64 = 0,
    attn_dim: u32 = 0,
    rope_width: u32 = 0,
    eps: f32 = 0,
    partials: u64 = 0,
    splits: u32 = 0,
    split: u32 = 0,
    split_band: u32 = 0,
    k_first: u32 = 0,
    k_total: u32 = 0,
};

pub const Position = struct {
    row_tile: u32,
    column_tile: u32,
};

/// Returns the tile of C of work group `tile`. Work groups visit tiles in serpentine panels of
/// `panel` tile rows (or `panel` tile columns when `by_columns` holds), reversing sweep direction
/// on odd panels so adjacent panels reuse tiles of A and B in L2.
pub inline fn rasterPosition(
    panel: u32,
    by_columns: bool,
    tile: u32,
    tiles_m: u32,
    tiles_n: u32,
) Position {
    const pos = raster.serpentineTile(tile, tiles_m, tiles_n, panel, by_columns);
    return .{ .row_tile = pos.m, .column_tile = pos.n };
}

const head_dim = configurations.qkv_head_dim;
const inverse_head_dim: f32 = 1.0 / @as(f32, head_dim);

const bf16_mma: nvptx.matrix.MmaOptions = .{
    .shape = .m16n8k16,
    .accumulator = .f32,
    .element = .bf16,
};

pub fn Gemm(comptime tile: Tile, comptime epilogue: Epilogue) type {
    return struct {
        const glu = epilogue == .swiglu or epilogue == .geglu_tanh;
        const split_k = epilogue == .split;
        /// A GLU tile computes `glu_columns` columns of `h`. Each warp multiplies its 32 columns
        /// of `lo` and of `hi`, which the B stage holds as boxes of 32 rows: `lo`, `hi`, `lo`...
        const glu_columns = tile_n / 2;
        const glu_box = 32;
        const Ring = pipeline.Pipeline(tile.stages, .cta);
        const tile_m = tile.m;
        const tile_n = tile.n;
        const tile_k = tile.k;
        const stage_bytes = tile.stageBytes();
        const row_chunks = tile_k / 16;
        const warp_m = tile_m / tile.warps_m;
        const warp_n = tile_n / tile.warps_n;
        const m_tiles = warp_m / 16;
        const n_tiles = warp_n / 8;
        const k_steps = tile_k / 32;
        const a_bytes = tile_m * tile_k;
        const Accumulators = [m_tiles][n_tiles]mma.Accumulator;

        var ring: Ring addrspace(.shared) = undefined;

        comptime {
            std.debug.assert(row_chunks == 8);
            std.debug.assert(n_tiles % 4 == 0);
            if (glu or epilogue == .qk_rms_norm_rope) {
                std.debug.assert(!tile.producer_warp);
                std.debug.assert(n_tiles == 8);
            }
        }

        const kernel_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
            .required_work_group_size = .{ .x = tile.threads() },
        } };

        const Loader = struct {
            map_a: *const tma.TensorMap,
            map_b: *const tma.TensorMap,
            base: u32,
            tile_row: u32,
            tile_column: u32,
            half: u32,
            k_first: u32 = 0,

            fn load(loader: Loader, slot: Ring.Slot, block: u32) void {
                mbarrier.waitPhaseBounded(
                    ring.emptyBarrier(slot),
                    ~slot.phase,
                    null,
                    configurations.wait_limit_ns,
                );
                ring.producerExpect(slot, stage_bytes);
                const stage = loader.base + slot.index * stage_bytes;
                const first = if (split_k) loader.k_first else 0;
                const k: i32 = @intCast((first + block) * tile_k);
                const full = ring.fullBarrier(slot);
                tma.load(2, stage, loader.map_a, .{ k, @intCast(loader.tile_row) }, full, null);
                if (glu) {
                    inline for (0..tile_n / glu_box) |box| {
                        const hi = (box % 2) * loader.half;
                        const row: i32 = @intCast(hi + loader.tile_column + box / 2 * glu_box);
                        const target = stage + a_bytes + @as(u32, box) * glu_box * tile_k;
                        tma.load(2, target, loader.map_b, .{ k, row }, full, null);
                    }
                } else {
                    const column: i32 = @intCast(loader.tile_column);
                    tma.load(2, stage + a_bytes, loader.map_b, .{ k, column }, full, null);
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

        fn Consumer(comptime recipe: Recipe) type {
            return struct {
                const scaled_rows = recipe == .fp8_block128_f32 or recipe == .fp8_rowwise;
                const WeightFactor = if (glu) [2]f32 else f32;

                /// Work item `lane` holds rows `lane / 4` and `lane / 4 + 8` of each accumulator
                /// fragment (PTX ISA 9.7.16.5.10).
                inline fn fragmentRow(
                    warp_row: u32,
                    comptime i: u32,
                    comptime h: u32,
                    lane: u32,
                ) u32 {
                    return warp_row + i * 16 + lane / 4 + h * 8;
                }

                inline fn scaleRow(row0: u32, comptime pair: u32, lane: u32) u32 {
                    return row0 + (pair * 2 + (lane / 2) % 2) * 16 + lane / 4 + (lane % 2) * 8;
                }

                /// The scales of one K block: E8M0 words for the block-scaled MMA or FP32
                /// factors. For `fp8_block128_f32`, the four lanes of a quad share the same
                /// fragment rows (`lane / 4`), so lane `q = lane % 4` loads only A fragment
                /// `4 * g + q` (4x fewer global `scale_a` loads) and `multiply` broadcasts
                /// each row's pair across the quad via `shfl.sync.idx`.
                const a_scale_groups = (m_tiles + 3) / 4;
                const BlockScales = switch (recipe) {
                    .mxfp8, .fp8_block128_e8m0 => struct { a: [m_tiles / 2]u32, b: [n_tiles / 4]u32 },
                    .fp8_block128_f32 => struct { a: [a_scale_groups][2]f32, b: WeightFactor },
                    .fp8_rowwise => void,
                };

                /// With the thread selectors `i % 2` for fragment `i` of `A` and `j % 4` for
                /// fragment `j` of `B`, the block-scaled MMA takes the byte of row `r` of
                /// fragment `i` from work item `4 (r % 8) + 2 (i % 2) + r / 8` and the byte of
                /// column `n` of fragment `j` from work item `4 n + j % 4` (PTX ISA 9.7.16.3).
                inline fn blockScales(
                    p: Problem,
                    block: u32,
                    row0: u32,
                    tile_column0: u32,
                    lane: u32,
                ) BlockScales {
                    const last_column0 = (p.n -| 1) / 128 * 128 + 128 - warp_n;
                    const column0 = if (tile_n > 128 and !glu)
                        @min(tile_column0, last_column0)
                    else
                        tile_column0;
                    const k_blocks = if (split_k) p.k_total else p.k_blocks;
                    const span = (k_blocks + 3) / 4;
                    const weight_index = column0 / 128 * (4 * span) + block;
                    const hi_index = (p.half + column0) / 128 * (4 * span) + block;
                    switch (recipe) {
                        .mxfp8 => {
                            const words_a: [*]addrspace(.global) const u32 = @ptrFromInt(p.scale_a);
                            const words_b: [*]addrspace(.global) const u32 = @ptrFromInt(p.scale_b);
                            var scales: BlockScales = undefined;
                            inline for (&scales.a, 0..) |*word, pair| {
                                const row = scaleRow(row0, pair, lane);
                                word.* = words_a[fp8_swizzled.atomIndex(row, block * 4, k_blocks) / 4];
                            }
                            inline for (&scales.b, 0..) |*word, quad| {
                                const quad_column = if (glu)
                                    @as(u32, quad) * p.half + (lane % 4) * 8
                                else
                                    @as(u32, quad) * 32 + (lane % 4) * 8;
                                const column = column0 + quad_column + lane / 4;
                                word.* = words_b[fp8_swizzled.atomIndex(column, block * 4, k_blocks) / 4];
                            }
                            return scales;
                        },
                        .fp8_block128_e8m0 => {
                            const bytes_a: [*]addrspace(.global) const u8 = @ptrFromInt(p.scale_a);
                            const bytes_b: [*]addrspace(.global) const u8 = @ptrFromInt(p.scale_b);
                            var scales: BlockScales = undefined;
                            inline for (&scales.a, 0..) |*word, pair| {
                                const row = scaleRow(row0, pair, lane);
                                word.* = bytes_a[fp8_swizzled.atomIndex(row, block, span)];
                            }
                            scales.b = if (glu)
                                .{ bytes_b[weight_index], bytes_b[hi_index] }
                            else
                                @splat(bytes_b[weight_index]);
                            return scales;
                        },
                        .fp8_block128_f32 => {
                            const Factors = [*]addrspace(.global) const f32;
                            const factors_a: Factors = @ptrFromInt(p.scale_a);
                            const factors_b: Factors = @ptrFromInt(p.scale_b);
                            var scales: BlockScales = undefined;
                            const quad_lane = lane % 4;
                            inline for (&scales.a, 0..) |*pair, g| {
                                const i: u32 = @as(u32, g * 4) + quad_lane;
                                if (m_tiles % 4 == 0 or i < m_tiles) {
                                    inline for (pair, 0..) |*factor, h| {
                                        const row = row0 + i * 16 + lane / 4 + @as(u32, h) * 8;
                                        factor.* = factors_a[fp8_swizzled.atomIndex(row, block, span)];
                                    }
                                }
                            }
                            scales.b = if (glu)
                                .{ factors_b[weight_index], factors_b[hi_index] }
                            else
                                factors_b[weight_index];
                            return scales;
                        },
                        .fp8_rowwise => return {},
                    }
                }

                inline fn multiply(
                    stage: [*]addrspace(.shared) Chunk,
                    a_lane: u32,
                    b_lane: u32,
                    lane: u32,
                    scales: BlockScales,
                    sums: *Accumulators,
                ) void {
                    @setEvalBranchQuota(100_000);
                    const b_stage = stage + a_bytes / 16;
                    if (recipe == .fp8_block128_f32) {
                        // Single-row chain across all N fragments: preload B once for all K-steps,
                        // accumulate each A row into a 1-row partial (halving partial regs 64 -> 32
                        // and eliminating duplicate A `ldmatrix` reads), then promote once per
                        // 128-K block into FP32 `sums`.
                        var b: [k_steps][n_tiles]mma.B = undefined;
                        inline for (&b, 0..) |*b_step, s| {
                            inline for (0..n_tiles / 2) |j| {
                                const pair = nvptx.ldmatrix(.x4, false, &b_stage[
                                    (b_lane ^ (s * 2)) + j * 16 * row_chunks
                                ]);
                                b_step[j * 2] = .{ pair[0], pair[1] };
                                b_step[j * 2 + 1] = .{ pair[2], pair[3] };
                            }
                        }
                        const quad_base = lane & ~@as(u32, 3);
                        inline for (0..m_tiles) |i| {
                            var partial: [n_tiles]mma.Accumulator = @splat(zero);
                            inline for (b, 0..) |b_step, s| {
                                const a = nvptx.ldmatrix(.x4, false, &stage[
                                    (a_lane ^ (s * 2)) + i * 16 * row_chunks
                                ]);
                                inline for (0..n_tiles) |j| {
                                    // Plain `QMMA.16832.F32` (`kind::f8f6f4`) is throttled to 0.5x
                                    // FP32-accum throughput on consumer Blackwell (`sm_120`), while
                                    // `QMMA.SF.16832.F32`
                                    // (`kind::mxf8f6f4.block_scale.scale_vec::1X.ue8m0`, PTX ISA
                                    // 9.7.14.5.14) runs at full unthrottled rate with unit `ue8m0`
                                    // scale `0x7f7f_7f7f` (= 1.0).
                                    partial[j] = mma.mmaBlockScaled(
                                        .{
                                            .a_byte = 0,
                                            .a_thread = 0,
                                            .b_byte = 0,
                                            .b_thread = 0,
                                        },
                                        a,
                                        b_step[j],
                                        partial[j],
                                        unit_e8m0_scale,
                                        unit_e8m0_scale,
                                    );
                                }
                            }
                            const owner = quad_base | @as(u32, i % 4);
                            const sa0 = warp_ops.shuffleIdx(scales.a[i / 4][0], owner);
                            const sa1 = warp_ops.shuffleIdx(scales.a[i / 4][1], owner);
                            if (glu) {
                                const f0_lo = sa0 * scales.b[0];
                                const f1_lo = sa1 * scales.b[0];
                                const f0_hi = sa0 * scales.b[1];
                                const f1_hi = sa1 * scales.b[1];
                                const factor_lo: mma.Accumulator = .{ f0_lo, f0_lo, f1_lo, f1_lo };
                                const factor_hi: mma.Accumulator = .{ f0_hi, f0_hi, f1_hi, f1_hi };
                                inline for (0..n_tiles) |j| {
                                    const factor = if (j < n_tiles / 2) factor_lo else factor_hi;
                                    sums[i][j] = @mulAdd(mma.Accumulator, partial[j], factor, sums[i][j]);
                                }
                            } else {
                                const f0 = sa0 * scales.b;
                                const f1 = sa1 * scales.b;
                                const factor: mma.Accumulator = .{ f0, f0, f1, f1 };
                                inline for (0..n_tiles) |j| {
                                    sums[i][j] = @mulAdd(mma.Accumulator, partial[j], factor, sums[i][j]);
                                }
                            }
                        }
                    } else {
                        inline for (0..k_steps) |s| {
                            var a: [m_tiles]mma.A = undefined;
                            inline for (&a, 0..) |*fragment, i| {
                                fragment.* = nvptx.ldmatrix(.x4, false, &stage[
                                    (a_lane ^ (s * 2)) + i * 16 * row_chunks
                                ]);
                            }
                            var b: [n_tiles]mma.B = undefined;
                            inline for (0..n_tiles / 2) |j| {
                                const pair = nvptx.ldmatrix(.x4, false, &b_stage[
                                    (b_lane ^ (s * 2)) + j * 16 * row_chunks
                                ]);
                                b[j * 2] = .{ pair[0], pair[1] };
                                b[j * 2 + 1] = .{ pair[2], pair[3] };
                            }
                            inline for (0..m_tiles) |i| {
                                inline for (0..n_tiles) |j| {
                                    // Plain `QMMA.16832.F32` (`kind::f8f6f4`) is throttled to 0.5x
                                    // FP32-accum throughput on consumer Blackwell (`sm_120`,
                                    // GeForce RTX 5090), while `QMMA.SF.16832.F32`
                                    // (`kind::mxf8f6f4.block_scale.scale_vec::1X.ue8m0`, PTX ISA
                                    // 9.7.14.5.14; Blackwell `sm_120` microbenchmark analysis /
                                    // CUTLASS `SM120` block-scaled MMA) runs at full unthrottled
                                    // rate. Unit `ue8m0` scale `0x7f` (= 1.0) in all bytes
                                    // (`0x7f7f_7f7f`, selectors 0) preserves exact unscaled products
                                    // for outer FP32 scaling.
                                    sums[i][j] = switch (recipe) {
                                        .mxfp8, .fp8_block128_e8m0 => mma.mmaBlockScaled(
                                            .{
                                                .a_byte = if (recipe == .mxfp8) s else 0,
                                                .a_thread = i % 2,
                                                .b_byte = if (recipe == .mxfp8) s else 0,
                                                .b_thread = j % 4,
                                            },
                                            a[i],
                                            b[j],
                                            sums[i][j],
                                            scales.a[i / 2],
                                            scales.b[j / 4],
                                        ),
                                        .fp8_rowwise => mma.mmaBlockScaled(
                                            .{
                                                .a_byte = 0,
                                                .a_thread = 0,
                                                .b_byte = 0,
                                                .b_thread = 0,
                                            },
                                            a[i],
                                            b[j],
                                            sums[i][j],
                                            unit_e8m0_scale,
                                            unit_e8m0_scale,
                                        ),
                                        .fp8_block128_f32 => comptime unreachable,
                                    };
                                }
                            }
                        }
                    }
                }

                /// Adds `low[row] · up[column]` to the sums with BF16 MMAs. Each MMA takes the K
                /// values `2 (lane % 4)`, `+ 1`, `+ 8` and `+ 9` of its step from the rows
                /// `lane / 4` and `lane / 4 + 8` of `A` and from the column `lane / 4` of `B`
                /// (PTX ISA 9.7.16.5.8).
                inline fn addLowRank(
                    p: Problem,
                    row0: u32,
                    column0: u32,
                    lane: u32,
                    sums: *Accumulators,
                ) void {
                    const low: [*]addrspace(.global) const u32 = @ptrFromInt(p.low);
                    const up: [*]addrspace(.global) const u32 = @ptrFromInt(p.up);
                    const words: u64 = p.rank / 2;
                    var step: u32 = 0;
                    while (step < p.rank / 16) : (step += 1) {
                        const word = step * 8 + lane % 4;
                        var a: [m_tiles]mma.A = @splat(@splat(0));
                        inline for (&a, 0..) |*fragment, i| {
                            inline for (0..4) |r| {
                                const row = fragmentRow(row0, i, r % 2, lane);
                                if (row < p.m) fragment[r] = low[row * words + word + r / 2 * 4];
                            }
                        }
                        inline for (0..n_tiles) |j| {
                            const column = column0 + j * 8 + lane / 4;
                            var b: mma.B = @splat(0);
                            if (column < p.n) {
                                const first = column * words + word;
                                b = .{ up[first], up[first + 4] };
                            }
                            inline for (0..m_tiles) |i| {
                                sums[i][j] = nvptx.matrix.mmaSync(bf16_mma, a[i], b, sums[i][j]);
                            }
                        }
                    }
                }

                fn run(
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
                    const column0 = tile_column + if (glu) warp_column / 2 else warp_column;
                    var sums: Accumulators = @splat(@splat(zero));
                    var slot: Ring.Slot = .{};
                    const first = if (split_k) p.k_first else 0;
                    var scales = if (p.k_blocks > 0)
                        blockScales(p, first, row0, column0, lane)
                    else
                        undefined;
                    var block: u32 = 0;
                    while (block < p.k_blocks) : (block += 1) {
                        const next_block = first + @min(block + 1, p.k_blocks - 1);
                        const next_scales = blockScales(p, next_block, row0, column0, lane);
                        mbarrier.waitPhaseBounded(
                            ring.fullBarrier(slot),
                            slot.phase,
                            null,
                            configurations.wait_limit_ns,
                        );
                        const stage: [*]addrspace(.shared) Chunk =
                            @ptrFromInt(base + slot.index * stage_bytes);
                        multiply(stage, a_lane, b_lane, lane, scales, &sums);
                        nvptx.barWarpSync(.all);
                        if (lane == 0) ring.consumerRelease(slot);
                        if (!tile.producer_warp) {
                            if (loader) |l| {
                                if (block + tile.stages < p.k_blocks) {
                                    l.load(slot.advance(tile.stages), block + tile.stages);
                                }
                            }
                            nvptx.barWarpSync(.all);
                        }
                        slot = slot.next();
                        scales = next_scales;
                    }
                    if (epilogue == .low_rank) addLowRank(p, row0, column0, lane, &sums);
                    if (glu) {
                        storeGlu(p, base, row0, column0, warp, lane, &sums);
                    } else if (epilogue == .qk_rms_norm_rope) {
                        storeQkv(p, base, row0, column0, warp, lane, &sums);
                    } else if (split_k and p.partials != 0) {
                        storePartial(p, row0, column0, lane, &sums);
                    } else {
                        store(p, row0, column0, lane, &sums);
                    }
                }

                /// Writes the q, k and v columns of `Z` that start at `column0` to `Q` and `KV`
                /// with the order of `qk_rms_norm_rope.zig`: after `quad_store.transposeQuad`,
                /// each lane holds 8 contiguous columns of a head, sums its 8 squares from lowest
                /// column up, butterfly-reduces over the 4-lane quad, combines the warp's two
                /// 32-column groups, and exchanges the 64-column half-head sums with warp
                /// `warp ^ 1` through the first 2 KB of the ring buffer.
                inline fn storeQkv(
                    p: Problem,
                    base: u32,
                    row0: u32,
                    column0: u32,
                    warp: u32,
                    lane: u32,
                    sums: *const Accumulators,
                ) void {
                    const quad = lane % 4;
                    const lane_row = lane / 4;
                    const q_ptr: [*]addrspace(.global) Chunk = @ptrFromInt(p.q);
                    const kv_ptr: [*]addrspace(.global) Chunk = @ptrFromInt(p.kv);
                    const partials: [*]addrspace(.shared) f32 = @ptrFromInt(base);
                    const plane = column0 / p.attn_dim;
                    const attn_chunks: u64 = p.attn_dim / 8;
                    const z_row_chunks: u64 = 3 * attn_chunks;
                    const kv_row_chunks: u64 = 2 * attn_chunks;
                    const col_in_plane_base = column0 - plane * p.attn_dim + quad * 8;
                    const col_z_base = column0 + quad * 8;

                    if (plane == 2) {
                        inline for (0..m_tiles) |i| {
                            inline for (0..2) |h| {
                                var v_chunks: [2]Chunk = undefined;
                                inline for (0..2) |grp| {
                                    var words: [4]u32 = undefined;
                                    inline for (&words, grp * 4..) |*word, j| {
                                        word.* = bf16.pack(sums[i][j][h * 2], sums[i][j][h * 2 + 1]);
                                    }
                                    v_chunks[grp] = quad_store.transposeQuad(words, quad);
                                }
                                const row = fragmentRow(row0, i, h, lane);
                                if (row < p.m) {
                                    const row64: u64 = row;
                                    if (p.z != 0) {
                                        const z_ptr: [*]addrspace(.global) Chunk = @ptrFromInt(p.z);
                                        const z_base = row64 * z_row_chunks + col_z_base / 8;
                                        quad_store.storeChunkCs(z_ptr, z_base, v_chunks[0]);
                                        quad_store.storeChunkCs(z_ptr, z_base + 4, v_chunks[1]);
                                    }
                                    const kv_base = row64 * kv_row_chunks + attn_chunks +
                                        col_in_plane_base / 8;
                                    quad_store.storeChunkCs(kv_ptr, kv_base, v_chunks[0]);
                                    quad_store.storeChunkCs(kv_ptr, kv_base + 4, v_chunks[1]);
                                }
                            }
                        }
                        return;
                    }

                    var chunks: [m_tiles][2][2]Chunk = undefined;
                    var halves: [m_tiles][2]f32 = undefined;
                    inline for (0..m_tiles) |i| {
                        inline for (0..2) |h| {
                            inline for (0..2) |grp| {
                                var words: [4]u32 = undefined;
                                inline for (&words, grp * 4..) |*word, j| {
                                    word.* = bf16.pack(sums[i][j][h * 2], sums[i][j][h * 2 + 1]);
                                }
                                chunks[i][h][grp] = quad_store.transposeQuad(words, quad);
                            }
                            const row = fragmentRow(row0, i, h, lane);
                            if (row < p.m and p.z != 0) {
                                const z_ptr: [*]addrspace(.global) Chunk = @ptrFromInt(p.z);
                                const z_base = @as(u64, row) * z_row_chunks + col_z_base / 8;
                                quad_store.storeChunkCs(z_ptr, z_base, chunks[i][h][0]);
                                quad_store.storeChunkCs(z_ptr, z_base + 4, chunks[i][h][1]);
                            }
                            const sq0 = qk_rope.sumOfSquares(4, bf16.unpackChunk(chunks[i][h][0]));
                            const sq1 = qk_rope.sumOfSquares(4, bf16.unpackChunk(chunks[i][h][1]));
                            halves[i][h] = math.addF32(.nearest_even, .{}, sq0, sq1);
                        }
                    }
                    nvptx.barrierSyncAligned(.work_group, null);
                    if (quad == 0) {
                        inline for (0..m_tiles) |i| {
                            inline for (0..2) |h| {
                                const slot = i * 16 + h * 8 + lane_row;
                                partials[warp * warp_m + slot] = halves[i][h];
                            }
                        }
                    }
                    nvptx.barrierSyncAligned(.work_group, null);

                    const head = (column0 % p.attn_dim) / head_dim;
                    const scale = if (p.scales_bf16) blk: {
                        const scale_halves: [*]addrspace(.global) const u16 =
                            @ptrFromInt(p.qk_scales);
                        break :blk bf16.toF32(scale_halves[head]);
                    } else blk: {
                        const scale_floats: [*]addrspace(.global) const f32 =
                            @ptrFromInt(p.qk_scales);
                        break :blk scale_floats[head];
                    };
                    const pair_base = warp & ~@as(u32, 1);
                    const rope_v2: [*]addrspace(.global) const @Vector(2, f32) = @ptrFromInt(p.rope);
                    const rope_vec4 = (p.rope_width % 4 == 0) and (p.rope % 16 == 0);

                    inline for (0..m_tiles) |i| {
                        inline for (0..2) |h| {
                            const row = fragmentRow(row0, i, h, lane);
                            if (row < p.m) {
                                const row64: u64 = row;
                                const slot = i * 16 + h * 8 + lane_row;
                                const total_sq = math.addF32(
                                    .nearest_even,
                                    .{},
                                    partials[pair_base * warp_m + slot],
                                    partials[(pair_base + 1) * warp_m + slot],
                                );
                                const mean = math.mulF32(.nearest_even, .{}, total_sq, inverse_head_dim);
                                const root = math.rsqrtApproxF32(
                                    true,
                                    math.addF32(.nearest_even, .{}, mean, p.eps),
                                );
                                const coeff = bf16.round(math.mulF32(.nearest_even, .{}, scale, root));
                                inline for (0..2) |grp| {
                                    const col_plane = col_in_plane_base + @as(u32, grp) * 32;
                                    const x = bf16.unpackChunk(chunks[i][h][grp]);
                                    var y: [8]f32 = undefined;
                                    inline for (&y, x) |*dst, input| {
                                        dst.* = bf16.round(math.mulF32(.nearest_even, .{}, input, coeff));
                                    }
                                    const first = col_plane % head_dim;
                                    if (rope_vec4 and first + 8 <= p.rope_width) {
                                        const rope_v4: [*]addrspace(.global) const F32x4 =
                                            @ptrFromInt(p.rope);
                                        const rbase = (row64 * p.rope_width + first) / 4;
                                        const r0 = rope_v4[rbase];
                                        const r1 = rope_v4[rbase + 1];
                                        const p0 = qk_rope.applyRopePair(y[0], y[1], r0[0], r0[1]);
                                        const p1 = qk_rope.applyRopePair(y[2], y[3], r0[2], r0[3]);
                                        const p2 = qk_rope.applyRopePair(y[4], y[5], r1[0], r1[1]);
                                        const p3 = qk_rope.applyRopePair(y[6], y[7], r1[2], r1[3]);
                                        y = .{ p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1] };
                                    } else {
                                        inline for (0..4) |pair_idx| {
                                            if (first + @as(u32, 2 * pair_idx + 1) < p.rope_width) {
                                                const turn = rope_v2[
                                                    (row64 * p.rope_width + first) / 2 + @as(u64, pair_idx)
                                                ];
                                                const rotated = qk_rope.applyRopePair(
                                                    y[2 * pair_idx],
                                                    y[2 * pair_idx + 1],
                                                    turn[0],
                                                    turn[1],
                                                );
                                                y[2 * pair_idx] = rotated[0];
                                                y[2 * pair_idx + 1] = rotated[1];
                                            }
                                        }
                                    }
                                    const out_chunk = bf16.packChunk(y);
                                    if (plane == 0) {
                                        quad_store.storeChunkCs(
                                            q_ptr,
                                            row64 * attn_chunks + col_plane / 8,
                                            out_chunk,
                                        );
                                    } else {
                                        quad_store.storeChunkCs(
                                            kv_ptr,
                                            row64 * kv_row_chunks + col_plane / 8,
                                            out_chunk,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }

                const GluFactors = if (recipe == .fp8_rowwise) struct {
                    rows: [m_tiles * 2]@Vector(2, f32),
                    columns: [n_tiles]@Vector(2, f32),
                } else void;

                /// Loads the row scales of the fragment rows and the column scales of the `lo`
                /// and `hi` columns that work item `lane` holds.
                inline fn gluFactors(p: Problem, row0: u32, column0: u32, lane: u32) GluFactors {
                    if (recipe != .fp8_rowwise) return {};
                    const row_scales: [*]addrspace(.global) const f32 = @ptrFromInt(p.scale_a);
                    const column_scales: [*]addrspace(.global) const f32 = @ptrFromInt(p.scale_b);
                    var factors: GluFactors = undefined;
                    inline for (&factors.rows, 0..) |*factor, r| {
                        const row = fragmentRow(row0, r / 2, r % 2, lane);
                        factor.* = @splat(if (row < p.m) row_scales[row] else 1);
                    }
                    inline for (&factors.columns, 0..) |*factor, j| {
                        const hi = j / (n_tiles / 2) * p.half;
                        const column = hi + column0 + (j % (n_tiles / 2)) * 8 + (lane % 4) * 2;
                        factor.* = .{ column_scales[column], column_scales[column + 1] };
                    }
                    return factors;
                }

                /// Returns the packed BF16 `h` chunk (8 contiguous columns
                /// `column0 + (lane % 4) * 8 .. +7`) of fragment row `r`: the GLU products of the
                /// BF16 `lo` and `hi` columns, which the epilogue also writes to `Z` when `p.z` is
                /// set. The rowwise values of `Z` are `(acc · row scale) · column scale`, as in
                /// `store`.
                inline fn gluRow(
                    p: Problem,
                    comptime r: u32,
                    row0: u32,
                    column0: u32,
                    lane: u32,
                    sums: *const Accumulators,
                    factors: GluFactors,
                ) Chunk {
                    const quad = lane % 4;
                    const i = r / 2;
                    const h = r % 2;
                    const row = fragmentRow(row0, i, h, lane);
                    const block_values = n_tiles / 2;
                    var lo_pairs: [block_values]u32 = undefined;
                    var hi_pairs: [block_values]u32 = undefined;
                    inline for (0..block_values) |j| {
                        if (recipe == .fp8_rowwise) {
                            const lo_sum = sums[i][j];
                            const hi_sum = sums[i][j + block_values];
                            var x: @Vector(2, f32) = .{ lo_sum[h * 2], lo_sum[h * 2 + 1] };
                            var y: @Vector(2, f32) = .{ hi_sum[h * 2], hi_sum[h * 2 + 1] };
                            x = x * factors.rows[r] * factors.columns[j];
                            y = y * factors.rows[r] * factors.columns[j + block_values];
                            lo_pairs[j] = bf16.pack(x[0], x[1]);
                            hi_pairs[j] = bf16.pack(y[0], y[1]);
                        } else {
                            lo_pairs[j] = bf16.pack(sums[i][j][h * 2], sums[i][j][h * 2 + 1]);
                            hi_pairs[j] = bf16.pack(
                                sums[i][j + block_values][h * 2],
                                sums[i][j + block_values][h * 2 + 1],
                            );
                        }
                    }
                    const lo_chunk = quad_store.transposeQuad(lo_pairs, quad);
                    const hi_chunk = quad_store.transposeQuad(hi_pairs, quad);
                    const column = column0 + quad * 8;
                    if (p.z != 0 and row < p.m) {
                        if (p.z % 16 == 0 and p.hidden % 8 == 0) {
                            if (column < p.hidden) {
                                const z_chunks: [*]addrspace(.global) Chunk = @ptrFromInt(p.z);
                                const hidden_chunks: u64 = p.hidden / 8;
                                const base_idx = @as(u64, row) * 2 * hidden_chunks + column / 8;
                                quad_store.storeChunkCs(z_chunks, base_idx, lo_chunk);
                                quad_store.storeChunkCs(z_chunks, base_idx + hidden_chunks, hi_chunk);
                            }
                        } else {
                            const z: [*]addrspace(.global) u32 = @ptrFromInt(p.z);
                            inline for (0..4) |w| {
                                const col = column + @as(u32, w) * 2;
                                if (col < p.hidden) {
                                    const index = (@as(u64, row) * 2 * p.hidden + col) / 2;
                                    z[index] = lo_chunk[w];
                                    z[index + p.hidden / 2] = hi_chunk[w];
                                }
                            }
                        }
                    }
                    const lo_vals = bf16.unpackChunk(lo_chunk);
                    const hi_vals = bf16.unpackChunk(hi_chunk);
                    var values: [8]f32 = undefined;
                    inline for (&values, lo_vals, hi_vals, 0..) |*dst, lo_v, hi_v, e| {
                        const up = if (p.gate_first) hi_v else lo_v;
                        const gate = if (p.gate_first) lo_v else hi_v;
                        const product = switch (epilogue) {
                            .swiglu => glu_math.swiglu(up, gate, p.limit),
                            .geglu_tanh => glu_math.gegluTanh(up, gate),
                            else => comptime unreachable,
                        };
                        const inside = row < p.m and column + @as(u32, e) < p.hidden;
                        dst.* = if (inside) product else 0;
                    }
                    return bf16.packChunk(values);
                }

                inline fn storeCodes(
                    p: Problem,
                    row: u32,
                    column0: u32,
                    quad: u32,
                    chunk: Chunk,
                    factor: f32,
                ) void {
                    if (row < p.m) {
                        const column = column0 + quad * 8;
                        const codes = fp8_swizzled.scaledCodes8(bf16.unpackChunk(chunk), factor);
                        quad_store.storeCodesCsAddr(p.out + @as(u64, row) * p.half + column, codes);
                    }
                }

                /// Writes the pack of the 32 columns of `h` that start at `column0`, or the BF16
                /// `h` for the rowwise recipe, whose row scales need whole rows of `h`. After
                /// `quad_store.transposeQuad`, the four work items of a row hold the 32 values of
                /// an MXFP8 scale block (8 contiguous columns each). A block128 block spans the
                /// four warps of a warp row, which exchange their BF16 `u16` amaxes through the
                /// first 1 KB of the ring buffer while keeping packed BF16 chunks in registers. A
                /// block128 scale of a row from `m` to the end of the tile, or of a block after
                /// the last one up to the end of its scale atom, is 0, as in the padding of
                /// `glu_quantize.zig`.
                inline fn storeGlu(
                    p: Problem,
                    base: u32,
                    row0: u32,
                    column0: u32,
                    warp: u32,
                    lane: u32,
                    sums: *const Accumulators,
                ) void {
                    const quad = lane % 4;
                    const factors = gluFactors(p, row0, column0, lane);
                    switch (recipe) {
                        .mxfp8 => inline for (0..m_tiles * 2) |r| {
                            const scales: [*]addrspace(.global) u8 = @ptrFromInt(p.h_scales);
                            const row = fragmentRow(row0, r / 2, r % 2, lane);
                            const chunk = gluRow(p, r, row0, column0, lane, sums, factors);
                            const amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(chunk), 4);
                            const scaling: fp8_swizzled.Scaling(.e8m0) = .init(amax);
                            storeCodes(p, row, column0, quad, chunk, scaling.factor);
                            if (quad == 0) {
                                scales[fp8_swizzled.atomIndex(row, column0 / 32, p.half / 128)] =
                                    scaling.scale;
                            }
                        },
                        .fp8_rowwise => {
                            const h_aligned = p.out % 16 == 0 and p.hidden % 8 == 0;
                            inline for (0..m_tiles * 2) |r| {
                                const row = fragmentRow(row0, r / 2, r % 2, lane);
                                const chunk = gluRow(p, r, row0, column0, lane, sums, factors);
                                if (row < p.m) {
                                    const column = column0 + quad * 8;
                                    if (h_aligned) {
                                        if (column < p.hidden) {
                                            const h_chunks: [*]addrspace(.global) Chunk =
                                                @ptrFromInt(p.out);
                                            quad_store.storeChunkCs(
                                                h_chunks,
                                                (@as(u64, row) * p.hidden + column) / 8,
                                                chunk,
                                            );
                                        }
                                    } else {
                                        const h: [*]addrspace(.global) u32 = @ptrFromInt(p.out);
                                        inline for (0..4) |w| {
                                            const col = column + @as(u32, w) * 2;
                                            if (col < p.hidden) {
                                                h[(@as(u64, row) * p.hidden + col) / 2] = chunk[w];
                                            }
                                        }
                                    }
                                }
                            }
                        },
                        .fp8_block128_e8m0, .fp8_block128_f32 => {
                            const format: fp8.ScaleFormat =
                                if (recipe == .fp8_block128_e8m0) .e8m0 else .f32;
                            const Scale = fp8.Scale(format);
                            const scales: [*]addrspace(.global) Scale = @ptrFromInt(p.h_scales);
                            const partials: [*]addrspace(.shared) u16 = @ptrFromInt(base);
                            var rows: [m_tiles * 2]Chunk = undefined;
                            var amaxes: [m_tiles * 2]u16 = undefined;
                            inline for (&rows, &amaxes, 0..) |*chunk, *amax_bits, r| {
                                chunk.* = gluRow(p, r, row0, column0, lane, sums, factors);
                                const amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(chunk.*), 4);
                                amax_bits.* = @truncate(@as(u32, @bitCast(amax)) >> 16);
                            }
                            nvptx.barrierSyncAligned(.work_group, null);
                            if (quad == 0) {
                                inline for (amaxes, 0..) |amax_bits, r| {
                                    partials[warp * warp_m + r * 8 + lane / 4] = amax_bits;
                                }
                            }
                            nvptx.barrierSyncAligned(.work_group, null);
                            const first_warp = warp / tile.warps_n * tile.warps_n;
                            const block = column0 / 128;
                            const atoms_per_row = (p.half + 511) / 512;
                            const padding_block = block + warp % tile.warps_n;
                            const pads = block + 1 == p.half / 128 and
                                padding_block < 4 * atoms_per_row;
                            inline for (rows, 0..) |chunk, r| {
                                const row = fragmentRow(row0, r / 2, r % 2, lane);
                                const slot = r * 8 + lane / 4;
                                var amax = bf16.toF32(partials[first_warp * warp_m + slot]);
                                inline for (1..tile.warps_n) |w| {
                                    const partial = bf16.toF32(
                                        partials[(first_warp + w) * warp_m + slot],
                                    );
                                    amax = fp8.maxNan(amax, partial);
                                }
                                const scaling: fp8_swizzled.Scaling(format) = .init(amax);
                                storeCodes(p, row, column0, quad, chunk, scaling.factor);
                                if (quad == 0) {
                                    if (warp == first_warp) {
                                        const scale = if (row < p.m) scaling.scale else 0;
                                        scales[fp8_swizzled.atomIndex(row, block, atoms_per_row)] =
                                            scale;
                                    } else if (pads) {
                                        scales[
                                            fp8_swizzled.atomIndex(row, padding_block, atoms_per_row)
                                        ] = 0;
                                    }
                                }
                            }
                        },
                    }
                }

                /// Writes the FP32 sums of split `p.split` to slot `2 c` of the partials
                /// `[c][2][128][128]` of `gemm_decode_reduce.zig`, with `c = column / 128 * splits +
                /// split`, so that the reduce kernel adds the splits of a tile in order.
                inline fn storePartial(
                    p: Problem,
                    row0: u32,
                    column0: u32,
                    lane: u32,
                    sums: *const Accumulators,
                ) void {
                    const partials: [*]addrspace(.global) @Vector(2, f32) = @ptrFromInt(p.partials);
                    const band_row0 = p.split_band * tile_m;
                    inline for (0..m_tiles) |i| {
                        inline for (0..2) |h| {
                            const row = fragmentRow(row0, i, h, lane);
                            if (row < p.m) {
                                inline for (0..n_tiles) |j| {
                                    const column = column0 + j * 8 + (lane % 4) * 2;
                                    if (column < p.n) {
                                        const sum = sums[i][j];
                                        const c: u64 = column / 128 * p.splits + p.split;
                                        const offset = (2 * c * 128 + row - band_row0) * 128;
                                        partials[(offset + column % 128) / 2] =
                                            .{ sum[h * 2], sum[h * 2 + 1] };
                                    }
                                }
                            }
                        }
                    }
                }

                /// The epilogue adds the FP32 terms in the order `acc + residual + bias`, rounds
                /// each pair to BF16, transposes across the 4-lane quad so each lane holds 8
                /// contiguous columns, and emits coalesced 16-byte `.cs` stores when `n` and `out`
                /// are 16-byte aligned (falling back to 4-byte stores for unaligned tails).
                inline fn store(
                    p: Problem,
                    row0: u32,
                    column0: u32,
                    lane: u32,
                    sums: *const Accumulators,
                ) void {
                    const quad = lane % 4;
                    const out_aligned = p.out % 16 == 0;
                    const aligned_chunks = out_aligned and p.n % 8 == 0;
                    var row_factors: [m_tiles][2]f32 = @splat(.{ 1, 1 });
                    var column_factors: [n_tiles]@Vector(2, f32) = @splat(@splat(1));
                    var bias_terms: [n_tiles]@Vector(2, f32) = @splat(@splat(0));
                    inline for (0..n_tiles) |j| {
                        const column = column0 + j * 8 + quad * 2;
                        if (column < p.n) {
                            if (recipe == .fp8_rowwise) {
                                const column_scales: [*]addrspace(.global) const f32 =
                                    @ptrFromInt(p.scale_b);
                                column_factors[j] = .{
                                    column_scales[column],
                                    column_scales[column + 1],
                                };
                            }
                            if (p.bias != 0) {
                                const bias: [*]addrspace(.global) const u32 = @ptrFromInt(p.bias);
                                bias_terms[j] = quad_store.biasPair(bias, column);
                            }
                        }
                    }
                    if (recipe == .fp8_rowwise) {
                        const row_scales: [*]addrspace(.global) const f32 = @ptrFromInt(p.scale_a);
                        inline for (0..m_tiles) |i| {
                            inline for (0..2) |h| {
                                const row = fragmentRow(row0, i, h, lane);
                                if (row < p.m) row_factors[i][h] = row_scales[row];
                            }
                        }
                    }
                    inline for (0..m_tiles) |i| {
                        inline for (0..2) |h| {
                            const row = fragmentRow(row0, i, h, lane);
                            const row64: u64 = row;
                            const row_factor: @Vector(2, f32) = @splat(row_factors[i][h]);
                            inline for (0..n_tiles / 4) |g| {
                                var words: [4]u32 = @splat(0);
                                inline for (0..4) |k| {
                                    const j = g * 4 + k;
                                    const column = column0 + j * 8 + quad * 2;
                                    if (row < p.m and column < p.n) {
                                        const sum = sums[i][j];
                                        var x: @Vector(2, f32) = .{ sum[h * 2], sum[h * 2 + 1] };
                                        if (recipe == .fp8_rowwise) {
                                            x = x * row_factor * column_factors[j];
                                        }
                                        if (p.residual != 0) {
                                            const residual: [*]addrspace(.global) const u32 =
                                                @ptrFromInt(p.residual);
                                            const index = (row64 * p.n + column) / 2;
                                            x += bf16.unpack(residual[index]);
                                        }
                                        if (p.bias != 0) x += bias_terms[j];
                                        words[k] = bf16.pack(x[0], x[1]);
                                    }
                                }
                                const chunk = quad_store.transposeQuad(words, quad);
                                if (row < p.m) {
                                    const out_column = column0 + (@as(u32, g * 4) + quad) * 8;
                                    if (aligned_chunks) {
                                        if (out_column < p.n) {
                                            const out_chunks: [*]addrspace(.global) Chunk =
                                                @ptrFromInt(p.out);
                                            quad_store.storeChunkCs(
                                                out_chunks,
                                                (row64 * p.n + out_column) / 8,
                                                chunk,
                                            );
                                        }
                                    } else if (out_aligned and out_column + 8 <= p.n and
                                        (row64 * p.n + out_column) % 8 == 0)
                                    {
                                        const out_chunks: [*]addrspace(.global) Chunk =
                                            @ptrFromInt(p.out);
                                        quad_store.storeChunkCs(
                                            out_chunks,
                                            (row64 * p.n + out_column) / 8,
                                            chunk,
                                        );
                                    } else {
                                        const out: [*]addrspace(.global) u32 = @ptrFromInt(p.out);
                                        inline for (0..4) |w| {
                                            const col = out_column + @as(u32, w) * 2;
                                            if (col < p.n) {
                                                out[(row64 * p.n + col) / 2] = chunk[w];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            };
        }

        pub fn Kernel(comptime recipe: Recipe) type {
            return struct {
                inline fn tilePosition(
                    m: u32,
                    col_extent: u32,
                    panel: u32,
                    by_columns: u32,
                ) Position {
                    const col_step: u32 = if (glu) glu_columns else tile_n;
                    const tiles_m = (m + tile_m - 1) / tile_m;
                    const tiles_n = (col_extent + col_step - 1) / col_step;
                    return rasterPosition(panel, by_columns != 0, @workGroupId(0), tiles_m, tiles_n);
                }

                pub fn kernel(
                    map_a: tma.TensorMap,
                    map_b: tma.TensorMap,
                    out: u64,
                    bias: u64,
                    residual: u64,
                    scale_a: u64,
                    scale_b: u64,
                    m: u32,
                    n: u32,
                    padded_n: u32,
                    k: u32,
                    panel: u32,
                    by_columns: u32,
                ) callconv(kernel_convention) void {
                    run(&map_a, &map_b, .{
                        .out = out,
                        .bias = bias,
                        .residual = residual,
                        .scale_a = scale_a,
                        .scale_b = scale_b,
                        .m = m,
                        .n = n,
                        .padded_n = padded_n,
                        .k_blocks = (k + tile_k - 1) / tile_k,
                    }, tilePosition(m, n, panel, by_columns));
                }

                /// Work groups `[0, split_band * tiles_n)` compute whole row bands with serpentine
                /// panel rasterization; work groups `[split_band * tiles_n, ...)` compute the last
                /// row band over the K blocks of split `s` and write FP32 partials.
                pub fn kernelSplit(
                    map_a: tma.TensorMap,
                    map_b: tma.TensorMap,
                    out: u64,
                    bias: u64,
                    residual: u64,
                    scale_a: u64,
                    scale_b: u64,
                    m: u32,
                    n: u32,
                    padded_n: u32,
                    k: u32,
                    partials: u64,
                    splits: u32,
                    panel: u32,
                    by_columns: u32,
                ) callconv(kernel_convention) void {
                    const k_total = (k + tile_k - 1) / tile_k;
                    const split_band = (m + tile_m - 1) / tile_m - 1;
                    const tiles_n = (n + tile_n - 1) / tile_n;
                    const dp_ctas = split_band * tiles_n;
                    const cta_id = @workGroupId(0);
                    const partial = cta_id >= dp_ctas;
                    const tail_idx = cta_id -| dp_ctas;
                    const split = if (partial) tail_idx / tiles_n else 0;
                    const pos: Position = if (partial)
                        .{ .row_tile = split_band, .column_tile = tail_idx % tiles_n }
                    else
                        rasterPosition(panel, by_columns != 0, cta_id, split_band, tiles_n);
                    const k_first = if (partial) split * k_total / splits else 0;
                    const k_end = if (partial) (split + 1) * k_total / splits else k_total;
                    run(&map_a, &map_b, .{
                        .out = out,
                        .bias = bias,
                        .residual = residual,
                        .scale_a = scale_a,
                        .scale_b = scale_b,
                        .m = m,
                        .n = n,
                        .padded_n = padded_n,
                        .k_blocks = k_end - k_first,
                        .partials = if (partial) partials else 0,
                        .splits = splits,
                        .split = split,
                        .split_band = split_band,
                        .k_first = k_first,
                        .k_total = k_total,
                    }, pos);
                }

                pub fn kernelLowRank(
                    map_a: tma.TensorMap,
                    map_b: tma.TensorMap,
                    out: u64,
                    bias: u64,
                    residual: u64,
                    scale_a: u64,
                    scale_b: u64,
                    m: u32,
                    n: u32,
                    padded_n: u32,
                    k: u32,
                    low: u64,
                    up: u64,
                    rank: u32,
                    panel: u32,
                    by_columns: u32,
                ) callconv(kernel_convention) void {
                    run(&map_a, &map_b, .{
                        .out = out,
                        .bias = bias,
                        .residual = residual,
                        .scale_a = scale_a,
                        .scale_b = scale_b,
                        .m = m,
                        .n = n,
                        .padded_n = padded_n,
                        .k_blocks = (k + tile_k - 1) / tile_k,
                        .low = low,
                        .up = up,
                        .rank = rank,
                    }, tilePosition(m, n, panel, by_columns));
                }

                pub fn kernelGlu(
                    map_a: tma.TensorMap,
                    map_b: tma.TensorMap,
                    codes: u64,
                    h_scales: u64,
                    z: u64,
                    scale_a: u64,
                    scale_b: u64,
                    m: u32,
                    half: u32,
                    hidden: u32,
                    k: u32,
                    gate_first: u32,
                    limit: f32,
                    panel: u32,
                    by_columns: u32,
                ) callconv(kernel_convention) void {
                    run(&map_a, &map_b, .{
                        .out = codes,
                        .bias = 0,
                        .residual = 0,
                        .scale_a = scale_a,
                        .scale_b = scale_b,
                        .m = m,
                        .n = 2 * half,
                        .padded_n = 2 * half,
                        .k_blocks = (k + tile_k - 1) / tile_k,
                        .h_scales = h_scales,
                        .z = z,
                        .half = half,
                        .hidden = hidden,
                        .gate_first = gate_first != 0,
                        .limit = limit,
                    }, tilePosition(m, half, panel, by_columns));
                }

                pub fn kernelQkv(
                    map_a: tma.TensorMap,
                    map_b: tma.TensorMap,
                    q: u64,
                    kv: u64,
                    z: u64,
                    scale_a: u64,
                    scale_b: u64,
                    qk_scales: u64,
                    rope: u64,
                    scales_bf16: u32,
                    m: u32,
                    attn_dim: u32,
                    k: u32,
                    rope_width: u32,
                    eps: f32,
                    panel: u32,
                    by_columns: u32,
                ) callconv(kernel_convention) void {
                    run(&map_a, &map_b, .{
                        .out = 0,
                        .bias = 0,
                        .residual = 0,
                        .scale_a = scale_a,
                        .scale_b = scale_b,
                        .m = m,
                        .n = 3 * attn_dim,
                        .padded_n = 3 * attn_dim,
                        .k_blocks = (k + tile_k - 1) / tile_k,
                        .z = z,
                        .q = q,
                        .kv = kv,
                        .qk_scales = qk_scales,
                        .scales_bf16 = scales_bf16 != 0,
                        .rope = rope,
                        .attn_dim = attn_dim,
                        .rope_width = rope_width,
                        .eps = eps,
                    }, tilePosition(m, 3 * attn_dim, panel, by_columns));
                }

                inline fn run(
                    map_a: *const tma.TensorMap,
                    map_b: *const tma.TensorMap,
                    p: Problem,
                    pos: Position,
                ) void {
                    const thread = @workItemId(0);
                    const warp = thread / 32;
                    const lane = thread % 32;
                    const base = std.mem.alignForward(
                        u32,
                        tma.sharedAddress(&storage),
                        configurations.swizzle_alignment,
                    );
                    if (thread == 0) {
                        tma.prefetch(map_a);
                        tma.prefetch(map_b);
                        ring.init(1, configurations.consumer_warps);
                    }
                    nvptx.barrierSyncAligned(.work_group, null);
                    const tile_row = pos.row_tile * tile_m;
                    const tile_column = pos.column_tile * if (glu) glu_columns else tile_n;
                    const loader: Loader = .{
                        .map_a = map_a,
                        .map_b = map_b,
                        .base = base,
                        .tile_row = tile_row,
                        .tile_column = tile_column,
                        .half = p.half,
                        .k_first = p.k_first,
                    };
                    if (tile.producer_warp and warp == configurations.consumer_warps) {
                        if (lane == 0) produce(loader, 0, p.k_blocks);
                        return;
                    }
                    if (!tile.producer_warp and thread == 0) {
                        produce(loader, 0, @min(p.k_blocks, tile.stages));
                    }
                    const refills = !tile.producer_warp and thread == 0;
                    const refill_loader: ?Loader = if (refills) loader else null;
                    const consumer = Consumer(recipe);
                    consumer.run(p, refill_loader, base, tile_row, tile_column, warp, lane);
                }
            };
        }
    };
}
