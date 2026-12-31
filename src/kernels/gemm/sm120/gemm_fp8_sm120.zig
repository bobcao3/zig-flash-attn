//! The product `A Bᵀ` of two FP8 packs on compute capability 12.x. One producer warp copies
//! 128-deep K stages of `A` and `B` by TMA into a ring of shared buffers. Eight consumer warps read
//! fragments with `ldmatrix`, multiply with `mma.sync.m16n8k32` and store BF16 results.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const hw_async = @import("hw_async");
const mma = @import("hw_mma_sm120");
const configurations = configs.gemm_fp8_sm120;
const raster = configs.tile_order;
const tma = hw_async.tma_nd;
const pipeline = hw_async.pipeline;
const mbarrier = hw_async.mbarrier;
const bf16 = hw_base.bf16;
const fp8 = @import("hw_fp8");
const fp8_swizzled = fp8.swizzled;
const warp_ops = hw_base.warp;
const glu_math = @import("glu");
const quad_transpose = @import("quad_transpose");
const qkv_store = @import("qkv_store");

const Recipe = configurations.Recipe;
const Tile = configurations.Tile;
const Epilogue = configurations.Epilogue;
const Chunk = bf16.Chunk;
const zero: mma.Accumulator = @splat(0);

extern var storage: [0]u8 align(16) addrspace(.shared);

const Problem = struct {
    out: u64,
    bias: u64,
    residual: u64,
    scale_a: u64,
    scale_b: u64,
    scale_b_hi: u64 = 0,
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
        /// of `lo` and of `hi`, which the B stage holds as two contiguous 128-row halves:
        /// `lo[0..128]` followed by `hi[0..128]`.
        const glu_columns = tile_n / 2;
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
                std.debug.assert(n_tiles == 8);
            }
            if (glu) {
                std.debug.assert(glu_columns == configurations.dense_glu_box_rows);
            }
            if (tile.producer_registers != 0 or tile.consumer_registers != 0) {
                std.debug.assert(tile.producer_warp and tile.producerWarpCount() == 4);
                const total = (configurations.consumer_warps * tile.consumer_registers +
                    tile.producerWarpCount() * tile.producer_registers) * 32;
                std.debug.assert(total <= 65_536);
            }
        }

        const Loader = struct {
            map_a: *const tma.TensorMap,
            map_b: *const tma.TensorMap,
            map_b_hi: *const tma.TensorMap,
            base: u32,
            tile_row: u32,
            tile_column: u32,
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
                const column: i32 = @intCast(loader.tile_column);
                if (glu) {
                    tma.load(2, stage + a_bytes, loader.map_b, .{ k, column }, full, null);
                    tma.load(
                        2,
                        stage + a_bytes + glu_columns * tile_k,
                        loader.map_b_hi,
                        .{ k, column },
                        full,
                        null,
                    );
                } else {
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

                /// For `.mxfp8`, with thread selectors `i % 2` for `A` and `j % 4` for `B`
                /// (PTX ISA 9.7.16.3), rows `r0` and `r0 + 32` (for `row0 % 64 == 0`) are
                /// adjacent `u32` words at an 8-byte-aligned offset inside each 512-byte `128x4`
                /// scale atom, allowing one 64-bit load stepping 512 bytes per K-block. The same
                /// pairing holds for `B` on `wide` (`warp_n = 64`) when `!glu`.
                const ScaleLoader = if (recipe == .mxfp8) struct {
                    a: [*]addrspace(.global) const u8,
                    b: [*]addrspace(.global) const u8,
                    b_hi: if (glu) [*]addrspace(.global) const u8 else void,

                    comptime {
                        std.debug.assert(tile_m % 128 == 0 and warp_m == 64 and m_tiles == 4);
                        if (!glu and n_tiles / 4 == 2) {
                            std.debug.assert(tile_n % 128 == 0 and warp_n == 64);
                        }
                        if (glu) std.debug.assert(n_tiles == 8);
                    }

                    inline fn init(p: Problem, row0: u32, tile_column0: u32, lane: u32) @This() {
                        const k_blocks = if (split_k) p.k_total else p.k_blocks;
                        const first_step: u64 = if (split_k)
                            @as(u64, p.k_first) * fp8_swizzled.atom_bytes
                        else
                            0;
                        const r0 = scaleRow(row0, 0, lane);
                        const a_off = fp8_swizzled.atomIndex(r0, 0, k_blocks) + first_step;
                        const last_column0 = (p.n -| 1) / 128 * 128 + 128 - warp_n;
                        const column0 = if (comptime tile_n > 128 and !glu)
                            @min(tile_column0, last_column0)
                        else
                            tile_column0;
                        const c0 = column0 + (lane % 4) * 8 + lane / 4;
                        const b_off = fp8_swizzled.atomIndex(c0, 0, k_blocks) + first_step;
                        return .{
                            .a = @ptrFromInt(p.scale_a + a_off),
                            .b = @ptrFromInt(p.scale_b + b_off),
                            .b_hi = if (glu) @ptrFromInt(p.scale_b_hi + b_off) else {},
                        };
                    }

                    inline fn load(
                        self: @This(),
                        _: Problem,
                        rel_block: u32,
                        _: u32,
                        _: u32,
                        _: u32,
                    ) BlockScales {
                        const byte_step = @as(u64, rel_block) * fp8_swizzled.atom_bytes;
                        const a_pair_ptr: *addrspace(.global) const @Vector(2, u32) =
                            @ptrCast(@alignCast(self.a + byte_step));
                        const a_pair = a_pair_ptr.*;
                        var scales: BlockScales = undefined;
                        scales.a = .{ a_pair[0], a_pair[1] };
                        if (glu) {
                            const b_ptr: *addrspace(.global) const u32 =
                                @ptrCast(@alignCast(self.b + byte_step));
                            const b_hi_ptr: *addrspace(.global) const u32 =
                                @ptrCast(@alignCast(self.b_hi + byte_step));
                            scales.b = .{ b_ptr.*, b_hi_ptr.* };
                        } else if (comptime n_tiles / 4 == 2) {
                            const b_pair_ptr: *addrspace(.global) const @Vector(2, u32) =
                                @ptrCast(@alignCast(self.b + byte_step));
                            const b_pair = b_pair_ptr.*;
                            scales.b = .{ b_pair[0], b_pair[1] };
                        } else {
                            const b_ptr: *addrspace(.global) const u32 =
                                @ptrCast(@alignCast(self.b + byte_step));
                            scales.b = .{b_ptr.*};
                        }
                        return scales;
                    }
                } else struct {
                    inline fn init(_: Problem, _: u32, _: u32, _: u32) @This() {
                        return .{};
                    }

                    inline fn load(
                        _: @This(),
                        p: Problem,
                        rel_block: u32,
                        row0: u32,
                        tile_column0: u32,
                        lane: u32,
                    ) BlockScales {
                        const first = if (split_k) p.k_first else 0;
                        return blockScales(p, first + rel_block, row0, tile_column0, lane);
                    }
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
                    switch (recipe) {
                        .mxfp8 => comptime unreachable,
                        .fp8_block128_e8m0 => {
                            const bytes_a: [*]addrspace(.global) const u8 = @ptrFromInt(p.scale_a);
                            const bytes_b: [*]addrspace(.global) const u8 = @ptrFromInt(p.scale_b);
                            const bytes_b_hi: [*]addrspace(.global) const u8 = @ptrFromInt(p.scale_b_hi);
                            var scales: BlockScales = undefined;
                            inline for (&scales.a, 0..) |*word, pair| {
                                const row = scaleRow(row0, pair, lane);
                                word.* = bytes_a[fp8_swizzled.atomIndex(row, block, span)];
                            }
                            scales.b = if (glu)
                                .{ bytes_b[weight_index], bytes_b_hi[weight_index] }
                            else
                                @splat(bytes_b[weight_index]);
                            return scales;
                        },
                        .fp8_block128_f32 => {
                            const Factors = [*]addrspace(.global) const f32;
                            const factors_a: Factors = @ptrFromInt(p.scale_a);
                            const factors_b: Factors = @ptrFromInt(p.scale_b);
                            const factors_b_hi: Factors = @ptrFromInt(p.scale_b_hi);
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
                                .{ factors_b[weight_index], factors_b_hi[weight_index] }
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
                        const quad_base = lane & ~@as(u32, 3);
                        if (n_tiles == 4 and !glu) {
                            // On 128x128x128 (`m_tiles=4, n_tiles=4`), load B per K-step (4 regs
                            // instead of 32) and serialize M-row partials with `bar.warp.sync` so
                            // peak registers drop below 168 with 0 stack spill.
                            inline for (0..m_tiles) |i| {
                                var partial: [n_tiles]mma.Accumulator = @splat(zero);
                                inline for (0..k_steps) |s| {
                                    const a = mma.loadA(stage, a_lane, s, i);
                                    inline for (0..n_tiles / 2) |jp| {
                                        const pair = mma.loadB(b_stage + jp * 16 * row_chunks, b_lane, s, 2);
                                        partial[jp * 2] = mma.mmaUnitScaled(a, pair[0], partial[jp * 2]);
                                        partial[jp * 2 + 1] = mma.mmaUnitScaled(a, pair[1], partial[jp * 2 + 1]);
                                    }
                                }
                                const owner = quad_base | @as(u32, i % 4);
                                const sa0 = warp_ops.shuffleIdx(scales.a[i / 4][0], owner);
                                const sa1 = warp_ops.shuffleIdx(scales.a[i / 4][1], owner);
                                const f0 = sa0 * scales.b;
                                const f1 = sa1 * scales.b;
                                const factor: mma.Accumulator = .{ f0, f0, f1, f1 };
                                inline for (0..n_tiles) |j| {
                                    sums[i][j] = @mulAdd(mma.Accumulator, partial[j], factor, sums[i][j]);
                                }
                                if (i + 1 < m_tiles) nvptx.barWarpSync(.all);
                            }
                        } else {
                            // Single-row sweep across all N fragments: preload B once for all K-steps,
                            // accumulate each A row into a 1-row partial (halving partial regs 64 -> 32
                            // and eliminating duplicate A `ldmatrix` reads), then promote once per
                            // 128-K block into FP32 `sums`.
                            var b: [k_steps][n_tiles]mma.B = undefined;
                            inline for (&b, 0..) |*b_step, s| {
                                inline for (0..n_tiles / 2) |j| {
                                    const b_src = if (glu and j >= n_tiles / 4)
                                        b_stage + glu_columns * row_chunks
                                    else
                                        b_stage;
                                    const j_local = if (glu and j >= n_tiles / 4)
                                        j - n_tiles / 4
                                    else
                                        j;
                                    const pair = nvptx.ldmatrix(.x4, false, &b_src[
                                        (b_lane ^ (s * 2)) + j_local * 16 * row_chunks
                                    ]);
                                    b_step[j * 2] = .{ pair[0], pair[1] };
                                    b_step[j * 2 + 1] = .{ pair[2], pair[3] };
                                }
                            }
                            inline for (0..m_tiles) |i| {
                                var partial: [n_tiles]mma.Accumulator = @splat(zero);
                                inline for (b, 0..) |b_step, s| {
                                    const a = nvptx.ldmatrix(.x4, false, &stage[
                                        (a_lane ^ (s * 2)) + i * 16 * row_chunks
                                    ]);
                                    inline for (0..n_tiles) |j| {
                                        partial[j] = mma.mmaUnitScaled(a, b_step[j], partial[j]);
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
                        }
                    } else {
                        inline for (0..k_steps) |s| {
                            var a: [m_tiles]mma.A = undefined;
                            inline for (&a, 0..) |*fragment, i| {
                                fragment.* = mma.loadA(stage, a_lane, s, i);
                            }
                            const b: [n_tiles]mma.B = if (glu) blk: {
                                const half_n = n_tiles / 2;
                                var fragments: [n_tiles]mma.B = undefined;
                                fragments[0..half_n].* = mma.loadB(b_stage, b_lane, s, half_n);
                                fragments[half_n..n_tiles].* = mma.loadB(
                                    b_stage + glu_columns * row_chunks,
                                    b_lane,
                                    s,
                                    half_n,
                                );
                                break :blk fragments;
                            } else mma.loadB(b_stage, b_lane, s, n_tiles);
                            inline for (0..m_tiles) |i| {
                                inline for (0..n_tiles) |j| {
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
                                        .fp8_rowwise => mma.mmaUnitScaled(a[i], b[j], sums[i][j]),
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
                    const warp_b_column = if (glu) warp_column / 2 else warp_column;
                    const b_lane = tma.swizzle128(
                        warp_b_column + lane % 8 + lane / 16 * 8,
                        (lane / 8) % 2,
                    );
                    const row0 = tile_row + warp_row;
                    const column0 = tile_column + if (glu) warp_column / 2 else warp_column;
                    var sums: Accumulators = @splat(@splat(zero));
                    var slot: Ring.Slot = .{};
                    const scale_loader: ScaleLoader = .init(p, row0, column0, lane);
                    var scales = if (p.k_blocks > 0)
                        scale_loader.load(p, 0, row0, column0, lane)
                    else
                        undefined;
                    var block: u32 = 0;
                    while (block < p.k_blocks) : (block += 1) {
                        const next_block = @min(block + 1, p.k_blocks - 1);
                        const next_scales = scale_loader.load(p, next_block, row0, column0, lane);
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
                        if (comptime !tile.producer_warp) {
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
                        comptime std.debug.assert(head_dim == 128);
                        qkv_store.storeQkv(.pipeline, m_tiles, p, @ptrFromInt(base), row0, column0, warp, lane, &sums);
                    } else if (split_k and p.partials != 0) {
                        storePartial(p, row0, column0, lane, &sums);
                    } else {
                        store(p, row0, column0, lane, &sums);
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
                    const column_scales_hi: [*]addrspace(.global) const f32 = @ptrFromInt(p.scale_b_hi);
                    var factors: GluFactors = undefined;
                    inline for (&factors.rows, 0..) |*factor, r| {
                        const row = fragmentRow(row0, r / 2, r % 2, lane);
                        factor.* = @splat(if (row < p.m) row_scales[row] else 1);
                    }
                    inline for (&factors.columns, 0..) |*factor, j| {
                        const src = if (j < n_tiles / 2) column_scales else column_scales_hi;
                        const column = column0 + (j % (n_tiles / 2)) * 8 + (lane % 4) * 2;
                        factor.* = .{ src[column], src[column + 1] };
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
                    const lo_chunk = quad_transpose.transposeQuad(lo_pairs, quad);
                    const hi_chunk = quad_transpose.transposeQuad(hi_pairs, quad);
                    const column = column0 + quad * 8;
                    if (p.z != 0 and row < p.m) {
                        if (p.z % 16 == 0 and p.hidden % 8 == 0) {
                            if (column < p.hidden) {
                                const z_chunks: [*]addrspace(.global) Chunk = @ptrFromInt(p.z);
                                const hidden_chunks: u64 = p.hidden / 8;
                                const base_idx = @as(u64, row) * 2 * hidden_chunks + column / 8;
                                nvptx.cache.store(.{ .operator = .cache_streaming }, &z_chunks[base_idx], lo_chunk);
                                nvptx.cache.store(.{ .operator = .cache_streaming }, &z_chunks[base_idx + hidden_chunks], hi_chunk);
                            }
                        } else {
                            const z: [*]addrspace(.global) u32 = @ptrFromInt(p.z);
                            inline for (0..4) |w| {
                                const col = column + @as(u32, w) * 2;
                                if (col < p.hidden) {
                                    const index = (@as(u64, row) * 2 * p.hidden + col) / 2;
                                    nvptx.cache.store(.{ .operator = .cache_streaming }, &z[index], lo_chunk[w]);
                                    nvptx.cache.store(.{ .operator = .cache_streaming }, &z[index + p.hidden / 2], hi_chunk[w]);
                                }
                            }
                        }
                    }
                    var result: Chunk = undefined;
                    inline for (0..4) |w| {
                        const lo_pair = bf16.unpack(lo_chunk[w]);
                        const hi_pair = bf16.unpack(hi_chunk[w]);
                        const up = if (p.gate_first) hi_pair else lo_pair;
                        const gate = if (p.gate_first) lo_pair else hi_pair;
                        var word = switch (epilogue) {
                            .swiglu => glu_math.swiglu2(up, gate, p.limit),
                            .geglu_tanh => glu_math.gegluTanh2(up, gate),
                            else => comptime unreachable,
                        };
                        const col = column + @as(u32, w) * 2;
                        if (row >= p.m or col >= p.hidden) {
                            word = 0;
                        } else if (col + 1 >= p.hidden) {
                            word &= 0x0000_ffff;
                        }
                        result[w] = word;
                    }
                    return result;
                }

                inline fn storeCodes(
                    comptime format: fp8.ScaleFormat,
                    p: Problem,
                    row: u32,
                    column0: u32,
                    quad: u32,
                    chunk: Chunk,
                    scaling: fp8_swizzled.Scaling(format),
                ) void {
                    if (row < p.m) {
                        const column = column0 + quad * 8;
                        const codes = fp8_swizzled.quantizeBf16Chunk(format, chunk, scaling);
                        const codes_ptr: *addrspace(.global) fp8.Codes =
                            @ptrFromInt(p.out + @as(u64, row) * p.half + column);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, codes_ptr, codes);
                    }
                }

                /// Writes the pack of the 32 columns of `h` that start at `column0`, or the BF16
                /// `h` for the rowwise recipe, whose row scales need whole rows of `h`. After
                /// `quad_transpose.transposeQuad`, the four work items of a row hold the 32 values of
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
                            storeCodes(.e8m0, p, row, column0, quad, chunk, scaling);
                            if (quad == 0) {
                                nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &scales[fp8_swizzled.atomIndex(row, column0 / 32, p.half / 128)],
                                    scaling.scale,
                                );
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
                                            nvptx.cache.store(
                                                .{ .operator = .cache_streaming },
                                                &h_chunks[(@as(u64, row) * p.hidden + column) / 8],
                                                chunk,
                                            );
                                        }
                                    } else {
                                        const h: [*]addrspace(.global) u32 = @ptrFromInt(p.out);
                                        inline for (0..4) |w| {
                                            const col = column + @as(u32, w) * 2;
                                            if (col < p.hidden) {
                                                nvptx.cache.store(
                                                    .{ .operator = .cache_streaming },
                                                    &h[(@as(u64, row) * p.hidden + col) / 2],
                                                    chunk[w],
                                                );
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
                            const partials: [*]addrspace(.shared) f32 = @ptrFromInt(base);
                            var rows: [m_tiles * 2]Chunk = undefined;
                            var amaxes: [m_tiles * 2]f32 = undefined;
                            inline for (&rows, &amaxes, 0..) |*chunk, *amax_val, r| {
                                chunk.* = gluRow(p, r, row0, column0, lane, sums, factors);
                                amax_val.* = fp8.maxNanOverLanes(fp8.amaxOfBf16(chunk.*), 4);
                            }
                            const consumer_barrier: nvptx.NamedBarrier = @fromBackingInt(1);
                            const consumer_threads = configurations.consumer_warps * 32;
                            if (comptime tile.producer_warp) {
                                nvptx.barrierSyncAligned(consumer_barrier, consumer_threads);
                            } else {
                                nvptx.barrierSyncAligned(.work_group, null);
                            }
                            if (quad == 0) {
                                inline for (amaxes, 0..) |amax_val, r| {
                                    partials[warp * warp_m + r * 8 + lane / 4] = amax_val;
                                }
                            }
                            if (comptime tile.producer_warp) {
                                nvptx.barrierSyncAligned(consumer_barrier, consumer_threads);
                            } else {
                                nvptx.barrierSyncAligned(.work_group, null);
                            }
                            const first_warp = warp / tile.warps_n * tile.warps_n;
                            const block = column0 / 128;
                            const atoms_per_row = (p.half + 511) / 512;
                            inline for (rows, 0..) |chunk, r| {
                                const row = fragmentRow(row0, r / 2, r % 2, lane);
                                const slot = r * 8 + lane / 4;
                                var amax = partials[first_warp * warp_m + slot];
                                inline for (1..tile.warps_n) |w| {
                                    amax = fp8.maxNan(amax, partials[(first_warp + w) * warp_m + slot]);
                                }
                                const scaling: fp8_swizzled.Scaling(format) = .init(amax);
                                storeCodes(format, p, row, column0, quad, chunk, scaling);
                                if (quad == 0) fp8_swizzled.writeBlock128ScaleAndPad(
                                    format,
                                    scales,
                                    row,
                                    p.m,
                                    block,
                                    p.half / 128,
                                    atoms_per_row,
                                    warp % tile.warps_n,
                                    scaling.scale,
                                );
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
                                        nvptx.cache.store(
                                            .{ .operator = .cache_streaming },
                                            &partials[(offset + column % 128) / 2],
                                            .{ sum[h * 2], sum[h * 2 + 1] },
                                        );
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
                                bias_terms[j] = bf16.unpack(bias[column / 2]);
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
                                const chunk = quad_transpose.transposeQuad(words, quad);
                                if (row < p.m) {
                                    const out_column = column0 + (@as(u32, g * 4) + quad) * 8;
                                    if (aligned_chunks) {
                                        if (out_column < p.n) {
                                            const out_chunks: [*]addrspace(.global) Chunk =
                                                @ptrFromInt(p.out);
                                            nvptx.cache.store(
                                                .{ .operator = .cache_streaming },
                                                &out_chunks[(row64 * p.n + out_column) / 8],
                                                chunk,
                                            );
                                        }
                                    } else if (out_aligned and out_column + 8 <= p.n and
                                        (row64 * p.n + out_column) % 8 == 0)
                                    {
                                        const out_chunks: [*]addrspace(.global) Chunk =
                                            @ptrFromInt(p.out);
                                        nvptx.cache.store(
                                            .{ .operator = .cache_streaming },
                                            &out_chunks[(row64 * p.n + out_column) / 8],
                                            chunk,
                                        );
                                    } else {
                                        const out: [*]addrspace(.global) u32 = @ptrFromInt(p.out);
                                        inline for (0..4) |w| {
                                            const col = out_column + @as(u32, w) * 2;
                                            if (col < p.n) {
                                                nvptx.cache.store(
                                                    .{ .operator = .cache_streaming },
                                                    &out[(row64 * p.n + col) / 2],
                                                    chunk[w],
                                                );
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

                pub fn kernel(args_wire: anytype) void {
                    const map_a = args_wire.a_map;
                    const map_b = args_wire.b_map;
                    const out = args_wire.out;
                    const bias = args_wire.bias;
                    const residual = args_wire.residual;
                    const scale_a = args_wire.scale_a;
                    const scale_b = args_wire.scale_b;
                    const m = args_wire.m;
                    const n = args_wire.n;
                    const padded_n = args_wire.padded_n;
                    const k = args_wire.k;
                    const panel = args_wire.panel;
                    const by_columns = args_wire.by_columns;

                    run(map_a, map_b, map_b, .{
                        .out = @intFromPtr(out),
                        .bias = @intFromPtr(bias),
                        .residual = @intFromPtr(residual),
                        .scale_a = @intFromPtr(scale_a),
                        .scale_b = @intFromPtr(scale_b),
                        .m = m,
                        .n = n,
                        .padded_n = padded_n,
                        .k_blocks = (k + tile_k - 1) / tile_k,
                    }, tilePosition(m, n, panel, by_columns));
                }

                /// Work groups `[0, split_band * tiles_n)` compute whole row bands with serpentine
                /// panel rasterization; work groups `[split_band * tiles_n, ...)` compute the last
                /// row band over the K blocks of split `s` and write FP32 partials.
                pub fn kernelSplit(args_wire: anytype) void {
                    const map_a = args_wire.a_map;
                    const map_b = args_wire.b_map;
                    const out = args_wire.out;
                    const bias = args_wire.bias;
                    const residual = args_wire.residual;
                    const scale_a = args_wire.scale_a;
                    const scale_b = args_wire.scale_b;
                    const m = args_wire.m;
                    const n = args_wire.n;
                    const padded_n = args_wire.padded_n;
                    const k = args_wire.k;
                    const partials = args_wire.partials;
                    const splits = args_wire.splits;
                    const panel = args_wire.panel;
                    const by_columns = args_wire.by_columns;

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
                    run(map_a, map_b, map_b, .{
                        .out = @intFromPtr(out),
                        .bias = @intFromPtr(bias),
                        .residual = @intFromPtr(residual),
                        .scale_a = @intFromPtr(scale_a),
                        .scale_b = @intFromPtr(scale_b),
                        .m = m,
                        .n = n,
                        .padded_n = padded_n,
                        .k_blocks = k_end - k_first,
                        .partials = if (partial) @intFromPtr(partials) else 0,
                        .splits = splits,
                        .split = split,
                        .split_band = split_band,
                        .k_first = k_first,
                        .k_total = k_total,
                    }, pos);
                }

                pub fn kernelLowRank(args_wire: anytype) void {
                    const map_a = args_wire.a_map;
                    const map_b = args_wire.b_map;
                    const out = args_wire.out;
                    const bias = args_wire.bias;
                    const residual = args_wire.residual;
                    const scale_a = args_wire.scale_a;
                    const scale_b = args_wire.scale_b;
                    const m = args_wire.m;
                    const n = args_wire.n;
                    const padded_n = args_wire.padded_n;
                    const k = args_wire.k;
                    const low = args_wire.low;
                    const up = args_wire.up;
                    const rank = args_wire.rank;
                    const panel = args_wire.panel;
                    const by_columns = args_wire.by_columns;

                    run(map_a, map_b, map_b, .{
                        .out = @intFromPtr(out),
                        .bias = @intFromPtr(bias),
                        .residual = @intFromPtr(residual),
                        .scale_a = @intFromPtr(scale_a),
                        .scale_b = @intFromPtr(scale_b),
                        .m = m,
                        .n = n,
                        .padded_n = padded_n,
                        .k_blocks = (k + tile_k - 1) / tile_k,
                        .low = @intFromPtr(low),
                        .up = @intFromPtr(up),
                        .rank = rank,
                    }, tilePosition(m, n, panel, by_columns));
                }

                pub fn kernelGlu(args_wire: anytype) void {
                    const map_a = args_wire.a_map;
                    const map_b = args_wire.b_map;
                    const map_b_hi = args_wire.b_hi_map;
                    const codes = args_wire.codes;
                    const h_scales = args_wire.h_scales;
                    const z = args_wire.z;
                    const scale_a = args_wire.scale_a;
                    const scale_b = args_wire.scale_b;
                    const scale_b_hi = args_wire.scale_b_hi;
                    const m = args_wire.m;
                    const half = args_wire.half;
                    const hidden = args_wire.hidden;
                    const k = args_wire.k;
                    const gate_first = args_wire.gate_first;
                    const limit = args_wire.limit;
                    const panel = args_wire.panel;
                    const by_columns = args_wire.by_columns;

                    run(map_a, map_b, map_b_hi, .{
                        .out = @intFromPtr(codes),
                        .bias = 0,
                        .residual = 0,
                        .scale_a = @intFromPtr(scale_a),
                        .scale_b = @intFromPtr(scale_b),
                        .scale_b_hi = @intFromPtr(scale_b_hi),
                        .m = m,
                        .n = 2 * half,
                        .padded_n = 2 * half,
                        .k_blocks = (k + tile_k - 1) / tile_k,
                        .h_scales = @intFromPtr(h_scales),
                        .z = @intFromPtr(z),
                        .half = half,
                        .hidden = hidden,
                        .gate_first = gate_first != 0,
                        .limit = limit,
                    }, tilePosition(m, half, panel, by_columns));
                }

                pub fn kernelQkv(args_wire: anytype) void {
                    const map_a = args_wire.a_map;
                    const map_b = args_wire.b_map;
                    const q = args_wire.q;
                    const kv = args_wire.kv;
                    const z = args_wire.z;
                    const scale_a = args_wire.scale_a;
                    const scale_b = args_wire.scale_b;
                    const qk_scales = args_wire.qk_scales;
                    const rope = args_wire.rope;
                    const scales_bf16 = args_wire.scales_bf16;
                    const m = args_wire.m;
                    const attn_dim = args_wire.attn_dim;
                    const k = args_wire.k;
                    const rope_width = args_wire.rope_width;
                    const eps = args_wire.eps;
                    const panel = args_wire.panel;
                    const by_columns = args_wire.by_columns;

                    run(map_a, map_b, map_b, .{
                        .out = 0,
                        .bias = 0,
                        .residual = 0,
                        .scale_a = @intFromPtr(scale_a),
                        .scale_b = @intFromPtr(scale_b),
                        .m = m,
                        .n = 3 * attn_dim,
                        .padded_n = 3 * attn_dim,
                        .k_blocks = (k + tile_k - 1) / tile_k,
                        .z = @intFromPtr(z),
                        .q = @intFromPtr(q),
                        .kv = @intFromPtr(kv),
                        .qk_scales = @intFromPtr(qk_scales),
                        .scales_bf16 = scales_bf16 != 0,
                        .rope = @intFromPtr(rope),
                        .attn_dim = attn_dim,
                        .rope_width = rope_width,
                        .eps = eps,
                    }, tilePosition(m, 3 * attn_dim, panel, by_columns));
                }

                inline fn run(
                    map_a: *const tma.TensorMap,
                    map_b: *const tma.TensorMap,
                    map_b_hi: *const tma.TensorMap,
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
                        nvptx.cache.prefetchTensormap(map_a);
                        nvptx.cache.prefetchTensormap(map_b);
                        if (glu) nvptx.cache.prefetchTensormap(map_b_hi);
                        ring.init(1, configurations.consumer_warps);
                    }
                    nvptx.barrierSyncAligned(.work_group, null);
                    nvptx.griddepcontrol(.wait);
                    nvptx.griddepcontrol(.launch_dependents);
                    const tile_row = pos.row_tile * tile_m;
                    const tile_column = pos.column_tile * if (glu) glu_columns else tile_n;
                    const loader: Loader = .{
                        .map_a = map_a,
                        .map_b = map_b,
                        .map_b_hi = map_b_hi,
                        .base = base,
                        .tile_row = tile_row,
                        .tile_column = tile_column,
                        .k_first = p.k_first,
                    };
                    if (comptime tile.producer_warp) {
                        if (warp >= configurations.consumer_warps) {
                            if (comptime tile.producer_registers != 0) {
                                hw_async.cluster.setMaxRegisters(.dec, tile.producer_registers);
                            }
                            if (warp == configurations.consumer_warps and lane == 0) {
                                produce(loader, 0, p.k_blocks);
                            }
                            if (epilogue == .qk_rms_norm_rope and tile_column < 2 * p.attn_dim) {
                                nvptx.barWarpSync(.all);
                                nvptx.barrierSyncAligned(.work_group, null);
                                nvptx.barrierSyncAligned(.work_group, null);
                            }
                            return;
                        }
                        if (comptime tile.consumer_registers != 0) {
                            hw_async.cluster.setMaxRegisters(.inc, tile.consumer_registers);
                        }
                    } else if (thread == 0) {
                        produce(loader, 0, @min(p.k_blocks, tile.stages));
                    }
                    const refill_loader: ?Loader = if ((comptime !tile.producer_warp) and thread == 0)
                        loader
                    else
                        null;
                    const consumer = Consumer(recipe);
                    consumer.run(p, refill_loader, base, tile_row, tile_column, warp, lane);
                }
            };
        }
    };
}
