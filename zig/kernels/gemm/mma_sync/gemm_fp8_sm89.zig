//! The kernels compute `C = A B^T` for E4M3 matrices `A` (`[m, k]`) and `B` (`[n, k]`) with FP32 or
//! E8M0 scales and BF16 outputs. Of `g` work groups, work group `i` computes the whole tiles `i`,
//! `i + g` and so on below `data_parallel_tiles`. Then the work group computes an even share of the
//! k tiles of the other tiles. The E4M3 `mma` of sm_89 accumulates with fewer bits than FP32, so a
//! `chains` kernel adds each chain of at most 64 values of k to FP32 sums.

const std = @import("std");
const nvptx = std.nvptx;
const cp_async = nvptx.cp_async;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const fp8 = hw_base.fp8;
const epilogue = @import("epilogue.zig");
const fp8_swizzled = hw_base.fp8.swizzled;
const warp_functions = hw_base.warp;
const configurations = configs.ops.gemm_fp8_sm89;
pub const decode = @import("gemm_decode_sm89.zig");

const Chunk = bf16.Chunk;
const Variant = configurations.Variant;
const Kind = configurations.Kind;
const Tiling = configurations.Tiling;
const scale_group = configurations.scale_group;
const mxfp8_atom_k = configurations.mxfp8_atom_k;
const ScaleFormat = configurations.ScaleFormat;
const GluActivation = configurations.GluActivation;

const mma_options: nvptx.matrix.MmaOptions = .{
    .shape = .m16n8k32,
    .element = .e4m3,
    .accumulator = .f32,
};

/// `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` (PTX ISA 9.7.16.5.14, requires PTX 8.7+).
/// Runs at full 2x Tensor Core throughput on consumer `sm_89` (RTX 4090) and halves partial
/// accumulator register pressure (`2` regs vs `4` regs per `16x8` fragment).
const mma_f16_options: nvptx.matrix.MmaOptions = .{
    .shape = .m16n8k32,
    .element = .e4m3,
    .accumulator = .f16,
};

const low_rank_mma: nvptx.matrix.MmaOptions = .{
    .shape = .m16n8k16,
    .element = .bf16,
    .accumulator = .f32,
};

/// Unpacks two IEEE-754 `f16` values from a `.b32` register into two `f32` registers using
/// `cvt.f32.f16` (PTX ISA 9.7.10.24 -> `F2F.F32.F16`).
inline fn unpackF16x2(pair: u32) @Vector(2, f32) {
    var lo: f32 = undefined;
    var hi: f32 = undefined;
    asm ("{\n.reg .b16 h0, h1;\nmov.b32 {h0, h1}, %[p];\ncvt.f32.f16 %[lo], h0;\ncvt.f32.f16 %[hi], h1;\n}"
        : [lo] "=f" (lo),
          [hi] "=f" (hi),
        : [p] "r" (pair),
    );
    return .{ lo, hi };
}

inline fn unpackF16x4(packed_frag: @Vector(2, u32)) @Vector(4, f32) {
    const lo = unpackF16x2(packed_frag[0]);
    const hi = unpackF16x2(packed_frag[1]);
    return .{ lo[0], lo[1], hi[0], hi[1] };
}

inline fn pick(comptime T: type, pair: [2]T, index: u32) T {
    return if (index == 1) pair[1] else pair[0];
}

pub fn Gemm(comptime variant: Variant, comptime kind: Kind, comptime tiling: Tiling) type {
    return struct {
        const block_scales = variant.scaling == .block128;
        const atom_scales = variant.scaling == .mxfp8;
        const fast = variant.accumulation == .fast;
        const halves = if (kind == .store or kind == .qk_rms_norm_rope) 1 else 2;
        const threads = tiling.threads();
        const tile_m = tiling.tile_m;
        const tile_n = tiling.tile_n;
        const tile_k = tiling.tile_k;
        const stages = tiling.stages;
        const warp_m = tiling.warp_m;
        const warp_n = tiling.warp_n;
        const warps_n = tile_n / warp_n;
        const warps = threads / 32;
        const k_warps = tiling.k_warps;
        const spatial_warps = warps / k_warps;
        const spatial_threads = spatial_warps * 32;
        const prefetch = stages - 1;
        const half_rows = tile_n / 2;
        const block_columns = tile_n / halves;
        const row_chunks = tile_k / 16;
        const k_steps = tile_k / 32 / k_warps;
        const chain_steps = if (atom_scales) 1 else if (block_scales and !fast) @min(k_steps, 4) else @min(k_steps, 2);
        const chains = k_steps / chain_steps;
        // Overflow-proof E4M3 exponent preshift for `QMMA.16832.F16`:
        // Preshift B (weights) by `d_b = 8` (`1/256`) using the 4-op MSB specialization while
        // keeping activations A untouched (`d_a = 0`, preserving activation outliers and hoisting
        // preshift into `loadB` outside the A-fragment loop).
        // Worst-case all-448 dot product:
        // - `chain_steps == 1` (`k=32`, MXFP8): `32 * 448 * 1.75 = 25,088 < 65,504` (FP16 max).
        // - `chain_steps == 2` (`k=64`, block128/rowwise): `64 * 448 * 1.75 = 50,176 < 65,504`.
        // The `2^8 = 256` restoration factor is split evenly (`16 * 16`) across `scale_a` and
        // `scale_b` so no single BF16-quantized E8M0 scale (max `2^120`) can overflow FP32.
        const preshift_a: u4 = 0;
        const preshift_b: u4 = 8;
        const total_preshift: u5 = @as(u5, preshift_a) + @as(u5, preshift_b);
        const scale_shift_a: u5 = total_preshift / 2;
        const scale_shift_b: u5 = total_preshift - scale_shift_a;
        const preshift_a_scale: f32 = @floatFromInt(@as(u32, 1) << scale_shift_a);
        const preshift_b_scale: f32 = @floatFromInt(@as(u32, 1) << scale_shift_b);
        const blocks_per_stage = @max(1, tile_k / scale_group);
        const stages_per_block = @max(1, scale_group / tile_k);
        const a_fragments = warp_m / 16;
        const b_fragments = warp_n / 8;
        const half_fragments = b_fragments / halves;
        const copy_rows = threads / row_chunks;
        const a_passes = tile_m / copy_rows;
        const b_passes = tile_n / copy_rows;
        const a_scale_copies = tile_m / 4;
        const slot_floats = tile_m * tile_n;

        comptime {
            if (tile_m % warp_m != 0 or tile_n % warp_n != 0 or scale_group % half_rows != 0) {
                @compileError("the warp tiles must divide the work group tile");
            }
            if (tile_n > scale_group and half_rows % warp_n != 0) {
                @compileError("a warp tile of a tile wider than a K block lies in one half");
            }
            if (tile_m % copy_rows != 0 or half_rows % copy_rows != 0 or copy_rows % 8 != 0) {
                @compileError("the copy passes must cover the work group tile in whole swizzle rows");
            }
            if (scale_group % tile_k != 0 and tile_k % scale_group != 0) {
                @compileError("a k tile holds a part of a K block or whole K blocks");
            }
            if (k_steps % chain_steps != 0 or k_steps * 32 > scale_group) {
                @compileError("the K steps of a warp lie in one K block");
            }
            if (warp_n % 32 != 0) @compileError("warp_n must be a multiple of 32");
            if (!atom_scales and a_fragments % 2 != 0) @compileError("a warp tile has two halves of A fragments");
            if (block_scales and threads < (a_scale_copies + 2) * blocks_per_stage) {
                @compileError("the work items copy the scales of A and of both halves of B");
            }
            if (atom_scales and (kind == .gated or tile_k % mxfp8_atom_k != 0)) {
                @compileError("mxfp8 kernels store whole scale atoms of each chain");
            }
            const glu_tile = k_warps == 1 and half_fragments == 4 and
                (atom_scales or block_columns == scale_group);
            if (kind == .glu and !glu_tile) {
                @compileError("the warps of a row of warp tiles hold one scale block of h");
            }
            const qkv_tile = atom_scales and k_warps == 1 and tile_n == 256 and warp_n == 64;
            if (kind == .qk_rms_norm_rope and !qkv_tile) {
                @compileError("qk_rms_norm_rope tiles hold two 128-column attention heads across four column warps");
            }
        }

        const kernel_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
            .required_work_group_size = .{ .x = threads },
            .min_work_groups_per_sm = 1,
        } };

        const Stage = struct {
            a: [tile_m * row_chunks]Chunk,
            b: [tile_n * row_chunks]Chunk,
        };
        const Layout = struct {
            stages: [stages]Stage,
            a_scales: if (block_scales) [stages][blocks_per_stage][tile_m]f32 else void,
            b_scales: if (block_scales) [stages][blocks_per_stage][4]f32 else void,
        };
        const pass_rows = passRows();
        const WarpSums = [k_warps - 1][pass_rows * b_fragments * spatial_threads]@Vector(4, f32);

        /// Returns the most A fragment rows whose sums of all warps but one fit in a stage.
        fn passRows() u32 {
            var rows: u32 = a_fragments;
            const row_bytes = (k_warps - 1) * b_fragments * spatial_threads * @sizeOf(@Vector(4, f32));
            while (rows > 1 and rows * row_bytes > @sizeOf(Stage)) rows /= 2;
            return rows;
        }
        comptime {
            if (@sizeOf(Layout) != tiling.sharedBytes(variant.scaling)) {
                @compileError("the launch configuration has another shared memory size");
            }
            if (@sizeOf(WarpSums) > @sizeOf(Stage)) @compileError("the warp sums exceed a stage");
        }

        extern var shared_storage: [0]u8 align(128) addrspace(.shared);
        const layout: *addrspace(.shared) Layout = @ptrCast(&shared_storage);
        var full: [stages]nvptx.Mbarrier addrspace(.shared) = undefined;
        var empty: [stages]nvptx.Mbarrier addrspace(.shared) = undefined;
        var last_part: bool addrspace(.shared) = undefined;

        const Accumulators = [a_fragments][b_fragments]@Vector(4, f32);
        const Partial = [b_fragments]@Vector(4, f32);
        const PartialF16 = [b_fragments]@Vector(2, u32);
        const BlockFactors = if (block_scales) [a_fragments][halves][2]f32 else void;
        const a_scale_words = @max(1, warp_m / 32);
        const b_scale_words = @max(1, warp_n / 32);
        const AtomWords = if (atom_scales) struct {
            a: [a_scale_words]u32,
            b: [b_scale_words]u32,
            a_row_bit: if (tile_m == 16) u32 else void = if (tile_m == 16) 0 else {},
        } else void;
        const AtomScalePtrs = if (atom_scales) struct {
            a: [*]addrspace(.global) const u8,
            b: [halves][*]addrspace(.global) const u8,
            b_valid: bool,
            a_row_bit: if (tile_m == 16) u32 else void = if (tile_m == 16) 0 else {},

            inline fn advance(self: *@This()) void {
                const stride = (tile_k / mxfp8_atom_k) * 512;
                self.a += stride;
                inline for (&self.b) |*ptr| ptr.* += stride;
            }
        } else void;

        /// Row `r` of A has the scale with index `r * a_rows + j * a_blocks` in scale group `j`, or
        /// `atomIndex(r, j, a_blocks)` with `a_atoms`.
        /// Row `c` of half `h` of B has the index `c * b_rows[h]` (rowwise) or, in weight tile row
        /// `t`, `t * b_rows[h] + j * b_blocks[h]`. The `e8m0` tensors hold one byte per scale.
        const Scales = struct {
            a: u64,
            b: [2]u64,
            a_rows: u32,
            a_blocks: u32,
            b_rows: [2]u32,
            b_blocks: [2]u32,
            a_e8m0: bool,
            b_e8m0: [2]bool,
            a_atoms: bool,
            a_vectors: bool,
        };

        const Raster = struct {
            panel: u32,
            along_m: bool,
        };

        /// Half 1 of a store tile holds the B rows that follow the rows of half 0. Half 0 of a
        /// gated tile holds rows of `up`, and half 1 holds the `gate` rows of the same columns.
        const Problem = struct {
            a: [*]addrspace(.global) const u8,
            b: [2][*]addrspace(.global) const u8,
            a_stride: u32,
            b_stride: u32,
            scales: Scales,
            m: u32,
            columns: u32,
            k: u32,
            raster: Raster,
            tiles_m: u32,
            tiles_n: u32,

            inline fn tileCount(p: Problem) u32 {
                return p.tiles_m * p.tiles_n;
            }

            /// The raster order visits panels of `panel` tile rows, or tile columns with `along_m`,
            /// using serpentine (snake) traversal across consecutive panels for non-MXFP8 L2 reuse.
            inline fn tileAt(p: Problem, index: u32) Tile {
                var row_tile: u32 = undefined;
                var column_tile: u32 = undefined;
                if (!p.raster.along_m) {
                    const panel_idx = index / (p.raster.panel * p.tiles_n);
                    const first = panel_idx * p.raster.panel;
                    const height = @min(p.raster.panel, p.tiles_m - first);
                    const within = index - first * p.tiles_n;
                    row_tile = first + within % height;
                    const raw_col = within / height;
                    column_tile = if ((panel_idx & 1) == 1)
                        p.tiles_n - 1 - raw_col
                    else
                        raw_col;
                } else {
                    const panel_idx = index / (p.raster.panel * p.tiles_m);
                    const first = panel_idx * p.raster.panel;
                    const width = @min(p.raster.panel, p.tiles_n - first);
                    const within = index - first * p.tiles_m;
                    column_tile = first + within % width;
                    const raw_row = within / width;
                    row_tile = if ((panel_idx & 1) == 1)
                        p.tiles_m - 1 - raw_row
                    else
                        raw_row;
                }
                const first_row = column_tile * block_columns;
                return .{
                    .m_offset = row_tile * tile_m,
                    .column_offset = first_row,
                    .b_rows = switch (kind) {
                        .store, .qk_rms_norm_rope => .{ first_row, first_row + half_rows },
                        .gated, .glu => .{ first_row, first_row },
                    },
                };
            }

            inline fn weightIndex(p: Problem, half: u32, row: u32, block: u32) u64 {
                const tile_row = @min(row, p.columns - 1) / scale_group;
                return @as(u64, tile_row) * pick(u32, p.scales.b_rows, half) +
                    @as(u64, block) * pick(u32, p.scales.b_blocks, half);
            }
        };

        const Tile = struct {
            m_offset: u32,
            column_offset: u32,
            b_rows: [2]u32,
        };

        const Output = struct {
            out: [*]addrspace(.global) Chunk,
            out_stride: u32,
            bias: [halves]u64,
            residual: u64,
            residual_stride: u32,
            residual_f32: bool = false,
            activation: u32,
            glu: GluOutput = undefined,
            qkv: QkvOutput = undefined,
            low_rank: LowRank = undefined,
        };

        const QkvOutput = struct {
            q: u64,
            kv: u64,
            z: u64,
            qk_scales: u64,
            rope: u64,
            scales_bf16: bool,
            attn_dim: u32,
            rope_width: u32,
            eps: f32,
        };

        /// `low` holds `m` rows and `up` holds `n` rows of `rank` BF16 values each.
        const LowRank = struct {
            low: u64,
            up: u64,
            rank: u32,
        };

        /// Row `r` of the pack of `h` holds `code_stride` codes from `codes + r * code_stride`, and
        /// its scales lie in atoms of `scale_spans` per 128 rows. A zero `z_up` or `z_gate` address
        /// stores no product.
        const GluOutput = struct {
            z_up: u64,
            z_gate: u64,
            z_stride: u32,
            codes: u64,
            code_stride: u32,
            scales: u64,
            scale_spans: u32,
            hidden: u32,
            scale_format: ScaleFormat,
            activation: GluActivation,
            limit: f32,
        };

        /// Stream-K tile `s` is k tile `s % k_tiles` of tile `data_parallel_tiles + s / k_tiles`.
        const Schedule = struct {
            k_tiles: u32,
            data_parallel_tiles: u32,
            stream_k_tiles: u32,
            begin: u32,
            end: u32,
            workspace: [*]allowzero addrspace(.global) @Vector(4, f32),
            counters: [*]allowzero addrspace(.global) u32,

            inline fn init(
                problem: Problem,
                data_parallel_tiles: u32,
                workspace: u64,
                counters: u64,
            ) Schedule {
                const k_tiles = (problem.k + tile_k - 1) / tile_k;
                const stream_k_tiles = (problem.tileCount() - data_parallel_tiles) * k_tiles;
                return .{
                    .k_tiles = k_tiles,
                    .data_parallel_tiles = data_parallel_tiles,
                    .stream_k_tiles = stream_k_tiles,
                    .begin = streamKTilesBefore(stream_k_tiles, @workGroupId(0)),
                    .end = streamKTilesBefore(stream_k_tiles, @workGroupId(0) + 1),
                    .workspace = @ptrFromInt(workspace),
                    .counters = @ptrFromInt(counters),
                };
            }

            inline fn streamKTilesBefore(stream_k_tiles: u32, work_group: u32) u32 {
                return stream_k_tiles * work_group / nvptx.nctaid(0);
            }

            inline fn owner(s: Schedule, stream_k_tile: u32) u32 {
                return ((stream_k_tile + 1) * nvptx.nctaid(0) + s.stream_k_tiles - 1) /
                    s.stream_k_tiles - 1;
            }

            inline fn steps(s: Schedule) u32 {
                const first = @workGroupId(0);
                const whole = if (first < s.data_parallel_tiles)
                    (s.data_parallel_tiles - first + nvptx.nctaid(0) - 1) / nvptx.nctaid(0)
                else
                    0;
                return whole * s.k_tiles + s.end - s.begin;
            }

            /// Slot `2 w` holds the first part of work group `w`, and slot `2 w + 1` its last part.
            inline fn slot(s: Schedule, work_group: u32, first_stream_k_tile: u32) u32 {
                return 2 * work_group +
                    @intFromBool(streamKTilesBefore(s.stream_k_tiles, work_group) < first_stream_k_tile);
            }
        };

        /// The current part of tile `tile` covers the k tiles `[k_begin, k_end)`.
        const Cursor = struct {
            tile: u32,
            k_tile: u32,
            k_begin: u32,
            k_end: u32,

            inline fn init(schedule: Schedule) Cursor {
                const first = @workGroupId(0);
                if (first < schedule.data_parallel_tiles) {
                    return .{ .tile = first, .k_tile = 0, .k_begin = 0, .k_end = schedule.k_tiles };
                }
                return .at(schedule, schedule.begin);
            }

            inline fn at(schedule: Schedule, stream_k_tile: u32) Cursor {
                const k_tile = stream_k_tile % schedule.k_tiles;
                return .{
                    .tile = schedule.data_parallel_tiles + stream_k_tile / schedule.k_tiles,
                    .k_tile = k_tile,
                    .k_begin = k_tile,
                    .k_end = @min(schedule.k_tiles, k_tile + (schedule.end -| stream_k_tile)),
                };
            }

            inline fn whole(cursor: Cursor, schedule: Schedule) bool {
                return cursor.k_begin == 0 and cursor.k_end == schedule.k_tiles;
            }

            inline fn firstBlock(cursor: Cursor) u32 {
                return cursor.k_tile * blocks_per_stage / stages_per_block;
            }

            inline fn next(cursor: *Cursor, schedule: Schedule) void {
                cursor.k_tile += 1;
                if (cursor.k_tile < cursor.k_end) return;
                if (cursor.tile < schedule.data_parallel_tiles) {
                    cursor.tile += nvptx.nctaid(0);
                    if (cursor.tile < schedule.data_parallel_tiles) {
                        cursor.k_tile = 0;
                    } else {
                        cursor.* = .at(schedule, schedule.begin);
                    }
                    return;
                }
                cursor.* = .at(
                    schedule,
                    (cursor.tile - schedule.data_parallel_tiles) * schedule.k_tiles + cursor.k_tile,
                );
            }
        };

        /// Assumes that `k` is a positive multiple of 16, or of 128 with `block128` scales. Assumes
        /// that `n % 8 == 0`. Assumes that `panel > 0`. Assumes that the rows of A, B, the output
        /// and the residual start at multiples of 16 bytes. Assumes that FP32 scales and the bias
        /// start at multiples of 4 bytes. Assumes that `data_parallel_tiles` is at most the tile
        /// count. Assumes that the stream-K tile count is 0 or at least the work group count.
        /// Assumes that the stream-K tile count times (work groups + 1) is below 2^32. Stream-K
        /// tiles need `2 * tile_m * tile_n` FP32 values of workspace per work group and a zero
        /// `u32` counter per tile from `data_parallel_tiles` on. A zero `bias` or `residual`
        /// address adds nothing. Bits 0 and 1 of `e8m0` mark E8M0 scales of A and B.
        pub fn storeKernel(
            a: [*]addrspace(.global) const u8,
            b: [*]addrspace(.global) const u8,
            scale_a: u64,
            scale_b: u64,
            out: [*]addrspace(.global) Chunk,
            bias: u64,
            residual: u64,
            workspace: u64,
            counters: u64,
            a_stride: u32,
            b_stride: u32,
            scale_a_rows: u32,
            scale_a_blocks: u32,
            scale_b_rows: u32,
            scale_b_blocks: u32,
            e8m0: u32,
            out_stride: u32,
            residual_stride: u32,
            m: u32,
            n: u32,
            k: u32,
            activation: u32,
            panel: u32,
            along_m: u32,
            data_parallel_tiles: u32,
        ) callconv(kernel_convention) void {
            runStore(false, a, b, scale_a, scale_b, out, bias, residual, undefined, workspace, counters, .{
                a_stride,   b_stride,   scale_a_rows,    scale_a_blocks,      scale_b_rows, scale_b_blocks,
                e8m0,       out_stride, residual_stride, m,                   n,            k,
                activation, panel,      along_m,         data_parallel_tiles,
            });
        }

        /// The assumptions of `storeKernel` hold, `rank % 16 == 0`, and the rows of `low` and
        /// `up` start at multiples of 4 bytes. The kernel adds `low upᵀ` to the FP32 sums before
        /// the bias, the residual and the one rounding to BF16.
        pub fn lowRankKernel(
            a: [*]addrspace(.global) const u8,
            b: [*]addrspace(.global) const u8,
            scale_a: u64,
            scale_b: u64,
            out: [*]addrspace(.global) Chunk,
            bias: u64,
            residual: u64,
            low: u64,
            up: u64,
            workspace: u64,
            counters: u64,
            a_stride: u32,
            b_stride: u32,
            scale_a_rows: u32,
            scale_a_blocks: u32,
            scale_b_rows: u32,
            scale_b_blocks: u32,
            e8m0: u32,
            out_stride: u32,
            residual_stride: u32,
            m: u32,
            n: u32,
            k: u32,
            activation: u32,
            rank: u32,
            panel: u32,
            along_m: u32,
            data_parallel_tiles: u32,
        ) callconv(kernel_convention) void {
            const low_rank: LowRank = .{ .low = low, .up = up, .rank = rank };
            runStore(true, a, b, scale_a, scale_b, out, bias, residual, low_rank, workspace, counters, .{
                a_stride,   b_stride,   scale_a_rows,    scale_a_blocks,      scale_b_rows, scale_b_blocks,
                e8m0,       out_stride, residual_stride, m,                   n,            k,
                activation, panel,      along_m,         data_parallel_tiles,
            });
        }

        inline fn runStore(
            comptime with_low_rank: bool,
            a: [*]addrspace(.global) const u8,
            b: [*]addrspace(.global) const u8,
            scale_a: u64,
            scale_b: u64,
            out: [*]addrspace(.global) Chunk,
            bias: u64,
            residual: u64,
            low_rank: LowRank,
            workspace: u64,
            counters: u64,
            sizes: [16]u32,
        ) void {
            const a_stride, const b_stride, const scale_a_rows, const scale_a_blocks = sizes[0..4].*;
            const scale_b_rows, const scale_b_blocks, const e8m0, const out_stride = sizes[4..8].*;
            const residual_stride, const m, const n, const k = sizes[8..12].*;
            const activation, const panel, const along_m, const data_parallel_tiles = sizes[12..16].*;
            const b_e8m0 = e8m0 & 2 != 0;
            const problem = problemOf(a, .{ b, b }, a_stride, b_stride, .{
                .a = scale_a,
                .b = .{ scale_b, scale_b },
                .a_rows = scale_a_rows,
                .a_blocks = scale_a_blocks,
                .b_rows = .{ scale_b_rows, scale_b_rows },
                .b_blocks = .{ scale_b_blocks, scale_b_blocks },
                .a_e8m0 = e8m0 & 1 != 0,
                .a_atoms = e8m0 & 16 != 0,
                .b_e8m0 = .{ b_e8m0, b_e8m0 },
                .a_vectors = undefined,
            }, m, n, k, panel, along_m);
            run(problem, .init(problem, data_parallel_tiles, workspace, counters), .{
                .out = out,
                .out_stride = out_stride,
                .bias = .{bias},
                .residual = residual,
                .residual_stride = residual_stride,
                .residual_f32 = e8m0 & 8 != 0,
                .activation = activation,
                .low_rank = low_rank,
            }, with_low_rank);
        }

        /// The assumptions of `storeKernel` hold with `f` for `n` and `gate` for B. Bit 2 of `e8m0`
        /// marks E8M0 `up` scales. `gate` and `up` hold `f` rows each at the stride `b_stride`.
        pub fn gatedKernel(
            a: [*]addrspace(.global) const u8,
            gate: [*]addrspace(.global) const u8,
            up: [*]addrspace(.global) const u8,
            scale_a: u64,
            scale_gate: u64,
            scale_up: u64,
            out: [*]addrspace(.global) Chunk,
            bias_gate: u64,
            bias_up: u64,
            residual: u64,
            workspace: u64,
            counters: u64,
            a_stride: u32,
            b_stride: u32,
            scale_a_rows: u32,
            scale_a_blocks: u32,
            scale_gate_rows: u32,
            scale_gate_blocks: u32,
            scale_up_rows: u32,
            scale_up_blocks: u32,
            e8m0: u32,
            out_stride: u32,
            residual_stride: u32,
            m: u32,
            f: u32,
            k: u32,
            activation: u32,
            panel: u32,
            along_m: u32,
            data_parallel_tiles: u32,
        ) callconv(kernel_convention) void {
            const problem = problemOf(a, .{ up, gate }, a_stride, b_stride, .{
                .a = scale_a,
                .b = .{ scale_up, scale_gate },
                .a_rows = scale_a_rows,
                .a_blocks = scale_a_blocks,
                .b_rows = .{ scale_up_rows, scale_gate_rows },
                .b_blocks = .{ scale_up_blocks, scale_gate_blocks },
                .a_e8m0 = e8m0 & 1 != 0,
                .a_atoms = e8m0 & 16 != 0,
                .b_e8m0 = .{ e8m0 & 4 != 0, e8m0 & 2 != 0 },
                .a_vectors = undefined,
            }, m, f, k, panel, along_m);
            run(problem, .init(problem, data_parallel_tiles, workspace, counters), .{
                .out = out,
                .out_stride = out_stride,
                .bias = .{ bias_up, bias_gate },
                .residual = residual,
                .residual_stride = residual_stride,
                .activation = activation,
            }, false);
        }

        /// The assumptions of `gatedKernel` hold, and `f % 128 == 0`. Bit 5 of `e8m0` marks E8M0
        /// scales of `h`. `activation` is a `GluActivation`, and `limit` bounds `gate` and `up`.
        pub fn gluKernel(
            a: [*]addrspace(.global) const u8,
            gate: [*]addrspace(.global) const u8,
            up: [*]addrspace(.global) const u8,
            scale_a: u64,
            scale_gate: u64,
            scale_up: u64,
            z_gate: u64,
            z_up: u64,
            codes: u64,
            scales: u64,
            workspace: u64,
            counters: u64,
            a_stride: u32,
            b_stride: u32,
            scale_a_rows: u32,
            scale_a_blocks: u32,
            scale_gate_rows: u32,
            scale_gate_blocks: u32,
            scale_up_rows: u32,
            scale_up_blocks: u32,
            e8m0: u32,
            z_stride: u32,
            code_stride: u32,
            scale_spans: u32,
            m: u32,
            f: u32,
            hidden: u32,
            k: u32,
            activation: u32,
            limit: f32,
            panel: u32,
            along_m: u32,
            data_parallel_tiles: u32,
        ) callconv(kernel_convention) void {
            const problem = problemOf(a, .{ up, gate }, a_stride, b_stride, .{
                .a = scale_a,
                .b = .{ scale_up, scale_gate },
                .a_rows = scale_a_rows,
                .a_blocks = scale_a_blocks,
                .b_rows = .{ scale_up_rows, scale_gate_rows },
                .b_blocks = .{ scale_up_blocks, scale_gate_blocks },
                .a_e8m0 = e8m0 & 1 != 0,
                .a_atoms = e8m0 & 16 != 0,
                .b_e8m0 = .{ e8m0 & 4 != 0, e8m0 & 2 != 0 },
                .a_vectors = undefined,
            }, m, f, k, panel, along_m);
            run(problem, .init(problem, data_parallel_tiles, workspace, counters), .{
                .out = undefined,
                .out_stride = 0,
                .bias = .{ 0, 0 },
                .residual = 0,
                .residual_stride = 0,
                .activation = 0,
                .glu = .{
                    .z_up = z_up,
                    .z_gate = z_gate,
                    .z_stride = z_stride,
                    .codes = codes,
                    .code_stride = code_stride,
                    .scales = scales,
                    .scale_spans = scale_spans,
                    .hidden = hidden,
                    .scale_format = if (e8m0 & 32 != 0) .e8m0 else .f32,
                    .activation = @fromBackingInt(activation),
                    .limit = limit,
                },
            }, false);
        }

        /// Fused MXFP8 QKV projection + head_dim=128 Q/K RMSNorm + interleaved-pair RoPE + split
        /// into `q` `[m, attn_dim]` and `kv` `[m, 2*attn_dim]` (plus optional raw BF16 `z`).
        /// Assumes `attn_dim % 256 == 0`, `k % 128 == 0`, and `panel > 0`.
        pub fn qkRmsNormRopeKernel(
            a: [*]addrspace(.global) const u8,
            b: [*]addrspace(.global) const u8,
            scale_a: u64,
            scale_b: u64,
            q_out: u64,
            kv_out: u64,
            z_out: u64,
            qk_scales: u64,
            rope: u64,
            workspace: u64,
            counters: u64,
            a_stride: u32,
            b_stride: u32,
            scales_bf16: u32,
            m: u32,
            attn_dim: u32,
            k: u32,
            rope_width: u32,
            eps: f32,
            panel: u32,
            along_m: u32,
            data_parallel_tiles: u32,
        ) callconv(kernel_convention) void {
            const problem = problemOf(a, .{ b, b }, a_stride, b_stride, .{
                .a = scale_a,
                .b = .{ scale_b, scale_b },
                .a_rows = 0,
                .a_blocks = 0,
                .b_rows = .{ 0, 0 },
                .b_blocks = .{ 0, 0 },
                .a_e8m0 = true,
                .a_atoms = false,
                .b_e8m0 = .{ true, true },
                .a_vectors = undefined,
            }, m, 3 * attn_dim, k, panel, along_m);
            run(problem, .init(problem, data_parallel_tiles, workspace, counters), .{
                .out = undefined,
                .out_stride = 0,
                .bias = .{0},
                .residual = 0,
                .residual_stride = 0,
                .activation = 0,
                .qkv = .{
                    .q = q_out,
                    .kv = kv_out,
                    .z = z_out,
                    .qk_scales = qk_scales,
                    .rope = rope,
                    .scales_bf16 = scales_bf16 != 0,
                    .attn_dim = attn_dim,
                    .rope_width = rope_width,
                    .eps = eps,
                },
            }, false);
        }

        /// FP32 activation scales of four rows arrive with one 16-byte copy when the rows lie next
        /// to each other at a multiple of 16 bytes (PTX ISA 9.7.10.28.3.1, 6.4.1).
        inline fn problemOf(
            a: [*]addrspace(.global) const u8,
            b: [2][*]addrspace(.global) const u8,
            a_stride: u32,
            b_stride: u32,
            scales: Scales,
            m: u32,
            columns: u32,
            k: u32,
            panel: u32,
            along_m: u32,
        ) Problem {
            var with_vectors = scales;
            with_vectors.a_vectors = !scales.a_e8m0 and scales.a_rows == 1 and
                scales.a_blocks % 4 == 0 and scales.a % 16 == 0;
            return .{
                .a = a,
                .b = b,
                .a_stride = a_stride,
                .b_stride = b_stride,
                .scales = with_vectors,
                .m = m,
                .columns = columns,
                .k = k,
                .raster = .{ .panel = panel, .along_m = along_m != 0 },
                .tiles_m = (m + tile_m - 1) / tile_m,
                .tiles_n = (columns + block_columns - 1) / block_columns,
            };
        }

        /// Step `s` multiplies k tile `s` of the work group from stage `s % stages`. Once every
        /// warp has arrived on `empty` after step `s + prefetch - stages`, step `s` copies the
        /// operands of step `s + prefetch`. A `bar.warp.sync` before lane 0 arrives orders the
        /// reads of the warp before the release of the arrival (PTX ISA 9.7.15.2, 9.7.15.16.16).
        inline fn run(
            problem: Problem,
            schedule: Schedule,
            output: Output,
            comptime with_low_rank: bool,
        ) void {
            @setEvalBranchQuota(40_000);
            const steps = schedule.steps();
            if (steps == 0) return;
            if (comptime !atom_scales) {
                var copier: FastCopier = .init(schedule);
                inline for (0..prefetch) |s| {
                    if (s < steps) copier.copy(problem, schedule, s);
                    cp_async.commitGroup();
                }
                const warp: Warp = .init();
                var cursor: Cursor = .init(schedule);
                var tile = problem.tileAt(cursor.tile);
                var active = warp.activeFragments(problem, tile);
                var sums: Accumulators = @splat(@splat(@splat(0)));
                var stage: u32 = 0;
                var refill_stage: u32 = if (stages == 2) undefined else prefetch;
                var step: u32 = 0;
                while (step < steps) : (step += 1) {
                    const current = stage;
                    const next_refill = if (stages == 2) stage ^ 1 else refill_stage;
                    cp_async.waitGroup(prefetch - 1);
                    nvptx.barrierSyncAligned(.work_group, null);
                    if (step + prefetch < steps) copier.copy(problem, schedule, next_refill);
                    cp_async.commitGroup();
                    if (comptime block_scales and chain_steps == 4 and a_fragments == 4) {
                        warp.multiplyBlock128SingleChain(problem, tile, cursor, &sums, stage, active);
                    } else {
                        const factors: BlockFactors = if (block_scales)
                            warp.tileFactors(problem, tile, cursor, stage)
                        else {};
                        inline for (0..chains) |chain| {
                            const b = loadB(stage, chain, warp.lanes);
                            warp.multiplyRows(&sums, b, undefined, {}, factors, stage, chain, 0, active);
                            warp.multiplyRows(&sums, b, undefined, {}, factors, stage, chain, 1, active);
                        }
                    }
                    stage = if (stages == 2) stage ^ 1 else if (stage == stages - 1) 0 else stage + 1;
                    if (stages != 2) {
                        refill_stage = if (refill_stage == stages - 1) 0 else refill_stage + 1;
                    }
                    if (cursor.k_tile + 1 == cursor.k_end) {
                        warp.addWarpSums(&sums, current);
                        const whole = cursor.whole(schedule) or
                            warp.addParts(problem, schedule, cursor, tile, &sums);
                        if (whole) {
                            warp.finish(problem, output, tile, &sums);
                        }
                        sums = @splat(@splat(@splat(0)));
                    }
                    cursor.next(schedule);
                    if (cursor.k_tile == cursor.k_begin and step + 1 < steps) {
                        tile = problem.tileAt(cursor.tile);
                        active = warp.activeFragments(problem, tile);
                    }
                }
                cp_async.waitAll();
                return;
            }
            var copier: Copier = .init(schedule);
            inline for (0..prefetch) |s| {
                if (s < steps) copier.copy(problem, schedule, s);
                cp_async.commitGroup();
            }
            const warp: Warp = .init();
            var cursor: Cursor = .init(schedule);
            var tile = problem.tileAt(cursor.tile);
            var active = warp.activeFragments(problem, tile);
            var scale_ptrs: AtomScalePtrs = warp.initAtomScalePtrs(problem, tile, cursor);
            var sums: Accumulators = @splat(@splat(@splat(0)));
            var stage: u32 = 0;
            var refill_stage: u32 = prefetch;
            var step: u32 = 0;
            while (step < steps) : (step += 1) {
                const current = stage;
                const atom_words = warp.loadAtomWords(problem, cursor, scale_ptrs);
                cp_async.waitGroup(prefetch - 1);
                nvptx.barrierSyncAligned(.work_group, null);
                if (comptime chains == 1 or a_fragments == 1) {
                    if (step + prefetch < steps) copier.copy(problem, schedule, refill_stage);
                    cp_async.commitGroup();
                }
                inline for (0..chains) |chain| {
                    const b = loadB(stage, chain, warp.lanes);
                    const columns = warp.atomColumnScales(atom_words, chain);
                    warp.multiplyRows(&sums, b, columns, atom_words, {}, stage, chain, 0, active);
                    if (comptime chains > 1 and a_fragments > 1) {
                        if (chain == 0) {
                            if (step + prefetch < steps) copier.copy(problem, schedule, refill_stage);
                            cp_async.commitGroup();
                        }
                    }
                    if (comptime a_fragments > 1) {
                        warp.multiplyRows(&sums, b, columns, atom_words, {}, stage, chain, 1, active);
                    }
                }
                stage = if (stage == stages - 1) 0 else stage + 1;
                refill_stage = if (refill_stage == stages - 1) 0 else refill_stage + 1;
                if (cursor.k_tile + 1 == cursor.k_end) {
                    warp.addWarpSums(&sums, current);
                    const whole = cursor.whole(schedule) or
                        warp.addParts(problem, schedule, cursor, tile, &sums);
                    if (whole) {
                        if (with_low_rank) warp.addLowRank(problem, output.low_rank, tile, &sums);
                        warp.finish(problem, output, tile, &sums);
                    }
                    sums = @splat(@splat(@splat(0)));
                }
                cursor.next(schedule);
                if (step + 1 < steps) {
                    if (cursor.k_tile == cursor.k_begin) {
                        tile = problem.tileAt(cursor.tile);
                        active = warp.activeFragments(problem, tile);
                        scale_ptrs = warp.initAtomScalePtrs(problem, tile, cursor);
                    } else {
                        scale_ptrs.advance();
                    }
                }
            }
            cp_async.waitAll();
        }

        /// Low-register global-to-shared copier for non-MXFP8 tiles. Keeps only `1 + halves`
        /// base pointers live across the K-loop (vs `a_passes + b_passes` in `Copier`) and uses
        /// a uniform interior-tile fast path with zero per-pass predication.
        const FastCopier = struct {
            cursor: Cursor,
            tile_m_offset: u32,
            tile_col_offset: u32,
            a_base: [*]addrspace(.global) const u8,
            b_base: [halves][*]addrspace(.global) const u8,
            valid: u32,
            chunk: u32,

            const all_valid: u32 = (@as(u32, 1) << (a_passes + b_passes)) - 1;

            inline fn init(schedule: Schedule) FastCopier {
                var copier: FastCopier = undefined;
                copier.cursor = .init(schedule);
                const tid = @workItemId(0);
                copier.chunk = swizzle(tid / row_chunks, tid % row_chunks);
                return copier;
            }

            inline fn start(copier: *FastCopier, problem: Problem) void {
                const tid = @workItemId(0);
                const row_in_pass = tid / row_chunks;
                const column = (tid % row_chunks) * 16;
                const tile = problem.tileAt(copier.cursor.tile);
                copier.tile_m_offset = tile.m_offset;
                copier.tile_col_offset = tile.column_offset;
                copier.valid = 0;
                const a_row0 = tile.m_offset + row_in_pass;
                copier.a_base = problem.a + @as(u64, @min(a_row0, problem.m - 1)) * problem.a_stride + column;
                inline for (0..a_passes) |pass| {
                    const row = a_row0 + @as(u32, pass) * copy_rows;
                    copier.valid |= @as(u32, @intFromBool(row < problem.m)) << pass;
                }
                inline for (0..halves) |h| {
                    const b_row0 = tile.b_rows[h] + row_in_pass;
                    copier.b_base[h] = problem.b[h] +
                        @as(u64, @min(b_row0, problem.columns - 1)) * problem.b_stride + column;
                }
                inline for (0..b_passes) |pass| {
                    const half = pass / (b_passes / 2);
                    const row = tile.b_rows[half] + row_in_pass +
                        @as(u32, pass % (b_passes / 2)) * copy_rows;
                    const valid: u32 = @intFromBool(row < problem.columns);
                    copier.valid |= valid << (a_passes + pass);
                }
            }

            inline fn copy(copier: *FastCopier, problem: Problem, schedule: Schedule, stage: u32) void {
                if (copier.cursor.k_tile == copier.cursor.k_begin) copier.start(problem);
                const tid = @workItemId(0);
                const column = tid % row_chunks;
                const inside = (block_scales and tile_k <= scale_group) or
                    copier.cursor.k_tile * tile_k + column * 16 < problem.k;
                const offset: u64 = if (inside) copier.cursor.k_tile * tile_k else 0;
                const a_chunks = layout.stages[stage].a[copier.chunk..];
                const b_chunks = layout.stages[stage].b[copier.chunk..];
                const a_step: u64 = @as(u64, copy_rows) * problem.a_stride;
                const b_step: u64 = @as(u64, copy_rows) * problem.b_stride;
                if (inside and copier.valid == all_valid) {
                    var a_ptr = copier.a_base + offset;
                    inline for (0..a_passes) |pass| {
                        cp_async.copy(
                            .cache_global_level,
                            &a_chunks[pass * copy_rows * row_chunks],
                            @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(a_ptr))),
                        );
                        if (pass + 1 < a_passes) a_ptr += a_step;
                    }
                    if (halves == 1) {
                        var b_ptr = copier.b_base[0] + offset;
                        inline for (0..b_passes) |pass| {
                            cp_async.copy(
                                .cache_global_level,
                                &b_chunks[pass * copy_rows * row_chunks],
                                @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(b_ptr))),
                            );
                            if (pass + 1 < b_passes) b_ptr += b_step;
                        }
                    } else {
                        inline for (0..2) |half| {
                            var b_ptr = copier.b_base[half] + offset;
                            inline for (0..b_passes / 2) |p| {
                                const rows = half * half_rows + p * copy_rows;
                                cp_async.copy(
                                    .cache_global_level,
                                    &b_chunks[rows * row_chunks],
                                    @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(b_ptr))),
                                );
                                if (p + 1 < b_passes / 2) b_ptr += b_step;
                            }
                        }
                    }
                } else {
                    inline for (0..a_passes) |pass| {
                        const ok = inside and (copier.valid >> pass) & 1 != 0;
                        const src = if (ok) copier.a_base + @as(u64, pass) * a_step + offset else copier.a_base;
                        cp_async.copyZeroFill(
                            .cache_global_level,
                            &a_chunks[pass * copy_rows * row_chunks],
                            @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(src))),
                            if (ok) 16 else 0,
                        );
                    }
                    inline for (0..b_passes) |pass| {
                        const ok = inside and (copier.valid >> (a_passes + pass)) & 1 != 0;
                        const half = pass / (b_passes / 2);
                        const p = pass % (b_passes / 2);
                        const rows = half * half_rows + p * copy_rows;
                        const base = if (halves == 1) copier.b_base[0] else copier.b_base[half];
                        const row_off: u64 = if (halves == 1) @as(u64, pass) * b_step else @as(u64, p) * b_step;
                        const src = if (ok) base + row_off + offset else base;
                        cp_async.copyZeroFill(
                            .cache_global_level,
                            &b_chunks[rows * row_chunks],
                            @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(src))),
                            if (ok) 16 else 0,
                        );
                    }
                }
                if (block_scales) copier.copyScales(problem, stage);
                copier.cursor.next(schedule);
            }

            inline fn copyScales(copier: *const FastCopier, problem: Problem, stage: u32) void {
                const tid = @workItemId(0);
                const first_block = copier.cursor.firstBlock();
                const blocks = problem.k / scale_group;
                const scales = problem.scales;
                if (tid < blocks_per_stage * a_scale_copies) {
                    const block = first_block + tid / a_scale_copies;
                    const first_row = (tid % a_scale_copies) * 4;
                    const row = copier.tile_m_offset + first_row;
                    const count: u32 = if (row < problem.m and block < blocks)
                        @min(problem.m - row, 4)
                    else
                        0;
                    const first = if (scales.a_atoms)
                        atomIndex(row, block, scales.a_blocks)
                    else
                        @as(u64, block) * scales.a_blocks + @as(u64, row) * scales.a_rows;
                    const target = &layout.a_scales[stage][tid / a_scale_copies];
                    if (scales.a_vectors and count == 4) {
                        const source: *addrspace(.global) const Chunk =
                            @ptrFromInt(scales.a + first * 4);
                        const chunk: *addrspace(.shared) Chunk =
                            @ptrCast(@alignCast(&target[first_row]));
                        cp_async.copy(.cache_all_levels, chunk, source);
                    } else {
                        inline for (0..4) |e| {
                            copyScale(
                                &target[first_row + e],
                                scales.a,
                                first + e * scales.a_rows,
                                scales.a_e8m0,
                                e < count,
                            );
                        }
                    }
                } else if (tid < (a_scale_copies + 2) * blocks_per_stage) {
                    const index = tid - blocks_per_stage * a_scale_copies;
                    const half = index % 2;
                    const block = first_block + index / 2;
                    const b_row = switch (kind) {
                        .store, .qk_rms_norm_rope => copier.tile_col_offset + half * half_rows,
                        .gated, .glu => copier.tile_col_offset,
                    };
                    copyScale(
                        &layout.b_scales[stage][index / 2][half],
                        pick(u64, scales.b, half),
                        problem.weightIndex(half, b_row, block),
                        pick(bool, scales.b_e8m0, half),
                        block < blocks,
                    );
                }
            }
        };

        /// A copy past the last row of A or B or past the end of k reads nothing and zero-fills its
        /// chunk (PTX ISA 9.7.10.28.3.1). With `k % 16 == 0`, no chunk crosses the end of k.
        const Copier = struct {
            cursor: Cursor,
            tile: Tile,
            a_sources: if (atom_scales) [*]addrspace(.global) const u8 else [a_passes][*]addrspace(.global) const u8,
            b_sources: if (atom_scales) [halves][*]addrspace(.global) const u8 else [b_passes][*]addrspace(.global) const u8,
            valid: u32,
            chunk: u32,

            inline fn init(schedule: Schedule) Copier {
                var copier: Copier = undefined;
                copier.cursor = .init(schedule);
                const tid = @workItemId(0);
                copier.chunk = swizzle(tid / row_chunks, tid % row_chunks);
                return copier;
            }

            inline fn start(copier: *Copier, problem: Problem) void {
                const tid = @workItemId(0);
                const column = (tid % row_chunks) * 16;
                copier.tile = problem.tileAt(copier.cursor.tile);
                copier.valid = 0;
                if (comptime atom_scales) {
                    const base_row = tid / row_chunks;
                    const a_row0 = copier.tile.m_offset + base_row;
                    copier.a_sources = problem.a + @as(u64, @min(a_row0, problem.m - 1)) * problem.a_stride + column;
                    inline for (0..a_passes) |pass| {
                        const row = a_row0 + @as(u32, pass) * copy_rows;
                        copier.valid |= @as(u32, @intFromBool(row < problem.m)) << pass;
                    }
                    const b_passes_per_half = b_passes / halves;
                    inline for (0..halves) |half| {
                        const b_row0 = copier.tile.b_rows[half] + base_row;
                        copier.b_sources[half] = problem.b[half] +
                            @as(u64, @min(b_row0, problem.columns - 1)) * problem.b_stride + column;
                        inline for (0..b_passes_per_half) |p| {
                            const pass = half * b_passes_per_half + p;
                            const row = b_row0 + @as(u32, p) * copy_rows;
                            copier.valid |= @as(u32, @intFromBool(row < problem.columns)) << (a_passes + pass);
                        }
                    }
                    return;
                }
                inline for (&copier.a_sources, 0..) |*source, pass| {
                    const row = copier.tile.m_offset + tid / row_chunks +
                        @as(u32, pass) * copy_rows;
                    copier.valid |= @as(u32, @intFromBool(row < problem.m)) << pass;
                    source.* = problem.a + @as(u64, @min(row, problem.m - 1)) * problem.a_stride +
                        column;
                }
                inline for (&copier.b_sources, 0..) |*source, pass| {
                    const half = pass / (b_passes / 2);
                    const row = copier.tile.b_rows[half] + tid / row_chunks +
                        @as(u32, pass % (b_passes / 2)) * copy_rows;
                    const valid: u32 = @intFromBool(row < problem.columns);
                    copier.valid |= valid << (a_passes + pass);
                    source.* = problem.b[half] +
                        @as(u64, @min(row, problem.columns - 1)) * problem.b_stride + column;
                }
            }

            inline fn refill(
                copier: *Copier,
                problem: Problem,
                schedule: Schedule,
                stage: u32,
            ) void {
                copier.copy(problem, schedule, stage);
                cp_async.mbarrierArriveNoinc(&full[stage]);
            }

            inline fn copy(copier: *Copier, problem: Problem, schedule: Schedule, stage: u32) void {
                if (copier.cursor.k_tile == copier.cursor.k_begin) copier.start(problem);
                const tid = @workItemId(0);
                const column = tid % row_chunks;
                const inside = (block_scales and tile_k <= scale_group) or
                    copier.cursor.k_tile * tile_k + column * 16 < problem.k;
                const offset: u64 = if (inside) @as(u64, copier.cursor.k_tile) * tile_k else 0;
                const a_chunks = layout.stages[stage].a[copier.chunk..];
                const b_chunks = layout.stages[stage].b[copier.chunk..];
                if (comptime atom_scales) {
                    const a_step: u64 = @as(u64, copy_rows) * problem.a_stride;
                    inline for (0..a_passes) |pass| {
                        const rows = pass * copy_rows;
                        const ok = inside and (copier.valid >> pass) & 1 != 0;
                        const src = if (ok) copier.a_sources + @as(u64, pass) * a_step + offset else copier.a_sources;
                        cp_async.copyZeroFill(
                            .cache_global_level,
                            &a_chunks[rows * row_chunks],
                            @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(src))),
                            if (ok) 16 else 0,
                        );
                    }
                    const b_step: u64 = @as(u64, copy_rows) * problem.b_stride;
                    const b_passes_per_half = b_passes / halves;
                    inline for (0..b_passes) |pass| {
                        const half = pass / b_passes_per_half;
                        const p = pass % b_passes_per_half;
                        const rows = if (halves == 2)
                            half * half_rows + p * copy_rows
                        else
                            pass * copy_rows;
                        const ok = inside and (copier.valid >> (a_passes + pass)) & 1 != 0;
                        const src = if (ok) copier.b_sources[half] + @as(u64, p) * b_step + offset else copier.b_sources[half];
                        cp_async.copyZeroFill(
                            .cache_global_level,
                            &b_chunks[rows * row_chunks],
                            @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(src))),
                            if (ok) 16 else 0,
                        );
                    }
                    copier.cursor.next(schedule);
                    return;
                }
                inline for (copier.a_sources, 0..) |source, pass| {
                    const rows = pass * copy_rows;
                    copier.copyChunk(&a_chunks[rows * row_chunks], source + offset, inside, pass);
                }
                inline for (copier.b_sources, 0..) |source, pass| {
                    const rows = pass / (b_passes / 2) * half_rows + (pass % (b_passes / 2)) * copy_rows;
                    copier.copyChunk(
                        &b_chunks[rows * row_chunks],
                        source + offset,
                        inside,
                        a_passes + pass,
                    );
                }
                if (block_scales) copier.copyScales(problem, stage);
                copier.cursor.next(schedule);
            }

            inline fn copyChunk(
                copier: *const Copier,
                target: *addrspace(.shared) Chunk,
                source: [*]addrspace(.global) const u8,
                inside: bool,
                comptime pass: u32,
            ) void {
                cp_async.copyZeroFill(
                    .cache_global_level,
                    target,
                    @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(source))),
                    if (inside and (copier.valid >> pass) & 1 != 0) 16 else 0,
                );
            }

            /// Copies the scales of the stage's scale groups, or zeros past the end of k or of A.
            inline fn copyScales(copier: *const Copier, problem: Problem, stage: u32) void {
                const tid = @workItemId(0);
                const first_block = copier.cursor.firstBlock();
                const blocks = problem.k / scale_group;
                const scales = problem.scales;
                if (tid < blocks_per_stage * a_scale_copies) {
                    const block = first_block + tid / a_scale_copies;
                    const first_row = (tid % a_scale_copies) * 4;
                    const row = copier.tile_m_offset + first_row;
                    const count: u32 = if (row < problem.m and block < blocks)
                        @min(problem.m - row, 4)
                    else
                        0;
                    const first = if (scales.a_atoms)
                        atomIndex(row, block, scales.a_blocks)
                    else
                        @as(u64, block) * scales.a_blocks + @as(u64, row) * scales.a_rows;
                    const target = &layout.a_scales[stage][tid / a_scale_copies];
                    if (scales.a_vectors and count == 4) {
                        const source: *addrspace(.global) const Chunk =
                            @ptrFromInt(scales.a + first * 4);
                        const chunk: *addrspace(.shared) Chunk =
                            @ptrCast(@alignCast(&target[first_row]));
                        cp_async.copy(.cache_all_levels, chunk, source);
                    } else {
                        inline for (0..4) |e| {
                            copyScale(
                                &target[first_row + e],
                                scales.a,
                                first + e * scales.a_rows,
                                scales.a_e8m0,
                                e < count,
                            );
                        }
                    }
                } else if (tid < (a_scale_copies + 2) * blocks_per_stage) {
                    const index = tid - blocks_per_stage * a_scale_copies;
                    const half = index % 2;
                    const block = first_block + index / 2;
                    const b_row = switch (kind) {
                        .store, .qk_rms_norm_rope => copier.tile_col_offset + half * half_rows,
                        .gated, .glu => copier.tile_col_offset,
                    };
                    copyScale(
                        &layout.b_scales[stage][index / 2][half],
                        pick(u64, scales.b, half),
                        problem.weightIndex(half, b_row, block),
                        pick(bool, scales.b_e8m0, half),
                        block < blocks,
                    );
                }
            }

            /// Copies the scale words of the stage's rows of A and B. The word of row `r` and 128
            /// values `w` lies at byte `512 * (r / 128 * k / 128 + w) + r % 32 * 16 + r % 128 / 32 * 4`.
            inline fn copyAtoms(copier: *const Copier, problem: Problem, stage: u32) void {
                const words = tile_k / mxfp8_atom_k;
                const rows = tile_m + tile_n;
                const row_atoms = problem.k / mxfp8_atom_k;
                const first_word = copier.cursor.k_tile * words;
                inline for (0..(words * rows + threads - 1) / threads) |pass| {
                    const index = @as(u32, pass) * threads + @workItemId(0);
                    if (index < words * rows) {
                        const word = index / rows;
                        const row = index % rows;
                        const in_a = row < tile_m;
                        const b_row = row -% tile_m;
                        const half = if (kind == .glu) b_row / half_rows else 0;
                        const global_row = if (in_a)
                            copier.tile.m_offset + row
                        else if (kind == .glu)
                            copier.tile.column_offset + b_row % half_rows
                        else
                            copier.tile.column_offset + b_row;
                        const k_word = first_word + word;
                        const limit = if (in_a) problem.m else problem.columns;
                        const atom = @as(u64, global_row / 128) * row_atoms + k_word;
                        const offset = atom * 512 + (global_row % 32) * 16 + (global_row % 128) / 32 * 4;
                        copyScale(
                            &layout.atoms[stage][word][row],
                            if (in_a) problem.scales.a else pick(u64, problem.scales.b, half),
                            offset / 4,
                            false,
                            k_word < row_atoms and global_row < limit,
                        );
                    }
                }
            }
        };

        /// Returns the index of the scale of `row` and scale group `group` in scale atoms with
        /// `spans` atoms per 128 rows, laid out as swizzled `fp8_block128` activation scales.
        inline fn atomIndex(row: u32, group: u32, spans: u32) u64 {
            const atom = @as(u64, row / 128) * spans + group / 4;
            return atom * 512 + (row % 32) * 16 + (row % 128) / 32 * 4 + group % 4;
        }

        /// A one-byte scale arrives in byte `address % 4` of the aligned word that holds it.
        inline fn copyScale(
            target: *addrspace(.shared) f32,
            base: u64,
            index: u64,
            one_byte: bool,
            exists: bool,
        ) void {
            const address = if (!exists) base else if (one_byte) base + index else base + index * 4;
            const source: *addrspace(.global) const f32 = @ptrFromInt(address & ~@as(u64, 3));
            const byte_size = @as(u32, @truncate(address % 4)) + 1;
            const size: u32 = if (!exists) 0 else if (one_byte) byte_size else @sizeOf(f32);
            cp_async.copyZeroFill(.cache_all_levels, target, source, size);
        }

        inline fn decodeByte(word: f32, address: u32) f32 {
            const bits: u32 = @bitCast(word);
            const byte: u32 = @as(u8, @truncate(bits >> @intCast((address & 3) * 8)));
            const shifted = byte << 23;
            return @bitCast(if (byte -% 1 >= 254) shifted | 0x0040_0000 else shifted);
        }

        inline fn swizzle(row: u32, column: u32) u32 {
            return row * row_chunks + (column ^ (((row % 8) * row_chunks) / 8));
        }

        inline fn bRow(warp_column: u32, comptime j: u32) u32 {
            return switch (kind) {
                .store, .qk_rms_norm_rope => warp_column * warp_n + j * 16,
                .gated, .glu => half_rows * (j / (warp_n / 32)) + warp_column * (warp_n / 2) +
                    (j % (warp_n / 32)) * 16,
            };
        }

        /// `ldmatrix` reads the 32 values of k step `s` at the chunks `a ^ 2 s` and `b ^ 2 s`. Each
        /// E4M3 fragment of `mma.m16n8k32` holds the bytes of a BF16 fragment of `mma.m16n8k16`, so
        /// the `ldmatrix` loads of BF16 fragments also load E4M3 fragments (PTX ISA 9.7.16.5.10).
        const Lanes = struct {
            a: u32,
            b: u32,
        };

        inline fn laneOffsets(warp_row: u32, warp_column: u32, lane: u32) Lanes {
            return .{
                .a = swizzle(warp_row + lane % 16, lane / 16),
                .b = swizzle(bRow(warp_column, 0) + lane % 8 + lane / 16 * 8, (lane / 8) % 2),
            };
        }

        inline fn loadA(
            stage: u32,
            comptime k_step: u32,
            comptime i: u32,
            lanes: Lanes,
        ) @Vector(4, u32) {
            var frag = nvptx.ldmatrix(.x4, false, &layout.stages[stage].a[
                (lanes.a ^ (k_step * 2)) + i * 16 * row_chunks
            ]);
            if (fast) {
                inline for (0..4) |w| frag[w] = configurations.preshiftE4m3x4(frag[w], preshift_a);
            }
            return frag;
        }

        const ChainB = [chain_steps][b_fragments]@Vector(2, u32);

        inline fn loadB(stage: u32, comptime chain: u32, lanes: Lanes) ChainB {
            var fragments: ChainB = undefined;
            inline for (&fragments, chain * chain_steps..) |*step_fragments, k_step| {
                inline for (0..b_fragments / 2) |j| {
                    var pair = nvptx.ldmatrix(.x4, false, &layout.stages[stage].b[
                        (lanes.b ^ (k_step * 2)) + (bRow(0, j) - bRow(0, 0)) * row_chunks
                    ]);
                    if (fast) {
                        inline for (0..4) |w| pair[w] = configurations.preshiftE4m3x4(pair[w], preshift_b);
                    }
                    step_fragments[j * 2] = .{ pair[0], pair[1] };
                    step_fragments[j * 2 + 1] = .{ pair[2], pair[3] };
                }
            }
            return fragments;
        }

        /// Work item `lane` holds the sums of rows `lane / 4 + 8 h` and columns `lane % 4 * 2 + e`
        /// in element `2 h + e` of each fragment (PTX ISA 9.7.16.5.10).
        inline fn fragmentRow(comptime i: u32, comptime h: u32, lane: u32) u32 {
            return i * 16 + lane / 4 + h * 8;
        }

        inline fn owns(k_index: u32, comptime i: u32) bool {
            return k_warps == 1 or i % k_warps == k_index;
        }

        inline fn sumIndex(comptime i: u32, comptime j: u32, index: u32) u32 {
            return (i * b_fragments + j) * spatial_threads + index;
        }

        inline fn partIndex(slot: u32, comptime i: u32, comptime j: u32, index: u32) u64 {
            return @as(u64, slot) * (slot_floats / 4) + sumIndex(i, j, index);
        }

        /// In `addParts`, work item 0 of each work group publishes and acquires the parts with an
        /// `atom.acq_rel.gpu` between two `bar.sync`. The parts that other work groups stored
        /// therefore precede the `ld.global.cg` of `loadPart` (PTX ISA 8.8, 8.9.4).
        inline fn loadPart(
            part: *allowzero addrspace(.global) const @Vector(4, f32),
        ) @Vector(4, f32) {
            var x: f32 = undefined;
            var y: f32 = undefined;
            var z: f32 = undefined;
            var w: f32 = undefined;
            asm volatile ("ld.global.cg.v4.f32 {%[x], %[y], %[z], %[w]}, [%[p]];"
                : [x] "=f" (x),
                  [y] "=f" (y),
                  [z] "=f" (z),
                  [w] "=f" (w),
                : [p] "l" (part),
                : .{ .memory = true });
            return .{ x, y, z, w };
        }

        inline fn globalScale(base: u64, index: u32, stride: u32) f32 {
            const scale: *addrspace(.global) const f32 =
                @ptrFromInt(base + @as(u64, index) * stride * @sizeOf(f32));
            return scale.*;
        }

        /// Warp `w` multiplies the `k_steps` k steps of each k tile from k step `k_steps * k_index`
        /// on, where `k_index = w / spatial_warps`. With `k_warps > 1`, warp `w` computes warp tile
        /// `(w + w / 4 * warps_n) % spatial_warps` in place of warp tile `w`. Warps `w` and `w + 4`
        /// therefore multiply different rows of A when the tile has two rows of warp tiles.
        const Warp = struct {
            lane: u32,
            /// The index of the work item among the work items of the warp tiles with `k_index` 0.
            index: u32,
            m: u32,
            n: u32,
            k_index: u32,
            lanes: Lanes,
            box: u32,

            inline fn init() Warp {
                const tid = @workItemId(0);
                const lane = tid % 32;
                const k_index = tid / 32 / spatial_warps;
                const warp_index = tid / 32;
                const spatial = if (k_warps == 1)
                    warp_index
                else
                    (warp_index + warp_index / 4 * warps_n) % spatial_warps;
                const warp_row = spatial / warps_n * warp_m;
                const warp_column = spatial % warps_n;
                const lanes = laneOffsets(warp_row, warp_column, lane);
                return .{
                    .lane = lane,
                    .index = spatial * 32 + lane,
                    .m = warp_row,
                    .n = warp_column,
                    .k_index = k_index,
                    .lanes = .{
                        .a = lanes.a ^ ((k_index * k_steps) * 2),
                        .b = lanes.b ^ ((k_index * k_steps) * 2),
                    },
                    .box = if (halves == 2) 0 else warp_column * warp_n / half_rows,
                };
            }

            /// Adds the warp sums of the warp tile in k order through stage `stage`, `pass_rows` A
            /// fragment rows at a time. Every warp has read the stage, and no copy refills the
            /// stage before the next step. Afterwards the warp that owns a row holds its sums.
            inline fn addWarpSums(warp: Warp, sums: *Accumulators, stage: u32) void {
                if (k_warps == 1) return;
                const buffer: *addrspace(.shared) WarpSums = @ptrCast(&layout.stages[stage]);
                inline for (0..a_fragments / pass_rows) |pass| {
                    nvptx.barrierSyncAligned(.work_group, null);
                    inline for (sums[pass * pass_rows ..][0..pass_rows], 0..) |row, r| {
                        const owner = (pass * pass_rows + r) % k_warps;
                        if (warp.k_index != owner) {
                            const slot = if (warp.k_index < owner) warp.k_index else warp.k_index - 1;
                            inline for (row, 0..) |fragment, j| {
                                buffer[slot][sumIndex(r, j, warp.index)] = fragment;
                            }
                        }
                    }
                    nvptx.barrierSyncAligned(.work_group, null);
                    inline for (sums[pass * pass_rows ..][0..pass_rows], 0..) |*row, r| {
                        const owner = (pass * pass_rows + r) % k_warps;
                        if (warp.k_index == owner) {
                            inline for (row, 0..) |*fragment, j| {
                                var total = if (owner == 0)
                                    fragment.*
                                else
                                    buffer[0][sumIndex(r, j, warp.index)];
                                inline for (1..k_warps) |other| {
                                    total += if (other == owner)
                                        fragment.*
                                    else
                                        buffer[if (other < owner) other else other - 1][
                                            sumIndex(r, j, warp.index)
                                        ];
                                }
                                fragment.* = total;
                            }
                        }
                    }
                }
                nvptx.barrierSyncAligned(.work_group, null);
            }

            inline fn activeFragments(warp: Warp, problem: Problem, tile: Tile) u32 {
                const rows = (problem.m -| tile.m_offset) -| warp.m;
                return @min(a_fragments, (rows + 15) / 16);
            }

            /// Returns the index of the scale group of the warp's chains within the k tile.
            inline fn localBlock(warp: Warp) u32 {
                return warp.k_index * k_steps * 32 / scale_group;
            }

            /// Returns the scale products of the rows of each A fragment row with each half of B.
            /// Rows of a work item lie 8 apart, so their one-byte scales share one position in a
            /// word. The chains of a warp in one k tile lie in one K block and share the products.
            inline fn tileFactors(
                warp: Warp,
                problem: Problem,
                tile: Tile,
                cursor: Cursor,
                stage: u32,
            ) BlockFactors {
                const scales = problem.scales;
                const block = cursor.firstBlock() + warp.localBlock();
                var weights: [halves]f32 = undefined;
                inline for (&weights, 0..) |*weight, half| {
                    const slot = warp.box + @as(u32, half);
                    const word = layout.b_scales[stage][warp.localBlock()][slot];
                    var w = if (pick(bool, scales.b_e8m0, slot)) one_byte: {
                        const row = @min(pick(u32, tile.b_rows, slot), problem.columns - 1);
                        const tile_row = row / scale_group;
                        const address = @as(u32, @truncate(pick(u64, scales.b, slot))) +%
                            tile_row *% pick(u32, scales.b_rows, slot) +%
                            block *% pick(u32, scales.b_blocks, slot);
                        break :one_byte decodeByte(word, address);
                    } else word;
                    if (fast) w *= preshift_b_scale;
                    weight.* = w;
                }
                var factors: BlockFactors = undefined;
                if (scales.a_e8m0) {
                    const first_row = tile.m_offset + warp.m + warp.lane / 4;
                    const a_address = if (scales.a_atoms)
                        @as(u32, @truncate(scales.a)) +% block
                    else
                        @as(u32, @truncate(scales.a)) +% block *% scales.a_blocks +%
                            first_row *% scales.a_rows;
                    const shift: u5 = @intCast((a_address & 3) * 8);
                    inline for (&factors, 0..) |*row_factors, i| {
                        inline for (0..2) |h| {
                            const row = warp.m + fragmentRow(i, h, warp.lane);
                            const word = layout.a_scales[stage][warp.localBlock()][row];
                            var scale_a = e8m0ToF32Fast(@truncate(@as(u32, @bitCast(word)) >> shift));
                            if (fast) scale_a *= preshift_a_scale;
                            inline for (row_factors, weights) |*pair, weight| pair[h] = scale_a * weight;
                        }
                    }
                } else {
                    inline for (&factors, 0..) |*row_factors, i| {
                        inline for (0..2) |h| {
                            const row = warp.m + fragmentRow(i, h, warp.lane);
                            var scale_a = layout.a_scales[stage][warp.localBlock()][row];
                            if (fast) scale_a *= preshift_a_scale;
                            inline for (row_factors, weights) |*pair, weight| pair[h] = scale_a * weight;
                        }
                    }
                }
                return factors;
            }

            inline fn shuffleIdxU32(x: u32, src_lane: u32) u32 {
                const clamp: nvptx.ShuffleClamp = .{ .clamp = 31, .segment_mask = 0 };
                return nvptx.shflSync(.idx, u32, x, src_lane, clamp, .all);
            }

            inline fn shuffleXorU32(x: u32, lane_mask: u32) u32 {
                const clamp: nvptx.ShuffleClamp = .{ .clamp = 31, .segment_mask = 0 };
                return nvptx.shflSync(.bfly, u32, x, lane_mask, clamp, .all);
            }

            inline fn prmt(a: u32, b: u32, comptime selector: u32) u32 {
                return asm (std.fmt.comptimePrint("prmt.b32 %[d], %[a], %[b], 0x{x};", .{selector})
                    : [d] "=r" (-> u32),
                    : [a] "r" (a),
                      [b] "r" (b),
                );
            }

            /// Fast branchless E8M0-to-F32 decode: shifts `b << 23` and sets bit 22 (`0x0040_0000`)
            /// for both special cases `b == 0` (`2^-127` subnormal) and `b == 255` (quiet NaN).
            inline fn e8m0ToF32Fast(byte: u8) f32 {
                const b: u32 = byte;
                const shifted = b << 23;
                const bits: u32 = if (b -% 1 >= 254) shifted | 0x0040_0000 else shifted;
                return @bitCast(bits);
            }

            /// Fast branchless E8M0-to-BF16 decode: every E8M0 byte (2^-127..2^127, NaN) has 0
            /// mantissa bits and converts bit-exact to BF16 (`b << 7`, setting bit 6 `0x0040` for
            /// both special cases `b == 0` subnormal `2^-127` and `b == 255` quiet NaN).
            inline fn e8m0ToBf16Fast(byte: u8) u16 {
                const b: u32 = byte;
                const shifted = b << 7;
                const bits: u32 = if (b -% 1 >= 254) shifted | 0x0040 else shifted;
                return @truncate(bits);
            }

            inline fn localKWord(warp: Warp) u32 {
                return if (k_warps == 1) 0 else (warp.k_index * k_steps) / 4;
            }

            inline fn localKByte0(warp: Warp) u32 {
                return if (k_warps == 1) 0 else (warp.k_index * k_steps) % 4;
            }

            /// Computes per-tile warp-cooperative pointers into the 512-byte MXFP8 scale atoms.
            /// Lane `l` (`0..31`) owns rows `l` (and `l + 32` when `warp_m == 64`) of A and columns
            /// `l` (and `l + 32` when `warp_n == 64`, or `up`/`gate` col `l` for `.glu`) of B.
            /// Rows `l` and `l + 32` are adjacent 32-bit words in the 512-byte atom layout, so
            /// each lane loads its scales for all 4 chains with one coalesced 64-bit load.
            inline fn initAtomScalePtrs(
                warp: Warp,
                problem: Problem,
                tile: Tile,
                cursor: Cursor,
            ) AtomScalePtrs {
                const row_atoms = (problem.k + mxfp8_atom_k - 1) / mxfp8_atom_k;
                const k_word = cursor.k_tile * (tile_k / mxfp8_atom_k) + warp.localKWord();
                const a_row_start = tile.m_offset + warp.m;
                const a_atom_row = a_row_start / 128;
                const m32 = (a_row_start % 128) / 32;
                const a_lane_base = warp.lane * 16 + m32 * 4;
                const a_addr = problem.scales.a + (@as(u64, a_atom_row) * row_atoms + k_word) * 512 + a_lane_base;

                const col_start = tile.column_offset + warp.n * (warp_n / halves);
                const b_valid = col_start < problem.columns;
                const safe_col = @min(col_start, problem.columns - 1);
                const b_atom_row = safe_col / 128;
                const n32 = (safe_col % 128) / 32;
                const b_lane_base = warp.lane * 16 + n32 * 4;
                const b_off = (@as(u64, b_atom_row) * row_atoms + k_word) * 512 + b_lane_base;
                var b_ptrs: [halves][*]addrspace(.global) const u8 = undefined;
                inline for (&b_ptrs, 0..) |*ptr, h| {
                    ptr.* = @ptrFromInt(problem.scales.b[h] + b_off);
                }
                return .{
                    .a = @ptrFromInt(a_addr),
                    .b = b_ptrs,
                    .b_valid = b_valid,
                    .a_row_bit = if (tile_m == 16) (tile.m_offset & 16) else {},
                };
            }

            /// Preloads the 4-chain E8M0 scale words of A and B cooperatively across the 32 lanes
            /// once per K-tile (before waiting on `full[stage]`). Only 2 global loads per lane per
            /// K-tile (1x `LDG.64` for A, 1x `LDG.64` or 2x `LDG.32` for B), zero SMEM.
            inline fn loadAtomWords(
                warp: Warp,
                problem: Problem,
                cursor: Cursor,
                ptrs: AtomScalePtrs,
            ) AtomWords {
                if (tile_k > mxfp8_atom_k) {
                    const row_atoms = (problem.k + mxfp8_atom_k - 1) / mxfp8_atom_k;
                    const k_word = cursor.k_tile * (tile_k / mxfp8_atom_k) + warp.localKWord();
                    if (k_word >= row_atoms) return .{ .a = @splat(0), .b = @splat(0), .a_row_bit = ptrs.a_row_bit };
                }
                var a_words: [a_scale_words]u32 = undefined;
                if (a_scale_words == 2) {
                    const pair_ptr: *addrspace(.global) const @Vector(2, u32) = @ptrCast(@alignCast(ptrs.a));
                    const pair = pair_ptr.*;
                    a_words = .{ pair[0], pair[1] };
                } else {
                    const word_ptr: *addrspace(.global) const u32 = @ptrCast(@alignCast(ptrs.a));
                    a_words = .{word_ptr.*};
                }
                var b_words: [b_scale_words]u32 = @splat(0);
                if (ptrs.b_valid) {
                    if (kind == .glu) {
                        const p0: *addrspace(.global) const u32 = @ptrCast(@alignCast(ptrs.b[0]));
                        const p1: *addrspace(.global) const u32 = @ptrCast(@alignCast(ptrs.b[1]));
                        b_words = .{ p0.*, p1.* };
                    } else if (b_scale_words == 2) {
                        const pair_ptr: *addrspace(.global) const @Vector(2, u32) = @ptrCast(@alignCast(ptrs.b[0]));
                        const pair = pair_ptr.*;
                        b_words = .{ pair[0], pair[1] };
                    } else {
                        const word_ptr: *addrspace(.global) const u32 = @ptrCast(@alignCast(ptrs.b[0]));
                        b_words = .{word_ptr.*};
                    }
                }
                return .{ .a = a_words, .b = b_words, .a_row_bit = ptrs.a_row_bit };
            }

            /// Decodes 1-2 E8M0 B column scales per lane as bit-exact BF16, packs adjacent even/odd
            /// column pairs via one `shfl.sync.bfly(1)` + `prmt`, broadcasts packed `bf16x2` pairs via
            /// `shfl.sync.idx` (-37.5% loop shuffles, -8..11 regs), and unpacks to FP32 once per chain.
            inline fn atomColumnScales(
                warp: Warp,
                atoms: AtomWords,
                comptime chain: u32,
            ) [b_fragments][2]f32 {
                const shift: u5 = @intCast((warp.localKByte0() + chain) * 8);
                var packed_pairs: [b_scale_words]u32 = undefined;
                if (b_scale_words == 2) {
                    const sb0: u32 = e8m0ToBf16Fast(@truncate(atoms.b[0] >> shift));
                    const sb1: u32 = e8m0ToBf16Fast(@truncate(atoms.b[1] >> shift));
                    const both = sb0 | (sb1 << 16);
                    const partner = shuffleXorU32(both, 1);
                    packed_pairs[0] = prmt(both, partner, 0x5410);
                    packed_pairs[1] = prmt(both, partner, 0x7632);
                } else {
                    const sb0: u32 = e8m0ToBf16Fast(@truncate(atoms.b[0] >> shift));
                    const partner = shuffleXorU32(sb0, 1);
                    packed_pairs[0] = prmt(sb0, partner, 0x5410);
                }
                var scales: [b_fragments][2]f32 = undefined;
                const quad_col = (warp.lane % 4) * 2;
                inline for (0..b_fragments) |j| {
                    const src = packed_pairs[j / 4];
                    const base: u32 = @as(u32, (j % 4) * 8) + quad_col;
                    const pair: nvptx.Bf16x2 = @fromBackingInt(shuffleIdxU32(src, base));
                    var u = pair.toF32();
                    if (fast) {
                        u[0] *= preshift_b_scale;
                        u[1] *= preshift_b_scale;
                    }
                    scales[j] = .{ u[0], u[1] };
                }
                return scales;
            }

            /// Decodes 1 E8M0 A row scale per lane as bit-exact BF16, packs rows `(r, r + 8)` via
            /// `shfl.sync.bfly(8)`, broadcasts via `shfl.sync.idx`, and unpacks once per part.
            inline fn atomPartRowScales(
                warp: Warp,
                atoms: AtomWords,
                comptime chain: u32,
                comptime part: u32,
            ) [@max(1, a_fragments / 2)][2]f32 {
                const shift: u5 = @intCast((warp.localKByte0() + chain) * 8);
                const word_idx = if (a_scale_words == 2) part else 0;
                const sa: u32 = e8m0ToBf16Fast(@truncate(atoms.a[word_idx] >> shift));
                const partner = shuffleXorU32(sa, 8);
                const packed_pair = prmt(sa, partner, 0x5410);
                const rows = @max(1, a_fragments / 2);
                const lane_row = warp.lane / 4;
                const row_off: u32 = if (tile_m == 16) atoms.a_row_bit else 0;
                var out: [rows][2]f32 = undefined;
                inline for (0..rows) |r| {
                    const i = part * rows + r;
                    const base: u32 = row_off + @as(u32, (i % 2) * 16) + lane_row;
                    const pair: nvptx.Bf16x2 = @fromBackingInt(shuffleIdxU32(packed_pair, base));
                    var u = pair.toF32();
                    if (fast) {
                        u[0] *= preshift_a_scale;
                        u[1] *= preshift_a_scale;
                    }
                    out[r] = .{ u[0], u[1] };
                }
                return out;
            }

            /// Single-chain 4-step (`k=128`) block128 multiply using exactly 32 `ldmatrix` (16 B +
            /// 16 A — zero redundant SMEM reads for optimal 290W TDP efficiency) and 128 scaling
            /// FFMAs (50% fewer than 2-step chains). Loads each row's two `a_scales` from SMEM once
            /// right before its 32 FFMAs, keeping only `weights` + `a_shift` live across QMMAs.
            inline fn multiplyBlock128SingleChain(
                warp: Warp,
                problem: Problem,
                tile: Tile,
                cursor: Cursor,
                sums: *Accumulators,
                stage: u32,
                active: u32,
            ) void {
                const scales = problem.scales;
                const block = cursor.firstBlock() + warp.localBlock();
                var weights: [halves]f32 = undefined;
                inline for (&weights, 0..) |*weight, half| {
                    const slot = warp.box + @as(u32, half);
                    const word = layout.b_scales[stage][warp.localBlock()][slot];
                    weight.* = if (pick(bool, scales.b_e8m0, slot)) one_byte: {
                        const row = @min(pick(u32, tile.b_rows, slot), problem.columns - 1);
                        const tile_row = row / scale_group;
                        const address = @as(u32, @truncate(pick(u64, scales.b, slot))) +%
                            tile_row *% pick(u32, scales.b_rows, slot) +%
                            block *% pick(u32, scales.b_blocks, slot);
                        break :one_byte decodeByte(word, address);
                    } else word;
                }
                const first_row = tile.m_offset + warp.m + warp.lane / 4;
                const a_address = if (scales.a_atoms)
                    @as(u32, @truncate(scales.a)) +% block
                else
                    @as(u32, @truncate(scales.a)) +% block *% scales.a_blocks +%
                        first_row *% scales.a_rows;
                const a_shift: u5 = @intCast((a_address & 3) * 8);

                const b = loadB(stage, 0, warp.lanes);
                inline for (sums, 0..) |*row, r| {
                    if (r < active) {
                        var partial: Partial = @splat(@splat(0));
                        inline for (b, 0..) |b_step, k_step| {
                            const a = loadA(stage, k_step, r, warp.lanes);
                            inline for (&partial, b_step) |*sum, fragment| {
                                sum.* = nvptx.mmaSync(mma_options, a, fragment, sum.*);
                            }
                        }
                        const w0 = layout.a_scales[stage][warp.localBlock()][warp.m + fragmentRow(r, 0, warp.lane)];
                        const w1 = layout.a_scales[stage][warp.localBlock()][warp.m + fragmentRow(r, 1, warp.lane)];
                        const sa0 = if (scales.a_e8m0)
                            e8m0ToF32Fast(@truncate(@as(u32, @bitCast(w0)) >> a_shift))
                        else
                            w0;
                        const sa1 = if (scales.a_e8m0)
                            e8m0ToF32Fast(@truncate(@as(u32, @bitCast(w1)) >> a_shift))
                        else
                            w1;
                        inline for (row, partial, 0..) |*sum, p, j| {
                            const weight = weights[j / half_fragments];
                            const f0 = sa0 * weight;
                            const f1 = sa1 * weight;
                            sum.* = @mulAdd(@Vector(4, f32), p, .{ f0, f0, f1, f1 }, sum.*);
                        }
                    }
                }
            }

            inline fn multiplyRows(
                warp: Warp,
                sums: *Accumulators,
                b: ChainB,
                columns: [b_fragments][2]f32,
                atom_words: AtomWords,
                block_factors: BlockFactors,
                stage: u32,
                comptime chain: u32,
                comptime part: u32,
                active: u32,
            ) void {
                const rows = @max(1, a_fragments / 2);
                const part_a_scales: if (atom_scales) [rows][2]f32 else void = if (atom_scales)
                    warp.atomPartRowScales(atom_words, chain, part)
                else {};
                inline for (sums[part * rows ..][0..rows], part * rows.., 0..) |*row, i, r| {
                    if (i < active) {
                        var partial: if (fast) PartialF16 else Partial = @splat(@splat(0));
                        inline for (b, chain * chain_steps..) |b_step, k_step| {
                            const a = loadA(stage, k_step, i, warp.lanes);
                            inline for (&partial, b_step) |*sum, fragment| {
                                sum.* = nvptx.mmaSync(
                                    if (fast) mma_f16_options else mma_options,
                                    a,
                                    fragment,
                                    sum.*,
                                );
                            }
                        }
                        if (atom_scales) {
                            const scale_a = part_a_scales[r];
                            // Software-pipeline factor FMULs (and F16->F32 unpacks in `fast`)
                            // one fragment ahead of FFMAs so conversion/FMUL latency is hidden
                            // behind 4 FFMAs.
                            var cur_factor: @Vector(4, f32) = .{
                                scale_a[0] * columns[0][0],
                                scale_a[0] * columns[0][1],
                                scale_a[1] * columns[0][0],
                                scale_a[1] * columns[0][1],
                            };
                            var cur_p: @Vector(4, f32) = if (fast) unpackF16x4(partial[0]) else partial[0];
                            inline for (0..b_fragments) |j| {
                                var next_factor: @Vector(4, f32) = undefined;
                                var next_p: @Vector(4, f32) = undefined;
                                if (j + 1 < b_fragments) {
                                    next_factor = .{
                                        scale_a[0] * columns[j + 1][0],
                                        scale_a[0] * columns[j + 1][1],
                                        scale_a[1] * columns[j + 1][0],
                                        scale_a[1] * columns[j + 1][1],
                                    };
                                    next_p = if (fast) unpackF16x4(partial[j + 1]) else partial[j + 1];
                                }
                                row[j] = @mulAdd(@Vector(4, f32), cur_p, cur_factor, row[j]);
                                if (j + 1 < b_fragments) {
                                    cur_factor = next_factor;
                                    cur_p = next_p;
                                }
                            }
                        } else if (!block_scales) {
                            inline for (row, partial) |*sum, p| {
                                sum.* += if (fast) unpackF16x4(p) else p;
                            }
                        } else {
                            inline for (row, partial, 0..) |*sum, p, j| {
                                const pair = block_factors[i][j / half_fragments];
                                const factor: @Vector(4, f32) =
                                    .{ pair[0], pair[0], pair[1], pair[1] };
                                const p_f32: @Vector(4, f32) = if (fast) unpackF16x4(p) else p;
                                sum.* = @mulAdd(@Vector(4, f32), p_f32, factor, sum.*);
                            }
                        }
                    }
                }
            }

            /// Writes the sums of a part of the tile to a slot. The last work group to finish a
            /// part takes the sum of all parts in k order and returns true.
            inline fn addParts(
                warp: Warp,
                problem: Problem,
                schedule: Schedule,
                cursor: Cursor,
                tile: Tile,
                sums: *Accumulators,
            ) bool {
                const tid = @workItemId(0);
                const index = warp.index;
                const first_stream_k_tile =
                    (cursor.tile - schedule.data_parallel_tiles) * schedule.k_tiles;
                const first = schedule.owner(first_stream_k_tile);
                const last = schedule.owner(first_stream_k_tile + schedule.k_tiles - 1);
                const rows = (problem.m - tile.m_offset) -| warp.m;
                const own = schedule.slot(@workGroupId(0), first_stream_k_tile);
                inline for (sums, 0..) |row, i| {
                    if (i * 16 < rows and owns(warp.k_index, i)) {
                        inline for (row, 0..) |fragment, j| {
                            schedule.workspace[partIndex(own, i, j, index)] = fragment;
                        }
                    }
                }
                nvptx.barrierSyncAligned(.work_group, null);
                if (tid == 0) {
                    const counter = &schedule.counters[cursor.tile - schedule.data_parallel_tiles];
                    const arrived = nvptx.atom(.gpu, .acq_rel, .add, counter, 1);
                    last_part = arrived == last - first;
                    if (last_part) counter.* = 0;
                }
                nvptx.barrierSyncAligned(.work_group, null);
                if (!last_part) return false;
                var work_group = first;
                while (work_group <= last) : (work_group += 1) {
                    const slot = schedule.slot(work_group, first_stream_k_tile);
                    inline for (sums, 0..) |*row, i| {
                        if (i * 16 < rows and owns(warp.k_index, i)) {
                            inline for (row, 0..) |*fragment, j| {
                                const source = &schedule.workspace[partIndex(slot, i, j, index)];
                                const part = loadPart(source);
                                fragment.* = if (work_group == first) part else fragment.* + part;
                            }
                        }
                    }
                }
                return true;
            }

            /// Multiplies each owned sum by `fp32(scale_a[row] * scale_b[column])`.
            /// Register `r` of a BF16 A fragment of `mma.m16n8k16` holds the k values
            /// `2 (lane % 4) + 8 (r / 2)` and the next one of row `lane / 4 + 8 (r % 2)`. Register
            /// `r` of a B fragment holds the same k values of column `lane / 4` (PTX ISA 9.7.16.5.8).
            inline fn addLowRank(
                warp: Warp,
                problem: Problem,
                low_rank: LowRank,
                tile: Tile,
                sums: *Accumulators,
            ) void {
                const low: [*]addrspace(.global) const u32 = @ptrFromInt(low_rank.low);
                const up: [*]addrspace(.global) const u32 = @ptrFromInt(low_rank.up);
                const words: u64 = low_rank.rank / 2;
                const first_row = tile.m_offset + warp.m;
                const first_column = tile.column_offset + warp.n * warp_n + warp.lane / 4;
                var step: u32 = 0;
                while (step < low_rank.rank / 16) : (step += 1) {
                    const word = step * 8 + warp.lane % 4;
                    var b: [b_fragments]@Vector(2, u32) = @splat(@splat(0));
                    inline for (&b, 0..) |*fragment, j| {
                        const column = first_column + j * 8;
                        if (column < problem.columns) {
                            const first = column * words + word;
                            fragment.* = .{ up[first], up[first + 4] };
                        }
                    }
                    inline for (sums, 0..) |*row_sums, i| {
                        if (owns(warp.k_index, i)) {
                            var a: @Vector(4, u32) = @splat(0);
                            inline for (0..4) |r| {
                                const row = first_row + fragmentRow(i, r % 2, warp.lane);
                                if (row < problem.m) a[r] = low[row * words + word + r / 2 * 4];
                            }
                            inline for (row_sums, b) |*sum, fragment| {
                                sum.* = nvptx.mmaSync(low_rank_mma, a, fragment, sum.*);
                            }
                        }
                    }
                }
            }

            inline fn applyScales(
                warp: Warp,
                problem: Problem,
                tile: Tile,
                sums: *Accumulators,
            ) void {
                const scales = problem.scales;
                var row_scales: [a_fragments][2]f32 = undefined;
                inline for (&row_scales, 0..) |*pair, i| {
                    inline for (pair, 0..) |*scale, h| {
                        const row = tile.m_offset + warp.m + fragmentRow(i, h, warp.lane);
                        var s: f32 = if (owns(warp.k_index, i))
                            globalScale(scales.a, @min(row, problem.m - 1), scales.a_rows)
                        else
                            0;
                        if (fast) s *= preshift_a_scale;
                        scale.* = s;
                    }
                }
                const quad = warp.lane % 4;
                const first_column = tile.column_offset + warp.n * (warp_n / halves) + quad * 2;
                inline for (0..b_fragments) |j| {
                    const half = j / half_fragments;
                    const column = first_column + (j % half_fragments) * 8;
                    var column_scales: [2]f32 = undefined;
                    inline for (&column_scales, 0..) |*scale, e| {
                        const row = @min(column + e, problem.columns - 1);
                        var s = globalScale(scales.b[half], row, scales.b_rows[half]);
                        if (fast) s *= preshift_b_scale;
                        scale.* = s;
                    }
                    inline for (sums, row_scales, 0..) |*row, pair, i| {
                        if (owns(warp.k_index, i)) {
                            row[j] *= .{
                                pair[0] * column_scales[0],
                                pair[0] * column_scales[1],
                                pair[1] * column_scales[0],
                                pair[1] * column_scales[1],
                            };
                        }
                    }
                }
            }

            inline fn finish(
                warp: Warp,
                problem: Problem,
                output: Output,
                tile: Tile,
                sums: *Accumulators,
            ) void {
                if (variant.scaling == .rowwise) warp.applyScales(problem, tile, sums);
                if (kind == .qk_rms_norm_rope) {
                    storeQkRmsNormRope(output.qkv, problem, warp, tile, sums);
                    return;
                }
                if (kind == .glu and variant.scaling == .rowwise) {
                    switch (output.glu.activation) {
                        inline else => |activation| storeRowGlu(activation, output.glu, problem, warp, tile, sums),
                    }
                    return;
                }
                if (kind == .glu and atom_scales) {
                    switch (output.glu.activation) {
                        inline else => |activation| storeAtomGlu(
                            activation,
                            output.glu,
                            problem,
                            warp,
                            tile,
                            sums,
                        ),
                    }
                    return;
                }
                if (kind == .glu) {
                    switch (output.glu.activation) {
                        inline else => |activation| switch (output.glu.scale_format) {
                            inline else => |format| storeGlu(
                                activation,
                                format,
                                output.glu,
                                problem,
                                warp,
                                tile,
                                sums,
                            ),
                        },
                    }
                    return;
                }
                const first_row = tile.m_offset + warp.m;
                const first_column = tile.column_offset + warp.n * (warp_n / halves);
                switch (@as(epilogue.Activation, @fromBackingInt(@intCast(output.activation)))) {
                    inline else => |activation| store(
                        activation,
                        output,
                        problem,
                        first_row,
                        first_column,
                        warp.lane,
                        warp.k_index,
                        sums,
                    ),
                }
            }
        };

        /// Work item `q` of a quad receives word `q` of each work item of the quad, in their order.
        inline fn transposeQuad(x: [4]u32, quad: u32) Chunk {
            const upper = quad >= 2;
            var y = x;
            inline for (0..2) |e| {
                const got: u32 = @bitCast(warp_functions.shuffleXor(
                    @bitCast(if (upper) x[e] else x[e + 2]),
                    2,
                ));
                if (upper) y[e] = got else y[e + 2] = got;
            }
            const odd = quad % 2 == 1;
            var z = y;
            inline for (0..2) |e| {
                const got: u32 = @bitCast(warp_functions.shuffleXor(
                    @bitCast(if (odd) y[2 * e] else y[2 * e + 1]),
                    1,
                ));
                if (odd) z[2 * e] = got else z[2 * e + 1] = got;
            }
            return z;
        }

        inline fn storeChunk(out: [*]addrspace(.global) Chunk, index: u64, chunk: Chunk) void {
            asm volatile ("st.global.cs.v4.u32 [%[p]], {%[x], %[y], %[z], %[w]};"
                :
                : [p] "l" (out + index),
                  [x] "r" (chunk[0]),
                  [y] "r" (chunk[1]),
                  [z] "r" (chunk[2]),
                  [w] "r" (chunk[3]),
                : .{ .memory = true });
        }

        inline fn storeCodes(address: u64, words: @Vector(4, u32)) void {
            asm volatile ("st.global.cs.v2.u32 [%[p]], {%[x], %[y]};"
                :
                : [p] "l" (address),
                  [x] "r" (words[0]),
                  [y] "r" (words[1]),
                : .{ .memory = true });
        }

        /// Pairs the BF16 rounding of the sums with the GEMM store, which adds a zero bias.
        inline fn zPair(v: @Vector(4, f32), comptime h: u32) u32 {
            return bf16.pack(v[h * 2] + 0.0, v[h * 2 + 1] + 0.0);
        }

        /// The values of `h` are BF16 values, so the upper 16 bits of an amax hold all of its bits.
        var glu_amax: [if (kind == .glu and block_scales) tile_m else 0][warps_n]u16 addrspace(.shared) = undefined;
        /// Per-warp sum of squares for fusing head_dim=128 Q/K RMSNorm across warp pairs (0,1) and (2,3).
        var qkv_sq: [if (kind == .qk_rms_norm_rope) tile_m / warp_m else 0][2][8][warps_n]f32 addrspace(.shared) = undefined;

        /// Fused head_dim=128 Q/K RMSNorm + interleaved-pair RoPE + split to `q` / `kv` (and
        /// optional raw `z`). Assumes `attn_dim % 256 == 0`, so all 256 columns of a tile lie in
        /// one plane (`0=Q`, `1=K`, `2=V`) and form two complete 128-column heads across warp
        /// pairs `(0, 1)` and `(2, 3)`. Exact rounding matches `zig/kernels/norm/qk_rms_norm_rope.zig`.
        inline fn storeQkRmsNormRope(
            qkv: QkvOutput,
            problem: Problem,
            warp: Warp,
            tile: Tile,
            sums: *const Accumulators,
        ) void {
            const math = nvptx.math;
            const quad = warp.lane % 4;
            const lane_row = warp.lane / 4;
            const warp_m_idx = warp.m / warp_m;
            const plane = tile.column_offset / qkv.attn_dim;
            const col_in_plane_base = tile.column_offset - plane * qkv.attn_dim + warp.n * warp_n + quad * 8;
            const col_z_base = tile.column_offset + warp.n * warp_n + quad * 8;
            const q_ptr: [*]addrspace(.global) Chunk = @ptrFromInt(qkv.q);
            const kv_ptr: [*]addrspace(.global) Chunk = @ptrFromInt(qkv.kv);
            const f32_scales: [*]addrspace(.global) const f32 = @ptrFromInt(qkv.qk_scales);
            const bf16_scales: [*]addrspace(.global) const u16 = @ptrFromInt(qkv.qk_scales);
            const rope_ptr: [*]addrspace(.global) const @Vector(2, f32) = @ptrFromInt(qkv.rope);
            const attn_chunks: u64 = qkv.attn_dim / 8;
            const z_row_chunks: u64 = 3 * attn_chunks;
            const kv_row_chunks: u64 = 2 * attn_chunks;

            inline for (sums, 0..) |row_fragments, i| {
                var chunks: [2][2]Chunk = undefined;
                inline for (0..2) |h| {
                    inline for (0..2) |grp| {
                        var words: [4]u32 = undefined;
                        inline for (&words, grp * 4..) |*word, j| {
                            word.* = zPair(row_fragments[j], h);
                        }
                        chunks[h][grp] = transposeQuad(words, quad);
                    }
                    const row = tile.m_offset + warp.m + fragmentRow(i, h, warp.lane);
                    if (row < problem.m and qkv.z != 0) {
                        const z_ptr: [*]addrspace(.global) Chunk = @ptrFromInt(qkv.z);
                        const z_base = @as(u64, row) * z_row_chunks + col_z_base / 8;
                        storeChunk(z_ptr, z_base, chunks[h][0]);
                        storeChunk(z_ptr, z_base + 4, chunks[h][1]);
                    }
                }
                if (plane == 2) {
                    inline for (0..2) |h| {
                        const row = tile.m_offset + warp.m + fragmentRow(i, h, warp.lane);
                        if (row < problem.m) {
                            const kv_base = @as(u64, row) * kv_row_chunks + attn_chunks + col_in_plane_base / 8;
                            storeChunk(kv_ptr, kv_base, chunks[h][0]);
                            storeChunk(kv_ptr, kv_base + 4, chunks[h][1]);
                        }
                    }
                } else {
                    inline for (0..2) |h| {
                        var sq0: f32 = 0;
                        inline for (bf16.unpackChunk(chunks[h][0])) |v| {
                            const sq = bf16.round(math.mulF32(.nearest_even, .{}, v, v));
                            sq0 = math.addF32(.nearest_even, .{}, sq0, sq);
                        }
                        var sq1: f32 = 0;
                        inline for (bf16.unpackChunk(chunks[h][1])) |v| {
                            const sq = bf16.round(math.mulF32(.nearest_even, .{}, v, v));
                            sq1 = math.addF32(.nearest_even, .{}, sq1, sq);
                        }
                        sq0 = math.addF32(.nearest_even, .{}, sq0, warp_functions.shuffleXor(sq0, 1));
                        sq0 = math.addF32(.nearest_even, .{}, sq0, warp_functions.shuffleXor(sq0, 2));
                        sq1 = math.addF32(.nearest_even, .{}, sq1, warp_functions.shuffleXor(sq1, 1));
                        sq1 = math.addF32(.nearest_even, .{}, sq1, warp_functions.shuffleXor(sq1, 2));
                        const warp_sq = math.addF32(.nearest_even, .{}, sq0, sq1);
                        if (quad == 0) qkv_sq[warp_m_idx][h][lane_row][warp.n] = warp_sq;
                    }
                    nvptx.barrierSyncAligned(.work_group, null);
                    const head = col_in_plane_base / 128;
                    const scale = if (qkv.scales_bf16) bf16.toF32(bf16_scales[head]) else f32_scales[head];
                    const pair_base = warp.n & ~@as(u32, 1);
                    inline for (0..2) |h| {
                        const row = tile.m_offset + warp.m + fragmentRow(i, h, warp.lane);
                        if (row < problem.m) {
                            const total_sq = math.addF32(
                                .nearest_even,
                                .{},
                                qkv_sq[warp_m_idx][h][lane_row][pair_base],
                                qkv_sq[warp_m_idx][h][lane_row][pair_base + 1],
                            );
                            const mean = math.mulF32(.nearest_even, .{}, total_sq, 1.0 / 128.0);
                            const root = math.rsqrtApproxF32(true, math.addF32(.nearest_even, .{}, mean, qkv.eps));
                            const coeff = bf16.round(math.mulF32(.nearest_even, .{}, scale, root));
                            inline for (0..2) |grp| {
                                const col_plane = col_in_plane_base + @as(u32, grp) * 32;
                                const x = bf16.unpackChunk(chunks[h][grp]);
                                var y: [8]f32 = undefined;
                                inline for (&y, x) |*dst, input| {
                                    dst.* = bf16.round(math.mulF32(.nearest_even, .{}, input, coeff));
                                }
                                const first = col_plane % 128;
                                inline for (0..4) |p| {
                                    if (first + 2 * p + 1 < qkv.rope_width) {
                                        const turn = rope_ptr[(@as(u64, row) * qkv.rope_width + first) / 2 + p];
                                        const y0 = y[2 * p];
                                        const y1 = y[2 * p + 1];
                                        y[2 * p] = bf16.round(math.subF32(
                                            .nearest_even,
                                            .{},
                                            math.mulF32(.nearest_even, .{}, y0, turn[0]),
                                            math.mulF32(.nearest_even, .{}, y1, turn[1]),
                                        ));
                                        y[2 * p + 1] = bf16.round(math.addF32(
                                            .nearest_even,
                                            .{},
                                            math.mulF32(.nearest_even, .{}, y0, turn[1]),
                                            math.mulF32(.nearest_even, .{}, y1, turn[0]),
                                        ));
                                    }
                                }
                                const out_chunk = bf16.packChunk(y);
                                if (plane == 0) {
                                    storeChunk(q_ptr, @as(u64, row) * attn_chunks + col_plane / 8, out_chunk);
                                } else {
                                    storeChunk(kv_ptr, @as(u64, row) * kv_row_chunks + col_plane / 8, out_chunk);
                                }
                            }
                        }
                    }
                    nvptx.barrierSyncAligned(.work_group, null);
                }
            }
        }

        /// After `transposeQuad`, work item `q` of a quad holds 8 columns of `up` and `gate`, the
        /// quad holds the 32 columns of the warp tile, and the `warps_n` warp tiles of a row hold
        /// one scale block of 128 columns with swizzled `fp8_block128` activation scale atoms.
        inline fn storeGlu(
            comptime activation: GluActivation,
            comptime format: ScaleFormat,
            glu: GluOutput,
            problem: Problem,
            warp: Warp,
            tile: Tile,
            sums: *const Accumulators,
        ) void {
            const quad = warp.lane % 4;
            const column = tile.column_offset + warp.n * (warp_n / halves) + quad * 8;
            const scales: [*]addrspace(.global) fp8.Scale(format) = @ptrFromInt(glu.scales);
            const block = tile.column_offset / scale_group;
            inline for (sums, 0..) |row_fragments, i| {
                var row_products: [2]Chunk = undefined;
                inline for (&row_products, 0..) |*chunk, h| {
                    var up_pairs: [half_fragments]u32 = undefined;
                    var gate_pairs: [half_fragments]u32 = undefined;
                    inline for (&up_pairs, &gate_pairs, 0..) |*up_pair, *gate_pair, j| {
                        up_pair.* = zPair(row_fragments[j], h);
                        gate_pair.* = zPair(row_fragments[j + half_fragments], h);
                    }
                    const up = transposeQuad(up_pairs, quad);
                    const gate = transposeQuad(gate_pairs, quad);
                    const tile_row = warp.m + fragmentRow(i, h, warp.lane);
                    const row = tile.m_offset + tile_row;
                    if (row < problem.m) {
                        const index = (@as(u64, row) * glu.z_stride + column) / 8;
                        if (glu.z_up != 0) storeChunk(@ptrFromInt(glu.z_up), index, up);
                        if (glu.z_gate != 0) storeChunk(@ptrFromInt(glu.z_gate), index, gate);
                    }
                    var values: [8]f32 = undefined;
                    inline for (&values, bf16.unpackChunk(up), bf16.unpackChunk(gate)) |*value, u, g| {
                        value.* = switch (activation) {
                            .swiglu => swiglu(u, g, glu.limit),
                            .geglu_tanh => gegluTanh(u, g),
                        };
                    }
                    chunk.* = bf16.packChunk(values);
                    const amax = fp8.maxNanOverLanes(fp8.amaxOf(values), 4);
                    if (quad == 0) glu_amax[tile_row][warp.n] = @truncate(@as(u32, @bitCast(amax)) >> 16);
                }
                nvptx.barrierSyncAligned(.work_group, null);
                inline for (row_products, 0..) |chunk, h| {
                    const tile_row = warp.m + fragmentRow(i, h, warp.lane);
                    const row = tile.m_offset + tile_row;
                    var amax = bf16.toF32(glu_amax[tile_row][0]);
                    inline for (1..warps_n) |w| {
                        amax = fp8.maxNan(amax, bf16.toF32(glu_amax[tile_row][w]));
                    }
                    const scaling: fp8_swizzled.Scaling(format) = .init(amax);
                    var values: [16]f32 = @splat(0);
                    values[0..8].* = bf16.unpackChunk(chunk);
                    if (row < problem.m) {
                        storeCodes(
                            glu.codes + @as(u64, row) * glu.code_stride + column,
                            fp8_swizzled.scaledCodes(values, scaling.factor),
                        );
                    }
                    if (warp.n == 0 and quad == 0) {
                        const atom = row / 128 * glu.scale_spans + block / 4;
                        const offset = atom * 512 + (row % 32) * 16 + (row % 128) / 32 * 4 + block % 4;
                        scales[offset] = if (row < problem.m) scaling.scale else 0;
                    }
                }
            }
            nvptx.barrierSyncAligned(.work_group, null);
        }

        /// Stores the BF16 values of `h` to row `r` at `codes + 2 * r * code_stride`.
        inline fn storeRowGlu(
            comptime activation: GluActivation,
            glu: GluOutput,
            problem: Problem,
            warp: Warp,
            tile: Tile,
            sums: *const Accumulators,
        ) void {
            const quad = warp.lane % 4;
            const column = tile.column_offset + warp.n * (warp_n / halves) + quad * 8;
            inline for (sums, 0..) |row_fragments, i| {
                inline for (0..2) |h| {
                    var up_pairs: [half_fragments]u32 = undefined;
                    var gate_pairs: [half_fragments]u32 = undefined;
                    inline for (&up_pairs, &gate_pairs, 0..) |*up_pair, *gate_pair, j| {
                        up_pair.* = zPair(row_fragments[j], h);
                        gate_pair.* = zPair(row_fragments[j + half_fragments], h);
                    }
                    const up = transposeQuad(up_pairs, quad);
                    const gate = transposeQuad(gate_pairs, quad);
                    const row = tile.m_offset + warp.m + fragmentRow(i, h, warp.lane);
                    if (row < problem.m) {
                        const index = (@as(u64, row) * glu.z_stride + column) / 8;
                        if (glu.z_up != 0) storeChunk(@ptrFromInt(glu.z_up), index, up);
                        if (glu.z_gate != 0) storeChunk(@ptrFromInt(glu.z_gate), index, gate);
                        var values: [8]f32 = undefined;
                        inline for (&values, bf16.unpackChunk(up), bf16.unpackChunk(gate)) |*value, u, g| {
                            value.* = switch (activation) {
                                .swiglu => swiglu(u, g, glu.limit),
                                .geglu_tanh => gegluTanh(u, g),
                            };
                        }
                        const index_h = (@as(u64, row) * glu.code_stride + column) / 8;
                        storeChunk(@ptrFromInt(glu.codes), index_h, bf16.packChunk(values));
                    }
                }
            }
        }

        /// After `transposeQuad`, the quad holds the 32 columns of `h` of a warp tile, which form
        /// one MXFP8 scale block. The columns from `hidden` on hold zeros.
        inline fn storeAtomGlu(
            comptime activation: GluActivation,
            glu: GluOutput,
            problem: Problem,
            warp: Warp,
            tile: Tile,
            sums: *const Accumulators,
        ) void {
            const quad = warp.lane % 4;
            const column = tile.column_offset + warp.n * (warp_n / halves) + quad * 8;
            const scales: [*]addrspace(.global) fp8.Scale(.e8m0) = @ptrFromInt(glu.scales);
            const block = (tile.column_offset + warp.n * (warp_n / halves)) / 32;
            inline for (sums, 0..) |row_fragments, i| {
                inline for (0..2) |h| {
                    var up_pairs: [half_fragments]u32 = undefined;
                    var gate_pairs: [half_fragments]u32 = undefined;
                    inline for (&up_pairs, &gate_pairs, 0..) |*up_pair, *gate_pair, j| {
                        up_pair.* = zPair(row_fragments[j], h);
                        gate_pair.* = zPair(row_fragments[j + half_fragments], h);
                    }
                    const up = transposeQuad(up_pairs, quad);
                    const gate = transposeQuad(gate_pairs, quad);
                    const row = tile.m_offset + warp.m + fragmentRow(i, h, warp.lane);
                    if (row < problem.m) {
                        const index = (@as(u64, row) * glu.z_stride + column) / 8;
                        if (glu.z_up != 0) storeChunk(@ptrFromInt(glu.z_up), index, up);
                        if (glu.z_gate != 0) storeChunk(@ptrFromInt(glu.z_gate), index, gate);
                    }
                    var values: [16]f32 = @splat(0);
                    inline for (values[0..8], bf16.unpackChunk(up), bf16.unpackChunk(gate), 0..) |*value, u, g, e| {
                        const product = switch (activation) {
                            .swiglu => swiglu(u, g, glu.limit),
                            .geglu_tanh => gegluTanh(u, g),
                        };
                        value.* = if (row < problem.m and column + e < glu.hidden) product else 0;
                    }
                    const amax = fp8.maxNanOverLanes(fp8.amaxOf(values[0..8].*), 4);
                    const scaling: fp8_swizzled.Scaling(.e8m0) = .init(amax);
                    if (row < problem.m) {
                        storeCodes(
                            glu.codes + @as(u64, row) * glu.code_stride + column,
                            fp8_swizzled.scaledCodes(values, scaling.factor),
                        );
                    }
                    if (quad == 0) {
                        const atom = row / 128 * glu.scale_spans + block / 4;
                        scales[atom * 512 + (row % 32) * 16 + (row % 128) / 32 * 4 + block % 4] =
                            scaling.scale;
                    }
                }
            }
        }

        inline fn activateChunk(comptime activation: epilogue.Activation, chunk: Chunk) Chunk {
            if (activation == .none) return chunk;
            var values = bf16.unpackChunk(chunk);
            inline for (&values) |*value| value.* = epilogue.activate(activation, value.*);
            return bf16.packChunk(values);
        }

        /// `mxfp8` kernels add the BF16 or FP32 residual to the FP32 sums before the one rounding to
        /// BF16. Bit 3 of `e8m0` marks an FP32 residual.
        inline fn residualPair(output: Output, row: u32, column: u32, problem: Problem) @Vector(2, f32) {
            if (output.residual == 0 or row >= problem.m or column >= problem.columns) return @splat(0);
            const index = (@as(u64, row) * output.residual_stride + column) / 2;
            if (output.residual_f32) {
                const pairs: [*]addrspace(.global) const [2]f32 = @ptrFromInt(output.residual);
                return pairs[index];
            }
            const words: [*]addrspace(.global) const u32 = @ptrFromInt(output.residual);
            return bf16.unpack(words[index]);
        }

        inline fn biasPair(bias: u64, column: u32, columns: u32) @Vector(2, f32) {
            if (bias == 0 or column >= columns) return @splat(0);
            const words: [*]addrspace(.global) const u32 = @ptrFromInt(bias);
            return bf16.unpack(words[column / 2]);
        }

        /// After a transpose in the quad, work item `q` holds the 8 columns of fragment `4 s + q`
        /// of each group `s` of up to four fragments.
        inline fn store(
            comptime activation: epilogue.Activation,
            output: Output,
            problem: Problem,
            first_row: u32,
            first_column: u32,
            lane: u32,
            k_index: u32,
            sums: *const Accumulators,
        ) void {
            const quad = lane % 4;
            const residual: [*]allowzero addrspace(.global) const Chunk =
                @ptrFromInt(output.residual);
            inline for (sums, 0..) |row_fragments, i| {
                if (owns(k_index, i)) {
                    inline for (0..2) |h| {
                        const row = first_row + fragmentRow(i, h, lane);
                        var pairs: [half_fragments]u32 = undefined;
                        inline for (&pairs, 0..) |*pair, j| {
                            const v = row_fragments[j];
                            const column = first_column + @as(u32, j) * 8 + quad * 2;
                            const bias = biasPair(output.bias[0], column, problem.columns);
                            pair.* = switch (kind) {
                                .store => if (atom_scales) store: {
                                    const c = residualPair(output, row, column, problem);
                                    break :store bf16.pack(
                                        v[h * 2] + c[0] + bias[0],
                                        v[h * 2 + 1] + c[1] + bias[1],
                                    );
                                } else bf16.pack(v[h * 2] + bias[0], v[h * 2 + 1] + bias[1]),
                                .glu, .qk_rms_norm_rope => unreachable,
                                .gated => blk: {
                                    const g = row_fragments[j + half_fragments];
                                    const gate_bias = biasPair(output.bias[1], column, problem.columns);
                                    var gated: [2]f32 = undefined;
                                    inline for (&gated, 0..) |*value, e| {
                                        value.* = epilogue.gate(
                                            activation,
                                            bf16.round(g[h * 2 + e] + gate_bias[e]),
                                            bf16.round(v[h * 2 + e] + bias[e]),
                                        );
                                    }
                                    break :blk bf16.pack(gated[0], gated[1]);
                                },
                            };
                        }
                        inline for (0..(half_fragments + 3) / 4) |group_index| {
                            var words: [4]u32 = @splat(0);
                            inline for (&words, group_index * 4..) |*word, j| {
                                if (j < half_fragments) word.* = pairs[j];
                            }
                            var chunk = transposeQuad(words, quad);
                            const fragment = @as(u32, group_index) * 4 + quad;
                            const column = first_column + fragment * 8;
                            if (fragment < half_fragments and row < problem.m and
                                column < problem.columns)
                            {
                                if (kind == .store) chunk = activateChunk(activation, chunk);
                                if (!atom_scales and output.residual != 0) {
                                    chunk = epilogue.addChunk(
                                        chunk,
                                        residual[(@as(u64, row) * output.residual_stride + column) / 8],
                                    );
                                }
                                storeChunk(
                                    output.out,
                                    (@as(u64, row) * output.out_stride + column) / 8,
                                    chunk,
                                );
                            }
                        }
                    }
                }
            }
        }
    };
}

const negative_log2e: f32 = @bitCast(@as(u32, 0xbfb8_aa3b));
const gelu_linear: f32 = @bitCast(@as(u32, 0x4013_5761));
const gelu_cubic: f32 = @bitCast(@as(u32, 0x3dd2_d3e8));

/// The GLU products give the bits of the products of `glu_quantize.zig`. That file flushes the
/// subnormal operands of the multiply and the add of the sigmoid, which changes no result:
/// `ex2.approx.ftz` flushes a subnormal input and never returns a subnormal result, and a product
/// with a normal `g` and `log2(e)` is normal (PTX ISA 9.7.3.21, 9.7.3.13).
inline fn swiglu(up: f32, gate: f32, limit: f32) f32 {
    const math = nvptx.math;
    const g = @min(gate, limit);
    const u = @max(@min(up, limit), -limit);
    const exponent = math.mulF32(.nearest_even, .{}, g, negative_log2e);
    const power = math.ex2ApproxF32(true, exponent);
    const sigmoid = math.rcpApproxF32(true, math.addF32(.nearest_even, .{}, power, 1));
    const silu = bf16.round(math.mulF32(.nearest_even, .{}, g, sigmoid));
    return bf16.round(math.mulF32(.nearest_even, .{}, u, silu));
}

inline fn gegluTanh(up: f32, gate: f32) f32 {
    const math = nvptx.math;
    const square = math.mulF32(.nearest_even, .{}, gate, gate);
    const inner = math.fmaF32(.nearest_even, .{}, gelu_cubic, square, gelu_linear);
    const power = math.ex2ApproxF32(true, math.mulF32(.nearest_even, .{}, @abs(gate), inner));
    const reciprocal = math.rcpApproxF32(true, math.addF32(.nearest_even, .{}, power, 1));
    const magnitude = math.fmaF32(.nearest_even, .{}, reciprocal, -2, 1);
    const sign: f32 = if (gate < 0) -0.5 else 0.5;
    const half = math.fmaF32(.nearest_even, .{}, sign, magnitude, 0.5);
    const gelu = bf16.round(math.mulF32(.nearest_even, .{}, gate, half));
    return bf16.round(math.mulF32(.nearest_even, .{}, gelu, up));
}

/// Zero-workspace register-direct MXFP8 decode kernel for `m <= 16` (`16` B columns per CTA).
/// Uses coalesced 128-bit (`Chunk`) global loads covering 64 contiguous bytes per instruction
/// (`2` scale blocks of 32 bytes) followed by `shfl.xor(2)` so all 4 threads of a group hold
/// matching K-elements within each 32-element MXFP8 scale block.
pub const FewRowsMxfp8 = struct {
    const warps = configurations.mxfp8_few_rows_warps;
    const threads = configurations.mxfp8_few_rows_threads;
    const max_m = configurations.mxfp8_few_rows_max_m;
    const b_rows = configurations.mxfp8_few_rows_b_rows;
    const partial_stride = configurations.mxfp8_few_rows_partial_stride;
    const a_tiles = max_m / 8;
    const Pair = @Vector(2, u32);
    const Sums = @Vector(4, f32);
    const Partials = [warps][max_m][partial_stride]f32;

    const kernel_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
        .required_work_group_size = .{ .x = threads },
        .min_work_groups_per_sm = 2,
    } };

    extern var shared_storage: [0]u8 align(128) addrspace(.shared);

    inline fn e8m0ToF32Fast(byte: u8) f32 {
        const b: u32 = byte;
        const shifted = b << 23;
        const bits: u32 = if (b -% 1 >= 254) shifted | 0x0040_0000 else shifted;
        return @bitCast(bits);
    }

    inline fn shuffleIdx(x: f32, src_lane: u32) f32 {
        const clamp: nvptx.ShuffleClamp = .{ .clamp = 31, .segment_mask = 0 };
        return nvptx.shflSync(.idx, f32, x, src_lane, clamp, .all);
    }

    inline fn unpackTwoBlocks(v: Chunk, t: u32) [2]Pair {
        const hi = t >= 2;
        const send0: u32 = if (hi) v[0] else v[2];
        const send1: u32 = if (hi) v[1] else v[3];
        const got0: u32 = @bitCast(warp_functions.shuffleXor(@bitCast(send0), 2));
        const got1: u32 = @bitCast(warp_functions.shuffleXor(@bitCast(send1), 2));
        return if (hi)
            .{ .{ got0, got1 }, .{ v[2], v[3] } }
        else
            .{ .{ v[0], v[1] }, .{ got0, got1 } };
    }

    inline fn loadChunk(ptr: [*]addrspace(.global) const u8, offset: u32, in_k: bool, valid: bool) Chunk {
        if (!in_k or !valid) return @splat(0);
        const p: *addrspace(.global) const Chunk = @ptrCast(@alignCast(ptr + offset));
        return p.*;
    }

    inline fn loadScaleWord(ptr: u64, k_atom: u32, valid: bool) u32 {
        if (!valid) return 0;
        const p: *addrspace(.global) const u32 = @ptrFromInt(ptr + @as(u64, k_atom) * 512);
        return p.*;
    }

    inline fn scaleRowAddr(base: u64, row: u32, row_atoms: u32) u64 {
        return base + (@as(u64, row / 128) * row_atoms) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4;
    }

    const Loaded = struct {
        low: [2]Chunk,
        high: [2]Chunk,
        a: [a_tiles][2]Chunk,
        sb_low: u32,
        sb_high: u32,
        sa: [a_tiles]u32,
    };

    const Sources = struct {
        low: [*]addrspace(.global) const u8,
        high: [*]addrspace(.global) const u8,
        a: [a_tiles][*]addrspace(.global) const u8,
        sb_low: u64,
        sb_high: u64,
        sa: [a_tiles]u64,
        low_valid: bool,
        high_valid: bool,
        a_valid: [a_tiles]bool,
        k: u32,
        t: u32,

        inline fn load(s: Sources, k_atom: u32) Loaded {
            var out: Loaded = undefined;
            const base_col = k_atom * 128 + s.t * 16;
            // Issue both 64B halves of each 128B B cache line back-to-back before A and scales.
            inline for (0..2) |h| {
                const col = base_col + @as(u32, h) * 64;
                out.low[h] = loadChunk(s.low, col, col < s.k, s.low_valid);
            }
            inline for (0..2) |h| {
                const col = base_col + @as(u32, h) * 64;
                out.high[h] = loadChunk(s.high, col, col < s.k, s.high_valid);
            }
            inline for (0..2) |h| {
                const col = base_col + @as(u32, h) * 64;
                const in_k = col < s.k;
                inline for (0..a_tiles) |j| {
                    out.a[j][h] = loadChunk(s.a[j], col, in_k, s.a_valid[j]);
                }
            }
            out.sb_low = loadScaleWord(s.sb_low, k_atom, s.low_valid);
            out.sb_high = loadScaleWord(s.sb_high, k_atom, s.high_valid);
            inline for (0..a_tiles) |j| {
                out.sa[j] = loadScaleWord(s.sa[j], k_atom, s.a_valid[j]);
            }
            return out;
        }
    };

    inline fn multiply(loaded: Loaded, totals: *[a_tiles]Sums, t: u32) void {
        const lane0 = t * 8;
        const lane1 = t * 8 + 4;
        inline for (0..2) |h| {
            const low_blocks = unpackTwoBlocks(loaded.low[h], t);
            const high_blocks = unpackTwoBlocks(loaded.high[h], t);
            var a_blocks: [a_tiles][2]Pair = undefined;
            inline for (0..a_tiles) |j| a_blocks[j] = unpackTwoBlocks(loaded.a[j][h], t);
            inline for (0..2) |s| {
                const c = h * 2 + s;
                const shift: u5 = @intCast(c * 8);
                const sb_low = e8m0ToF32Fast(@truncate(loaded.sb_low >> shift));
                const sb_high = e8m0ToF32Fast(@truncate(loaded.sb_high >> shift));
                const b_frag: @Vector(4, u32) = .{
                    low_blocks[s][0],
                    high_blocks[s][0],
                    low_blocks[s][1],
                    high_blocks[s][1],
                };
                inline for (0..a_tiles) |j| {
                    const a_frag: @Vector(2, u32) = .{ a_blocks[j][s][0], a_blocks[j][s][1] };
                    const p = nvptx.mmaSync(mma_options, b_frag, a_frag, @as(Sums, @splat(0)));
                    const sa_lane = e8m0ToF32Fast(@truncate(loaded.sa[j] >> shift));
                    const sa0 = shuffleIdx(sa_lane, lane0);
                    const sa1 = shuffleIdx(sa_lane, lane1);
                    totals[j] = @mulAdd(Sums, p, .{
                        sb_low * sa0,
                        sb_low * sa1,
                        sb_high * sa0,
                        sb_high * sa1,
                    }, totals[j]);
                }
            }
        }
    }

    inline fn storeChunk(out: [*]addrspace(.global) Chunk, index: u64, chunk: Chunk) void {
        asm volatile ("st.global.cs.v4.u32 [%[p]], {%[x], %[y], %[z], %[w]};"
            :
            : [p] "l" (out + index),
              [x] "r" (chunk[0]),
              [y] "r" (chunk[1]),
              [z] "r" (chunk[2]),
              [w] "r" (chunk[3]),
            : .{ .memory = true });
    }

    pub fn storeKernel(
        a: [*]addrspace(.global) const u8,
        b: [*]addrspace(.global) const u8,
        scale_a: u64,
        scale_b: u64,
        out: [*]addrspace(.global) Chunk,
        bias: u64,
        residual: u64,
        _: u64,
        _: u64,
        a_stride: u32,
        b_stride: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        e8m0: u32,
        out_stride: u32,
        residual_stride: u32,
        m: u32,
        n: u32,
        k: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
    ) callconv(kernel_convention) void {
        @setEvalBranchQuota(20_000);
        const tid = @workItemId(0);
        const lane = tid % 32;
        const warp = tid / 32;
        const group_id = lane / 4;
        const t = lane % 4;
        const first_col = @workGroupId(0) * b_rows;
        const low_row = first_col + group_id;
        const high_row = low_row + 8;
        const row_atoms = (k + mxfp8_atom_k - 1) / mxfp8_atom_k;

        var sources: Sources = .{
            .low = b + @as(u64, @min(low_row, n - 1)) * b_stride,
            .high = b + @as(u64, @min(high_row, n - 1)) * b_stride,
            .a = undefined,
            .sb_low = scaleRowAddr(scale_b, @min(low_row, n - 1), row_atoms),
            .sb_high = scaleRowAddr(scale_b, @min(high_row, n - 1), row_atoms),
            .sa = undefined,
            .low_valid = low_row < n,
            .high_valid = high_row < n,
            .a_valid = undefined,
            .k = k,
            .t = t,
        };
        inline for (0..a_tiles) |j| {
            const a_row = @as(u32, j) * 8 + group_id;
            sources.a_valid[j] = a_row < m;
            const safe_a = @min(a_row, m - 1);
            sources.a[j] = a + @as(u64, safe_a) * a_stride;
            sources.sa[j] = scaleRowAddr(scale_a, safe_a, row_atoms);
        }

        var totals: [a_tiles]Sums = @splat(@splat(0));
        var k_turn = warp;
        var current = if (k_turn < row_atoms) sources.load(k_turn) else undefined;
        while (k_turn < row_atoms) : (k_turn += warps) {
            const next = if (k_turn + warps < row_atoms) sources.load(k_turn + warps) else undefined;
            multiply(current, &totals, t);
            current = next;
        }

        const partials: *addrspace(.shared) Partials = @ptrCast(&shared_storage);
        inline for (0..a_tiles) |j| {
            const a_row = @as(u32, j) * 8 + t * 2;
            partials[warp][a_row][group_id] = totals[j][0];
            partials[warp][a_row + 1][group_id] = totals[j][1];
            partials[warp][a_row][group_id + 8] = totals[j][2];
            partials[warp][a_row + 1][group_id + 8] = totals[j][3];
        }
        nvptx.barrierSyncAligned(.work_group, null);

        if (tid < max_m * 2) {
            const row = tid / 2;
            const chunk_idx = tid % 2;
            const col = first_col + chunk_idx * 8;
            if (row < m and col < n) {
                var vals: [8]f32 = @splat(0);
                inline for (0..warps) |w| {
                    inline for (0..8) |e| {
                        vals[e] += partials[w][row][chunk_idx * 8 + e];
                    }
                }
                if (residual != 0) {
                    if (e8m0 & 8 != 0) {
                        const res_f32: [*]addrspace(.global) const f32 = @ptrFromInt(residual);
                        const base = @as(u64, row) * residual_stride + col;
                        inline for (0..8) |e| vals[e] += res_f32[base + e];
                    } else {
                        const res_chunks: [*]addrspace(.global) const Chunk = @ptrFromInt(residual);
                        const r = bf16.unpackChunk(res_chunks[(@as(u64, row) * residual_stride + col) / 8]);
                        inline for (0..8) |e| vals[e] += r[e];
                    }
                }
                if (bias != 0) {
                    const bias_chunks: [*]addrspace(.global) const Chunk = @ptrFromInt(bias);
                    const bv = bf16.unpackChunk(bias_chunks[col / 8]);
                    inline for (0..8) |e| vals[e] += bv[e];
                }
                storeChunk(out, (@as(u64, row) * out_stride + col) / 8, bf16.packChunk(vals));
            }
        }
    }
};
