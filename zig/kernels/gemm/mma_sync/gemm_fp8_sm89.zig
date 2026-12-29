//! The kernels compute `C = A B^T` for E4M3 matrices `A` (`[m, k]`) and `B` (`[n, k]`) with FP32 or
//! E8M0 scales and BF16 outputs. Of `g` work groups, work group `i` computes the whole tiles `i`,
//! `i + g` and so on below `data_parallel_tiles`. Then the work group computes an even share of the
//! k tiles of the other tiles. The E4M3 `mma` of sm_89 accumulates with fewer bits than FP32, so a
//! `promoted` kernel adds each K-group to FP32 sums, while `fast_f32` accumulates `QMMA.F32`
//! directly across K and `fast_f16` uses preshifted `QMMA.F16` with two-level FP32 promotion.

const std = @import("std");
const nvptx = std.nvptx;
const cp_async = nvptx.cp_async;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const fp8 = hw_base.fp8;
const activations = @import("activations");
const glu_math = activations.glu;
const epilogue = activations.pointwise;
const fp8_swizzled = hw_base.fp8.swizzled;
const warp_functions = hw_base.warp;
const quad_store = @import("gemm_common").quad_store;
const configurations = configs.gemm.gemm_fp8_sm89;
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

pub const Epilogue = struct {
    activation: epilogue.Activation = .none,
    glu_activation: GluActivation = .swiglu,
    grouped: bool = false,
};

pub fn Gemm(
    comptime variant: Variant,
    comptime kind: Kind,
    comptime epilogue_spec: Epilogue,
    comptime tiling: Tiling,
) type {
    return struct {
        const block_scales = variant.scaling.isBlock128();
        const scale_is_e8m0 = variant.scaling.isE8m0();
        const atom_scales = variant.scaling == .mxfp8;
        const promoted = variant.accumulation == .promoted;
        const fast_f32 = variant.accumulation == .fast_f32;
        const fast_f16 = variant.accumulation == .fast_f16;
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
        const group_k_steps = if (atom_scales)
            1
        else if (fast_f32)
            k_steps
        else if (promoted)
            @min(k_steps, 4)
        else
            @min(k_steps, 2);
        const k_groups = k_steps / group_k_steps;
        // Overflow-proof E4M3 exponent preshift for `QMMA.16832.F16`:
        // Preshift B (weights) by `d_b = 8` (`1/256`) using the 4-op MSB specialization while
        // keeping activations A untouched (`d_a = 0`, preserving activation outliers and hoisting
        // preshift into `loadBStep` outside the A-fragment loop).
        // Worst-case all-448 dot product:
        // - `group_k_steps == 1` (`k=32`, MXFP8): `32 * 448 * 1.75 = 25,088 < 65,504` (FP16 max).
        // - `group_k_steps == 2` (`k=64`, block128/rowwise): `64 * 448 * 1.75 = 50,176 < 65,504`.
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
            if (fast_f32 and (block_scales or atom_scales)) {
                @compileError("fast_f32 accumulation is only supported for rowwise scaling");
            }
            if (k_steps % group_k_steps != 0 or k_steps * 32 > scale_group) {
                @compileError("the K steps of a warp lie in one K block");
            }
            if (warp_n % 32 != 0) @compileError("warp_n must be a multiple of 32");
            if (!atom_scales and a_fragments % 2 != 0) @compileError("a warp tile has two halves of A fragments");
            if (block_scales and threads < (a_scale_copies + 2) * blocks_per_stage) {
                @compileError("the work items copy the scales of A and of both halves of B");
            }
            if (atom_scales and (kind == .gated or tile_k % mxfp8_atom_k != 0)) {
                @compileError("mxfp8 kernels store whole scale atoms of each K-group");
            }
            const glu_tile = k_warps == 1 and half_fragments == 4 and
                (atom_scales or block_columns == scale_group) and
                (!(block_scales or atom_scales) or tile_m == fp8_swizzled.atom_rows);
            if (kind == .glu and !glu_tile) {
                @compileError("the warps of a row of warp tiles hold one scale block of h");
            }
            if (kind == .glu and block_scales and @sizeOf([warps_n][tile_m]f32) > @sizeOf(Stage)) {
                @compileError("the glu amax buffer exceeds a stage");
            }
            const qkv_tile = atom_scales and k_warps == 1 and tile_n == 256 and warp_n == 64;
            if (kind == .qk_rms_norm_rope and !qkv_tile) {
                @compileError("qk_rms_norm_rope tiles hold two 128-column attention heads across four column warps");
            }
        }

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
        var last_part: bool addrspace(.shared) = undefined;

        const Accumulators = [a_fragments][b_fragments]@Vector(4, f32);
        const RowPartial = [b_fragments]@Vector(4, f32);
        const RowPartialF16 = [b_fragments]@Vector(2, u32);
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
        /// `t`, `t * b_rows[h] + j * b_blocks[h]`. E8M0 variants hold one byte per scale.
        const Scales = struct {
            a: u64,
            b: [2]u64,
            a_rows: u32,
            a_blocks: u32,
            b_rows: [2]u32,
            b_blocks: [2]u32,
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
            /// using serpentine (snake) traversal across consecutive panels for L2 reuse.
            inline fn tileAt(p: Problem, index: u32) Tile {
                const pos = configs.raster.serpentineTile(
                    index,
                    p.tiles_m,
                    p.tiles_n,
                    p.raster.panel,
                    p.raster.along_m,
                );
                const first_row = pos.n * block_columns;
                return .{
                    .m_offset = pos.m * tile_m,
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
            glu: GluOutput = undefined,
            qkv: QkvOutput = undefined,
            low_rank: LowRank = undefined,
        };

        const QkvOutput = struct {
            m: u32,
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
        pub fn groupedKernel(args_wire: anytype) void {
            const a = args_wire.a;
            const gate = args_wire.gate;
            const up = args_wire.up;
            const offsets = args_wire.offsets;
            const out = args_wire.out;
            const sa = @intFromPtr(args_wire.sa);
            const sg = @intFromPtr(args_wire.sg);
            const su = @intFromPtr(args_wire.su);
            const scales = @intFromPtr(args_wire.scales);
            const gate_stride = args_wire.gate_stride;
            const up_stride = args_wire.up_stride;
            const sg_stride = args_wire.sg_stride;
            const su_stride = args_wire.su_stride;
            const a_stride = args_wire.a_stride;
            const b_stride = args_wire.b_stride;
            const out_stride = args_wire.out_stride;
            const experts = args_wire.experts;
            const m = args_wire.m;
            const n = args_wire.n;
            const k = args_wire.k;
            const hidden = args_wire.hidden;
            const limit = args_wire.limit;

            var p = problemOf(a, .{ up, gate }, a_stride, b_stride, .{
                .a = sa,
                .b = .{ su, sg },
                .a_rows = 0,
                .a_blocks = 0,
                .b_rows = .{ 0, 0 },
                .b_blocks = .{ 0, 0 },
                .a_atoms = true,
                .a_vectors = undefined,
            }, m, n, k, 1, 0);
            const row = p.tileAt(@workGroupId(0)).m_offset;
            if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);
            if (row >= offsets[experts]) return;
            const e = @import("segments.zig").ownerForRow(offsets, experts, row);
            p.b = .{ up + up_stride * e, gate + gate_stride * e };
            p.scales.b = .{ su + su_stride * e, sg + sg_stride * e };
            run(p, .init(p, p.tileCount(), 0, 0), .{
                .out = if (comptime kind == .store) out else undefined,
                .out_stride = out_stride,
                .bias = @splat(0),
                .residual = 0,
                .residual_stride = 0,
                .glu = .{ .z_up = 0, .z_gate = 0, .z_stride = 0, .codes = @intFromPtr(out), .code_stride = out_stride, .scales = scales, .scale_spans = out_stride / 128, .hidden = hidden, .limit = limit },
            }, false);
        }

        pub fn storeKernel(args_wire: anytype) void {
            const a = args_wire.a;
            const b = args_wire.b;
            const scale_a = @intFromPtr(args_wire.scale_a);
            const scale_b = @intFromPtr(args_wire.scale_b);
            const out = args_wire.out;
            const bias = @intFromPtr(args_wire.bias);
            const residual = @intFromPtr(args_wire.residual);
            const workspace = @intFromPtr(args_wire.workspace);
            const counters = @intFromPtr(args_wire.counters);
            const a_stride = args_wire.a_stride;
            const b_stride = args_wire.b_stride;
            const scale_a_rows = args_wire.sa_rows;
            const scale_a_blocks = args_wire.sa_blocks;
            const scale_b_rows = args_wire.sb_rows;
            const scale_b_blocks = args_wire.sb_blocks;
            const a_scale_swizzled = args_wire.a_scale_swizzled;
            const residual_f32 = args_wire.residual_f32;
            const out_stride = args_wire.out_stride;
            const residual_stride = args_wire.res_stride;
            const m = args_wire.m;
            const n = args_wire.n;
            const k = args_wire.k;
            const panel = args_wire.panel;
            const along_m = args_wire.along_m;
            const data_parallel_tiles = args_wire.dp_tiles;

            runStore(false, a, b, scale_a, scale_b, out, bias, residual, undefined, workspace, counters, a_scale_swizzled != 0, residual_f32 != 0, .{
                a_stride,   b_stride,            scale_a_rows, scale_a_blocks, scale_b_rows, scale_b_blocks,
                out_stride, residual_stride,     m,            n,              k,            panel,
                along_m,    data_parallel_tiles,
            });
        }

        /// The assumptions of `storeKernel` hold, `rank % 16 == 0`, and the rows of `low` and
        /// `up` start at multiples of 4 bytes. The kernel adds `low upᵀ` to the FP32 sums before
        /// the bias, the residual and the one rounding to BF16.
        pub fn lowRankKernel(args_wire: anytype) void {
            const a = args_wire.a;
            const b = args_wire.b;
            const scale_a = @intFromPtr(args_wire.scale_a);
            const scale_b = @intFromPtr(args_wire.scale_b);
            const out = args_wire.out;
            const bias = @intFromPtr(args_wire.bias);
            const residual = @intFromPtr(args_wire.residual);
            const low = @intFromPtr(args_wire.low);
            const up = @intFromPtr(args_wire.up);
            const workspace = @intFromPtr(args_wire.workspace);
            const counters = @intFromPtr(args_wire.counters);
            const a_stride = args_wire.a_stride;
            const b_stride = args_wire.b_stride;
            const scale_a_rows = args_wire.sa_rows;
            const scale_a_blocks = args_wire.sa_blocks;
            const scale_b_rows = args_wire.sb_rows;
            const scale_b_blocks = args_wire.sb_blocks;
            const residual_f32 = args_wire.residual_f32;
            const out_stride = args_wire.out_stride;
            const residual_stride = args_wire.res_stride;
            const m = args_wire.m;
            const n = args_wire.n;
            const k = args_wire.k;
            const rank = args_wire.rank;
            const panel = args_wire.panel;
            const along_m = args_wire.along_m;
            const data_parallel_tiles = args_wire.dp_tiles;

            const low_rank: LowRank = .{ .low = low, .up = up, .rank = rank };
            runStore(true, a, b, scale_a, scale_b, out, bias, residual, low_rank, workspace, counters, false, residual_f32 != 0, .{
                a_stride,   b_stride,            scale_a_rows, scale_a_blocks, scale_b_rows, scale_b_blocks,
                out_stride, residual_stride,     m,            n,              k,            panel,
                along_m,    data_parallel_tiles,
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
            a_scale_swizzled: bool,
            residual_f32: bool,
            sizes: [14]u32,
        ) void {
            const a_stride, const b_stride, const scale_a_rows, const scale_a_blocks = sizes[0..4].*;
            const scale_b_rows, const scale_b_blocks, const out_stride, const residual_stride = sizes[4..8].*;
            const m, const n, const k, const panel = sizes[8..12].*;
            const along_m, const data_parallel_tiles = sizes[12..14].*;
            const problem = problemOf(a, .{ b, b }, a_stride, b_stride, .{
                .a = scale_a,
                .b = .{ scale_b, scale_b },
                .a_rows = scale_a_rows,
                .a_blocks = scale_a_blocks,
                .b_rows = .{ scale_b_rows, scale_b_rows },
                .b_blocks = .{ scale_b_blocks, scale_b_blocks },
                .a_atoms = a_scale_swizzled,
                .a_vectors = undefined,
            }, m, n, k, panel, along_m);
            run(problem, .init(problem, data_parallel_tiles, workspace, counters), .{
                .out = out,
                .out_stride = out_stride,
                .bias = .{bias},
                .residual = residual,
                .residual_stride = residual_stride,
                .residual_f32 = residual_f32,
                .low_rank = low_rank,
            }, with_low_rank);
        }

        /// The assumptions of `storeKernel` hold with `f` for `n` and `gate` for B.
        /// `gate` and `up` hold `f` rows each at the stride `b_stride`.
        pub fn gatedKernel(args_wire: anytype) void {
            const a = args_wire.a;
            const gate = args_wire.gate;
            const up = args_wire.up;
            const scale_a = @intFromPtr(args_wire.scale_a);
            const scale_gate = @intFromPtr(args_wire.scale_gate);
            const scale_up = @intFromPtr(args_wire.scale_up);
            const out = args_wire.out;
            const bias_gate = @intFromPtr(args_wire.bias_gate);
            const bias_up = @intFromPtr(args_wire.bias_up);
            const residual = @intFromPtr(args_wire.residual);
            const workspace = @intFromPtr(args_wire.workspace);
            const counters = @intFromPtr(args_wire.counters);
            const a_stride = args_wire.a_stride;
            const b_stride = args_wire.b_stride;
            const scale_a_rows = args_wire.sa_rows;
            const scale_a_blocks = args_wire.sa_blocks;
            const scale_gate_rows = args_wire.sg_rows;
            const scale_gate_blocks = args_wire.sg_blocks;
            const scale_up_rows = args_wire.su_rows;
            const scale_up_blocks = args_wire.su_blocks;
            const a_scale_swizzled = args_wire.a_scale_swizzled;
            const out_stride = args_wire.out_stride;
            const residual_stride = args_wire.res_stride;
            const m = args_wire.m;
            const f = args_wire.n;
            const k = args_wire.k;
            const panel = args_wire.panel;
            const along_m = args_wire.along_m;
            const data_parallel_tiles = args_wire.dp_tiles;

            const problem = problemOf(a, .{ up, gate }, a_stride, b_stride, .{
                .a = scale_a,
                .b = .{ scale_up, scale_gate },
                .a_rows = scale_a_rows,
                .a_blocks = scale_a_blocks,
                .b_rows = .{ scale_up_rows, scale_gate_rows },
                .b_blocks = .{ scale_up_blocks, scale_gate_blocks },
                .a_atoms = a_scale_swizzled != 0,
                .a_vectors = undefined,
            }, m, f, k, panel, along_m);
            run(problem, .init(problem, data_parallel_tiles, workspace, counters), .{
                .out = out,
                .out_stride = out_stride,
                .bias = .{ bias_up, bias_gate },
                .residual = residual,
                .residual_stride = residual_stride,
            }, false);
        }

        /// Assumes `gatedKernel` alignment, `f % 128 == 0` and `hidden == f`. `limit` bounds `gate`
        /// and `up`.
        pub fn gluKernel(args_wire: anytype) void {
            const a = args_wire.a;
            const gate = args_wire.gate;
            const up = args_wire.up;
            const scale_a = @intFromPtr(args_wire.scale_a);
            const scale_gate = @intFromPtr(args_wire.scale_gate);
            const scale_up = @intFromPtr(args_wire.scale_up);
            const z_gate = @intFromPtr(args_wire.z_gate);
            const z_up = @intFromPtr(args_wire.z_up);
            const codes = @intFromPtr(args_wire.codes);
            const scales = @intFromPtr(args_wire.h_scales);
            const workspace = @intFromPtr(args_wire.workspace);
            const counters = @intFromPtr(args_wire.counters);
            const a_stride = args_wire.a_stride;
            const b_stride = args_wire.b_stride;
            const scale_a_rows = args_wire.sa_rows;
            const scale_a_blocks = args_wire.sa_blocks;
            const scale_gate_rows = args_wire.sg_rows;
            const scale_gate_blocks = args_wire.sg_blocks;
            const scale_up_rows = args_wire.su_rows;
            const scale_up_blocks = args_wire.su_blocks;
            const a_scale_swizzled = args_wire.a_scale_swizzled;
            const z_stride = args_wire.z_stride;
            const code_stride = args_wire.code_stride;
            const scale_spans = args_wire.scale_span;
            const m = args_wire.m;
            const f = args_wire.half;
            const hidden = args_wire.hidden;
            const k = args_wire.k;
            const limit = args_wire.limit;
            const panel = args_wire.panel;
            const along_m = args_wire.along_m;
            const data_parallel_tiles = args_wire.dp_tiles;

            const problem = problemOf(a, .{ up, gate }, a_stride, b_stride, .{
                .a = scale_a,
                .b = .{ scale_up, scale_gate },
                .a_rows = scale_a_rows,
                .a_blocks = scale_a_blocks,
                .b_rows = .{ scale_up_rows, scale_gate_rows },
                .b_blocks = .{ scale_up_blocks, scale_gate_blocks },
                .a_atoms = a_scale_swizzled != 0,
                .a_vectors = undefined,
            }, m, f, k, panel, along_m);
            run(problem, .init(problem, data_parallel_tiles, workspace, counters), .{
                .out = undefined,
                .out_stride = 0,
                .bias = .{ 0, 0 },
                .residual = 0,
                .residual_stride = 0,
                .glu = .{
                    .z_up = z_up,
                    .z_gate = z_gate,
                    .z_stride = z_stride,
                    .codes = codes,
                    .code_stride = code_stride,
                    .scales = scales,
                    .scale_spans = scale_spans,
                    .hidden = hidden,
                    .limit = limit,
                },
            }, false);
        }

        /// Fused MXFP8 QKV projection + head_dim=128 Q/K RMSNorm + interleaved-pair RoPE + split
        /// into `q` `[m, attn_dim]` and `kv` `[m, 2*attn_dim]` (plus optional raw BF16 `z`).
        /// Assumes `attn_dim % 256 == 0`, `k % 128 == 0`, and `panel > 0`.
        pub fn qkRmsNormRopeKernel(args_wire: anytype) void {
            const a = args_wire.a;
            const b = args_wire.b;
            const scale_a = @intFromPtr(args_wire.scale_a);
            const scale_b = @intFromPtr(args_wire.scale_b);
            const q_out = @intFromPtr(args_wire.q);
            const kv_out = @intFromPtr(args_wire.kv);
            const z_out = @intFromPtr(args_wire.z);
            const qk_scales = @intFromPtr(args_wire.qk_scales);
            const rope = @intFromPtr(args_wire.rope);
            const workspace = @intFromPtr(args_wire.workspace);
            const counters = @intFromPtr(args_wire.counters);
            const a_stride = args_wire.a_stride;
            const b_stride = args_wire.b_stride;
            const scales_bf16 = args_wire.scales_bf16;
            const m = args_wire.m;
            const attn_dim = args_wire.attn_dim;
            const k = args_wire.k;
            const rope_width = args_wire.rope_width;
            const eps = args_wire.eps;
            const panel = args_wire.panel;
            const along_m = args_wire.along_m;
            const data_parallel_tiles = args_wire.dp_tiles;

            const problem = problemOf(a, .{ b, b }, a_stride, b_stride, .{
                .a = scale_a,
                .b = .{ scale_b, scale_b },
                .a_rows = 0,
                .a_blocks = 0,
                .b_rows = .{ 0, 0 },
                .b_blocks = .{ 0, 0 },
                .a_atoms = false,
                .a_vectors = undefined,
            }, m, 3 * attn_dim, k, panel, along_m);
            run(problem, .init(problem, data_parallel_tiles, workspace, counters), .{
                .out = undefined,
                .out_stride = 0,
                .bias = .{0},
                .residual = 0,
                .residual_stride = 0,
                .qkv = .{
                    .m = m,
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
            with_vectors.a_vectors = (comptime !scale_is_e8m0) and scales.a_rows == 1 and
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
            if (comptime !epilogue_spec.grouped and hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);
            var copier: Copier = .init(schedule);
            inline for (0..prefetch) |s| {
                if (s < steps) copier.copy(problem, schedule, s);
                cp_async.commitGroup();
            }
            const warp: Warp = .init();
            var cursor: Cursor = .init(schedule);
            const init_tile = problem.tileAt(cursor.tile);
            var tile: if (block_scales) Tile else void = if (comptime block_scales) init_tile else {};
            var active: if (!fast_f32) u32 else void = if (comptime !fast_f32) warp.activeFragments(problem, init_tile) else {};
            var scale_ptrs: AtomScalePtrs = if (comptime atom_scales) warp.initAtomScalePtrs(problem, init_tile, cursor) else {};
            var atom_words: AtomWords = if (comptime atom_scales) warp.loadAtomWords(problem, cursor.k_tile, scale_ptrs) else {};
            const defer_group_row = !atom_scales and !fast_f32 and ((k_groups > 1 and a_fragments > 1) or (k_groups == 1 and a_fragments >= 4));
            const defer_mxfp8 = atom_scales and k_groups > 1 and a_fragments > 1;
            const defer_refill = (fast_f32 and k_steps > 1) or defer_group_row or defer_mxfp8;
            var sums: Accumulators = @splat(@splat(@splat(0)));
            var stage: u32 = 0;
            var refill_stage: u32 = prefetch;
            var step: u32 = 0;
            while (step < steps) : (step += 1) {
                const current = stage;
                const refill = if (comptime stages == 2) stage ^ 1 else refill_stage;
                cp_async.waitGroup(prefetch - 1);
                nvptx.barrierSyncAligned(.work_group, null);
                if (comptime !defer_refill) {
                    if (step + prefetch < steps) copier.copy(problem, schedule, refill);
                    cp_async.commitGroup();
                }
                warp.multiplyStep(problem, schedule, tile, cursor, &copier, &sums, &atom_words, &scale_ptrs, stage, refill, step, steps, active);
                stage = if (comptime stages == 2) stage ^ 1 else if (stage == stages - 1) 0 else stage + 1;
                if (comptime stages != 2) refill_stage = if (refill_stage == stages - 1) 0 else refill_stage + 1;
                if (cursor.k_tile + 1 == cursor.k_end) {
                    const epilogue_tile = if (comptime block_scales) tile else problem.tileAt(cursor.tile);
                    warp.addWarpSums(&sums, current);
                    const whole = cursor.whole(schedule) or
                        warp.addParts(problem, schedule, cursor, epilogue_tile, &sums);
                    if (step + 1 == steps) {
                        if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                    }
                    if (whole) {
                        if (comptime with_low_rank) warp.addLowRank(problem, output.low_rank, epilogue_tile, &sums);
                        warp.finish(problem, output, epilogue_tile, &sums, current);
                    }
                    sums = @splat(@splat(@splat(0)));
                }
                cursor.next(schedule);
                if (step + 1 < steps) {
                    if (cursor.k_tile == cursor.k_begin) {
                        const next_tile = problem.tileAt(cursor.tile);
                        if (comptime block_scales) tile = next_tile;
                        if (comptime !fast_f32) active = warp.activeFragments(problem, next_tile);
                        if (comptime atom_scales) {
                            scale_ptrs = warp.initAtomScalePtrs(problem, next_tile, cursor);
                            atom_words = warp.loadAtomWords(problem, cursor.k_tile, scale_ptrs);
                        }
                    }
                }
            }
            cp_async.waitAll();
        }

        /// Keep one base per matrix across K. The interior path issues unpredicated
        /// copies. At edges invalid chunks zero-fill without dereferencing their source.
        const Copier = struct {
            cursor: Cursor,
            tile_m_offset: u32,
            tile_col_offset: u32,
            a_base: [*]addrspace(.global) const u8,
            b_base: [halves][*]addrspace(.global) const u8,
            valid: u32,
            chunk: u32,

            const all_valid: u32 = (@as(u32, 1) << (a_passes + b_passes)) - 1;

            inline fn init(schedule: Schedule) Copier {
                var copier: Copier = undefined;
                copier.cursor = .init(schedule);
                const tid = @workItemId(0);
                copier.chunk = swizzle(tid / row_chunks, tid % row_chunks);
                return copier;
            }

            inline fn start(copier: *Copier, problem: Problem) void {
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
                    inline for (0..b_passes / halves) |p| {
                        const pass = h * (b_passes / halves) + p;
                        const row = b_row0 + @as(u32, p) * copy_rows;
                        copier.valid |= @as(u32, @intFromBool(row < problem.columns)) << (a_passes + pass);
                    }
                }
            }

            inline fn copy(copier: *Copier, problem: Problem, schedule: Schedule, stage: u32) void {
                if (copier.cursor.k_tile == copier.cursor.k_begin) copier.start(problem);
                const tid = @workItemId(0);
                const column = tid % row_chunks;
                const full_k = (block_scales and tile_k <= scale_group) or
                    copier.cursor.k_tile < problem.k / tile_k;
                const a_chunks = layout.stages[stage].a[copier.chunk..];
                const b_chunks = layout.stages[stage].b[copier.chunk..];
                const a_step: u64 = @as(u64, copy_rows) * problem.a_stride;
                const b_step: u64 = @as(u64, copy_rows) * problem.b_stride;
                if (full_k and copier.valid == all_valid) {
                    const offset: u64 = @as(u64, copier.cursor.k_tile) * tile_k;
                    var a_ptr = copier.a_base + offset;
                    inline for (0..a_passes) |pass| {
                        cp_async.copy(
                            .cache_global_level,
                            &a_chunks[pass * copy_rows * row_chunks],
                            @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(a_ptr))),
                        );
                        if (pass + 1 < a_passes) a_ptr += a_step;
                    }
                    inline for (0..halves) |h| {
                        var b_ptr = copier.b_base[h] + offset;
                        inline for (0..b_passes / halves) |p| {
                            const pass = h * (b_passes / halves) + p;
                            cp_async.copy(
                                .cache_global_level,
                                &b_chunks[pass * copy_rows * row_chunks],
                                @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(b_ptr))),
                            );
                            if (p + 1 < b_passes / halves) b_ptr += b_step;
                        }
                    }
                } else {
                    const inside = (block_scales and tile_k <= scale_group) or
                        copier.cursor.k_tile * tile_k + column * 16 < problem.k;
                    const offset: u64 = if (inside) @as(u64, copier.cursor.k_tile) * tile_k else 0;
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
                        const base = copier.b_base[pass / (b_passes / halves)];
                        const p = pass % (b_passes / halves);
                        const src = if (ok) base + @as(u64, p) * b_step + offset else base;
                        cp_async.copyZeroFill(
                            .cache_global_level,
                            &b_chunks[pass * copy_rows * row_chunks],
                            @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(src))),
                            if (ok) 16 else 0,
                        );
                    }
                }
                if (block_scales) copyBlockScales(
                    problem,
                    stage,
                    copier.cursor.firstBlock(),
                    copier.tile_m_offset,
                    copier.tile_col_offset,
                );
                copier.cursor.next(schedule);
            }
        };

        /// Copies the scales of the stage's scale groups, or zeros past the end of k or of A.
        inline fn copyBlockScales(
            problem: Problem,
            stage: u32,
            first_block: u32,
            tile_m_offset: u32,
            tile_col_offset: u32,
        ) void {
            const tid = @workItemId(0);
            const blocks = problem.k / scale_group;
            const scales = problem.scales;
            if (tid < blocks_per_stage * a_scale_copies) {
                const block = first_block + tid / a_scale_copies;
                const first_row = (tid % a_scale_copies) * 4;
                const row = tile_m_offset + first_row;
                const count: u32 = if (row < problem.m and block < blocks)
                    @min(problem.m - row, 4)
                else
                    0;
                const first = if (scales.a_atoms)
                    fp8_swizzled.atomIndex(row, block, scales.a_blocks)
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
                            e < count,
                        );
                    }
                }
            } else if (tid < (a_scale_copies + 2) * blocks_per_stage) {
                const index = tid - blocks_per_stage * a_scale_copies;
                const half = index % 2;
                const block = first_block + index / 2;
                const b_row = switch (kind) {
                    .store, .qk_rms_norm_rope => tile_col_offset + half * half_rows,
                    .gated, .glu => tile_col_offset,
                };
                copyScale(
                    &layout.b_scales[stage][index / 2][half],
                    pick(u64, scales.b, half),
                    problem.weightIndex(half, b_row, block),
                    block < blocks,
                );
            }
        }

        /// A one-byte scale arrives in byte `address % 4` of the aligned word that holds it.
        inline fn copyScale(
            target: *addrspace(.shared) f32,
            base: u64,
            index: u64,
            exists: bool,
        ) void {
            const address = if (!exists) base else if (comptime scale_is_e8m0) base + index else base + index * 4;
            const source: *addrspace(.global) const f32 = @ptrFromInt(address & ~@as(u64, 3));
            const byte_size = @as(u32, @truncate(address % 4)) + 1;
            const size: u32 = if (!exists) 0 else if (comptime scale_is_e8m0) byte_size else @sizeOf(f32);
            cp_async.copyZeroFill(.cache_all_levels, target, source, size);
        }

        inline fn decodeByte(word: f32, address: u32) f32 {
            const bits: u32 = @bitCast(word);
            return fp8.e8m0ToF32Fast(@truncate(bits >> @intCast((address & 3) * 8)));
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
            k_step: u32,
            comptime i: u32,
            lanes: Lanes,
        ) @Vector(4, u32) {
            var frag = nvptx.ldmatrix(.x4, false, &layout.stages[stage].a[
                (lanes.a ^ (k_step * 2)) + i * 16 * row_chunks
            ]);
            if (comptime fast_f16) {
                inline for (0..4) |w| frag[w] = configurations.preshiftE4m3x4(frag[w], preshift_a);
            }
            return frag;
        }

        const BStep = [b_fragments]@Vector(2, u32);
        const GroupB = [group_k_steps][b_fragments]@Vector(2, u32);

        inline fn loadBStep(stage: u32, k_step: u32, lanes: Lanes) BStep {
            var step_fragments: BStep = undefined;
            inline for (0..b_fragments / 2) |j| {
                var pair = nvptx.ldmatrix(.x4, false, &layout.stages[stage].b[
                    (lanes.b ^ (k_step * 2)) + (bRow(0, j) - bRow(0, 0)) * row_chunks
                ]);
                if (comptime fast_f16) {
                    inline for (0..4) |w| pair[w] = configurations.preshiftE4m3x4(pair[w], preshift_b);
                }
                step_fragments[j * 2] = .{ pair[0], pair[1] };
                step_fragments[j * 2 + 1] = .{ pair[2], pair[3] };
            }
            return step_fragments;
        }

        inline fn loadGroupB(stage: u32, comptime k_step_base: u32, lanes: Lanes) GroupB {
            var b: GroupB = undefined;
            inline for (0..group_k_steps) |s| {
                b[s] = loadBStep(stage, k_step_base + s, lanes);
            }
            return b;
        }

        inline fn prmt(a: u32, b: u32, comptime selector: u32) u32 {
            return asm (std.fmt.comptimePrint("prmt.b32 %[d], %[a], %[b], 0x{x};", .{selector})
                : [d] "=r" (-> u32),
                : [a] "r" (a),
                  [b] "r" (b),
            );
        }

        /// Unpacks two packed BF16 values from a `u32` into two `f32` values using ALU-pipe
        /// `prmt.b32` and bitmask (avoiding `IMAD.U32` on the FP32 FMA pipe).
        inline fn unpackBf16x2(packed_word: u32) [2]f32 {
            const lo: f32 = @bitCast(prmt(packed_word, 0, 0x1044));
            const hi: f32 = @bitCast(packed_word & 0xffff_0000);
            return .{ lo, hi };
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

            /// Returns the index of the scale group of the warp's K-groups within the k tile.
            inline fn localBlock(warp: Warp) u32 {
                return warp.k_index * k_steps * 32 / scale_group;
            }

            /// Per-K-tile `block128` B-half scales and A-scale byte shift. Reading A row scales
            /// from SMEM inside each row keeps live register pressure minimal (`STACK:0`).
            const BlockScaleInfo = struct {
                weights: [halves]f32,
                a_shift: if (scale_is_e8m0) u5 else void,
            };

            inline fn blockScaleInfo(
                warp: Warp,
                problem: Problem,
                tile: Tile,
                cursor: Cursor,
                stage: u32,
            ) BlockScaleInfo {
                const scales = problem.scales;
                const block = cursor.firstBlock() + warp.localBlock();
                var weights: [halves]f32 = undefined;
                inline for (&weights, 0..) |*weight, half| {
                    const slot = warp.box + @as(u32, half);
                    const word = layout.b_scales[stage][warp.localBlock()][slot];
                    var w = if (comptime scale_is_e8m0) one_byte: {
                        const row = @min(pick(u32, tile.b_rows, slot), problem.columns - 1);
                        const tile_row = row / scale_group;
                        const address = @as(u32, @truncate(pick(u64, scales.b, slot))) +%
                            tile_row *% pick(u32, scales.b_rows, slot) +%
                            block *% pick(u32, scales.b_blocks, slot);
                        break :one_byte decodeByte(word, address);
                    } else word;
                    if (comptime fast_f16) w *= preshift_b_scale;
                    weight.* = w;
                }
                const a_shift: if (scale_is_e8m0) u5 else void = if (comptime scale_is_e8m0) blk: {
                    const first_row = tile.m_offset + warp.m + warp.lane / 4;
                    const a_address = if (scales.a_atoms)
                        @as(u32, @truncate(scales.a)) +% block
                    else
                        @as(u32, @truncate(scales.a)) +% block *% scales.a_blocks +%
                            first_row *% scales.a_rows;
                    break :blk @intCast((a_address & 3) * 8);
                } else {};
                return .{ .weights = weights, .a_shift = a_shift };
            }

            inline fn localKWord(warp: Warp) u32 {
                return if (comptime k_warps == 1) 0 else (warp.k_index * k_steps) / 4;
            }

            inline fn localKByte0(warp: Warp) u32 {
                return if (comptime k_warps == 1) 0 else (warp.k_index * k_steps) % 4;
            }

            /// Computes per-tile warp-cooperative pointers into the 512-byte MXFP8 scale atoms.
            /// Lane `l` (`0..31`) owns rows `l` (and `l + 32` when `warp_m == 64`) of A and columns
            /// `l` (and `l + 32` when `warp_n == 64`, or `up`/`gate` col `l` for `.glu`) of B.
            /// Rows `l` and `l + 32` are adjacent 32-bit words in the 512-byte atom layout, so
            /// each lane loads its scales for all 4 K-groups with one coalesced 64-bit load.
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
                    .a_row_bit = if (comptime tile_m == 16) (tile.m_offset & 16) else {},
                };
            }

            /// Preloads the 4-group E8M0 scale words of A and B cooperatively across the 32 lanes
            /// once per K-tile (before waiting on `full[stage]`). Only 2 global loads per lane per
            /// K-tile (1x `LDG.64` for A, 1x `LDG.64` or 2x `LDG.32` for B), zero SMEM.
            inline fn loadAtomWords(
                warp: Warp,
                problem: Problem,
                k_tile: u32,
                ptrs: AtomScalePtrs,
            ) AtomWords {
                if (comptime tile_k > mxfp8_atom_k) {
                    const row_atoms = (problem.k + mxfp8_atom_k - 1) / mxfp8_atom_k;
                    const k_word = k_tile * (tile_k / mxfp8_atom_k) + warp.localKWord();
                    if (k_word >= row_atoms) return .{ .a = @splat(0), .b = @splat(0), .a_row_bit = ptrs.a_row_bit };
                }
                var a_words: [a_scale_words]u32 = undefined;
                if (comptime a_scale_words == 2) {
                    const pair_ptr: *addrspace(.global) const @Vector(2, u32) = @ptrCast(@alignCast(ptrs.a));
                    const pair = pair_ptr.*;
                    a_words = .{ pair[0], pair[1] };
                } else {
                    const word_ptr: *addrspace(.global) const u32 = @ptrCast(@alignCast(ptrs.a));
                    a_words = .{word_ptr.*};
                }
                var b_words: [b_scale_words]u32 = @splat(0);
                if (ptrs.b_valid) {
                    if (comptime kind == .glu) {
                        const p0: *addrspace(.global) const u32 = @ptrCast(@alignCast(ptrs.b[0]));
                        const p1: *addrspace(.global) const u32 = @ptrCast(@alignCast(ptrs.b[1]));
                        b_words = .{ p0.*, p1.* };
                    } else if (comptime b_scale_words == 2) {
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

            const BroadcastScales = struct {
                a: [a_fragments][2]u32,
                b: [b_fragments][2]u32,
            };

            /// Broadcasts all 4 K-groups of E8M0 scale bytes once per K-tile (`24 SHFL`s total vs
            /// `56` per-group shuffles), eliminating 32 `SHFL`s per warp per K-tile.
            inline fn broadcastAtomScales(warp: Warp, atoms: AtomWords) BroadcastScales {
                var b_out: [b_fragments][2]u32 = undefined;
                const quad_col = (warp.lane % 4) * 2;
                inline for (0..b_fragments) |j| {
                    const src = atoms.b[j / 4];
                    const base: u32 = @as(u32, (j % 4) * 8) + quad_col;
                    b_out[j][0] = warp_functions.shuffleIdx(src, base);
                    b_out[j][1] = warp_functions.shuffleIdx(src, base + 1);
                }
                var a_out: [a_fragments][2]u32 = undefined;
                const lane_row = warp.lane / 4;
                const row_off: u32 = if (comptime tile_m == 16) atoms.a_row_bit else 0;
                inline for (0..a_fragments) |i| {
                    const src = atoms.a[if (comptime a_scale_words == 2) i / 2 else 0];
                    const base = row_off + @as(u32, (i % 2) * 16) + lane_row;
                    a_out[i][0] = warp_functions.shuffleIdx(src, base);
                    a_out[i][1] = warp_functions.shuffleIdx(src, base + 8);
                }
                return .{ .a = a_out, .b = b_out };
            }

            /// Bit 7 of each byte is 1 iff that E8M0 byte lies in `[64, 159]` (`2^-63 .. 2^+32`).
            /// For any two bytes `ea, eb in [64, 159]`, `ea + eb - 127 in [1, 191]`, so
            /// `((ea - 127) << 23) +% (eb << 23)` is the bit-exact IEEE-754 FP32 product with
            /// zero overflow, underflow, subnormals, or NaNs.
            inline fn safeExpMask(w: u32) u32 {
                return ((w ^ (w << 1)) & ~(w & (w << 2))) & 0x8080_8080;
            }

            inline fn allScalesSafeExp(atoms: AtomWords) bool {
                var mask: u32 = 0x8080_8080;
                inline for (atoms.a) |w| mask &= safeExpMask(w);
                inline for (atoms.b) |w| mask &= safeExpMask(w);
                return nvptx.voteSync(.all, mask == 0x8080_8080, .all);
            }

            inline fn extractExpBits(w: u32, comptime byte_idx: u32) u32 {
                return switch (byte_idx) {
                    0 => (w << 23) & 0x7f80_0000,
                    1 => (w << 15) & 0x7f80_0000,
                    2 => (w << 7) & 0x7f80_0000,
                    3 => (w >> 1) & 0x7f80_0000,
                    else => unreachable,
                };
            }

            const PackedGroupScales = struct {
                a: [a_fragments]u32,
                b: [b_fragments]u32,
            };

            /// Decodes only the lane's own E8M0 scales for `k_group` to bit-exact BF16 BEFORE
            /// shuffling (4 decodes/lane instead of 24), packs pairs via `shfl.xor` + `prmt`, and
            /// broadcasts raw `bf16x2` `u32` words (12 regs total vs 48 regs). Deferring `toF32()`
            /// until after Row 0's `LDSM` + 8 `QMMA`s hides the full `SHFL` latency.
            inline fn packGroupScales(
                warp: Warp,
                atoms: AtomWords,
                comptime k_group: u32,
            ) PackedGroupScales {
                const shift: u5 = @intCast((warp.localKByte0() + k_group) * 8);
                var packed_b: [b_scale_words]u32 = undefined;
                if (comptime b_scale_words == 2) {
                    const sb0: u32 = fp8.e8m0ToBf16Fast(@truncate(atoms.b[0] >> shift));
                    const sb1: u32 = fp8.e8m0ToBf16Fast(@truncate(atoms.b[1] >> shift));
                    const both = sb0 | (sb1 << 16);
                    const partner = warp_functions.shuffleXor(both, 1);
                    packed_b[0] = prmt(both, partner, 0x5410);
                    packed_b[1] = prmt(both, partner, 0x7632);
                } else {
                    const sb0: u32 = fp8.e8m0ToBf16Fast(@truncate(atoms.b[0] >> shift));
                    const partner = warp_functions.shuffleXor(sb0, 1);
                    packed_b[0] = prmt(sb0, partner, 0x5410);
                }
                var b_out: [b_fragments]u32 = undefined;
                const quad_col = (warp.lane % 4) * 2;
                inline for (0..b_fragments) |j| {
                    const src = packed_b[j / 4];
                    const base: u32 = @as(u32, (j % 4) * 8) + quad_col;
                    b_out[j] = warp_functions.shuffleIdx(src, base);
                }

                var packed_a: [a_scale_words]u32 = undefined;
                if (comptime a_scale_words == 2) {
                    const sa0: u32 = fp8.e8m0ToBf16Fast(@truncate(atoms.a[0] >> shift));
                    const sa1: u32 = fp8.e8m0ToBf16Fast(@truncate(atoms.a[1] >> shift));
                    const both = sa0 | (sa1 << 16);
                    const partner = warp_functions.shuffleXor(both, 8);
                    packed_a[0] = prmt(both, partner, 0x5410);
                    packed_a[1] = prmt(both, partner, 0x7632);
                } else {
                    const sa0: u32 = fp8.e8m0ToBf16Fast(@truncate(atoms.a[0] >> shift));
                    const partner = warp_functions.shuffleXor(sa0, 8);
                    packed_a[0] = prmt(sa0, partner, 0x5410);
                }

                var a_out: [a_fragments]u32 = undefined;
                const lane_row = warp.lane / 4;
                const row_off: u32 = if (comptime tile_m == 16) atoms.a_row_bit else 0;
                inline for (0..a_fragments) |i| {
                    const src = packed_a[if (comptime a_scale_words == 2) i / 2 else 0];
                    const base = row_off + @as(u32, (i % 2) * 16) + lane_row;
                    a_out[i] = warp_functions.shuffleIdx(src, base);
                }

                return .{ .a = a_out, .b = b_out };
            }

            /// Direct unpromoted `.fast_f32` multiply: accumulates `QMMA.16832.F32.E4M3` directly
            /// into `sums[i][j]` with zero `partial` register array and zero `FADD`s inside K.
            inline fn multiplyFastF32(
                warp: Warp,
                problem: Problem,
                schedule: Schedule,
                copier: *Copier,
                sums: *Accumulators,
                stage: u32,
                refill: u32,
                step: u32,
                steps: u32,
            ) void {
                const defer_refill = fast_f32 and k_steps > 1;
                inline for (0..k_steps) |k_step| {
                    const b_step = loadBStep(stage, k_step, warp.lanes);
                    inline for (sums, 0..) |*row, i| {
                        const a = loadA(stage, k_step, i, warp.lanes);
                        inline for (row, b_step) |*sum, fragment| {
                            sum.* = nvptx.mmaSync(mma_options, a, fragment, sum.*);
                        }
                    }
                    if (comptime defer_refill and k_step == 0) {
                        if (step + prefetch < steps) copier.copy(problem, schedule, refill);
                        cp_async.commitGroup();
                    }
                }
            }

            /// Unrolled MXFP8 multiply (`group_k_steps == 1`). When `!fast_f16 and k_warps == 1`,
            /// broadcasts all 4 K-groups once per K-tile (`24 SHFL`s total, prefetching the next
            /// K-tile's `atom_words` immediately) and uses pre-shifted FP32 exponent addition
            /// (`((ea - 127) << 23) +% (eb << 23)`) on the fast path, eliminating all 512 FP32
            /// scale `FMUL`s and 32 `SHFL`s per K-tile while falling back to a compact bit-exact
            /// FP32 loop when any E8M0 scale falls outside `[64, 159]`.
            inline fn multiplyMxfp8(
                warp: Warp,
                problem: Problem,
                schedule: Schedule,
                cursor: Cursor,
                copier: *Copier,
                sums: *Accumulators,
                atom_words: *AtomWords,
                scale_ptrs: *AtomScalePtrs,
                stage: u32,
                refill: u32,
                step: u32,
                steps: u32,
                active: u32,
            ) void {
                const zero_p: if (fast_f16) @Vector(2, u32) else @Vector(4, f32) = @splat(0);
                const defer_mxfp8 = k_groups > 1 and a_fragments > 1;
                if (comptime !fast_f16 and k_warps == 1 and k_groups <= 4) {
                    const fast_exp = allScalesSafeExp(atom_words.*);
                    const sc = warp.broadcastAtomScales(atom_words.*);
                    if (cursor.k_tile + 1 < cursor.k_end) {
                        scale_ptrs.advance();
                        atom_words.* = warp.loadAtomWords(problem, cursor.k_tile + 1, scale_ptrs.*);
                    }
                    if (fast_exp) {
                        inline for (0..k_groups) |k_group| {
                            const b_step = loadBStep(stage, k_group, warp.lanes);
                            var a_cur = loadA(stage, k_group, 0, warp.lanes);
                            var b_bits: [b_fragments][2]u32 = undefined;
                            inline for (0..b_fragments) |j| {
                                b_bits[j] = .{
                                    extractExpBits(sc.b[j][0], k_group),
                                    extractExpBits(sc.b[j][1], k_group),
                                };
                            }
                            inline for (sums, 0..) |*row, i| {
                                if (i < active) {
                                    var partial: RowPartial = undefined;
                                    inline for (&partial, b_step) |*p, fragment| {
                                        p.* = nvptx.mmaSync(mma_options, a_cur, fragment, zero_p);
                                    }
                                    if (comptime i + 1 < a_fragments) {
                                        a_cur = loadA(stage, k_group, i + 1, warp.lanes);
                                    }
                                    const a0 = extractExpBits(sc.a[i][0], k_group);
                                    const a1 = extractExpBits(sc.a[i][1], k_group);
                                    const bias: u32 = 0xc080_0000;
                                    var cur_factor: @Vector(4, f32) = .{
                                        @bitCast(a0 +% b_bits[0][0] +% bias),
                                        @bitCast(a0 +% b_bits[0][1] +% bias),
                                        @bitCast(a1 +% b_bits[0][0] +% bias),
                                        @bitCast(a1 +% b_bits[0][1] +% bias),
                                    };
                                    inline for (0..b_fragments) |j| {
                                        var next_factor: @Vector(4, f32) = undefined;
                                        if (j + 1 < b_fragments) {
                                            next_factor = .{
                                                @bitCast(a0 +% b_bits[j + 1][0] +% bias),
                                                @bitCast(a0 +% b_bits[j + 1][1] +% bias),
                                                @bitCast(a1 +% b_bits[j + 1][0] +% bias),
                                                @bitCast(a1 +% b_bits[j + 1][1] +% bias),
                                            };
                                        }
                                        row[j] = @mulAdd(@Vector(4, f32), partial[j], cur_factor, row[j]);
                                        if (j + 1 < b_fragments) cur_factor = next_factor;
                                    }
                                }
                                if (comptime defer_mxfp8 and k_group == 0 and i == 1) {
                                    if (step + prefetch < steps) copier.copy(problem, schedule, refill);
                                    cp_async.commitGroup();
                                }
                            }
                        }
                    } else {
                        var k_group: u32 = 0;
                        while (k_group < k_groups) : (k_group += 1) {
                            const shift: u5 = @intCast(k_group * 8);
                            const b_step = loadBStep(stage, k_group, warp.lanes);
                            var b_f32: [b_fragments][2]f32 = undefined;
                            inline for (0..b_fragments) |j| {
                                b_f32[j] = .{
                                    fp8.e8m0ToF32Fast(@truncate(sc.b[j][0] >> shift)),
                                    fp8.e8m0ToF32Fast(@truncate(sc.b[j][1] >> shift)),
                                };
                            }
                            inline for (sums, 0..) |*row, i| {
                                if (i < active) {
                                    const a = loadA(stage, k_group, i, warp.lanes);
                                    var partial: RowPartial = undefined;
                                    inline for (&partial, b_step) |*p, fragment| {
                                        p.* = nvptx.mmaSync(mma_options, a, fragment, zero_p);
                                    }
                                    const a0 = fp8.e8m0ToF32Fast(@truncate(sc.a[i][0] >> shift));
                                    const a1 = fp8.e8m0ToF32Fast(@truncate(sc.a[i][1] >> shift));
                                    inline for (0..b_fragments) |j| {
                                        const factor: @Vector(4, f32) = .{
                                            a0 * b_f32[j][0],
                                            a0 * b_f32[j][1],
                                            a1 * b_f32[j][0],
                                            a1 * b_f32[j][1],
                                        };
                                        row[j] = @mulAdd(@Vector(4, f32), partial[j], factor, row[j]);
                                    }
                                }
                            }
                            if (comptime defer_mxfp8) {
                                if (k_group == 0) {
                                    if (step + prefetch < steps) copier.copy(problem, schedule, refill);
                                    cp_async.commitGroup();
                                }
                            }
                        }
                    }
                    return;
                }
                inline for (0..k_groups) |k_group| {
                    const packed_sc = warp.packGroupScales(atom_words.*, k_group);
                    if (comptime k_group == k_groups - 1) {
                        if (cursor.k_tile + 1 < cursor.k_end) {
                            scale_ptrs.advance();
                            atom_words.* = warp.loadAtomWords(problem, cursor.k_tile + 1, scale_ptrs.*);
                        }
                    }
                    const b_step = loadBStep(stage, k_group, warp.lanes);
                    var a_cur = loadA(stage, k_group, 0, warp.lanes);
                    var b_f32: [b_fragments][2]f32 = undefined;
                    inline for (0..b_fragments) |j| {
                        var u = unpackBf16x2(packed_sc.b[j]);
                        if (comptime fast_f16) {
                            u[0] *= preshift_b_scale;
                            u[1] *= preshift_b_scale;
                        }
                        b_f32[j] = u;
                    }
                    inline for (sums, 0..) |*row, i| {
                        if (i < active) {
                            var partial: if (fast_f16) RowPartialF16 else RowPartial = undefined;
                            inline for (&partial, b_step) |*p, fragment| {
                                p.* = nvptx.mmaSync(
                                    if (comptime fast_f16) mma_f16_options else mma_options,
                                    a_cur,
                                    fragment,
                                    zero_p,
                                );
                            }
                            if (comptime i + 1 < a_fragments) {
                                a_cur = loadA(stage, k_group, i + 1, warp.lanes);
                            }
                            var a_u = unpackBf16x2(packed_sc.a[i]);
                            if (comptime fast_f16) {
                                a_u[0] *= preshift_a_scale;
                                a_u[1] *= preshift_a_scale;
                            }
                            var cur_factor: @Vector(4, f32) = .{
                                a_u[0] * b_f32[0][0],
                                a_u[0] * b_f32[0][1],
                                a_u[1] * b_f32[0][0],
                                a_u[1] * b_f32[0][1],
                            };
                            var cur_p: @Vector(4, f32) = if (comptime fast_f16) unpackF16x4(partial[0]) else partial[0];
                            inline for (0..b_fragments) |j| {
                                var next_factor: @Vector(4, f32) = undefined;
                                var next_p: @Vector(4, f32) = undefined;
                                if (j + 1 < b_fragments) {
                                    next_factor = .{
                                        a_u[0] * b_f32[j + 1][0],
                                        a_u[0] * b_f32[j + 1][1],
                                        a_u[1] * b_f32[j + 1][0],
                                        a_u[1] * b_f32[j + 1][1],
                                    };
                                    next_p = if (comptime fast_f16) unpackF16x4(partial[j + 1]) else partial[j + 1];
                                }
                                row[j] = @mulAdd(@Vector(4, f32), cur_p, cur_factor, row[j]);
                                if (j + 1 < b_fragments) {
                                    cur_factor = next_factor;
                                    cur_p = next_p;
                                }
                            }
                        }
                        if (comptime defer_mxfp8 and k_group == 0 and i == 1) {
                            if (step + prefetch < steps) copier.copy(problem, schedule, refill);
                            cp_async.commitGroup();
                        }
                    }
                }
            }

            inline fn multiplyStep(
                warp: Warp,
                problem: Problem,
                schedule: Schedule,
                tile: if (block_scales) Tile else void,
                cursor: Cursor,
                copier: *Copier,
                sums: *Accumulators,
                atom_words: *AtomWords,
                scale_ptrs: *AtomScalePtrs,
                stage: u32,
                refill: u32,
                step: u32,
                steps: u32,
                active: if (!fast_f32) u32 else void,
            ) void {
                if (comptime fast_f32) {
                    warp.multiplyFastF32(problem, schedule, copier, sums, stage, refill, step, steps);
                } else if (comptime atom_scales) {
                    warp.multiplyMxfp8(problem, schedule, cursor, copier, sums, atom_words, scale_ptrs, stage, refill, step, steps, active);
                } else {
                    const block_info: if (block_scales) BlockScaleInfo else void =
                        if (comptime block_scales) warp.blockScaleInfo(problem, tile, cursor, stage) else {};
                    const defer_row: ?u32 = if (k_groups > 1 and a_fragments > 1)
                        1
                    else if (k_groups == 1 and a_fragments >= 4)
                        0
                    else
                        null;
                    inline for (0..k_groups) |k_group| {
                        warp.multiplyGroup(
                            problem,
                            schedule,
                            copier,
                            sums,
                            block_info,
                            stage,
                            refill,
                            step,
                            steps,
                            k_group * group_k_steps,
                            active,
                            if (k_group == 0) defer_row else null,
                        );
                    }
                }
            }

            /// Row-by-row K-group multiply for `rowwise` and `block128` (`.promoted` and `.fast_f16`):
            /// preloads `GroupB` once (`8` or `16` `LDSM`) and iterates over `a_fragments` rows with
            /// one `RowPartial` (32 regs in FP32, 16 regs in FP16) plus 4-reg `a0_cur` software
            /// pipelining for step 0 of the next row, achieving exactly 32 `LDSM` per K=128 tile.
            inline fn multiplyGroup(
                warp: Warp,
                problem: Problem,
                schedule: Schedule,
                copier: *Copier,
                sums: *Accumulators,
                block_info: if (block_scales) BlockScaleInfo else void,
                stage: u32,
                refill: u32,
                step: u32,
                steps: u32,
                comptime k_step_base: u32,
                active: u32,
                comptime defer_after_row: ?u32,
            ) void {
                const b = loadGroupB(stage, k_step_base, warp.lanes);
                const split_row_partials = !block_scales and !fast_f16 and group_k_steps > 2 and b_fragments >= 8;
                var a0_cur: @Vector(4, u32) = loadA(stage, k_step_base, 0, warp.lanes);
                inline for (sums, 0..) |*row, r| {
                    if (r < active) {
                        const w0: if (block_scales) f32 else void = if (comptime block_scales)
                            layout.a_scales[stage][warp.localBlock()][warp.m + fragmentRow(r, 0, warp.lane)]
                        else {};
                        const w1: if (block_scales) f32 else void = if (comptime block_scales)
                            layout.a_scales[stage][warp.localBlock()][warp.m + fragmentRow(r, 1, warp.lane)]
                        else {};
                        if (comptime split_row_partials) {
                            var a_group: [group_k_steps]@Vector(4, u32) = undefined;
                            a_group[0] = a0_cur;
                            inline for (1..group_k_steps) |s| {
                                a_group[s] = loadA(stage, k_step_base + s, r, warp.lanes);
                            }
                            const half_frags = b_fragments / 2;
                            inline for (0..2) |j_half| {
                                const j_base = j_half * half_frags;
                                var partial: [half_frags]@Vector(4, f32) = @splat(@splat(0));
                                inline for (b, a_group) |b_step, a| {
                                    inline for (&partial, b_step[j_base..][0..half_frags]) |*sum, fragment| {
                                        sum.* = nvptx.mmaSync(mma_options, a, fragment, sum.*);
                                    }
                                }
                                if (comptime j_half == 1 and r + 1 < a_fragments) {
                                    a0_cur = loadA(stage, k_step_base, r + 1, warp.lanes);
                                }
                                inline for (row[j_base..][0..half_frags], partial) |*sum, p| {
                                    sum.* += p;
                                }
                            }
                        } else {
                            var partial: if (fast_f16) RowPartialF16 else RowPartial = @splat(@splat(0));
                            inline for (b, 0..) |b_step, s| {
                                const a = if (comptime s == 0)
                                    a0_cur
                                else
                                    loadA(stage, k_step_base + s, r, warp.lanes);
                                inline for (&partial, b_step) |*sum, fragment| {
                                    sum.* = nvptx.mmaSync(
                                        if (comptime fast_f16) mma_f16_options else mma_options,
                                        a,
                                        fragment,
                                        sum.*,
                                    );
                                }
                            }
                            if (comptime r + 1 < a_fragments) {
                                a0_cur = loadA(stage, k_step_base, r + 1, warp.lanes);
                            }
                            if (comptime !block_scales) {
                                inline for (row, partial) |*sum, p| {
                                    sum.* += if (comptime fast_f16) unpackF16x4(p) else p;
                                }
                            } else {
                                var sa0 = if (comptime scale_is_e8m0)
                                    fp8.e8m0ToF32Fast(@truncate(@as(u32, @bitCast(w0)) >> block_info.a_shift))
                                else
                                    w0;
                                var sa1 = if (comptime scale_is_e8m0)
                                    fp8.e8m0ToF32Fast(@truncate(@as(u32, @bitCast(w1)) >> block_info.a_shift))
                                else
                                    w1;
                                if (comptime fast_f16) {
                                    sa0 *= preshift_a_scale;
                                    sa1 *= preshift_a_scale;
                                }
                                inline for (row, partial, 0..) |*sum, p, j| {
                                    const weight = block_info.weights[j / half_fragments];
                                    const f0 = sa0 * weight;
                                    const f1 = sa1 * weight;
                                    const p_f32: @Vector(4, f32) = if (comptime fast_f16) unpackF16x4(p) else p;
                                    sum.* = @mulAdd(@Vector(4, f32), p_f32, .{ f0, f0, f1, f1 }, sum.*);
                                }
                            }
                        }
                    }
                    if (comptime defer_after_row) |target_row| {
                        if (comptime r == target_row) {
                            if (step + prefetch < steps) copier.copy(problem, schedule, refill);
                            cp_async.commitGroup();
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
                        if (comptime fast_f16) s *= preshift_a_scale;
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
                        if (comptime fast_f16) s *= preshift_b_scale;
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
                stage: u32,
            ) void {
                if (variant.scaling == .rowwise) warp.applyScales(problem, tile, sums);
                if (kind == .qk_rms_norm_rope) {
                    const warp_id = (warp.m / warp_m) * warps_n + warp.n;
                    quad_store.storeQkv(
                        .dedicated,
                        a_fragments,
                        output.qkv,
                        &qkv_sq,
                        tile.m_offset + warp.m,
                        tile.column_offset + warp.n * warp_n,
                        warp_id,
                        warp.lane,
                        sums,
                    );
                    return;
                }
                if (kind == .glu) {
                    storeGlu(
                        epilogue_spec.glu_activation,
                        if (block_scales) variant.scaling.scaleFormat() else .e8m0,
                        output.glu,
                        problem,
                        warp,
                        tile,
                        sums,
                        stage,
                    );
                    return;
                }
                const first_row = tile.m_offset + warp.m;
                const first_column = tile.column_offset + warp.n * (warp_n / halves);
                store(
                    epilogue_spec.activation,
                    output,
                    problem,
                    first_row,
                    first_column,
                    warp.lane,
                    warp.k_index,
                    sums,
                );
            }
        };

        /// Pairs the BF16 rounding of the sums with the GEMM store, which adds a zero bias.
        inline fn zPair(v: @Vector(4, f32), comptime h: u32) u32 {
            return bf16.pack(v[h * 2] + 0.0, v[h * 2 + 1] + 0.0);
        }

        /// Per-warp sum of squares for fusing head_dim=128 Q/K RMSNorm across warp pairs (0,1) and (2,3).
        var qkv_sq: [if (kind == .qk_rms_norm_rope) spatial_warps * warp_m else 0]f32 addrspace(.shared) = undefined;

        inline fn gluChunk(comptime activation: GluActivation, up: Chunk, gate: Chunk, limit: f32) Chunk {
            var result: Chunk = undefined;
            inline for (0..4) |w| {
                const u = bf16.unpack(up[w]);
                const g = bf16.unpack(gate[w]);
                result[w] = switch (activation) {
                    .swiglu => glu_math.swiglu2(u, g, limit),
                    .geglu_tanh => glu_math.gegluTanh2(u, g),
                };
            }
            return result;
        }

        /// Each quad holds one 32-column MXFP8 block after the transpose.
        /// Block128 combines four quads from neighboring warps, exchanging
        /// all rows' maxima in one round through shared memory.
        inline fn storeGlu(
            comptime activation: GluActivation,
            comptime format: ScaleFormat,
            glu: GluOutput,
            problem: Problem,
            warp: Warp,
            tile: Tile,
            sums: *const Accumulators,
            stage: u32,
        ) void {
            const quad = warp.lane % 4;
            const column = tile.column_offset + warp.n * (warp_n / halves) + quad * 8;
            var products: [a_fragments][2]Chunk = undefined;
            var block_amaxes: [if (block_scales) a_fragments else 0][2]f32 = undefined;
            inline for (sums, 0..) |row_fragments, i| {
                inline for (0..2) |h| {
                    var up_pairs: [half_fragments]u32 = undefined;
                    var gate_pairs: [half_fragments]u32 = undefined;
                    inline for (&up_pairs, &gate_pairs, 0..) |*up_pair, *gate_pair, j| {
                        up_pair.* = zPair(row_fragments[j], h);
                        gate_pair.* = zPair(row_fragments[j + half_fragments], h);
                    }
                    const up = quad_store.transposeQuad(up_pairs, quad);
                    const gate = quad_store.transposeQuad(gate_pairs, quad);
                    const tile_row = warp.m + fragmentRow(i, h, warp.lane);
                    const row = if (variant.scaling == .rowwise)
                        tile.m_offset + warp.m + fragmentRow(i, h, warp.lane)
                    else
                        tile.m_offset + tile_row;
                    if (row < problem.m) {
                        const index = (@as(u64, row) * glu.z_stride + column) / 8;
                        if (glu.z_up != 0) {
                            const z_up: [*]addrspace(.global) Chunk = @ptrFromInt(glu.z_up);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &z_up[index], up);
                        }
                        if (glu.z_gate != 0) {
                            const z_gate: [*]addrspace(.global) Chunk = @ptrFromInt(glu.z_gate);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &z_gate[index], gate);
                        }
                        // Rowwise output needs no inter-lane reduction. Skip activation
                        // entirely on padding, and keep its temporaries local to the store.
                        if (variant.scaling == .rowwise and column < glu.hidden) {
                            const index_h = (@as(u64, row) * glu.code_stride + column) / 8;
                            const h_out: [*]addrspace(.global) Chunk = @ptrFromInt(glu.codes);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &h_out[index_h], gluChunk(activation, up, gate, glu.limit));
                        }
                    }
                    if (variant.scaling == .rowwise) continue;
                    var chunk = gluChunk(activation, up, gate, glu.limit);
                    if (atom_scales) {
                        if (row >= problem.m or column >= glu.hidden) chunk = @splat(0) else if (column + 8 > glu.hidden) {
                            var words: @Vector(8, u16) = @bitCast(chunk);
                            inline for (0..8) |j| if (column + j >= glu.hidden) {
                                words[j] = 0;
                            };
                            chunk = @bitCast(words);
                        }
                        const amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(chunk), 4);
                        const scaling: fp8_swizzled.Scaling(.e8m0) = .init(amax);
                        if (row < problem.m) {
                            const codes_ptr: *addrspace(.global) fp8.Codes =
                                @ptrFromInt(glu.codes + @as(u64, row) * glu.code_stride + column);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, codes_ptr, fp8_swizzled.quantizeBf16Chunk(.e8m0, chunk, scaling));
                        }
                        if (quad == 0) {
                            const scales: [*]addrspace(.global) u8 = @ptrFromInt(glu.scales);
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &scales[fp8_swizzled.atomIndex(row, column / 32, glu.scale_spans)],
                                scaling.scale,
                            );
                        }
                    } else if (block_scales) {
                        products[i][h] = chunk;
                        block_amaxes[i][h] = fp8.maxNanOverLanes(fp8.amaxOfBf16(chunk), 4);
                    }
                }
            }
            if (!block_scales) return;
            // Reuse the just-consumed ring stage as `[warps_n][tile_m]f32` (0 static SMEM, 1-way banks).
            // All warps have finished reading `layout.stages[stage]`, and no cp.async refills `stage`
            // until after the trailing barrier (same invariant as `addWarpSums`).
            nvptx.barrierSyncAligned(.work_group, null);
            const glu_amax: *addrspace(.shared) [warps_n][tile_m]f32 = @ptrCast(@alignCast(&layout.stages[stage]));
            if (quad == 0) {
                inline for (0..a_fragments) |i| {
                    inline for (0..2) |h| {
                        const tile_row = warp.m + fragmentRow(i, h, warp.lane);
                        glu_amax[warp.n][tile_row] = block_amaxes[i][h];
                    }
                }
            }
            nvptx.barrierSyncAligned(.work_group, null);
            inline for (products, 0..) |row_products, i| {
                inline for (row_products, 0..) |chunk, h| {
                    const tile_row = warp.m + fragmentRow(i, h, warp.lane);
                    const row = tile.m_offset + tile_row;
                    var amax = glu_amax[0][tile_row];
                    inline for (1..warps_n) |w| {
                        amax = fp8.maxNan(amax, glu_amax[w][tile_row]);
                    }
                    const scaling: fp8_swizzled.Scaling(format) = .init(amax);
                    if (row < problem.m) {
                        const codes_ptr: *addrspace(.global) fp8.Codes =
                            @ptrFromInt(glu.codes + @as(u64, row) * glu.code_stride + column);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, codes_ptr, fp8_swizzled.quantizeBf16Chunk(format, chunk, scaling));
                    }
                    if (warp.n == 0) fp8_swizzled.writeBlock128ScaleAndPad(
                        format,
                        @ptrFromInt(glu.scales),
                        row,
                        problem.m,
                        tile.column_offset / scale_group,
                        glu.hidden / scale_group,
                        glu.scale_spans,
                        quad,
                        scaling.scale,
                    );
                }
            }
            nvptx.barrierSyncAligned(.work_group, null);
        }

        /// `mxfp8` kernels add the BF16 or FP32 residual to the FP32 sums before the one rounding to
        /// BF16. Bit 3 of `e8m0` marks an FP32 residual.
        inline fn residualPair(output: Output, row: u32, column: u32, problem: Problem) @Vector(2, f32) {
            if (output.residual == 0 or row >= problem.m or column >= problem.columns) return @splat(0);
            const index = (@as(u64, row) * output.residual_stride + column) / 2;
            if (output.residual_f32) {
                const pairs: [*]addrspace(.global) const @Vector(2, f32) = @ptrFromInt(output.residual);
                return nvptx.cache.load(.{ .operator = .cache_streaming }, &pairs[index]);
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
                                .store => if (atom_scales and activation == .none) store: {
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
                            var chunk = quad_store.transposeQuad(words, quad);
                            const fragment = @as(u32, group_index) * 4 + quad;
                            const column = first_column + fragment * 8;
                            if (fragment < half_fragments and row < problem.m and
                                column < problem.columns)
                            {
                                if (kind == .store) chunk = epilogue.activateChunk(activation, chunk);
                                if ((!atom_scales or activation != .none) and output.residual != 0) {
                                    if (atom_scales and output.residual_f32) {
                                        const act_vals = bf16.unpackChunk(chunk);
                                        const res_pairs: [*]addrspace(.global) const @Vector(2, f32) = @ptrFromInt(output.residual);
                                        const base = (@as(u64, row) * output.residual_stride + column) / 2;
                                        var out_vals: [8]f32 = undefined;
                                        inline for (0..4) |p| {
                                            const rp = nvptx.cache.load(.{ .operator = .cache_streaming }, &res_pairs[base + p]);
                                            out_vals[2 * p] = act_vals[2 * p] + rp[0];
                                            out_vals[2 * p + 1] = act_vals[2 * p + 1] + rp[1];
                                        }
                                        chunk = bf16.packChunk(out_vals);
                                    } else {
                                        chunk = epilogue.addChunk(
                                            chunk,
                                            residual[(@as(u64, row) * output.residual_stride + column) / 8],
                                        );
                                    }
                                }
                                if (epilogue_spec.grouped and (output.out_stride % 8 != 0 or column + 8 > problem.columns)) {
                                    const dest: [*]addrspace(.global) u16 = @ptrCast(output.out);
                                    const tail_words: @Vector(8, u16) = @bitCast(chunk);
                                    inline for (0..8) |j| {
                                        if (column + j < problem.columns) dest[@as(u64, row) * output.out_stride + column + j] = tail_words[j];
                                    }
                                } else nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &output.out[(@as(u64, row) * output.out_stride + column) / 8],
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

/// Zero-workspace register-direct MXFP8 decode kernel for `m <= 16` (`16` B columns per CTA).
/// Uses coalesced 128-bit (`Chunk`) global loads covering 64 contiguous bytes per instruction
/// (`2` scale blocks of 32 bytes) followed by `shfl.xor(2)` so all 4 threads of a group hold
/// matching K-elements within each 32-element MXFP8 scale block.
pub fn FewRowsMxfp8(comptime activation: epilogue.Activation) type {
    return struct {
        const warps = configurations.mxfp8_few_rows_warps;
        const threads = configurations.mxfp8_few_rows_threads;
        const max_m = configurations.mxfp8_few_rows_max_m;
        const b_rows = configurations.mxfp8_few_rows_b_rows;
        const partial_stride = configurations.mxfp8_few_rows_partial_stride;
        const a_tiles = max_m / 8;
        const Pair = @Vector(2, u32);
        const Sums = @Vector(4, f32);
        const Partials = [warps][max_m][partial_stride]f32;

        extern var shared_storage: [0]u8 align(128) addrspace(.shared);

        inline fn unpackTwoBlocks(v: Chunk, t: u32) [2]Pair {
            const hi = t >= 2;
            const send0: u32 = if (hi) v[0] else v[2];
            const send1: u32 = if (hi) v[1] else v[3];
            const got0 = warp_functions.shuffleXor(send0, 2);
            const got1 = warp_functions.shuffleXor(send1, 2);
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
            return base + fp8_swizzled.atomIndex(row, 0, row_atoms);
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
            var sa0_words: [a_tiles]u32 = undefined;
            var sa1_words: [a_tiles]u32 = undefined;
            inline for (0..a_tiles) |j| {
                sa0_words[j] = warp_functions.shuffleIdx(loaded.sa[j], lane0);
                sa1_words[j] = warp_functions.shuffleIdx(loaded.sa[j], lane1);
            }
            inline for (0..2) |h| {
                const low_blocks = unpackTwoBlocks(loaded.low[h], t);
                const high_blocks = unpackTwoBlocks(loaded.high[h], t);
                var a_blocks: [a_tiles][2]Pair = undefined;
                inline for (0..a_tiles) |j| a_blocks[j] = unpackTwoBlocks(loaded.a[j][h], t);
                inline for (0..2) |s| {
                    const c = h * 2 + s;
                    const shift: u5 = @intCast(c * 8);
                    const sb_low = fp8.e8m0ToF32Fast(@truncate(loaded.sb_low >> shift));
                    const sb_high = fp8.e8m0ToF32Fast(@truncate(loaded.sb_high >> shift));
                    const b_frag: @Vector(4, u32) = .{
                        low_blocks[s][0],
                        high_blocks[s][0],
                        low_blocks[s][1],
                        high_blocks[s][1],
                    };
                    inline for (0..a_tiles) |j| {
                        const a_frag: @Vector(2, u32) = .{ a_blocks[j][s][0], a_blocks[j][s][1] };
                        const p = nvptx.mmaSync(mma_options, b_frag, a_frag, @as(Sums, @splat(0)));
                        const sa0 = fp8.e8m0ToF32Fast(@truncate(sa0_words[j] >> shift));
                        const sa1 = fp8.e8m0ToF32Fast(@truncate(sa1_words[j] >> shift));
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

        inline fn addResidualVals(vals: *[8]f32, residual: u64, residual_stride: u32, residual_f32: bool, row: u32, col: u32) void {
            if (residual_f32) {
                const base = @as(u64, row) * residual_stride + col;
                if ((residual & 15) == 0 and (residual_stride & 3) == 0) {
                    const res_quads: [*]addrspace(.global) const @Vector(4, f32) = @ptrFromInt(residual);
                    const r0 = nvptx.cache.load(.{ .operator = .cache_streaming }, &res_quads[base / 4]);
                    const r1 = nvptx.cache.load(.{ .operator = .cache_streaming }, &res_quads[base / 4 + 1]);
                    inline for (0..4) |e| {
                        vals[e] += r0[e];
                        vals[4 + e] += r1[e];
                    }
                } else {
                    const res_pairs: [*]addrspace(.global) const @Vector(2, f32) = @ptrFromInt(residual);
                    inline for (0..4) |p| {
                        const rp = nvptx.cache.load(.{ .operator = .cache_streaming }, &res_pairs[base / 2 + p]);
                        vals[2 * p] += rp[0];
                        vals[2 * p + 1] += rp[1];
                    }
                }
            } else {
                const res_chunks: [*]addrspace(.global) const Chunk = @ptrFromInt(residual);
                const r = bf16.unpackChunk(
                    nvptx.cache.load(.{ .operator = .cache_streaming }, &res_chunks[(@as(u64, row) * residual_stride + col) / 8]),
                );
                inline for (0..8) |e| vals[e] += r[e];
            }
        }

        pub fn storeKernel(args_wire: anytype) void {
            const a = args_wire.a;
            const b = args_wire.b;
            const scale_a = @intFromPtr(args_wire.scale_a);
            const scale_b = @intFromPtr(args_wire.scale_b);
            const out = args_wire.out;
            const bias = @intFromPtr(args_wire.bias);
            const residual = @intFromPtr(args_wire.residual);
            const a_stride = args_wire.a_stride;
            const b_stride = args_wire.b_stride;
            const residual_f32 = args_wire.residual_f32 != 0;
            const out_stride = args_wire.out_stride;
            const residual_stride = args_wire.res_stride;
            const m = args_wire.m;
            const n = args_wire.n;
            const k = args_wire.k;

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

            if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);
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
            if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);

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
                    if (activation == .none) {
                        if (residual != 0) addResidualVals(&vals, residual, residual_stride, residual_f32, row, col);
                        if (bias != 0) {
                            const bias_chunks: [*]addrspace(.global) const Chunk = @ptrFromInt(bias);
                            const bv = bf16.unpackChunk(
                                nvptx.cache.loadNonCoherent(.cache_all_levels, &bias_chunks[col / 8]),
                            );
                            inline for (0..8) |e| vals[e] += bv[e];
                        }
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &out[(@as(u64, row) * out_stride + col) / 8], bf16.packChunk(vals));
                    } else {
                        if (bias != 0) {
                            const bias_chunks: [*]addrspace(.global) const Chunk = @ptrFromInt(bias);
                            const bv = bf16.unpackChunk(
                                nvptx.cache.loadNonCoherent(.cache_all_levels, &bias_chunks[col / 8]),
                            );
                            inline for (0..8) |e| vals[e] += bv[e];
                        }
                        var chunk = epilogue.activateChunk(activation, bf16.packChunk(vals));
                        if (residual != 0) {
                            if (residual_f32) {
                                var act_vals = bf16.unpackChunk(chunk);
                                addResidualVals(&act_vals, residual, residual_stride, residual_f32, row, col);
                                chunk = bf16.packChunk(act_vals);
                            } else {
                                const res_chunks: [*]addrspace(.global) const Chunk = @ptrFromInt(residual);
                                chunk = epilogue.addChunk(
                                    chunk,
                                    nvptx.cache.load(.{ .operator = .cache_streaming }, &res_chunks[(@as(u64, row) * residual_stride + col) / 8]),
                                );
                            }
                        }
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &out[(@as(u64, row) * out_stride + col) / 8], chunk);
                    }
                }
            }
        }
    };
}
