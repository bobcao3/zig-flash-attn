const std = @import("std");
const ops = @import("root.zig");

pub const ScaleFormat = ops.ScaleFormat;

/// `rowwise` kernels multiply the sum of row `r` and column `c` by the FP32 scales of row `r` of A
/// and row `c` of B. The kernels read the scales at element strides, and a zero stride gives
/// tensorwise scales. `block128` kernels multiply each chain by the scales of its scale group.
/// `mxfp8` kernels multiply each chain of 32 values by the E8M0 scales of its row of A and of B.
pub const Scaling = enum { rowwise, block128, mxfp8 };
/// `chains` kernels add the FP32 `mma` sum of each chain of at most 64 values of k to FP32 sums.
/// `fast` kernels use `QMMA.16832.F16` with in-register 4-byte E4M3 exponent preshift and two-level
/// promotion into full FP32 outer accumulators (2x consumer Ada Tensor Core rate, zero FP16
/// overflow even on adversarial all-448 inputs).
pub const Accumulation = enum { chains, fast };
pub const Variant = struct {
    scaling: Scaling,
    accumulation: Accumulation = .chains,
};
pub const variants: []const Variant = &.{
    .{ .scaling = .rowwise },
    .{ .scaling = .rowwise, .accumulation = .fast },
    .{ .scaling = .block128 },
    .{ .scaling = .block128, .accumulation = .fast },
    .{ .scaling = .mxfp8 },
    .{ .scaling = .mxfp8, .accumulation = .fast },
};

/// Bit-parallel 4-byte E4M3FN exponent decrement by `d` (`0..8`), dividing each finite E4M3 lane
/// by `2^d` without cross-byte borrows. Each byte is `[s:1 | exp:4 | man:3]` (bias 7):
/// - `exp > d` (normal stays normal): exact `exp' = exp - d`, sign and mantissa preserved.
/// - `exp == d` (normal becomes subnormal): `exp' = 0`, sign and mantissa preserved (`<= 0.5 * 2^-6` error).
/// - `exp < d` (includes `0` and subnormals): clamped cleanly to `0x00`.
/// For `d == 8` (MSB of the 4-bit exponent), `exp >= 8` iff bit 6 (`0x40`) is set and subtracting
/// 8 simply clears bit 6, requiring only 4 integer ops (`SHF`, `LOP3`, `IMAD`, `LOP3`).
/// Expects finite E4M3 codes (quantized inputs are always finite; NaN `0x7F`/`0xFF` is not preserved).
pub inline fn preshiftE4m3x4(x: u32, comptime d: u4) u32 {
    if (d == 0) return x;
    if (d == 8) {
        const keep = (x >> 6) & 0x0101_0101;
        // 0xBF preserves sign (bit 7), low exponent bits (5..3), and mantissa (2..0) while clearing bit 6.
        return x & (keep *% 0xBF);
    }
    comptime std.debug.assert(d <= 8);
    const d_rep: u32 = (@as(u32, d) << 3) * 0x0101_0101;
    // Bit 7 guard prevents borrows across byte lanes; `d_rep` has zero low 3 bits so mantissas pass through.
    const guarded = x | 0x8080_8080;
    const shifted = guarded -% d_rep;
    // Bit 7 of each byte in `shifted` is 1 iff `exp >= d`.
    const keep_bits = shifted & 0x8080_8080;
    // Expand per-byte bit 7 (0x80 or 0x00) into 7-bit magnitude mask (0x7F or 0x00).
    const mask_lo7 = keep_bits -% (keep_bits >> 7);
    return (x & keep_bits) | (shifted & mask_lo7);
}
pub const Kind = enum { store, gated, glu, qk_rms_norm_rope };
pub const GluActivation = enum(u32) { swiglu, geglu_tanh };
pub const Element = enum { bf16, f32 };
pub const Quantizer = enum { rows, tiles, tensorwise, amax };

/// A `block128` scale covers `scale_group` values of an activation row, or a weight tile of
/// `scale_group` rows by `scale_group` values.
pub const scale_group = 128;
/// A scale atom holds the four E8M0 scales of 128 values of a row in one word.
pub const mxfp8_atom_k = 128;

/// The `k_warps` warps of a warp tile split the `tile_k` values of each k tile.
pub const Tiling = struct {
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    stages: u32,
    warp_m: u32,
    warp_n: u32,
    k_warps: u32,

    pub fn threads(tiling: Tiling) u32 {
        const warp_tiles = tiling.tile_m / tiling.warp_m * (tiling.tile_n / tiling.warp_n);
        return warp_tiles * tiling.k_warps * 32;
    }

    pub fn sharedBytes(tiling: Tiling, scaling: Scaling) u32 {
        const operands = (tiling.tile_m + tiling.tile_n) * tiling.tile_k;
        const scales = switch (scaling) {
            .rowwise, .mxfp8 => 0,
            .block128 => @max(1, tiling.tile_k / scale_group) * (tiling.tile_m + 4) * @sizeOf(f32),
        };
        const warp_scales = 0;
        return tiling.stages * (operands + scales) + warp_scales;
    }
};

pub const tiling_128x256x128: Tiling = .{
    .tile_m = 128,
    .tile_n = 256,
    .tile_k = 128,
    .stages = 2,
    .warp_m = 64,
    .warp_n = 64,
    .k_warps = 1,
};

pub const tiling_64x128x256: Tiling = .{
    .tile_m = 64,
    .tile_n = 128,
    .tile_k = 256,
    .stages = 2,
    .warp_m = 32,
    .warp_n = 64,
    .k_warps = 2,
};

/// The narrow tiles of this tiling suit products with few rows.
pub const tiling_32x64x256: Tiling = .{
    .tile_m = 32,
    .tile_n = 64,
    .tile_k = 256,
    .stages = 4,
    .warp_m = 32,
    .warp_n = 32,
    .k_warps = 4,
};

pub const tiling_128x128x128: Tiling = .{
    .tile_m = 128,
    .tile_n = 128,
    .tile_k = 128,
    .stages = 3,
    .warp_m = 64,
    .warp_n = 64,
    .k_warps = 2,
};

pub const tiling_128x64x256: Tiling = .{
    .tile_m = 128,
    .tile_n = 64,
    .tile_k = 256,
    .stages = 2,
    .warp_m = 64,
    .warp_n = 64,
    .k_warps = 4,
};

pub const tilings: []const Tiling = &.{
    tiling_128x256x128,
    tiling_64x128x256,
    tiling_32x64x256,
    tiling_128x128x128,
    tiling_128x64x256,
};

/// `mxfp8` kernels load 512-byte scale atoms directly through L1 cache, leaving the full 99 KiB
/// shared memory budget for operand stages.
pub const mxfp8_tilings: []const Tiling = &.{
    .{ .tile_m = 128, .tile_n = 256, .tile_k = 128, .stages = 2, .warp_m = 64, .warp_n = 64, .k_warps = 1 },
    .{ .tile_m = 128, .tile_n = 128, .tile_k = 128, .stages = 3, .warp_m = 32, .warp_n = 64, .k_warps = 1 },
    .{ .tile_m = 64, .tile_n = 128, .tile_k = 128, .stages = 3, .warp_m = 32, .warp_n = 64, .k_warps = 2 },
    .{ .tile_m = 32, .tile_n = 64, .tile_k = 256, .stages = 3, .warp_m = 32, .warp_n = 32, .k_warps = 4 },
    .{ .tile_m = 32, .tile_n = 32, .tile_k = 256, .stages = 5, .warp_m = 32, .warp_n = 32, .k_warps = 8 },
};

pub const mxfp8_few_rows_warps = 8;
pub const mxfp8_few_rows_threads = mxfp8_few_rows_warps * 32;
pub const mxfp8_few_rows_max_m = 16;
pub const mxfp8_few_rows_b_rows = 16;
pub const mxfp8_few_rows_partial_stride = 17;
pub const mxfp8_few_rows_shared_bytes =
    mxfp8_few_rows_warps * mxfp8_few_rows_max_m * mxfp8_few_rows_partial_stride * @sizeOf(f32);
pub const mxfp8_few_rows_name = "mxfp8_mm_abt_sm89_m16";

pub fn tilingsOf(comptime variant: Variant) []const Tiling {
    return if (variant.scaling == .mxfp8) mxfp8_tilings else tilings;
}

pub const quantize_threads = 256;

pub fn gemmName(
    comptime variant: Variant,
    comptime kind: Kind,
    comptime tiling: Tiling,
) []const u8 {
    const fast_suffix = if (variant.accumulation == .fast) "_fast" else "";
    if (variant.scaling == .mxfp8) {
        if (kind == .qk_rms_norm_rope) {
            return std.fmt.comptimePrint("mxfp8_mm_qk_rms_norm_rope_d128_sm89{s}_{d}x{d}", .{ fast_suffix, tiling.tile_m, tiling.tile_n });
        }
        const operation = if (kind == .glu) "glu" else "abt";
        return std.fmt.comptimePrint("mxfp8_mm_{s}_sm89{s}_{d}x{d}", .{ operation, fast_suffix, tiling.tile_m, tiling.tile_n });
    }
    return std.fmt.comptimePrint("fp8_gemm_{s}{s}_{s}_{d}x{d}", .{
        @tagName(variant.scaling),
        fast_suffix,
        @tagName(kind),
        tiling.tile_m,
        tiling.tile_n,
    });
}

pub const decode_max_ms: []const u32 = &.{ 8, 16 };
pub const decode_k_warps: u32 = 4;
pub const decode_tile_n: u32 = 8;

pub fn decodeName(comptime scaling: Scaling, comptime max_m: u32) []const u8 {
    return std.fmt.comptimePrint("fp8_gemm_{s}_store_m{d}", .{ @tagName(scaling), max_m });
}

pub fn decodeContigName(comptime scaling: Scaling) []const u8 {
    return std.fmt.comptimePrint("fp8_gemm_{s}_store_m4", .{@tagName(scaling)});
}

pub fn lowRankName(comptime variant: Variant, comptime tiling: Tiling) []const u8 {
    const fast_suffix = if (variant.accumulation == .fast) "_fast" else "";
    return std.fmt.comptimePrint("mxfp8_mm_abt_low_rank_sm89{s}_{d}x{d}", .{ fast_suffix, tiling.tile_m, tiling.tile_n });
}

pub fn quantizerName(
    comptime quantizer: Quantizer,
    comptime element: Element,
    comptime format: ScaleFormat,
) []const u8 {
    const prefix = if (quantizer == .amax) "fp8_" else "fp8_quantize_";
    const suffix = if (format == .e8m0) "_e8m0" else "";
    return prefix ++ @tagName(quantizer) ++ "_" ++ @tagName(element) ++ suffix;
}

pub const modules: []const ops.Module = &.{
    .{
        .name = "fp8_gemm_sm89",
        .source = "fp8_gemm_sm89",
        .export_path = "zig/kernels/exports/sm89/fp8_gemm.zig",
        .family = .gemm_mma_sync,
        .arch = 89,
        .kernels = gemmKernels(),
    },
    .{
        .name = "fp8_quantize_sm89",
        .source = "fp8_quantize",
        .export_path = "zig/kernels/exports/sm89/fp8_quantize.zig",
        .family = .quant,
        .arch = 89,
        .kernels = quantizerKernels(),
    },
};

fn gemmKernels() []const ops.Kernel {
    @setEvalBranchQuota(100_000);
    var kernels: []const ops.Kernel = &.{};
    for (variants) |variant| {
        for (tilingsOf(variant)) |tiling| {
            const glu: []const Kind = if (hasGlu(variant, tiling)) &.{.glu} else &.{};
            const qkv: []const Kind = if (hasQkRmsNormRope(variant, tiling)) &.{.qk_rms_norm_rope} else &.{};
            const low_rank: []const []const u8 = if (variant.scaling == .mxfp8) &.{lowRankName(variant, tiling)} else &.{};
            var names: []const []const u8 = low_rank;
            for (kinds(variant) ++ glu ++ qkv) |kind| names = names ++ .{gemmName(variant, kind, tiling)};
            for (names) |name| {
                kernels = kernels ++ .{ops.Kernel{
                    .name = name,
                    .launch = .{
                        .threads = tiling.threads(),
                        .shared_bytes = tiling.sharedBytes(variant.scaling),
                        .tile_m = tiling.tile_m,
                        .tile_n = tiling.tile_n,
                        .tile_k = tiling.tile_k,
                        .stages = tiling.stages,
                        .warp_m = tiling.warp_m,
                        .warp_n = tiling.warp_n,
                    },
                }};
            }
        }
    }
    for ([_]Scaling{ .block128, .rowwise }) |scaling| {
        kernels = kernels ++ .{ops.Kernel{
            .name = decodeContigName(scaling),
            .launch = .{
                .threads = 256,
                .shared_bytes = 0,
                .tile_m = 4,
                .tile_n = 8,
                .tile_k = 2048,
                .stages = 1,
                .warp_m = 4,
                .warp_n = 1,
            },
        }};
        for (decode_max_ms) |max_m| {
            kernels = kernels ++ .{ops.Kernel{
                .name = decodeName(scaling, max_m),
                .launch = .{
                    .threads = decode_k_warps * 32,
                    .shared_bytes = 0,
                    .tile_m = max_m,
                    .tile_n = decode_tile_n,
                    .tile_k = scale_group,
                    .stages = 1,
                    .warp_m = max_m,
                    .warp_n = decode_tile_n,
                },
            }};
        }
    }
    kernels = kernels ++ .{ops.Kernel{
        .name = mxfp8_few_rows_name,
        .launch = .{
            .threads = mxfp8_few_rows_threads,
            .shared_bytes = mxfp8_few_rows_shared_bytes,
            .tile_m = mxfp8_few_rows_max_m,
            .tile_n = mxfp8_few_rows_b_rows,
            .tile_k = mxfp8_atom_k,
        },
    }};
    return kernels;
}

pub fn kinds(comptime variant: Variant) []const Kind {
    return if (variant.scaling == .mxfp8) &.{.store} else &.{ .store, .gated };
}

pub fn hasGlu(comptime variant: Variant, comptime tiling: Tiling) bool {
    return switch (variant.scaling) {
        .block128 => std.meta.eql(tiling, tiling_128x256x128),
        .mxfp8 => std.meta.eql(tiling, mxfp8_tilings[0]),
        .rowwise => std.meta.eql(tiling, tiling_128x256x128),
    };
}

pub fn hasQkRmsNormRope(comptime variant: Variant, comptime tiling: Tiling) bool {
    return variant.scaling == .mxfp8 and std.meta.eql(tiling, mxfp8_tilings[0]);
}

fn quantizerKernels() []const ops.Kernel {
    var kernels: []const ops.Kernel = &.{};
    for ([_]Quantizer{ .rows, .tiles, .tensorwise, .amax }) |quantizer| {
        const formats: []const ScaleFormat = switch (quantizer) {
            .rows, .tiles => &.{ .f32, .e8m0 },
            .tensorwise, .amax => &.{.f32},
        };
        for ([_]Element{ .bf16, .f32 }) |element| {
            for (formats) |format| {
                kernels = kernels ++ .{ops.Kernel{
                    .name = quantizerName(quantizer, element, format),
                    .launch = .{
                        .threads = quantize_threads,
                        .tile_m = if (quantizer == .tiles) scale_group else 0,
                    },
                }};
            }
        }
    }
    return kernels;
}
