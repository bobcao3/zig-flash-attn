const std = @import("std");
const ops = @import("root.zig");

pub const ScaleFormat = ops.ScaleFormat;
pub const Activation = ops.Activation;
pub const GluActivation = ops.GluActivation;

/// `rowwise` kernels multiply the sum of row `r` and column `c` by the FP32 scales of row `r` of A
/// and row `c` of B. The kernels read the scales at element strides, and a zero stride gives
/// tensorwise scales. `block128` kernels multiply each K-group by the scales of its scale group.
/// `mxfp8` kernels multiply each 32-element K-group by the E8M0 scales of its row of A and of B.
pub const Scaling = enum { rowwise, block128, mxfp8 };

/// Accumulation policy for `sm_89` FP8 tensor-core GEMMs:
/// - `promoted`: `QMMA.16832.F32` promoted into true FP32 sums every K-group (`64`, `128`, or
///   `32` for `mxfp8`). Matches SM90's `promoted` accumulation.
/// - `fast_f32`: unpromoted `QMMA.16832.F32` directly into sums across K (cuBLAS/SM90-style
///   `fast_accum` on full-rate workstation/datacenter `sm_89`, `rowwise` only).
/// - `fast_f16`: `QMMA.16832.F16` with in-register 4-byte E4M3 exponent preshift and two-level
///   promotion into FP32 sums (2x consumer GeForce `sm_89` Tensor Core rate, zero FP16 overflow).
pub const Accumulation = enum { promoted, fast_f32, fast_f16 };

pub const Variant = struct {
    scaling: Scaling,
    accumulation: Accumulation = .promoted,
};

pub fn accumulationsOf(comptime scaling: Scaling) []const Accumulation {
    return switch (scaling) {
        .rowwise => &.{ .promoted, .fast_f32, .fast_f16 },
        .block128, .mxfp8 => &.{ .promoted, .fast_f16 },
    };
}

pub const variants: []const Variant = &.{
    .{ .scaling = .rowwise, .accumulation = .promoted },
    .{ .scaling = .rowwise, .accumulation = .fast_f32 },
    .{ .scaling = .rowwise, .accumulation = .fast_f16 },
    .{ .scaling = .block128, .accumulation = .promoted },
    .{ .scaling = .block128, .accumulation = .fast_f16 },
    .{ .scaling = .mxfp8, .accumulation = .promoted },
    .{ .scaling = .mxfp8, .accumulation = .fast_f16 },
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

pub const ModuleSpec = union(enum) {
    store: struct { scaling: Scaling, activation: Activation, accumulation: Accumulation },
    gated: struct { scaling: Scaling, activation: Activation, accumulation: Accumulation },
    low_rank,
    fp8_glu_quantize: struct { scaling: Scaling, accumulation: Accumulation },
    mxfp8_glu_quantize,
    qk_rms_norm_rope,
};

pub const module_specs = blk: {
    var list: []const ModuleSpec = &.{};
    for ([_]Scaling{ .rowwise, .block128, .mxfp8 }) |scaling| {
        for (std.enums.values(Activation)) |activation| {
            for (accumulationsOf(scaling)) |accumulation| {
                list = list ++ .{ModuleSpec{ .store = .{
                    .scaling = scaling,
                    .activation = activation,
                    .accumulation = accumulation,
                } }};
            }
        }
    }
    for ([_]Scaling{ .rowwise, .block128 }) |scaling| {
        for (std.enums.values(Activation)) |activation| {
            for (accumulationsOf(scaling)) |accumulation| {
                list = list ++ .{ModuleSpec{ .gated = .{
                    .scaling = scaling,
                    .activation = activation,
                    .accumulation = accumulation,
                } }};
            }
        }
    }
    for ([_]Scaling{ .rowwise, .block128 }) |scaling| {
        for (accumulationsOf(scaling)) |accumulation| {
            list = list ++ .{ModuleSpec{ .fp8_glu_quantize = .{
                .scaling = scaling,
                .accumulation = accumulation,
            } }};
        }
    }
    list = list ++ .{
        ModuleSpec.low_rank,
        ModuleSpec.mxfp8_glu_quantize,
        ModuleSpec.qk_rms_norm_rope,
    };
    break :blk list;
};

fn activationSuffix(comptime activation: Activation) []const u8 {
    return if (activation == .none) "" else "_" ++ @tagName(activation);
}

fn accumulationSuffix(comptime accumulation: Accumulation) []const u8 {
    return switch (accumulation) {
        .promoted => "",
        .fast_f32 => "_fast_accum",
        .fast_f16 => "_f16_fast_accum",
    };
}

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
        return tiling.stages * (operands + scales);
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

pub const tiling_128x256x64: Tiling = .{
    .tile_m = 128,
    .tile_n = 256,
    .tile_k = 64,
    .stages = 4,
    .warp_m = 64,
    .warp_n = 64,
    .k_warps = 1,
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

pub const tiling_128x128x64: Tiling = .{
    .tile_m = 128,
    .tile_n = 128,
    .tile_k = 64,
    .stages = 4,
    .warp_m = 32,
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

pub const tiling_64x128x128: Tiling = .{
    .tile_m = 64,
    .tile_n = 128,
    .tile_k = 128,
    .stages = 4,
    .warp_m = 32,
    .warp_n = 64,
    .k_warps = 2,
};

pub const tiling_64x128x64: Tiling = .{
    .tile_m = 64,
    .tile_n = 128,
    .tile_k = 64,
    .stages = 4,
    .warp_m = 32,
    .warp_n = 32,
    .k_warps = 1,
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

pub const tiling_128x64x64: Tiling = .{
    .tile_m = 128,
    .tile_n = 64,
    .tile_k = 64,
    .stages = 4,
    .warp_m = 64,
    .warp_n = 32,
    .k_warps = 1,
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

pub const tiling_32x64x64: Tiling = .{
    .tile_m = 32,
    .tile_n = 64,
    .tile_k = 64,
    .stages = 4,
    .warp_m = 32,
    .warp_n = 32,
    .k_warps = 2,
};

pub const rowwise_tilings: []const Tiling = &.{
    tiling_128x256x128,
    tiling_128x256x64,
    tiling_128x128x128,
    tiling_128x128x64,
    tiling_64x128x256,
    tiling_64x128x128,
    tiling_64x128x64,
    tiling_128x64x256,
    tiling_128x64x64,
    tiling_32x64x256,
    tiling_32x64x64,
};

pub const block128_tilings: []const Tiling = &.{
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
pub const mxfp8_few_rows_partial_stride = 20;
pub const mxfp8_few_rows_shared_bytes =
    mxfp8_few_rows_warps * mxfp8_few_rows_max_m * mxfp8_few_rows_partial_stride * @sizeOf(f32);

pub fn mxfp8FewRowsName(comptime activation: Activation) []const u8 {
    return std.fmt.comptimePrint("gemm_mxfp8{s}_sm89_m16", .{activationSuffix(activation)});
}

pub fn tilingsOf(comptime variant: Variant) []const Tiling {
    return switch (variant.scaling) {
        .rowwise => rowwise_tilings,
        .block128 => block128_tilings,
        .mxfp8 => mxfp8_tilings,
    };
}

pub fn gluTilingsOf(comptime scaling: Scaling) []const Tiling {
    return switch (scaling) {
        .rowwise => &.{ tiling_128x256x128, tiling_128x256x64 },
        .block128 => &.{tiling_128x256x128},
        .mxfp8 => &.{mxfp8_tilings[0]},
    };
}

pub fn gluScaleFormats(comptime scaling: Scaling) []const ScaleFormat {
    return if (scaling == .block128) &.{ .e8m0, .f32 } else &.{.e8m0};
}

pub fn gemmName(
    comptime variant: Variant,
    comptime kind: Kind,
    comptime activation: Activation,
    comptime tiling: Tiling,
) []const u8 {
    const acc_suffix = accumulationSuffix(variant.accumulation);
    const act_suffix = activationSuffix(activation);
    if (variant.scaling == .mxfp8) {
        return switch (kind) {
            .store => std.fmt.comptimePrint("gemm_mxfp8{s}_sm89_{d}x{d}x{d}{s}", .{
                act_suffix,
                tiling.tile_m,
                tiling.tile_n,
                tiling.tile_k,
                acc_suffix,
            }),
            .qk_rms_norm_rope => std.fmt.comptimePrint("gemm_mxfp8_qk_rms_norm_rope_d128_sm89_{d}x{d}x{d}{s}", .{
                tiling.tile_m,
                tiling.tile_n,
                tiling.tile_k,
                acc_suffix,
            }),
            .gated, .glu => unreachable,
        };
    }
    const kind_suffix = switch (kind) {
        .store => "",
        .gated => "_gated",
        .glu, .qk_rms_norm_rope => unreachable,
    };
    return std.fmt.comptimePrint("gemm_fp8_{s}{s}{s}_sm89_{d}x{d}x{d}{s}", .{
        @tagName(variant.scaling),
        kind_suffix,
        act_suffix,
        tiling.tile_m,
        tiling.tile_n,
        tiling.tile_k,
        acc_suffix,
    });
}

pub fn gluName(
    comptime variant: Variant,
    comptime glu_activation: GluActivation,
    comptime scale_format: ScaleFormat,
    comptime tiling: Tiling,
) []const u8 {
    const acc_suffix = accumulationSuffix(variant.accumulation);
    const gate_act = glu_activation.gateActivationName();
    return switch (variant.scaling) {
        .mxfp8 => std.fmt.comptimePrint("gemm_mxfp8_glu_{s}_quantize_sm89_{d}x{d}x{d}{s}", .{
            gate_act,
            tiling.tile_m,
            tiling.tile_n,
            tiling.tile_k,
            acc_suffix,
        }),
        .rowwise => std.fmt.comptimePrint("gemm_fp8_rowwise_glu_{s}_quantize_sm89_{d}x{d}x{d}{s}", .{
            gate_act,
            tiling.tile_m,
            tiling.tile_n,
            tiling.tile_k,
            acc_suffix,
        }),
        .block128 => std.fmt.comptimePrint("gemm_fp8_block128_{s}_glu_{s}_quantize_sm89_{d}x{d}x{d}{s}", .{
            @tagName(scale_format),
            gate_act,
            tiling.tile_m,
            tiling.tile_n,
            tiling.tile_k,
            acc_suffix,
        }),
    };
}

pub const decode_max_ms: []const u32 = &.{ 8, 16 };
pub const decode_k_warps: u32 = 4;
pub const decode_tile_n: u32 = 8;

pub fn decodeName(comptime scaling: Scaling, comptime activation: Activation, comptime max_m: u32) []const u8 {
    return std.fmt.comptimePrint("gemm_fp8_{s}{s}_sm89_m{d}", .{ @tagName(scaling), activationSuffix(activation), max_m });
}

pub fn decodeContigName(comptime scaling: Scaling, comptime activation: Activation) []const u8 {
    return std.fmt.comptimePrint("gemm_fp8_{s}{s}_sm89_m4", .{ @tagName(scaling), activationSuffix(activation) });
}

pub fn lowRankName(comptime variant: Variant, comptime tiling: Tiling) []const u8 {
    return std.fmt.comptimePrint("gemm_mxfp8_low_rank_sm89_{d}x{d}x{d}{s}", .{
        tiling.tile_m,
        tiling.tile_n,
        tiling.tile_k,
        accumulationSuffix(variant.accumulation),
    });
}

pub fn moduleName(comptime spec: ModuleSpec) []const u8 {
    return switch (spec) {
        .store => |s| if (s.scaling == .mxfp8)
            std.fmt.comptimePrint("gemm_mxfp8{s}{s}_sm89", .{
                activationSuffix(s.activation),
                accumulationSuffix(s.accumulation),
            })
        else
            std.fmt.comptimePrint("gemm_fp8_{s}{s}{s}_sm89", .{
                @tagName(s.scaling),
                activationSuffix(s.activation),
                accumulationSuffix(s.accumulation),
            }),
        .gated => |s| std.fmt.comptimePrint("gemm_fp8_{s}_gated{s}{s}_sm89", .{
            @tagName(s.scaling),
            activationSuffix(s.activation),
            accumulationSuffix(s.accumulation),
        }),
        .low_rank => "gemm_mxfp8_low_rank_sm89",
        .fp8_glu_quantize => |g| std.fmt.comptimePrint("gemm_fp8_{s}_glu_quantize{s}_sm89", .{
            @tagName(g.scaling),
            accumulationSuffix(g.accumulation),
        }),
        .mxfp8_glu_quantize => "gemm_mxfp8_glu_quantize_sm89",
        .qk_rms_norm_rope => "gemm_mxfp8_qk_rms_norm_rope_sm89",
    };
}

fn moduleTargets(comptime spec: ModuleSpec) ?[]const []const u8 {
    return switch (spec) {
        .store, .gated => null,
        .low_rank, .fp8_glu_quantize, .mxfp8_glu_quantize, .qk_rms_norm_rope => &.{"sm_89"},
    };
}

fn tiledLaunch(comptime scaling: Scaling, comptime tiling: Tiling) ops.Launch {
    return .{
        .threads = tiling.threads(),
        .shared_bytes = tiling.sharedBytes(scaling),
        .tile_m = tiling.tile_m,
        .tile_n = tiling.tile_n,
        .tile_k = tiling.tile_k,
        .stages = tiling.stages,
        .warp_m = tiling.warp_m,
        .warp_n = tiling.warp_n,
    };
}

fn specKernels(comptime spec: ModuleSpec) []const ops.Kernel {
    @setEvalBranchQuota(1_000_000);
    var kernels: []const ops.Kernel = &.{};
    switch (spec) {
        .store => |s| {
            const variant: Variant = .{ .scaling = s.scaling, .accumulation = s.accumulation };
            for (tilingsOf(variant)) |tiling| {
                kernels = kernels ++ .{ops.Kernel{
                    .name = gemmName(variant, .store, s.activation, tiling),
                    .abi = .sm89_store,
                    .launch = tiledLaunch(s.scaling, tiling),
                }};
            }
            if (s.accumulation == .promoted) {
                if (s.scaling == .mxfp8) {
                    kernels = kernels ++ .{ops.Kernel{
                        .name = mxfp8FewRowsName(s.activation),
                        .abi = .sm89_store,
                        .launch = .{
                            .threads = mxfp8_few_rows_threads,
                            .shared_bytes = mxfp8_few_rows_shared_bytes,
                            .tile_m = mxfp8_few_rows_max_m,
                            .tile_n = mxfp8_few_rows_b_rows,
                            .tile_k = mxfp8_atom_k,
                        },
                    }};
                } else {
                    kernels = kernels ++ .{ops.Kernel{
                        .name = decodeContigName(s.scaling, s.activation),
                        .abi = .sm89_store,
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
                            .name = decodeName(s.scaling, s.activation, max_m),
                            .abi = .sm89_store,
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
            }
        },
        .gated => |s| {
            const variant: Variant = .{ .scaling = s.scaling, .accumulation = s.accumulation };
            for (tilingsOf(variant)) |tiling| {
                kernels = kernels ++ .{ops.Kernel{
                    .name = gemmName(variant, .gated, s.activation, tiling),
                    .abi = .sm89_gated,
                    .launch = tiledLaunch(s.scaling, tiling),
                }};
            }
        },
        .low_rank => {
            for (accumulationsOf(.mxfp8)) |accum| {
                const variant: Variant = .{ .scaling = .mxfp8, .accumulation = accum };
                for (mxfp8_tilings) |tiling| {
                    kernels = kernels ++ .{ops.Kernel{
                        .name = lowRankName(variant, tiling),
                        .abi = .sm89_low_rank,
                        .launch = tiledLaunch(.mxfp8, tiling),
                    }};
                }
            }
        },
        .fp8_glu_quantize => |g| {
            const variant: Variant = .{ .scaling = g.scaling, .accumulation = g.accumulation };
            for (gluTilingsOf(g.scaling)) |tiling| {
                for (gluScaleFormats(g.scaling)) |fmt| {
                    for (std.enums.values(GluActivation)) |glu_act| {
                        kernels = kernels ++ .{ops.Kernel{
                            .name = gluName(variant, glu_act, fmt, tiling),
                            .abi = .sm89_glu,
                            .launch = tiledLaunch(g.scaling, tiling),
                        }};
                    }
                }
            }
        },
        .mxfp8_glu_quantize => {
            for (accumulationsOf(.mxfp8)) |accum| {
                const variant: Variant = .{ .scaling = .mxfp8, .accumulation = accum };
                for (gluTilingsOf(.mxfp8)) |tiling| {
                    for (std.enums.values(GluActivation)) |glu_act| {
                        kernels = kernels ++ .{ops.Kernel{
                            .name = gluName(variant, glu_act, .e8m0, tiling),
                            .abi = .sm89_glu,
                            .launch = tiledLaunch(.mxfp8, tiling),
                        }};
                    }
                }
            }
        },
        .qk_rms_norm_rope => {
            for (accumulationsOf(.mxfp8)) |accum| {
                const variant: Variant = .{ .scaling = .mxfp8, .accumulation = accum };
                for (mxfp8_tilings) |tiling| {
                    if (!hasQkRmsNormRope(variant, tiling)) continue;
                    kernels = kernels ++ .{ops.Kernel{
                        .name = gemmName(variant, .qk_rms_norm_rope, .none, tiling),
                        .abi = .sm89_qkv,
                        .launch = tiledLaunch(.mxfp8, tiling),
                    }};
                }
            }
        },
    }
    return kernels;
}

pub const modules: []const ops.Module = modules: {
    @setEvalBranchQuota(4_000_000);
    var list: [module_specs.len]ops.Module = undefined;
    for (module_specs, 0..) |spec, index| {
        list[index] = .{
            .name = moduleName(spec),
            .source = "gemm_fp8_sm89",
            .export_path = "zig/kernels/exports/sm89/gemm_fp8.zig",
            .family = .gemm_mma_sync,
            .variant = index,
            .arch = 89,
            .targets = moduleTargets(spec),
            .kernels = specKernels(spec),
        };
    }
    const final = list;
    break :modules &final;
};

pub fn kinds(comptime variant: Variant) []const Kind {
    return if (variant.scaling == .mxfp8) &.{.store} else &.{ .store, .gated };
}

pub fn hasGlu(comptime variant: Variant, comptime tiling: Tiling) bool {
    for (gluTilingsOf(variant.scaling)) |t| {
        if (std.meta.eql(tiling, t)) return true;
    }
    return false;
}

pub fn hasQkRmsNormRope(comptime variant: Variant, comptime tiling: Tiling) bool {
    return variant.scaling == .mxfp8 and std.meta.eql(tiling, mxfp8_tilings[0]);
}
