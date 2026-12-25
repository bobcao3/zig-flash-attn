//! Declarative correctness and benchmark cases for BF16, FP8, MXFP8, fused-GLU, and
//! fused-QKV-prep GEMM operators.

const std = @import("std");
const host = @import("host");
const kc = @import("../kernel_case.zig");
const ib = @import("../input_builder.zig");

const Axis = kc.Axis;
const KernelCase = kc.KernelCase;
const OutputTolerance = kc.OutputTolerance;
const gemm_launch = host.launch.gemm;

const tol_gemm_bf16: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 5e-2, .rtol = 2e-2 } },
    .on_split_k = .{ .atol_rtol = .{ .atol = 1e-1, .rtol = 3e-2 } },
};

const tol_gemm_f32: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 2e-2, .rtol = 1e-2 } },
    .on_split_k = .{ .atol_rtol = .{ .atol = 5e-2, .rtol = 2e-2 } },
};

const tol_gemm_fp8: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 5e-2, .rtol = 2e-2 } },
    .on_split_k = .{ .atol_rtol = .{ .atol = 1e-1, .rtol = 3e-2 } },
};

const tol_glu_codes: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 4.0, .rtol = 0.20, .max_outlier_fraction = 0.05 } },
    .on_split_k = .{ .atol_rtol = .{ .atol = 8.0, .rtol = 0.25, .max_outlier_fraction = 0.08 } },
};

const tol_glu_scale_e8m0: OutputTolerance = .{
    .default = .{ .ulp = .{ .max_ulp = 1 } },
    .on_split_k = .{ .ulp = .{ .max_ulp = 1 } },
};

const tol_glu_scale_f32: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 5e-3, .rtol = 5e-2 } },
    .on_split_k = .{ .atol_rtol = .{ .atol = 1e-2, .rtol = 8e-2 } },
};

const tol_qkv_out: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 5e-2, .rtol = 2e-2 } },
    .on_split_k = .{ .atol_rtol = .{ .atol = 1e-1, .rtol = 3e-2 } },
};

const tol_qkv_out_fast_accum: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 1e-1, .rtol = 3e-2 } },
    .on_split_k = .{ .atol_rtol = .{ .atol = 1.5e-1, .rtol = 4e-2 } },
};

const dyn_m_any: kc.DynamicBounds = .{ .min = 1, .max = 16384, .multiple_of = 1 };
const dyn_m_128: kc.DynamicBounds = .{ .min = 128, .max = 16384, .multiple_of = 128 };

fn bf16QkvCase(comptime id: []const u8, comptime m: u64, comptime bench: bool) KernelCase(gemm_launch.GemmBf16Params) {
    return .{
        .id = id,
        .dynamic_group = "gemm_bf16_qkv",
        .benchmark = bench,
        .min_sm_arch = 80,
        .inputs = .{
            .a = ib.gaussian(.{ Axis.dynamic("m", m, dyn_m_any), Axis.fixed(6144) }, .bf16, 0.125),
            .b = ib.gaussian(.{ Axis.fixed(6144), Axis.fixed(6144) }, .bf16, 0.125),
            .b_up = null,
            .bias = null,
            .bias_up = null,
            .residual = null,
            .activation = .none,
        },
        .tolerances = .{ .out = tol_gemm_bf16, .workspace = null },
    };
}

pub const gemm_bf16_cases: []const KernelCase(gemm_launch.GemmBf16Params) = &.{
    .{
        .id = "gemm_bf16_store_few_rows_bias_res_act",
        .min_sm_arch = 80,
        .inputs = .{
            .a = ib.gaussian(.{ Axis.fixed(13), Axis.fixed(512) }, .bf16, 0.25),
            .b = ib.gaussian(.{ Axis.fixed(768), Axis.fixed(512) }, .bf16, 0.25),
            .b_up = null,
            .bias = ib.gaussian(.{Axis.fixed(768)}, .bf16, 0.25),
            .bias_up = null,
            .residual = ib.gaussian(.{ Axis.fixed(13), Axis.fixed(768) }, .bf16, 0.25),
            .activation = .gelu_tanh,
        },
        .tolerances = .{ .out = tol_gemm_bf16, .workspace = null },
    },
    .{
        .id = "gemm_bf16_store_3d_batched",
        .min_sm_arch = 80,
        .inputs = .{
            .a = ib.gaussian(.{ Axis.fixed(2), Axis.fixed(65), Axis.fixed(512) }, .bf16, 0.25),
            .b = ib.gaussian(.{ Axis.fixed(512), Axis.fixed(512) }, .bf16, 0.25),
            .b_up = null,
            .bias = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.25),
            .bias_up = null,
            .residual = null,
            .activation = .silu,
        },
        .tolerances = .{ .out = tol_gemm_bf16, .workspace = null },
    },
    .{
        .id = "gemm_bf16_store_f32_out",
        .min_sm_arch = 80,
        .inputs = .{
            .a = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(512) }, .bf16, 0.25),
            .b = ib.gaussian(.{ Axis.fixed(512), Axis.fixed(512) }, .bf16, 0.25),
            .b_up = null,
            .bias = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.25),
            .bias_up = null,
            .residual = null,
            .activation = .none,
        },
        .outputs = .{ .out = .{ .element_type = .f32 } },
        .tolerances = .{ .out = tol_gemm_f32, .workspace = null },
    },
    .{
        .id = "gemm_bf16_gated_silu",
        .min_sm_arch = 80,
        .inputs = .{
            .a = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(512) }, .bf16, 0.20),
            .b = ib.gaussian(.{ Axis.fixed(512), Axis.fixed(512) }, .bf16, 0.20),
            .b_up = ib.gaussian(.{ Axis.fixed(512), Axis.fixed(512) }, .bf16, 0.20),
            .bias = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.125),
            .bias_up = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.125),
            .residual = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(512) }, .bf16, 0.25),
            .activation = .silu,
        },
        .tolerances = .{ .out = tol_gemm_bf16, .workspace = null },
    },
    bf16QkvCase("gemm_bf16_qkv_m16", 16, false),
    bf16QkvCase("gemm_bf16_qkv_m1124", 1124, true),
    bf16QkvCase("gemm_bf16_qkv_m4196", 4196, true),
    bf16QkvCase("gemm_bf16_qkv_m8392", 8392, true),
};

fn fp8Qwen21QkvCase(comptime id: []const u8, comptime m: u64, comptime bench: bool) KernelCase(gemm_launch.GemmFp8Params) {
    const a_pair = ib.fp8RowBlock128("a", .{ Axis.dynamic("m", m, dyn_m_any), Axis.fixed(4096) }, 0.125, .e8m0, true);
    const b_pair = ib.fp8Tile128x128("b", .{ Axis.fixed(12288), Axis.fixed(4096) }, 0.125, .e8m0, true);
    return .{
        .id = id,
        .dynamic_group = "qwen21_qkv_fp8",
        .benchmark = bench,
        .min_sm_arch = 89,
        .inputs = .{
            .a = a_pair.data,
            .b = b_pair.data,
            .b_up = null,
            .a_scale = a_pair.scale,
            .b_scale = b_pair.scale,
            .up_scale = null,
            .bias = null,
            .bias_up = null,
            .residual = null,
            .activation = .none,
            .fast_accum = false,
        },
        .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
    };
}

pub const gemm_fp8_cases: []const KernelCase(gemm_launch.GemmFp8Params) = &.{
    blk: {
        const a_pair = ib.fp8Rowwise("a", .{ Axis.fixed(130), Axis.fixed(512) }, 0.25);
        const b_pair = ib.fp8Rowwise("b", .{ Axis.fixed(768), Axis.fixed(512) }, 0.25);
        break :blk .{
            .id = "gemm_fp8_rowwise_bias",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .b_up = null,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .up_scale = null,
                .bias = ib.gaussian(.{Axis.fixed(768)}, .bf16, 0.25),
                .bias_up = null,
                .residual = null,
                .activation = .none,
                .fast_accum = false,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    blk: {
        const a_pair = ib.fp8Rowwise("a", .{ Axis.fixed(256), Axis.fixed(1024) }, 0.20);
        const b_pair = ib.fp8Rowwise("b", .{ Axis.fixed(1024), Axis.fixed(1024) }, 0.20);
        break :blk .{
            .id = "gemm_fp8_rowwise_fast_accum",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .b_up = null,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .up_scale = null,
                .bias = null,
                .bias_up = null,
                .residual = null,
                .activation = .none,
                .fast_accum = true,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    blk: {
        const a_pair = ib.fp8RowBlock128("a", .{ Axis.fixed(256), Axis.fixed(1024) }, 0.20, .e8m0, true);
        const b_pair = ib.fp8Tile128x128("b", .{ Axis.fixed(1024), Axis.fixed(1024) }, 0.20, .e8m0, true);
        break :blk .{
            .id = "gemm_fp8_b128_swizzled_e8m0_unpadded_n",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .b_up = null,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .up_scale = null,
                .bias = ib.gaussian(.{Axis.fixed(960)}, .bf16, 0.25),
                .bias_up = null,
                .residual = null,
                .activation = .none,
                .fast_accum = false,
            },
            .outputs = .{ .out = .{ .last_extent = 960 } },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    blk: {
        const a_pair = ib.fp8RowBlock128("a", .{ Axis.fixed(256), Axis.fixed(1024) }, 0.20, .f32, true);
        const b_pair = ib.fp8Tile128x128("b", .{ Axis.fixed(1024), Axis.fixed(1024) }, 0.20, .f32, true);
        break :blk .{
            .id = "gemm_fp8_b128_swizzled_f32",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .b_up = null,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .up_scale = null,
                .bias = null,
                .bias_up = null,
                .residual = null,
                .activation = .none,
                .fast_accum = false,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    blk: {
        const a_pair = ib.fp8RowBlock128("a", .{ Axis.fixed(130), Axis.fixed(512) }, 0.25, .f32, false);
        const b_pair = ib.fp8Tile128x128("b", .{ Axis.fixed(512), Axis.fixed(512) }, 0.25, .f32, false);
        break :blk .{
            .id = "gemm_fp8_b128_linear_f32",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .b_up = null,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .up_scale = null,
                .bias = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.25),
                .bias_up = null,
                .residual = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(512) }, .bf16, 0.25),
                .activation = .none,
                .fast_accum = false,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    blk: {
        const a_pair = ib.fp8Tensorwise("a", .{ Axis.fixed(128), Axis.fixed(512) }, 0.25);
        const b_pair = ib.fp8Tensorwise("b", .{ Axis.fixed(512), Axis.fixed(512) }, 0.25);
        break :blk .{
            .id = "gemm_fp8_tensorwise_gelu",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .b_up = null,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .up_scale = null,
                .bias = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.25),
                .bias_up = null,
                .residual = null,
                .activation = .gelu_tanh,
                .fast_accum = false,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    blk: {
        const a_pair = ib.fp8Rowwise("a", .{ Axis.fixed(130), Axis.fixed(512) }, 0.20);
        const b_pair = ib.fp8Rowwise("b", .{ Axis.fixed(512), Axis.fixed(512) }, 0.20);
        const up_pair = ib.fp8Rowwise("b_up", .{ Axis.fixed(512), Axis.fixed(512) }, 0.20);
        break :blk .{
            .id = "gemm_fp8_gated_silu",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .b_up = up_pair.data,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .up_scale = up_pair.scale,
                .bias = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.125),
                .bias_up = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.125),
                .residual = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(512) }, .bf16, 0.25),
                .activation = .silu,
                .fast_accum = false,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    fp8Qwen21QkvCase("qwen21_qkv_fp8_m4", 4, true),
    fp8Qwen21QkvCase("qwen21_qkv_fp8_m1024", 1024, false),
    fp8Qwen21QkvCase("qwen21_qkv_fp8_m4096", 4096, true),
    fp8Qwen21QkvCase("qwen21_qkv_fp8_m4136", 4136, true),
    fp8Qwen21QkvCase("qwen21_qkv_fp8_m8232", 8232, true),
    blk: {
        const a_pair = ib.fp8RowBlock128("a", .{ Axis.fixed(256), Axis.fixed(1024) }, 0.20, .e8m0, true);
        const b_pair = ib.fp8Tile128x128("b", .{ Axis.fixed(1024), Axis.fixed(1024) }, 0.20, .e8m0, true);
        break :blk .{
            .id = "gemm_fp8_b128_swizzled_e8m0_fast_accum",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .b_up = null,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .up_scale = null,
                .bias = null,
                .bias_up = null,
                .residual = null,
                .activation = .none,
                .fast_accum = true,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    blk: {
        const a_pair = ib.fp8Rowwise("a", .{ Axis.fixed(130), Axis.fixed(512) }, 0.20);
        const b_pair = ib.fp8Rowwise("b", .{ Axis.fixed(512), Axis.fixed(512) }, 0.20);
        const up_pair = ib.fp8Rowwise("b_up", .{ Axis.fixed(512), Axis.fixed(512) }, 0.20);
        break :blk .{
            .id = "gemm_fp8_gated_silu_fast_accum",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .b_up = up_pair.data,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .up_scale = up_pair.scale,
                .bias = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.125),
                .bias_up = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.125),
                .residual = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(512) }, .bf16, 0.25),
                .activation = .silu,
                .fast_accum = true,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    .{
        .id = "gemm_fp8_rowwise_fast_accum_max448_stress",
        .min_sm_arch = 89,
        .inputs = .{
            .a = ib.adversarial(.{ Axis.fixed(128), Axis.fixed(512) }, .fp8_e4m3, .near_fp8_max),
            .b = ib.adversarial(.{ Axis.fixed(256), Axis.fixed(512) }, .fp8_e4m3, .near_fp8_max),
            .b_up = null,
            .a_scale = ib.constantF32(.{ Axis.fixed(128), Axis.fixed(1) }, 1.0 / 1024.0),
            .b_scale = ib.constantF32(.{ Axis.fixed(256), Axis.fixed(1) }, 1.0 / 1024.0),
            .up_scale = null,
            .bias = null,
            .bias_up = null,
            .residual = null,
            .activation = .none,
            .fast_accum = true,
        },
        .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
    },
    blk: {
        const a_pair = ib.fp8RowBlock128("a", .{ Axis.fixed(4096), Axis.fixed(4096) }, 0.125, .e8m0, true);
        const b_pair = ib.fp8Tile128x128("b", .{ Axis.fixed(12288), Axis.fixed(4096) }, 0.125, .e8m0, true);
        break :blk .{
            .id = "qwen21_qkv_fp8_fast_accum_m4096",
            .benchmark = true,
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .b_up = null,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .up_scale = null,
                .bias = null,
                .bias_up = null,
                .residual = null,
                .activation = .none,
                .fast_accum = true,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
};

fn mxfp8ProjCase(comptime id: []const u8, comptime m: u64, comptime fast_accum: bool, comptime bench: bool) KernelCase(gemm_launch.GemmMxfp8Params) {
    const a_pair = ib.mxfp8Block32("a", .{ Axis.dynamic("m", m, dyn_m_any), Axis.fixed(4096) }, 0.125);
    const b_pair = ib.mxfp8Block32("b", .{ Axis.fixed(4096), Axis.fixed(4096) }, 0.125);
    return .{
        .id = id,
        .dynamic_group = if (fast_accum) "gemm_mxfp8_proj_fast_accum" else "gemm_mxfp8_proj",
        .benchmark = bench,
        .min_sm_arch = 89,
        .inputs = .{
            .a = a_pair.data,
            .b = b_pair.data,
            .a_scale = a_pair.scale,
            .b_scale = b_pair.scale,
            .bias = null,
            .residual = null,
            .low = null,
            .up = null,
            .transpose_a = false,
            .fast_accum = fast_accum,
        },
        .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
    };
}

pub const gemm_mxfp8_cases: []const KernelCase(gemm_launch.GemmMxfp8Params) = &.{
    blk: {
        const a_pair = ib.mxfp8Block32("a", .{ Axis.fixed(130), Axis.fixed(512) }, 0.25);
        const b_pair = ib.mxfp8Block32("b", .{ Axis.fixed(768), Axis.fixed(512) }, 0.25);
        break :blk .{
            .id = "gemm_mxfp8_bias_residual",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .bias = ib.gaussian(.{Axis.fixed(768)}, .bf16, 0.25),
                .residual = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(768) }, .bf16, 0.25),
                .low = null,
                .up = null,
                .transpose_a = false,
                .fast_accum = false,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    blk: {
        const a_pair = ib.mxfp8Block32("a", .{ Axis.fixed(130), Axis.fixed(512) }, 0.25);
        const b_pair = ib.mxfp8Block32("b", .{ Axis.fixed(768), Axis.fixed(512) }, 0.25);
        break :blk .{
            .id = "gemm_mxfp8_fast_accum_bias_residual",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .bias = ib.gaussian(.{Axis.fixed(768)}, .bf16, 0.25),
                .residual = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(768) }, .bf16, 0.25),
                .low = null,
                .up = null,
                .transpose_a = false,
                .fast_accum = true,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    blk: {
        const a_pair = ib.mxfp8Block32("a", .{ Axis.fixed(256), Axis.fixed(1024) }, 0.20);
        const b_pair = ib.mxfp8Block32("b", .{ Axis.fixed(1024), Axis.fixed(1024) }, 0.20);
        break :blk .{
            .id = "gemm_mxfp8_unpadded_n",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .bias = ib.gaussian(.{Axis.fixed(960)}, .bf16, 0.25),
                .residual = ib.gaussian(.{ Axis.fixed(256), Axis.fixed(960) }, .bf16, 0.25),
                .low = null,
                .up = null,
                .transpose_a = false,
                .fast_accum = false,
            },
            .outputs = .{ .out = .{ .last_extent = 960 } },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    blk: {
        const a_pair = ib.mxfp8Block32("a", .{ Axis.fixed(256), Axis.fixed(512) }, 0.25);
        const b_pair = ib.mxfp8Block32("b", .{ Axis.fixed(512), Axis.fixed(512) }, 0.25);
        break :blk .{
            .id = "gemm_mxfp8_low_rank",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .bias = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.25),
                .residual = null,
                .low = ib.gaussian(.{ Axis.fixed(256), Axis.fixed(32) }, .bf16, 0.25),
                .up = ib.gaussian(.{ Axis.fixed(512), Axis.fixed(32) }, .bf16, 0.25),
                .transpose_a = false,
                .fast_accum = false,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    blk: {
        const a_pair = ib.mxfp8Block32("a", .{ Axis.fixed(256), Axis.fixed(512) }, 0.25);
        const b_pair = ib.mxfp8Block32("b", .{ Axis.fixed(512), Axis.fixed(512) }, 0.25);
        break :blk .{
            .id = "gemm_mxfp8_fast_accum_low_rank",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .bias = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.25),
                .residual = null,
                .low = ib.gaussian(.{ Axis.fixed(256), Axis.fixed(32) }, .bf16, 0.25),
                .up = ib.gaussian(.{ Axis.fixed(512), Axis.fixed(32) }, .bf16, 0.25),
                .transpose_a = false,
                .fast_accum = true,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    .{
        .id = "gemm_mxfp8_fast_accum_max448_stress",
        .min_sm_arch = 89,
        .inputs = .{
            .a = ib.adversarial(.{ Axis.fixed(128), Axis.fixed(512) }, .fp8_e4m3, .near_fp8_max),
            .b = ib.adversarial(.{ Axis.fixed(256), Axis.fixed(512) }, .fp8_e4m3, .near_fp8_max),
            .a_scale = ib.e8m0Exponents(.{ Axis.fixed(1), Axis.fixed(4), Axis.fixed(32), Axis.fixed(16) }),
            .b_scale = ib.e8m0Exponents(.{ Axis.fixed(2), Axis.fixed(4), Axis.fixed(32), Axis.fixed(16) }),
            .bias = null,
            .residual = null,
            .low = null,
            .up = null,
            .transpose_a = false,
            .fast_accum = true,
        },
        .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
    },
    blk: {
        const a_pair = ib.mxfp8Block32Axis("a", .{ Axis.fixed(1024), Axis.fixed(512) }, .col, 0.20);
        const b_pair = ib.mxfp8Block32Axis("b", .{ Axis.fixed(1024), Axis.fixed(512) }, .col, 0.20);
        break :blk .{
            .id = "gemm_mxfp8_transpose_a_sm100",
            .min_sm_arch = 100,
            .max_sm_arch = 109,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .bias = null,
                .residual = null,
                .low = null,
                .up = null,
                .transpose_a = true,
                .fast_accum = false,
            },
            .tolerances = .{ .out = tol_gemm_fp8, .workspace = null },
        };
    },
    mxfp8ProjCase("gemm_mxfp8_proj_m16", 16, false, true),
    mxfp8ProjCase("gemm_mxfp8_proj_m1024", 1024, false, false),
    mxfp8ProjCase("gemm_mxfp8_proj_m4096", 4096, false, true),
    mxfp8ProjCase("gemm_mxfp8_proj_m8192", 8192, false, true),
    mxfp8ProjCase("gemm_mxfp8_proj_fast_accum_m1024", 1024, true, false),
    mxfp8ProjCase("gemm_mxfp8_proj_fast_accum_m4096", 4096, true, true),
    mxfp8ProjCase("gemm_mxfp8_proj_fast_accum_m8192", 8192, true, true),
};

fn gluMxfp8GroupCase(comptime id: []const u8, comptime m: u64, comptime fast_accum: bool, comptime bench: bool) KernelCase(gemm_launch.GemmGluQuantizeParams) {
    const dyn_m_ge256: kc.DynamicBounds = .{ .min = 256, .max = 16384 };
    const a_pair = ib.mxfp8Block32("a", .{ Axis.dynamic("m", m, dyn_m_ge256), Axis.fixed(6144) }, 0.125);
    const w1_pair = ib.mxfp8Block32("w1", .{ Axis.fixed(16384), Axis.fixed(6144) }, 0.125);
    return .{
        .id = id,
        .dynamic_group = if (fast_accum) "gemm_glu_quantize_mxfp8_fast_accum" else "gemm_glu_quantize_mxfp8",
        .benchmark = bench,
        .min_sm_arch = 89,
        .inputs = .{
            .a = a_pair.data,
            .w1 = w1_pair.data,
            .a_scale = a_pair.scale,
            .w1_scale = w1_pair.scale,
            .format = .mxfp8,
            .activation = .swiglu,
            .gate_first = true,
            .clamp_limit = std.math.inf(f64),
            .hidden = 8192,
            .fast_accum = fast_accum,
        },
        .tolerances = .{
            .h_out = tol_glu_codes,
            .h_scale_out = tol_glu_scale_e8m0,
            .z_out = null,
            .workspace = null,
        },
    };
}

pub const gemm_glu_quantize_cases: []const KernelCase(gemm_launch.GemmGluQuantizeParams) = &.{
    blk: {
        const a_pair = ib.mxfp8Block32("a", .{ Axis.fixed(130), Axis.fixed(512) }, 0.20);
        const w1_pair = ib.mxfp8Block32("w1", .{ Axis.fixed(1024), Axis.fixed(512) }, 0.20);
        break :blk .{
            .id = "gemm_glu_mxfp8_swiglu_with_z",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .w1 = w1_pair.data,
                .a_scale = a_pair.scale,
                .w1_scale = w1_pair.scale,
                .format = .mxfp8,
                .activation = .swiglu,
                .gate_first = false,
                .clamp_limit = 7.0,
                .hidden = 512,
                .fast_accum = false,
            },
            .outputs = .{ .z_out = .{ .presence = .requested } },
            .tolerances = .{
                .h_out = tol_glu_codes,
                .h_scale_out = tol_glu_scale_e8m0,
                .z_out = tol_gemm_fp8,
                .workspace = null,
            },
        };
    },
    blk: {
        const a_pair = ib.mxfp8Block32("a", .{ Axis.fixed(256), Axis.fixed(512) }, 0.20);
        const w1_pair = ib.mxfp8Block32("w1", .{ Axis.fixed(1024), Axis.fixed(512) }, 0.20);
        break :blk .{
            .id = "gemm_glu_mxfp8_geglu",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .w1 = w1_pair.data,
                .a_scale = a_pair.scale,
                .w1_scale = w1_pair.scale,
                .format = .mxfp8,
                .activation = .geglu_tanh,
                .gate_first = true,
                .clamp_limit = std.math.inf(f64),
                .hidden = 512,
                .fast_accum = false,
            },
            .tolerances = .{
                .h_out = tol_glu_codes,
                .h_scale_out = tol_glu_scale_e8m0,
                .z_out = null,
                .workspace = null,
            },
        };
    },
    blk: {
        const a_pair = ib.fp8RowBlock128("a", .{ Axis.fixed(256), Axis.fixed(512) }, 0.20, .e8m0, true);
        const w1_pair = ib.fp8Tile128x128("w1", .{ Axis.fixed(1024), Axis.fixed(512) }, 0.20, .e8m0, true);
        break :blk .{
            .id = "gemm_glu_b128_e8m0_swiglu_with_z",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .w1 = w1_pair.data,
                .a_scale = a_pair.scale,
                .w1_scale = w1_pair.scale,
                .format = .fp8_b128_e8m0,
                .activation = .swiglu,
                .gate_first = true,
                .clamp_limit = std.math.inf(f64),
                .hidden = 512,
                .fast_accum = false,
            },
            .outputs = .{ .z_out = .{ .presence = .requested } },
            .tolerances = .{
                .h_out = tol_glu_codes,
                .h_scale_out = tol_glu_scale_e8m0,
                .z_out = tol_gemm_fp8,
                .workspace = null,
            },
        };
    },
    blk: {
        const a_pair = ib.fp8RowBlock128("a", .{ Axis.fixed(256), Axis.fixed(512) }, 0.20, .f32, true);
        const w1_pair = ib.fp8Tile128x128("w1", .{ Axis.fixed(1024), Axis.fixed(512) }, 0.20, .f32, true);
        break :blk .{
            .id = "gemm_glu_b128_fp32_geglu",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .w1 = w1_pair.data,
                .a_scale = a_pair.scale,
                .w1_scale = w1_pair.scale,
                .format = .fp8_b128_fp32,
                .activation = .geglu_tanh,
                .gate_first = true,
                .clamp_limit = std.math.inf(f64),
                .hidden = 512,
                .fast_accum = false,
            },
            .tolerances = .{
                .h_out = tol_glu_codes,
                .h_scale_out = tol_glu_scale_f32,
                .z_out = null,
                .workspace = null,
            },
        };
    },
    blk: {
        const a_pair = ib.fp8Rowwise("a", .{ Axis.fixed(256), Axis.fixed(512) }, 0.20);
        const w1_pair = ib.fp8Rowwise("w1", .{ Axis.fixed(1024), Axis.fixed(512) }, 0.20);
        break :blk .{
            .id = "gemm_glu_rowwise_swiglu",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .w1 = w1_pair.data,
                .a_scale = a_pair.scale,
                .w1_scale = w1_pair.scale,
                .format = .fp8_rowwise,
                .activation = .swiglu,
                .gate_first = true,
                .clamp_limit = std.math.inf(f64),
                .hidden = 512,
                .fast_accum = false,
            },
            .tolerances = .{
                .h_out = tol_glu_codes,
                .h_scale_out = tol_glu_scale_f32,
                .z_out = null,
                .workspace = null,
            },
        };
    },
    blk: {
        const a_pair = ib.fp8Rowwise("a", .{ Axis.fixed(130), Axis.fixed(512) }, 0.20);
        const w1_pair = ib.fp8Rowwise("w1", .{ Axis.fixed(1024), Axis.fixed(512) }, 0.20);
        break :blk .{
            .id = "gemm_glu_rowwise_geglu_with_z",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .w1 = w1_pair.data,
                .a_scale = a_pair.scale,
                .w1_scale = w1_pair.scale,
                .format = .fp8_rowwise,
                .activation = .geglu_tanh,
                .gate_first = true,
                .clamp_limit = std.math.inf(f64),
                .hidden = 512,
                .fast_accum = false,
            },
            .outputs = .{ .z_out = .{ .presence = .requested } },
            .tolerances = .{
                .h_out = tol_glu_codes,
                .h_scale_out = tol_glu_scale_f32,
                .z_out = tol_gemm_fp8,
                .workspace = null,
            },
        };
    },
    blk: {
        const a_pair = ib.fp8RowBlock128("a", .{ Axis.fixed(256), Axis.fixed(512) }, 0.20, .e8m0, true);
        const w1_pair = ib.fp8Tile128x128("w1", .{ Axis.fixed(1024), Axis.fixed(512) }, 0.20, .e8m0, true);
        break :blk .{
            .id = "gemm_glu_b128_e8m0_fast_accum_swiglu",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .w1 = w1_pair.data,
                .a_scale = a_pair.scale,
                .w1_scale = w1_pair.scale,
                .format = .fp8_b128_e8m0,
                .activation = .swiglu,
                .gate_first = true,
                .clamp_limit = std.math.inf(f64),
                .hidden = 512,
                .fast_accum = true,
            },
            .tolerances = .{
                .h_out = tol_glu_codes,
                .h_scale_out = tol_glu_scale_e8m0,
                .z_out = null,
                .workspace = null,
            },
        };
    },
    blk: {
        const a_pair = ib.fp8Rowwise("a", .{ Axis.fixed(256), Axis.fixed(512) }, 0.20);
        const w1_pair = ib.fp8Rowwise("w1", .{ Axis.fixed(1024), Axis.fixed(512) }, 0.20);
        break :blk .{
            .id = "gemm_glu_rowwise_fast_accum_swiglu",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .w1 = w1_pair.data,
                .a_scale = a_pair.scale,
                .w1_scale = w1_pair.scale,
                .format = .fp8_rowwise,
                .activation = .swiglu,
                .gate_first = true,
                .clamp_limit = std.math.inf(f64),
                .hidden = 512,
                .fast_accum = true,
            },
            .tolerances = .{
                .h_out = tol_glu_codes,
                .h_scale_out = tol_glu_scale_f32,
                .z_out = null,
                .workspace = null,
            },
        };
    },
    gluMxfp8GroupCase("gemm_glu_mxfp8_m256", 256, false, false),
    gluMxfp8GroupCase("gemm_glu_mxfp8_m1124", 1124, false, true),
    gluMxfp8GroupCase("gemm_glu_mxfp8_m4196", 4196, false, true),
    gluMxfp8GroupCase("gemm_glu_mxfp8_fast_accum_m256", 256, true, false),
    gluMxfp8GroupCase("gemm_glu_mxfp8_fast_accum_m4196", 4196, true, true),
};

fn gemmMxfp8QkRmsNormRopeCase(comptime id: []const u8, comptime m: u64, comptime fast_accum: bool, comptime bench: bool) KernelCase(gemm_launch.GemmMxfp8QkRmsNormRopeParams) {
    const m_axis = Axis.dynamic("m", m, dyn_m_128);
    const a_pair = ib.mxfp8Block32("a", .{ m_axis, Axis.fixed(4096) }, 0.125);
    const b_pair = ib.mxfp8Block32("b", .{ Axis.fixed(12288), Axis.fixed(4096) }, 0.125);
    return .{
        .id = id,
        .dynamic_group = if (fast_accum) "gemm_mxfp8_qk_rms_norm_rope_fast_accum" else "gemm_mxfp8_qk_rms_norm_rope",
        .benchmark = bench,
        .min_sm_arch = 89,
        .inputs = .{
            .a = a_pair.data,
            .b = b_pair.data,
            .a_scale = a_pair.scale,
            .b_scale = b_pair.scale,
            .qk_scales = ib.positiveScale(.{Axis.fixed(32)}, .bf16),
            .rope = ib.ropeFreqs(m_axis, 128),
            .eps = 1e-6,
            .head_dim = 128,
            .fast_accum = fast_accum,
        },
        .tolerances = .{
            .q_out = if (fast_accum) tol_qkv_out_fast_accum else tol_qkv_out,
            .kv_out = if (fast_accum) tol_qkv_out_fast_accum else tol_qkv_out,
            .z_out = null,
            .workspace = null,
        },
    };
}

pub const gemm_mxfp8_qk_rms_norm_rope_cases: []const KernelCase(gemm_launch.GemmMxfp8QkRmsNormRopeParams) = &.{
    blk: {
        const a_pair = ib.mxfp8Block32("a", .{ Axis.fixed(130), Axis.fixed(512) }, 0.25);
        const b_pair = ib.mxfp8Block32("b", .{ Axis.fixed(3072), Axis.fixed(512) }, 0.25);
        break :blk .{
            .id = "gemm_mxfp8_qkv_d128_f32_scales_with_z",
            .min_sm_arch = 89,
            .inputs = .{
                .a = a_pair.data,
                .b = b_pair.data,
                .a_scale = a_pair.scale,
                .b_scale = b_pair.scale,
                .qk_scales = ib.positiveScale(.{Axis.fixed(8)}, .f32),
                .rope = ib.ropeFreqs(Axis.fixed(130), 128),
                .eps = 1e-6,
                .head_dim = 128,
                .fast_accum = false,
            },
            .outputs = .{ .z_out = .{ .presence = .requested } },
            .tolerances = .{
                .q_out = tol_qkv_out,
                .kv_out = tol_qkv_out,
                .z_out = tol_gemm_fp8,
                .workspace = null,
            },
        };
    },
    gemmMxfp8QkRmsNormRopeCase("gemm_mxfp8_qk_rms_norm_rope_m128", 128, false, false),
    gemmMxfp8QkRmsNormRopeCase("gemm_mxfp8_qk_rms_norm_rope_m1024", 1024, false, true),
    gemmMxfp8QkRmsNormRopeCase("gemm_mxfp8_qk_rms_norm_rope_m4096", 4096, false, true),
    gemmMxfp8QkRmsNormRopeCase("gemm_mxfp8_qk_rms_norm_rope_fast_accum_m128", 128, true, false),
    gemmMxfp8QkRmsNormRopeCase("gemm_mxfp8_qk_rms_norm_rope_fast_accum_m1024", 1024, true, true),
    gemmMxfp8QkRmsNormRopeCase("gemm_mxfp8_qk_rms_norm_rope_fast_accum_m4096", 4096, true, true),
};
