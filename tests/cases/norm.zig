//! Declarative test and benchmark cases for `rms_norm`, `rms_norm_residual`, and
//! `qk_rms_norm_rope`.

const host = @import("host");
const kc = @import("../kernel_case.zig");
const ib = @import("../input_builder.zig");

const launch = host.launch.norm;
const Axis = kc.Axis;

const bf16_tol: kc.OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 2e-2, .rtol = 1e-2 } },
};

const f32_tol: kc.OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 1e-4, .rtol = 1e-4 } },
};

const fp8_tol: kc.OutputTolerance = .{
    .default = .{ .ulp_split = .{ .normal_ulp = 1, .subnormal_ulp = 2 } },
};

const scale_f32_tol: kc.OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 1e-3, .rtol = 1e-2 } },
};

const scale_e8m0_tol: kc.OutputTolerance = .{
    .default = .{ .ulp = .{ .max_ulp = 1 } },
    .require_finite = false,
};

fn rmsNormBenchCase(
    comptime id: []const u8,
    comptime dynamic_group: []const u8,
    comptime rows: u64,
    comptime d: u64,
    comptime fp8_scaling: host.select.norm.Fp8Scaling,
) kc.KernelCase(launch.RmsNormParams) {
    const is_fp8 = fp8_scaling != .none;
    return .{
        .id = id,
        .dynamic_group = dynamic_group,
        .benchmark = true,
        .min_sm_arch = if (is_fp8) 89 else 80,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.dynamic("rows", rows, .{ .min = 1 }), Axis.fixed(d) }, .bf16, 1.0),
            .weight = ib.gaussian(.{Axis.fixed(d)}, .bf16, 0.25),
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = fp8_scaling,
        },
        .tolerances = .{
            .out = if (is_fp8) fp8_tol else bf16_tol,
            .scales_out = switch (fp8_scaling) {
                .none, .tensorwise => null,
                .rowwise, .block128_f32 => scale_f32_tol,
                .block128_e8m0 => scale_e8m0_tol,
            },
        },
    };
}

pub const rms_norm_cases: []const kc.KernelCase(launch.RmsNormParams) = &.{
    .{
        .id = "rms_norm_bf16_weight_bf16_a1_32x256",
        .min_sm_arch = 80,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(256) }, .bf16, 1.0),
            .weight = ib.gaussian(.{Axis.fixed(256)}, .bf16, 0.25),
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .none,
        },
        .tolerances = .{ .out = bf16_tol },
    },
    .{
        .id = "rms_norm_bf16_weight_f32_a0_64x512",
        .min_sm_arch = 80,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(64), Axis.fixed(512) }, .bf16, 1.0),
            .weight = ib.gaussian(.{Axis.fixed(512)}, .f32, 1.0),
            .fp8_scale_in = null,
            .a = 0.0,
            .eps = 1e-5,
            .fp8_scaling = .none,
        },
        .tolerances = .{ .out = bf16_tol },
    },
    .{
        .id = "rms_norm_bf16_no_weight_16x256",
        .min_sm_arch = 80,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(16), Axis.fixed(256) }, .bf16, 1.0),
            .weight = null,
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .none,
        },
        .tolerances = .{ .out = bf16_tol },
    },
    .{
        .id = "rms_norm_f32_weight_f32_a1_32x256",
        .min_sm_arch = 80,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(256) }, .f32, 1.0),
            .weight = ib.gaussian(.{Axis.fixed(256)}, .f32, 0.25),
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .none,
        },
        .tolerances = .{ .out = f32_tol },
    },
    .{
        .id = "rms_norm_f32_no_weight_16x256",
        .min_sm_arch = 80,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(16), Axis.fixed(256) }, .f32, 1.0),
            .weight = null,
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .none,
        },
        .tolerances = .{ .out = f32_tol },
    },
    .{
        .id = "rms_norm_bf16_adaptive_4x16x256",
        .min_sm_arch = 80,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(4), Axis.fixed(16), Axis.fixed(256) }, .bf16, 1.0),
            .weight = ib.gaussian(.{ Axis.fixed(4), Axis.fixed(1), Axis.fixed(256) }, .bf16, 0.25),
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .none,
        },
        .tolerances = .{ .out = bf16_tol },
    },
    .{
        .id = "rms_norm_quantize_fp8_tensorwise_32x512",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(512) }, .bf16, 1.0),
            .weight = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.25),
            .fp8_scale_in = ib.constantF32(.{Axis.fixed(1)}, 0.02),
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .tensorwise,
        },
        .tolerances = .{ .out = fp8_tol },
    },
    .{
        .id = "rms_norm_quantize_fp8_rowwise_32x512",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(512) }, .bf16, 1.0),
            .weight = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.25),
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .rowwise,
        },
        .tolerances = .{
            .out = fp8_tol,
            .scales_out = scale_f32_tol,
        },
    },
    .{
        .id = "rms_norm_quantize_fp8_block128_f32_32x512",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(512) }, .bf16, 1.0),
            .weight = ib.gaussian(.{Axis.fixed(512)}, .bf16, 1.0),
            .fp8_scale_in = null,
            .a = 0.0,
            .eps = 1e-6,
            .fp8_scaling = .block128_f32,
        },
        .tolerances = .{
            .out = fp8_tol,
            .scales_out = scale_f32_tol,
        },
    },
    .{
        .id = "rms_norm_quantize_fp8_block128_e8m0_32x512",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(512) }, .bf16, 1.0),
            .weight = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.25),
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .block128_e8m0,
        },
        .tolerances = .{
            .out = fp8_tol,
            .scales_out = scale_e8m0_tol,
        },
    },
    // Benchmark shapes (DiT / encoder widths)
    rmsNormBenchCase("rms_norm_bf16_1088x4096", "rms_norm_bf16_d4096", 1088, 4096, .none),
    rmsNormBenchCase("rms_norm_bf16_4196x4096", "rms_norm_bf16_d4096", 4196, 4096, .none),
    rmsNormBenchCase("rms_norm_bf16_8392x4096", "rms_norm_bf16_d4096", 8392, 4096, .none),
    rmsNormBenchCase("rms_norm_bf16_4196x3840", "rms_norm_bf16_d3840", 4196, 3840, .none),
    rmsNormBenchCase("rms_norm_bf16_4196x6144", "rms_norm_bf16_d6144", 4196, 6144, .none),
    rmsNormBenchCase("rms_norm_quantize_fp8_block128_f32_1088x4096", "rms_norm_quantize_fp8_block128_f32_d4096", 1088, 4096, .block128_f32),
    rmsNormBenchCase("rms_norm_quantize_fp8_block128_f32_4196x4096", "rms_norm_quantize_fp8_block128_f32_d4096", 4196, 4096, .block128_f32),
    rmsNormBenchCase("rms_norm_quantize_fp8_block128_f32_8392x4096", "rms_norm_quantize_fp8_block128_f32_d4096", 8392, 4096, .block128_f32),
};

fn rmsNormResidualBenchCase(
    comptime id: []const u8,
    comptime dynamic_group: []const u8,
    comptime rows: u64,
    comptime d: u64,
) kc.KernelCase(launch.RmsNormResidualParams) {
    return .{
        .id = id,
        .dynamic_group = dynamic_group,
        .benchmark = true,
        .min_sm_arch = 80,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.dynamic("rows", rows, .{ .min = 1 }), Axis.fixed(d) }, .bf16, 1.0),
            .residual = ib.gaussian(.{ Axis.dynamic("rows", rows, .{ .min = 1 }), Axis.fixed(d) }, .bf16, 0.5),
            .weight = ib.gaussian(.{Axis.fixed(d)}, .bf16, 0.25),
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .none,
        },
        .tolerances = .{ .out = bf16_tol },
    };
}

pub const rms_norm_residual_cases: []const kc.KernelCase(launch.RmsNormResidualParams) = &.{
    .{
        .id = "rms_norm_residual_bf16_weight_bf16_a1_32x256",
        .min_sm_arch = 80,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(256) }, .bf16, 1.0),
            .residual = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(256) }, .bf16, 0.5),
            .weight = ib.gaussian(.{Axis.fixed(256)}, .bf16, 0.25),
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .none,
        },
        .tolerances = .{ .out = bf16_tol },
    },
    .{
        .id = "rms_norm_residual_bf16_no_weight_16x256",
        .min_sm_arch = 80,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(16), Axis.fixed(256) }, .bf16, 1.0),
            .residual = ib.gaussian(.{ Axis.fixed(16), Axis.fixed(256) }, .bf16, 0.5),
            .weight = null,
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .none,
        },
        .tolerances = .{ .out = bf16_tol },
    },
    .{
        .id = "rms_norm_residual_f32_weight_f32_a0_32x256",
        .min_sm_arch = 80,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(256) }, .f32, 1.0),
            .residual = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(256) }, .f32, 0.5),
            .weight = ib.gaussian(.{Axis.fixed(256)}, .f32, 1.0),
            .fp8_scale_in = null,
            .a = 0.0,
            .eps = 1e-6,
            .fp8_scaling = .none,
        },
        .tolerances = .{ .out = f32_tol },
    },
    .{
        .id = "rms_norm_residual_bf16_adaptive_4x16x256",
        .min_sm_arch = 80,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(4), Axis.fixed(16), Axis.fixed(256) }, .bf16, 1.0),
            .residual = ib.gaussian(.{ Axis.fixed(4), Axis.fixed(1), Axis.fixed(256) }, .bf16, 0.5),
            .weight = ib.gaussian(.{ Axis.fixed(4), Axis.fixed(1), Axis.fixed(256) }, .bf16, 0.25),
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .none,
        },
        .tolerances = .{ .out = bf16_tol },
    },
    .{
        .id = "rms_norm_residual_quantize_fp8_tensorwise_32x512",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(512) }, .bf16, 1.0),
            .residual = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(512) }, .bf16, 0.5),
            .weight = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.25),
            .fp8_scale_in = ib.constantF32(.{Axis.fixed(1)}, 0.02),
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .tensorwise,
        },
        .tolerances = .{ .out = fp8_tol },
    },
    .{
        .id = "rms_norm_residual_quantize_fp8_rowwise_32x512",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(512) }, .bf16, 1.0),
            .residual = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(512) }, .bf16, 0.5),
            .weight = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.25),
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .rowwise,
        },
        .tolerances = .{
            .out = fp8_tol,
            .scales_out = scale_f32_tol,
        },
    },
    .{
        .id = "rms_norm_residual_quantize_fp8_block128_f32_32x512",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(512) }, .bf16, 1.0),
            .residual = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(512) }, .bf16, 0.5),
            .weight = ib.gaussian(.{Axis.fixed(512)}, .bf16, 1.0),
            .fp8_scale_in = null,
            .a = 0.0,
            .eps = 1e-6,
            .fp8_scaling = .block128_f32,
        },
        .tolerances = .{
            .out = fp8_tol,
            .scales_out = scale_f32_tol,
        },
    },
    .{
        .id = "rms_norm_residual_quantize_fp8_block128_e8m0_32x512",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(512) }, .bf16, 1.0),
            .residual = ib.gaussian(.{ Axis.fixed(32), Axis.fixed(512) }, .bf16, 0.5),
            .weight = ib.gaussian(.{Axis.fixed(512)}, .bf16, 0.25),
            .fp8_scale_in = null,
            .a = 1.0,
            .eps = 1e-6,
            .fp8_scaling = .block128_e8m0,
        },
        .tolerances = .{
            .out = fp8_tol,
            .scales_out = scale_e8m0_tol,
        },
    },
    // Benchmark shapes
    rmsNormResidualBenchCase("rms_norm_residual_bf16_1088x4096", "rms_norm_residual_bf16_d4096", 1088, 4096),
    rmsNormResidualBenchCase("rms_norm_residual_bf16_4196x4096", "rms_norm_residual_bf16_d4096", 4196, 4096),
    rmsNormResidualBenchCase("rms_norm_residual_bf16_8392x4096", "rms_norm_residual_bf16_d4096", 8392, 4096),
};

const tol_qk_rope: kc.OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 2e-2, .rtol = 2e-2 } },
};

const dyn_rows_128: kc.DynamicBounds = .{ .min = 128, .max = 8192, .multiple_of = 128 };

pub const qk_rms_norm_rope_cases: []const kc.KernelCase(launch.QkRmsNormRopeParams) = &.{
    .{
        .id = "qk_rms_norm_rope_d64_bf16_16x768",
        .min_sm_arch = 89,
        .inputs = .{
            .z = ib.gaussian(.{ Axis.fixed(16), Axis.fixed(768) }, .bf16, 1.0),
            .qk_scales = ib.positiveScale(.{Axis.fixed(4)}, .bf16),
            .rope = ib.ropeFreqs(Axis.fixed(16), 64),
            .eps = 1e-6,
            .head_dim = 64,
        },
        .tolerances = .{ .q_out = tol_qk_rope, .kv_out = tol_qk_rope },
    },
    .{
        .id = "qk_rms_norm_rope_d128_f32_scales_33x3072",
        .min_sm_arch = 89,
        .inputs = .{
            .z = ib.gaussian(.{ Axis.fixed(33), Axis.fixed(3072) }, .bf16, 1.0),
            .qk_scales = ib.positiveScale(.{Axis.fixed(8)}, .f32),
            .rope = ib.ropeFreqs(Axis.fixed(33), 128),
            .eps = 1e-6,
            .head_dim = 128,
        },
        .tolerances = .{ .q_out = tol_qk_rope, .kv_out = tol_qk_rope },
    },
    .{
        .id = "qk_rms_norm_rope_d128_bf16_37x1152",
        .min_sm_arch = 89,
        .inputs = .{
            .z = ib.gaussian(.{ Axis.fixed(37), Axis.fixed(1152) }, .bf16, 1.0),
            .qk_scales = ib.positiveScale(.{Axis.fixed(3)}, .bf16),
            .rope = ib.ropeFreqs(Axis.fixed(37), 128),
            .eps = 1e-6,
            .head_dim = 128,
        },
        .tolerances = .{ .q_out = tol_qk_rope, .kv_out = tol_qk_rope },
    },
    .{
        .id = "qk_rms_norm_rope_d128_bf16_1024x6144",
        .dynamic_group = "qk_rms_norm_rope_d128_bf16_d6144",
        .benchmark = true,
        .min_sm_arch = 89,
        .inputs = .{
            .z = ib.gaussian(.{ Axis.dynamic("batch_tokens", 1024, dyn_rows_128), Axis.fixed(6144) }, .bf16, 1.0),
            .qk_scales = ib.positiveScale(.{Axis.fixed(16)}, .bf16),
            .rope = ib.ropeFreqs(Axis.dynamic("batch_tokens", 1024, dyn_rows_128), 128),
            .eps = 1e-6,
            .head_dim = 128,
        },
        .tolerances = .{ .q_out = tol_qk_rope, .kv_out = tol_qk_rope },
    },
    .{
        .id = "qk_rms_norm_rope_d128_bf16_4096x6144",
        .dynamic_group = "qk_rms_norm_rope_d128_bf16_d6144",
        .benchmark = true,
        .min_sm_arch = 89,
        .inputs = .{
            .z = ib.gaussian(.{ Axis.dynamic("batch_tokens", 4096, dyn_rows_128), Axis.fixed(6144) }, .bf16, 1.0),
            .qk_scales = ib.positiveScale(.{Axis.fixed(16)}, .bf16),
            .rope = ib.ropeFreqs(Axis.dynamic("batch_tokens", 4096, dyn_rows_128), 128),
            .eps = 1e-6,
            .head_dim = 128,
        },
        .tolerances = .{ .q_out = tol_qk_rope, .kv_out = tol_qk_rope },
    },
};
