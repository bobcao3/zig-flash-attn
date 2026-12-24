//! Declarative correctness and benchmark cases for quantization, GLU, and QK-RMSNorm-RoPE ops.

const std = @import("std");
const host = @import("host");
const kc = @import("../kernel_case.zig");
const ib = @import("../input_builder.zig");

const Axis = kc.Axis;
const KernelCase = kc.KernelCase;
const OutputTolerance = kc.OutputTolerance;
const quant_launch = host.launch.quant;

const tol_bitwise: OutputTolerance = .{ .default = .bitwise };
const tol_ulp1: OutputTolerance = .{ .default = .{ .ulp = .{ .max_ulp = 1 } } };
const tol_qk_rope: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 2e-2, .rtol = 2e-2 } },
};
const tol_bf16_approx: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 1e-2, .rtol = 1e-2 } },
};
const tol_fp8_approx: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 0.0, .rtol = 0.0, .max_outlier_fraction = 0.02 } },
};
const tol_scale_f32: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 1e-6, .rtol = 1e-5 } },
};

const dyn_rows_128: kc.DynamicBounds = .{ .min = 128, .max = 8192, .multiple_of = 128 };
const dyn_rows_1: kc.DynamicBounds = .{ .min = 1, .max = 8192, .multiple_of = 1 };

pub const qk_rms_norm_rope_cases: []const KernelCase(quant_launch.QkRmsNormRopeParams) = &.{
    .{
        .id = "qk_rope_d64_edge",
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
        .id = "qk_rope_d128_f32_scales",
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
        .id = "qk_rope_d128_3d_bench_m1024",
        .dynamic_group = "qk_rope_d128_h16",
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
        .id = "qk_rope_d128_3d_bench_m4096",
        .dynamic_group = "qk_rope_d128_h16",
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

pub const quantize_fp8_cases: []const KernelCase(quant_launch.QuantizeFp8Params) = &.{
    .{
        .id = "fp8_tensorwise_dynamic",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(128), Axis.fixed(512) }, .bf16, 1.0),
            .granularity = .tensorwise,
            .scale_layout = .linear,
            .static_scale = null,
        },
        .tolerances = .{ .q_out = tol_ulp1, .scale_out = tol_scale_f32, .amax_scratch = null },
    },
    .{
        .id = "fp8_tensorwise_static",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(128), Axis.fixed(512) }, .bf16, 1.0),
            .granularity = .tensorwise,
            .scale_layout = .linear,
            .static_scale = ib.constantF32(.{Axis.fixed(1)}, 0.05),
        },
        .tolerances = .{ .q_out = tol_ulp1, .scale_out = null, .amax_scratch = null },
    },
    .{
        .id = "fp8_rowwise_bf16_held",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(65), Axis.fixed(1024) }, .bf16, 1.0),
            .granularity = .rowwise,
            .scale_layout = .linear,
            .static_scale = null,
        },
        .tolerances = .{ .q_out = tol_ulp1, .scale_out = tol_scale_f32, .amax_scratch = null },
    },
    .{
        .id = "fp8_rowwise_f32_bench_m4096",
        .dynamic_group = "fp8_rowwise_k2048",
        .benchmark = true,
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.dynamic("rows", 4096, dyn_rows_1), Axis.fixed(2048) }, .f32, 1.0),
            .granularity = .rowwise,
            .scale_layout = .linear,
            .static_scale = null,
        },
        .tolerances = .{ .q_out = tol_ulp1, .scale_out = tol_scale_f32, .amax_scratch = null },
    },
    .{
        .id = "fp8_block128_linear_f32",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(512) }, .bf16, 1.0),
            .granularity = .block128,
            .scale_layout = .linear,
            .static_scale = null,
        },
        .outputs = .{ .scale_out = .{ .element_type = .f32 } },
        .tolerances = .{ .q_out = tol_ulp1, .scale_out = tol_scale_f32, .amax_scratch = null },
    },
    .{
        .id = "fp8_block128_linear_e8m0",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(512) }, .bf16, 1.0),
            .granularity = .block128,
            .scale_layout = .linear,
            .static_scale = null,
        },
        .outputs = .{ .scale_out = .{ .element_type = .e8m0 } },
        .tolerances = .{ .q_out = tol_bitwise, .scale_out = tol_bitwise, .amax_scratch = null },
    },
    .{
        .id = "fp8_block128_swizzled_e8m0_bench",
        .dynamic_group = "fp8_b128_swz_e8m0_k2048",
        .benchmark = true,
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.dynamic("rows", 4096, dyn_rows_128), Axis.fixed(2048) }, .bf16, 1.0),
            .granularity = .block128,
            .scale_layout = .swizzled_128x4,
            .static_scale = null,
        },
        .outputs = .{ .scale_out = .{ .element_type = .e8m0 } },
        .tolerances = .{ .q_out = tol_bitwise, .scale_out = tol_bitwise, .amax_scratch = null },
    },
    .{
        .id = "fp8_block128_swizzled_f32",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(256), Axis.fixed(1024) }, .bf16, 1.0),
            .granularity = .block128,
            .scale_layout = .swizzled_128x4,
            .static_scale = null,
        },
        .outputs = .{ .scale_out = .{ .element_type = .f32 } },
        .tolerances = .{ .q_out = tol_ulp1, .scale_out = tol_scale_f32, .amax_scratch = null },
    },
    .{
        .id = "fp8_tile128_linear_f32",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(256), Axis.fixed(512) }, .bf16, 1.0),
            .granularity = .tile128,
            .scale_layout = .linear,
            .static_scale = null,
        },
        .outputs = .{ .scale_out = .{ .element_type = .f32 } },
        .tolerances = .{ .q_out = tol_ulp1, .scale_out = tol_scale_f32, .amax_scratch = null },
    },
    .{
        .id = "fp8_tile128_swizzled_e8m0",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(256), Axis.fixed(1024) }, .bf16, 1.0),
            .granularity = .tile128,
            .scale_layout = .swizzled_128x4,
            .static_scale = null,
        },
        .outputs = .{ .scale_out = .{ .element_type = .e8m0 } },
        .tolerances = .{ .q_out = tol_bitwise, .scale_out = tol_bitwise, .amax_scratch = null },
    },
    .{
        .id = "fp8_tile128_swizzled_f32",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(256), Axis.fixed(1024) }, .f32, 1.0),
            .granularity = .tile128,
            .scale_layout = .swizzled_128x4,
            .static_scale = null,
        },
        .outputs = .{ .scale_out = .{ .element_type = .f32 } },
        .tolerances = .{ .q_out = tol_ulp1, .scale_out = tol_scale_f32, .amax_scratch = null },
    },
};

pub const quantize_mxfp8_cases: []const KernelCase(quant_launch.QuantizeMxfp8Params) = &.{
    .{
        .id = "mxfp8_row_2d_bf16",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(512) }, .bf16, 1.0),
            .axis_mode = .row,
        },
        .tolerances = .{ .q_out = tol_bitwise, .scale_out = tol_bitwise, .col_q_out = null, .col_scale_out = null },
    },
    .{
        .id = "mxfp8_row_3d_bf16",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(2), Axis.fixed(130), Axis.fixed(256) }, .bf16, 1.0),
            .axis_mode = .row,
        },
        .tolerances = .{ .q_out = tol_bitwise, .scale_out = tol_bitwise, .col_q_out = null, .col_scale_out = null },
    },
    .{
        .id = "mxfp8_row_2d_bench_m4096",
        .dynamic_group = "mxfp8_row_k2048",
        .benchmark = true,
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.dynamic("rows", 4096, dyn_rows_128), Axis.fixed(2048) }, .bf16, 1.0),
            .axis_mode = .row,
        },
        .tolerances = .{ .q_out = tol_bitwise, .scale_out = tol_bitwise, .col_q_out = null, .col_scale_out = null },
    },
    .{
        .id = "mxfp8_col_2d_f32",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(160), Axis.fixed(256) }, .f32, 1.0),
            .axis_mode = .col,
        },
        .tolerances = .{ .q_out = tol_bitwise, .scale_out = tol_bitwise, .col_q_out = null, .col_scale_out = null },
    },
    .{
        .id = "mxfp8_dual_2d_bf16_bench",
        .dynamic_group = "mxfp8_dual_k2048",
        .benchmark = true,
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.dynamic("rows", 2048, dyn_rows_128), Axis.fixed(2048) }, .bf16, 1.0),
            .axis_mode = .dual,
        },
        .tolerances = .{
            .q_out = tol_bitwise,
            .scale_out = tol_bitwise,
            .col_q_out = tol_bitwise,
            .col_scale_out = tol_bitwise,
        },
    },
};

pub const glu_quantize_cases: []const KernelCase(quant_launch.GluQuantizeParams) = &.{
    .{
        .id = "glu_quant_mxfp8_swiglu",
        .min_sm_arch = 89,
        .inputs = .{
            .z = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(1024) }, .bf16, 1.0),
            .format = .mxfp8,
            .activation = .swiglu,
            .gate_first = true,
            .clamp_limit = std.math.inf(f64),
            .hidden = 512,
        },
        .tolerances = .{ .h_out = tol_fp8_approx, .h_scale_out = tol_bitwise, .workspace = null },
    },
    .{
        .id = "glu_quant_mxfp8_geglu_bench",
        .dynamic_group = "glu_mxfp8_geglu_h2048",
        .benchmark = true,
        .min_sm_arch = 89,
        .inputs = .{
            .z = ib.gaussian(.{ Axis.dynamic("rows", 4096, dyn_rows_128), Axis.fixed(4096) }, .bf16, 1.0),
            .format = .mxfp8,
            .activation = .geglu_tanh,
            .gate_first = true,
            .clamp_limit = std.math.inf(f64),
            .hidden = 2048,
        },
        .tolerances = .{ .h_out = tol_fp8_approx, .h_scale_out = tol_bitwise, .workspace = null },
    },
    .{
        .id = "glu_quant_b128_e8m0_swiglu",
        .min_sm_arch = 89,
        .inputs = .{
            .z = ib.gaussian(.{ Axis.fixed(128), Axis.fixed(1024) }, .bf16, 1.0),
            .format = .fp8_b128_e8m0,
            .activation = .swiglu,
            .gate_first = false,
            .clamp_limit = 7.0,
            .hidden = 512,
        },
        .tolerances = .{ .h_out = tol_fp8_approx, .h_scale_out = tol_bitwise, .workspace = null },
    },
    .{
        .id = "glu_quant_b128_fp32_geglu",
        .min_sm_arch = 89,
        .inputs = .{
            .z = ib.gaussian(.{ Axis.fixed(128), Axis.fixed(1024) }, .bf16, 1.0),
            .format = .fp8_b128_fp32,
            .activation = .geglu_tanh,
            .gate_first = true,
            .clamp_limit = std.math.inf(f64),
            .hidden = 512,
        },
        .tolerances = .{ .h_out = tol_fp8_approx, .h_scale_out = tol_scale_f32, .workspace = null },
    },
    .{
        .id = "glu_quant_rowwise_swiglu_bench",
        .dynamic_group = "glu_rowwise_swiglu_h2048",
        .benchmark = true,
        .min_sm_arch = 89,
        .inputs = .{
            .z = ib.gaussian(.{ Axis.dynamic("rows", 4096, dyn_rows_128), Axis.fixed(4096) }, .bf16, 1.0),
            .format = .fp8_rowwise,
            .activation = .swiglu,
            .gate_first = true,
            .clamp_limit = std.math.inf(f64),
            .hidden = 2048,
        },
        .tolerances = .{ .h_out = tol_fp8_approx, .h_scale_out = tol_scale_f32, .workspace = null },
    },
    .{
        .id = "glu_quant_rowwise_geglu_two_pass",
        .min_sm_arch = 89,
        .inputs = .{
            .z = ib.gaussian(.{ Axis.fixed(128), Axis.fixed(1024) }, .bf16, 1.0),
            .format = .fp8_rowwise,
            .activation = .geglu_tanh,
            .gate_first = true,
            .clamp_limit = std.math.inf(f64),
            .hidden = 512,
        },
        .tolerances = .{ .h_out = tol_fp8_approx, .h_scale_out = tol_scale_f32, .workspace = null },
    },
};

pub const glu_bwd_cases: []const KernelCase(quant_launch.GluBwdParams) = &.{
    .{
        .id = "glu_bwd_swiglu_dz_only",
        .min_sm_arch = 89,
        .inputs = .{
            .dh = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(512) }, .bf16, 1.0),
            .z = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(1024) }, .bf16, 1.0),
            .activation = .swiglu,
            .gate_first = true,
            .clamp_limit = 7.0,
        },
        .tolerances = .{ .dz = tol_bf16_approx, .out_dz_fp8 = null, .out_dz_scale = null, .out_h = null },
    },
    .{
        .id = "glu_bwd_geglu_with_optional_outputs",
        .min_sm_arch = 89,
        .inputs = .{
            .dh = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(512) }, .bf16, 1.0),
            .z = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(1024) }, .bf16, 1.0),
            .activation = .geglu_tanh,
            .gate_first = true,
            .clamp_limit = std.math.inf(f64),
        },
        .outputs = .{
            .out_dz_fp8 = .{ .presence = .requested },
            .out_dz_scale = .{ .presence = .requested },
            .out_h = .{ .presence = .requested },
        },
        .tolerances = .{
            .dz = tol_bf16_approx,
            .out_dz_fp8 = tol_fp8_approx,
            .out_dz_scale = tol_bitwise,
            .out_h = tol_bf16_approx,
        },
    },
};

pub const glu_quantize_mxfp8_bwd_cases: []const KernelCase(quant_launch.GluQuantizeMxfp8BwdParams) = &.{
    .{
        .id = "glu_quant_mxfp8_bwd_swiglu_bench",
        .dynamic_group = "glu_mxfp8_bwd_h2048",
        .benchmark = true,
        .min_sm_arch = 89,
        .inputs = .{
            .dh = ib.gaussian(.{ Axis.dynamic("rows", 2048, dyn_rows_128), Axis.fixed(2048) }, .bf16, 1.0),
            .z = ib.gaussian(.{ Axis.dynamic("rows", 2048, dyn_rows_128), Axis.fixed(4096) }, .bf16, 1.0),
            .activation = .swiglu,
            .gate_first = true,
            .clamp_limit = std.math.inf(f64),
        },
        .tolerances = .{
            .dz_row = tol_fp8_approx,
            .dz_row_scale = tol_bitwise,
            .dz_col = tol_fp8_approx,
            .dz_col_scale = tol_bitwise,
            .h_col = tol_fp8_approx,
            .h_col_scale = tol_bitwise,
        },
    },
    .{
        .id = "glu_quant_mxfp8_bwd_geglu",
        .min_sm_arch = 89,
        .inputs = .{
            .dh = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(512) }, .bf16, 1.0),
            .z = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(1024) }, .bf16, 1.0),
            .activation = .geglu_tanh,
            .gate_first = true,
            .clamp_limit = std.math.inf(f64),
        },
        .tolerances = .{
            .dz_row = tol_fp8_approx,
            .dz_row_scale = tol_bitwise,
            .dz_col = tol_fp8_approx,
            .dz_col_scale = tol_bitwise,
            .h_col = tol_fp8_approx,
            .h_col_scale = tol_bitwise,
        },
    },
};
