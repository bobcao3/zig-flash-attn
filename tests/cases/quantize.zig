//! Declarative correctness and benchmark cases for FP8 and MXFP8 quantization ops.

const host = @import("host");
const kc = @import("../kernel_case.zig");
const ib = @import("../input_builder.zig");

const Axis = kc.Axis;
const KernelCase = kc.KernelCase;
const OutputTolerance = kc.OutputTolerance;
const quantize_launch = host.launch.quantize;

const tol_bitwise: OutputTolerance = .{ .default = .bitwise };
const tol_ulp1: OutputTolerance = .{ .default = .{ .ulp = .{ .max_ulp = 1 } } };
const tol_scale_f32: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 1e-6, .rtol = 1e-5 } },
};

const dyn_rows_128: kc.DynamicBounds = .{ .min = 128, .max = 8192, .multiple_of = 128 };
const dyn_rows_1: kc.DynamicBounds = .{ .min = 1, .max = 8192, .multiple_of = 1 };

pub const quantize_fp8_cases: []const KernelCase(quantize_launch.QuantizeFp8Params) = &.{
    .{
        .id = "quantize_fp8_tensorwise_dynamic_bf16_128x512",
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
        .id = "quantize_fp8_tensorwise_static_bf16_128x512",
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
        .id = "quantize_fp8_rowwise_bf16_65x1024",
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
        .id = "quantize_fp8_rowwise_f32_4096x2048",
        .dynamic_group = "quantize_fp8_rowwise_f32_k2048",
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
        .id = "quantize_fp8_block128_linear_f32_bf16_130x512",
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
        .id = "quantize_fp8_block128_linear_e8m0_bf16_130x512",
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
        .id = "quantize_fp8_block128_swizzled_e8m0_bf16_4096x2048",
        .dynamic_group = "quantize_fp8_block128_swizzled_e8m0_bf16_k2048",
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
        .id = "quantize_fp8_block128_swizzled_f32_bf16_256x1024",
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
        .id = "quantize_fp8_tile128_linear_f32_bf16_256x512",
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
        .id = "quantize_fp8_tile128_swizzled_e8m0_bf16_256x1024",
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
        .id = "quantize_fp8_tile128_swizzled_f32_f32_256x1024",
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

pub const quantize_mxfp8_cases: []const KernelCase(quantize_launch.QuantizeMxfp8Params) = &.{
    .{
        .id = "quantize_mxfp8_bf16_130x512",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(130), Axis.fixed(512) }, .bf16, 1.0),
            .axis_mode = .row,
        },
        .tolerances = .{ .q_out = tol_bitwise, .scale_out = tol_bitwise, .col_q_out = null, .col_scale_out = null },
    },
    .{
        .id = "quantize_mxfp8_bf16_2x130x256",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(2), Axis.fixed(130), Axis.fixed(256) }, .bf16, 1.0),
            .axis_mode = .row,
        },
        .tolerances = .{ .q_out = tol_bitwise, .scale_out = tol_bitwise, .col_q_out = null, .col_scale_out = null },
    },
    .{
        .id = "quantize_mxfp8_bf16_4096x2048",
        .dynamic_group = "quantize_mxfp8_bf16_k2048",
        .benchmark = true,
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.dynamic("rows", 4096, dyn_rows_128), Axis.fixed(2048) }, .bf16, 1.0),
            .axis_mode = .row,
        },
        .tolerances = .{ .q_out = tol_bitwise, .scale_out = tol_bitwise, .col_q_out = null, .col_scale_out = null },
    },
    .{
        .id = "quantize_mxfp8_col_f32_160x256",
        .min_sm_arch = 89,
        .inputs = .{
            .x = ib.gaussian(.{ Axis.fixed(160), Axis.fixed(256) }, .f32, 1.0),
            .axis_mode = .col,
        },
        .tolerances = .{ .q_out = tol_bitwise, .scale_out = tol_bitwise, .col_q_out = null, .col_scale_out = null },
    },
    .{
        .id = "quantize_mxfp8_dual_bf16_2048x2048",
        .dynamic_group = "quantize_mxfp8_dual_bf16_k2048",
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
