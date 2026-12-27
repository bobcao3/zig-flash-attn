//! Declarative correctness and benchmark cases for GLU ops (`glu_quantize`, `glu_bwd`,
//! `glu_quantize_mxfp8_bwd`).

const std = @import("std");
const host = @import("host");
const kc = @import("../kernel_case.zig");
const ib = @import("../input_builder.zig");

const Axis = kc.Axis;
const KernelCase = kc.KernelCase;
const OutputTolerance = kc.OutputTolerance;
const glu_launch = host.launch.activations;

const tol_bitwise: OutputTolerance = .{ .default = .bitwise };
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

pub const glu_quantize_cases: []const KernelCase(glu_launch.GluQuantizeParams) = &.{
    .{
        .id = "glu_quantize_mxfp8_swiglu_130x1024",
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
        .id = "glu_quantize_mxfp8_geglu_tanh_4096x4096",
        .dynamic_group = "glu_quantize_mxfp8_geglu_tanh_h2048",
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
        .id = "glu_quantize_fp8_block128_e8m0_swiglu_128x1024",
        .min_sm_arch = 89,
        .inputs = .{
            .z = ib.gaussian(.{ Axis.fixed(128), Axis.fixed(1024) }, .bf16, 1.0),
            .format = .fp8_block128_e8m0,
            .activation = .swiglu,
            .gate_first = false,
            .clamp_limit = 7.0,
            .hidden = 512,
        },
        .tolerances = .{ .h_out = tol_fp8_approx, .h_scale_out = tol_bitwise, .workspace = null },
    },
    .{
        .id = "glu_quantize_fp8_block128_f32_geglu_tanh_128x1024",
        .min_sm_arch = 89,
        .inputs = .{
            .z = ib.gaussian(.{ Axis.fixed(128), Axis.fixed(1024) }, .bf16, 1.0),
            .format = .fp8_block128_f32,
            .activation = .geglu_tanh,
            .gate_first = true,
            .clamp_limit = std.math.inf(f64),
            .hidden = 512,
        },
        .tolerances = .{ .h_out = tol_fp8_approx, .h_scale_out = tol_scale_f32, .workspace = null },
    },
    .{
        .id = "glu_quantize_fp8_rowwise_swiglu_4096x4096",
        .dynamic_group = "glu_quantize_fp8_rowwise_swiglu_h2048",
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
        .id = "glu_quantize_fp8_rowwise_geglu_tanh_128x1024",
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

pub const glu_bwd_cases: []const KernelCase(glu_launch.GluBwdParams) = &.{
    .{
        .id = "glu_bwd_swiglu_130x512",
        .benchmark = true,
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
        .id = "glu_bwd_geglu_tanh_with_fp8_h_130x512",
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

pub const glu_quantize_mxfp8_bwd_cases: []const KernelCase(glu_launch.GluQuantizeMxfp8BwdParams) = &.{
    .{
        .id = "glu_quantize_mxfp8_bwd_swiglu_2048x2048",
        .dynamic_group = "glu_quantize_mxfp8_bwd_swiglu_h2048",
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
        .id = "glu_quantize_mxfp8_bwd_geglu_tanh_130x512",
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
