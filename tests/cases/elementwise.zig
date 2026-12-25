//! Declarative test and benchmark cases for elementwise operators (`axpby`, `randn`).

const host = @import("host");
const launch = host.launch.elementwise;
const kc = @import("../kernel_case.zig");
const ib = @import("../input_builder.zig");

const ulp1: kc.OutputTolerance = .{ .default = .bitwise };
const bitwise: kc.OutputTolerance = .{ .default = .bitwise };

const rows_dyn_bounds: kc.DynamicBounds = .{ .min = 1, .max = 8192 };

pub const axpby_cases: []const kc.KernelCase(launch.AxpbyParams) = &.{
    .{
        .id = "axpby_bf16_128",
        .inputs = .{
            .x = ib.gaussian(.{kc.Axis.fixed(128)}, .bf16, 1.0),
            .y = ib.gaussian(.{kc.Axis.fixed(128)}, .bf16, 1.0),
            .alpha = 1.5,
            .beta = -0.25,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_bf16_137",
        .inputs = .{
            .x = ib.gaussian(.{kc.Axis.fixed(137)}, .bf16, 1.0),
            .y = ib.gaussian(.{kc.Axis.fixed(137)}, .bf16, 1.0),
            .alpha = 0.75,
            .beta = 1.25,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_f32_256",
        .inputs = .{
            .x = ib.gaussian(.{kc.Axis.fixed(256)}, .f32, 1.0),
            .y = ib.gaussian(.{kc.Axis.fixed(256)}, .f32, 1.0),
            .alpha = 1.5,
            .beta = -0.5,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_f32_131",
        .inputs = .{
            .x = ib.gaussian(.{kc.Axis.fixed(131)}, .f32, 1.0),
            .y = ib.gaussian(.{kc.Axis.fixed(131)}, .f32, 1.0),
            .alpha = 0.3,
            .beta = 0.7,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_bf16_zero_alpha_64x128",
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.fixed(64), kc.Axis.fixed(128) }, .bf16, 1.0),
            .y = ib.gaussian(.{ kc.Axis.fixed(64), kc.Axis.fixed(128) }, .bf16, 1.0),
            .alpha = 0.0,
            .beta = 2.0,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_bf16_zero_beta_64x128",
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.fixed(64), kc.Axis.fixed(128) }, .bf16, 1.0),
            .y = ib.gaussian(.{ kc.Axis.fixed(64), kc.Axis.fixed(128) }, .bf16, 1.0),
            .alpha = 2.0,
            .beta = 0.0,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_f32_zero_alpha_64x128",
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.fixed(64), kc.Axis.fixed(128) }, .f32, 1.0),
            .y = ib.gaussian(.{ kc.Axis.fixed(64), kc.Axis.fixed(128) }, .f32, 1.0),
            .alpha = 0.0,
            .beta = -1.5,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_f32_zero_beta_64x128",
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.fixed(64), kc.Axis.fixed(128) }, .f32, 1.0),
            .y = ib.gaussian(.{ kc.Axis.fixed(64), kc.Axis.fixed(128) }, .f32, 1.0),
            .alpha = -1.5,
            .beta = 0.0,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_bf16_both_zero_32x64",
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.fixed(32), kc.Axis.fixed(64) }, .bf16, 1.0),
            .y = ib.gaussian(.{ kc.Axis.fixed(32), kc.Axis.fixed(64) }, .bf16, 1.0),
            .alpha = 0.0,
            .beta = 0.0,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_bf16_4x32x128",
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.fixed(4), kc.Axis.fixed(32), kc.Axis.fixed(128) }, .bf16, 1.0),
            .y = ib.gaussian(.{ kc.Axis.fixed(4), kc.Axis.fixed(32), kc.Axis.fixed(128) }, .bf16, 1.0),
            .alpha = 1.0,
            .beta = 1.0,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_f32_4x32x128",
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.fixed(4), kc.Axis.fixed(32), kc.Axis.fixed(128) }, .f32, 1.0),
            .y = ib.gaussian(.{ kc.Axis.fixed(4), kc.Axis.fixed(32), kc.Axis.fixed(128) }, .f32, 1.0),
            .alpha = 1.0,
            .beta = -1.0,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_bf16_256x4096",
        .dynamic_group = "axpby_bf16_d4096",
        .benchmark = true,
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.dynamic("rows", 256, rows_dyn_bounds), kc.Axis.fixed(4096) }, .bf16, 1.0),
            .y = ib.gaussian(.{ kc.Axis.dynamic("rows", 256, rows_dyn_bounds), kc.Axis.fixed(4096) }, .bf16, 1.0),
            .alpha = 1.25,
            .beta = -0.5,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_bf16_1024x4096",
        .dynamic_group = "axpby_bf16_d4096",
        .benchmark = true,
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.dynamic("rows", 1024, rows_dyn_bounds), kc.Axis.fixed(4096) }, .bf16, 1.0),
            .y = ib.gaussian(.{ kc.Axis.dynamic("rows", 1024, rows_dyn_bounds), kc.Axis.fixed(4096) }, .bf16, 1.0),
            .alpha = 1.25,
            .beta = -0.5,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_bf16_4096x4096",
        .dynamic_group = "axpby_bf16_d4096",
        .benchmark = true,
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.dynamic("rows", 4096, rows_dyn_bounds), kc.Axis.fixed(4096) }, .bf16, 1.0),
            .y = ib.gaussian(.{ kc.Axis.dynamic("rows", 4096, rows_dyn_bounds), kc.Axis.fixed(4096) }, .bf16, 1.0),
            .alpha = 1.25,
            .beta = -0.5,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_f32_256x4096",
        .dynamic_group = "axpby_f32_d4096",
        .benchmark = true,
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.dynamic("rows", 256, rows_dyn_bounds), kc.Axis.fixed(4096) }, .f32, 1.0),
            .y = ib.gaussian(.{ kc.Axis.dynamic("rows", 256, rows_dyn_bounds), kc.Axis.fixed(4096) }, .f32, 1.0),
            .alpha = 1.25,
            .beta = -0.5,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_f32_1024x4096",
        .dynamic_group = "axpby_f32_d4096",
        .benchmark = true,
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.dynamic("rows", 1024, rows_dyn_bounds), kc.Axis.fixed(4096) }, .f32, 1.0),
            .y = ib.gaussian(.{ kc.Axis.dynamic("rows", 1024, rows_dyn_bounds), kc.Axis.fixed(4096) }, .f32, 1.0),
            .alpha = 1.25,
            .beta = -0.5,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_f32_4096x4096",
        .dynamic_group = "axpby_f32_d4096",
        .benchmark = true,
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.dynamic("rows", 4096, rows_dyn_bounds), kc.Axis.fixed(4096) }, .f32, 1.0),
            .y = ib.gaussian(.{ kc.Axis.dynamic("rows", 4096, rows_dyn_bounds), kc.Axis.fixed(4096) }, .f32, 1.0),
            .alpha = 1.25,
            .beta = -0.5,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_bf16_4x256x1024",
        .dynamic_group = "axpby_bf16_4xd1024",
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.fixed(4), kc.Axis.dynamic("seq", 256, rows_dyn_bounds), kc.Axis.fixed(1024) }, .bf16, 1.0),
            .y = ib.gaussian(.{ kc.Axis.fixed(4), kc.Axis.dynamic("seq", 256, rows_dyn_bounds), kc.Axis.fixed(1024) }, .bf16, 1.0),
            .alpha = 0.5,
            .beta = 0.5,
        },
        .tolerances = .{ .out = ulp1 },
    },
    .{
        .id = "axpby_bf16_4x1024x1024",
        .dynamic_group = "axpby_bf16_4xd1024",
        .benchmark = true,
        .inputs = .{
            .x = ib.gaussian(.{ kc.Axis.fixed(4), kc.Axis.dynamic("seq", 1024, rows_dyn_bounds), kc.Axis.fixed(1024) }, .bf16, 1.0),
            .y = ib.gaussian(.{ kc.Axis.fixed(4), kc.Axis.dynamic("seq", 1024, rows_dyn_bounds), kc.Axis.fixed(1024) }, .bf16, 1.0),
            .alpha = 0.5,
            .beta = 0.5,
        },
        .tolerances = .{ .out = ulp1 },
    },
};

pub const randn_cases: []const kc.KernelCase(launch.RandnParams) = &.{
    .{
        .id = "randn_bf16_64x128",
        .min_sm_arch = 80,
        .inputs = .{
            .key = 1,
            .mean = 0.0,
            .std_dev = 1.0,
        },
        .outputs = .{
            .out = .{
                .presence = .requested,
                .element_type = .bf16,
                .axes = &.{ kc.Axis.fixed(64), kc.Axis.fixed(128) },
            },
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "randn_bf16_17x19",
        .min_sm_arch = 80,
        .inputs = .{
            .key = 42,
            .mean = -0.25,
            .std_dev = 0.5,
        },
        .outputs = .{
            .out = .{
                .presence = .requested,
                .element_type = .bf16,
                .axes = &.{ kc.Axis.fixed(17), kc.Axis.fixed(19) },
            },
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "randn_f32_64x128",
        .min_sm_arch = 80,
        .inputs = .{
            .key = 2,
            .mean = 0.0,
            .std_dev = 1.0,
        },
        .outputs = .{
            .out = .{
                .presence = .requested,
                .element_type = .f32,
                .axes = &.{ kc.Axis.fixed(64), kc.Axis.fixed(128) },
            },
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "randn_f32_137",
        .min_sm_arch = 80,
        .inputs = .{
            .key = 99,
            .mean = 1.5,
            .std_dev = 2.0,
        },
        .outputs = .{
            .out = .{
                .presence = .requested,
                .element_type = .f32,
                .axes = &.{kc.Axis.fixed(137)},
            },
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "randn_f16_64x128",
        .min_sm_arch = 80,
        .inputs = .{
            .key = 3,
            .mean = 0.0,
            .std_dev = 1.0,
        },
        .outputs = .{
            .out = .{
                .presence = .requested,
                .element_type = .f16,
                .axes = &.{ kc.Axis.fixed(64), kc.Axis.fixed(128) },
            },
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "randn_fp8_e4m3_64x128",
        .min_sm_arch = 80,
        .inputs = .{
            .key = 4,
            .mean = 0.0,
            .std_dev = 1.0,
        },
        .outputs = .{
            .out = .{
                .presence = .requested,
                .element_type = .fp8_e4m3,
                .axes = &.{ kc.Axis.fixed(64), kc.Axis.fixed(128) },
            },
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "randn_fp8_e5m2_64x128",
        .min_sm_arch = 80,
        .inputs = .{
            .key = 5,
            .mean = 0.0,
            .std_dev = 1.0,
        },
        .outputs = .{
            .out = .{
                .presence = .requested,
                .element_type = .fp8_e5m2,
                .axes = &.{ kc.Axis.fixed(64), kc.Axis.fixed(128) },
            },
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "randn_bf16_4096x4096",
        .dynamic_group = "randn_bf16",
        .benchmark = true,
        .min_sm_arch = 80,
        .inputs = .{
            .key = 1001,
            .mean = 0.0,
            .std_dev = 1.0,
        },
        .outputs = .{
            .out = .{
                .presence = .requested,
                .element_type = .bf16,
                .axes = &.{ kc.Axis.fixed(4096), kc.Axis.fixed(4096) },
            },
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "randn_f32_4096x4096",
        .dynamic_group = "randn_f32",
        .benchmark = true,
        .min_sm_arch = 80,
        .inputs = .{
            .key = 1002,
            .mean = 0.0,
            .std_dev = 1.0,
        },
        .outputs = .{
            .out = .{
                .presence = .requested,
                .element_type = .f32,
                .axes = &.{ kc.Axis.fixed(4096), kc.Axis.fixed(4096) },
            },
        },
        .tolerances = .{ .out = bitwise },
    },
};
