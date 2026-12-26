//! Declarative kernel test and benchmark case types derived directly from each op's `Params`.

const std = @import("std");
const host = @import("host");
const tl = host.tensor_layout;
const select_quantize = host.select.quantize;

pub const ElementType = tl.ElementType;
pub const OutputPresence = tl.OutputPresence;
pub const ParamKind = tl.ParamKind;
pub const Fp8Granularity = select_quantize.Fp8Granularity;
pub const ScaleLayout = select_quantize.ScaleLayout;
pub const Mxfp8Axis = select_quantize.Mxfp8Axis;

pub const DynamicBounds = struct {
    min: u64 = 1,
    max: u64 = 0, // 0 means unbounded above (use max concrete shape in group * 2)
    multiple_of: u64 = 1,
};

pub const Axis = struct {
    extent: u64,
    dynamic_name: ?[]const u8 = null,
    bounds: DynamicBounds = .{},

    pub fn fixed(n: u64) Axis {
        return .{ .extent = n };
    }

    pub fn dynamic(name: []const u8, n: u64, bounds: DynamicBounds) Axis {
        return .{ .extent = n, .dynamic_name = name, .bounds = bounds };
    }
};

pub const VisibilityPattern = enum {
    all_visible,
    causal_block,
    diagonal,
    checkerboard,
};

pub const AdversarialPattern = enum {
    all_zeros,
    subnormals,
    large_finite,
    near_fp8_max,
    alternating_sign,
};

pub const InitRule = union(enum) {
    gaussian: struct {
        mean: f32 = 0.0,
        std_dev: f32 = 1.0,
    },
    positive_scale: struct {
        min: f32 = 0.25,
        max: f32 = 4.0,
    },
    e8m0_exponents: struct {
        min_exp: i8 = -4,
        max_exp: i8 = 4,
    },
    constant_f32: f32,
    constant_i32: i32,
    fp8_quantized_data: struct {
        parent_id: []const u8,
        granularity: Fp8Granularity,
        scale_layout: ScaleLayout,
        scale_element: ElementType,
        std_dev: f32,
        parent_element: ElementType = .bf16,
    },
    fp8_quantized_scale: struct {
        parent_id: []const u8,
        granularity: Fp8Granularity,
        scale_layout: ScaleLayout,
        scale_element: ElementType,
        std_dev: f32,
        parent_element: ElementType = .bf16,
    },
    mxfp8_quantized_data: struct {
        parent_id: []const u8,
        axis_mode: Mxfp8Axis,
        std_dev: f32,
        parent_element: ElementType = .bf16,
    },
    mxfp8_quantized_scale: struct {
        parent_id: []const u8,
        axis_mode: Mxfp8Axis,
        std_dev: f32,
        parent_element: ElementType = .bf16,
    },
    rope_freqs: struct {
        base: f32 = 10000.0,
        head_dim: u32 = 128,
    },
    varlen_seqlens: struct {
        lengths: []const u32,
    },
    visibility_bits: struct {
        pattern: VisibilityPattern = .causal_block,
    },
    window_sizes: struct {
        left: i32 = -1,
        right: i32 = -1,
    },
    adversarial: AdversarialPattern,
};

pub const TensorInput = struct {
    axes: []const Axis,
    element_type: ElementType,
    init: InitRule = .{ .gaussian = .{} },
    stride_override: ?[]const u64 = null,
    seed_epoch: u64 = 0,
    is_cpu: bool = false,
};

pub const CallerOutputSpec = struct {
    presence: OutputPresence = .default,
    element_type: ?ElementType = null,
    axes: ?[]const Axis = null,
    last_extent: ?u64 = null,
    is_cpu: bool = false,
};

pub const Tolerance = union(enum) {
    bitwise,
    ulp: struct {
        max_ulp: u32,
    },
    ulp_split: struct {
        normal_ulp: u32,
        subnormal_ulp: u32,
        flush_subnormal_to_zero: bool = false,
    },
    atol_rtol: struct {
        atol: f64,
        rtol: f64,
        max_outlier_fraction: f64 = 0.0,
    },
};

pub const OutputTolerance = struct {
    default: Tolerance,
    on_split_k: ?Tolerance = null,
    require_finite: bool = true,
};

fn countNonMutFields(comptime Params: type) usize {
    const s_info = @typeInfo(Params).@"struct";
    var n: usize = 0;
    for (s_info.field_types) |ft| {
        const k = ParamKind.fromZigType(ft);
        if (k != .mut_tensor and k != .opt_mut_tensor) n += 1;
    }
    return n;
}

pub fn CaseInputs(comptime Params: type) type {
    const s_info = @typeInfo(Params).@"struct";
    const count = countNonMutFields(Params);
    var names: [count][]const u8 = undefined;
    var ftypes: [count]type = undefined;
    var attrs: [count]std.builtin.Type.Struct.FieldAttributes = undefined;
    const default_opt_input: ?TensorInput = null;

    var idx: usize = 0;
    for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = ParamKind.fromZigType(ft);
        switch (k) {
            .mut_tensor, .opt_mut_tensor => continue,
            .tensor => {
                names[idx] = fname;
                ftypes[idx] = TensorInput;
                attrs[idx] = .{};
            },
            .opt_tensor => {
                names[idx] = fname;
                ftypes[idx] = ?TensorInput;
                attrs[idx] = .{ .default_value_ptr = &default_opt_input };
            },
            .int => {
                names[idx] = fname;
                ftypes[idx] = i64;
                attrs[idx] = .{};
            },
            .int_enum => {
                names[idx] = fname;
                ftypes[idx] = ft;
                attrs[idx] = .{};
            },
            .float => {
                names[idx] = fname;
                ftypes[idx] = f64;
                attrs[idx] = .{};
            },
            .bool => {
                names[idx] = fname;
                ftypes[idx] = bool;
                attrs[idx] = .{};
            },
        }
        idx += 1;
    }
    return @Struct(.auto, null, &names, &ftypes, &attrs);
}

pub fn CaseOutputs(comptime Params: type) type {
    const s_info = @typeInfo(Params).@"struct";
    const count = tl.countMutOutputs(Params);
    var names: [count][]const u8 = undefined;
    var ftypes: [count]type = undefined;
    var attrs: [count]std.builtin.Type.Struct.FieldAttributes = undefined;
    const default_spec: CallerOutputSpec = .{};

    var idx: usize = 0;
    for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = ParamKind.fromZigType(ft);
        if (k == .mut_tensor or k == .opt_mut_tensor) {
            names[idx] = fname;
            ftypes[idx] = CallerOutputSpec;
            attrs[idx] = .{ .default_value_ptr = &default_spec };
            idx += 1;
        }
    }
    return @Struct(.auto, null, &names, &ftypes, &attrs);
}

pub fn CaseTolerances(comptime Params: type) type {
    const s_info = @typeInfo(Params).@"struct";
    const count = tl.countMutOutputs(Params);
    var names: [count][]const u8 = undefined;
    var ftypes: [count]type = undefined;
    var attrs: [count]std.builtin.Type.Struct.FieldAttributes = undefined;
    const default_tol: ?OutputTolerance = null;

    var idx: usize = 0;
    for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = ParamKind.fromZigType(ft);
        if (k == .mut_tensor or k == .opt_mut_tensor) {
            names[idx] = fname;
            ftypes[idx] = ?OutputTolerance;
            attrs[idx] = .{ .default_value_ptr = &default_tol };
            idx += 1;
        }
    }
    return @Struct(.auto, null, &names, &ftypes, &attrs);
}

pub fn KernelCase(comptime Params: type) type {
    return struct {
        id: []const u8,
        dynamic_group: ?[]const u8 = null,
        benchmark: bool = false,
        min_sm_arch: u32 = 80,
        max_sm_arch: u32 = 999,
        seed_epoch: u64 = 0,
        inputs: CaseInputs(Params),
        outputs: CaseOutputs(Params) = .{},
        tolerances: CaseTolerances(Params),
    };
}
