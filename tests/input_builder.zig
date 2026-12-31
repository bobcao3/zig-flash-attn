//! Comptime input tensor builders for `tests/cases/*.zig`.
//! Computes exact quantized scale shapes in plain Zig so PyTorch reference generation
//! and `gpu_runner` consume the exact same shapes, dynamic axis annotations, and init rules.

const std = @import("std");
const kc = @import("kernel_case.zig");

pub const Axis = kc.Axis;
pub const ElementType = kc.ElementType;
pub const TensorInput = kc.TensorInput;

pub const QuantizedPair = struct {
    data: TensorInput,
    scale: TensorInput,
};

fn ceilDiv(a: u64, b: u64) u64 {
    return if (a == 0) 0 else (a + b - 1) / b;
}

fn alignUp(a: u64, alignment: u64) u64 {
    return ceilDiv(a, alignment) * alignment;
}

pub fn gaussian(comptime axes: anytype, comptime element_type: ElementType, comptime std_dev: f32) TensorInput {
    return gaussianMeanStd(axes, element_type, 0.0, std_dev);
}

pub fn gaussianMeanStd(
    comptime axes: anytype,
    comptime element_type: ElementType,
    comptime mean: f32,
    comptime std_dev: f32,
) TensorInput {
    const slice: []const Axis = &axes;
    return .{
        .axes = slice,
        .element_type = element_type,
        .init = .{ .gaussian = .{ .mean = mean, .std_dev = std_dev } },
    };
}

pub fn positiveScale(comptime axes: anytype, comptime element_type: ElementType) TensorInput {
    const slice: []const Axis = &axes;
    return .{
        .axes = slice,
        .element_type = element_type,
        .init = .{ .positive_scale = .{} },
    };
}

pub fn e8m0Exponents(comptime axes: anytype) TensorInput {
    const slice: []const Axis = &axes;
    return .{
        .axes = slice,
        .element_type = .e8m0,
        .init = .{ .e8m0_exponents = .{} },
    };
}

pub fn constantF32(comptime axes: anytype, comptime val: f32) TensorInput {
    const slice: []const Axis = &axes;
    return .{
        .axes = slice,
        .element_type = .f32,
        .init = .{ .constant_f32 = val },
    };
}

pub fn constantI32(comptime axes: anytype, comptime val: i32) TensorInput {
    const slice: []const Axis = &axes;
    return .{
        .axes = slice,
        .element_type = .i32,
        .init = .{ .constant_i32 = val },
    };
}

pub fn adversarial(comptime axes: anytype, comptime element_type: ElementType, comptime pattern: kc.AdversarialPattern) TensorInput {
    const slice: []const Axis = &axes;
    return .{
        .axes = slice,
        .element_type = element_type,
        .init = .{ .adversarial = pattern },
    };
}

pub fn stridedSlice(comptime base: TensorInput, comptime strides: []const u64) TensorInput {
    var out = base;
    out.stride_override = strides;
    return out;
}

fn scaledDynamicAxis(comptime base: Axis, comptime suffix: []const u8, comptime divisor: u64) Axis {
    const scaled = ceilDiv(base.extent, divisor);
    if (base.dynamic_name) |dyn_name| {
        return Axis.dynamic(
            dyn_name ++ suffix,
            scaled,
            .{
                .min = @max(@as(u64, 1), ceilDiv(base.bounds.min, divisor)),
                .max = if (base.bounds.max == 0) 0 else ceilDiv(base.bounds.max, divisor),
                .multiple_of = 1,
            },
        );
    }
    return Axis.fixed(scaled);
}

/// Builds a 2D FP8 `block128` (1x128 per row) quantized pair from a deterministic `bf16` Gaussian parent.
/// When `swizzled = true`, scale shape is 4D `(ceil(rows/128), ceil(cols/512), 32, 16)`.
/// When `swizzled = false`, scale shape is 2D col-major `(rows, cols/128)` with strides `(1, rows)`.
pub fn fp8RowBlock128(
    comptime parent_id: []const u8,
    comptime axes: [2]Axis,
    comptime std_dev: f32,
    comptime scale_element: ElementType,
    comptime swizzled: bool,
) QuantizedPair {
    const data_axes: []const Axis = &axes;
    const scale_layout: kc.ScaleLayout = if (swizzled) .swizzled_128x4 else .linear;
    const scale_axes: []const Axis = if (swizzled) &[_]Axis{
        scaledDynamicAxis(axes[0], "_blk128", 128),
        scaledDynamicAxis(axes[1], "_blk512", 512),
        Axis.fixed(32),
        Axis.fixed(16),
    } else &[_]Axis{
        axes[0],
        Axis.fixed(axes[1].extent / 128),
    };
    const scale_strides: ?[]const u64 = if (swizzled) null else &[_]u64{ 1, axes[0].extent };

    return .{
        .data = .{
            .axes = data_axes,
            .element_type = .fp8_e4m3,
            .init = .{ .fp8_quantized_data = .{
                .parent_id = parent_id,
                .granularity = .block128,
                .scale_layout = scale_layout,
                .scale_element = scale_element,
                .std_dev = std_dev,
            } },
        },
        .scale = .{
            .axes = scale_axes,
            .element_type = scale_element,
            .stride_override = scale_strides,
            .init = .{ .fp8_quantized_scale = .{
                .parent_id = parent_id,
                .granularity = .block128,
                .scale_layout = scale_layout,
                .scale_element = scale_element,
                .std_dev = std_dev,
            } },
        },
    };
}

/// Builds a 2D FP8 `tile128` (128x128 weight tile) quantized pair from a deterministic `bf16` Gaussian parent.
pub fn fp8Tile128x128(
    comptime parent_id: []const u8,
    comptime axes: [2]Axis,
    comptime std_dev: f32,
    comptime scale_element: ElementType,
    comptime swizzled: bool,
) QuantizedPair {
    const data_axes: []const Axis = &axes;
    const scale_layout: kc.ScaleLayout = if (swizzled) .swizzled_128x4 else .linear;
    const scale_axes: []const Axis = if (swizzled) &[_]Axis{
        Axis.fixed(axes[0].extent / 128),
        Axis.fixed(4 * ceilDiv(axes[1].extent, 512)),
    } else &[_]Axis{
        Axis.fixed(ceilDiv(axes[0].extent, 128)),
        Axis.fixed(axes[1].extent / 128),
    };

    return .{
        .data = .{
            .axes = data_axes,
            .element_type = .fp8_e4m3,
            .init = .{ .fp8_quantized_data = .{
                .parent_id = parent_id,
                .granularity = .tile128,
                .scale_layout = scale_layout,
                .scale_element = scale_element,
                .std_dev = std_dev,
            } },
        },
        .scale = .{
            .axes = scale_axes,
            .element_type = scale_element,
            .init = .{ .fp8_quantized_scale = .{
                .parent_id = parent_id,
                .granularity = .tile128,
                .scale_layout = scale_layout,
                .scale_element = scale_element,
                .std_dev = std_dev,
            } },
        },
    };
}

/// Builds a 2D FP8 `rowwise` quantized pair.
pub fn fp8Rowwise(
    comptime parent_id: []const u8,
    comptime axes: [2]Axis,
    comptime std_dev: f32,
) QuantizedPair {
    const data_axes: []const Axis = &axes;
    const scale_axes: []const Axis = &[_]Axis{ axes[0], Axis.fixed(1) };
    return .{
        .data = .{
            .axes = data_axes,
            .element_type = .fp8_e4m3,
            .init = .{ .fp8_quantized_data = .{
                .parent_id = parent_id,
                .granularity = .rowwise,
                .scale_layout = .linear,
                .scale_element = .f32,
                .std_dev = std_dev,
            } },
        },
        .scale = .{
            .axes = scale_axes,
            .element_type = .f32,
            .init = .{ .fp8_quantized_scale = .{
                .parent_id = parent_id,
                .granularity = .rowwise,
                .scale_layout = .linear,
                .scale_element = .f32,
                .std_dev = std_dev,
            } },
        },
    };
}

/// Builds a 2D FP8 `tensorwise` quantized pair.
pub fn fp8Tensorwise(
    comptime parent_id: []const u8,
    comptime axes: [2]Axis,
    comptime std_dev: f32,
) QuantizedPair {
    const data_axes: []const Axis = &axes;
    const scale_axes: []const Axis = &[_]Axis{Axis.fixed(1)};
    return .{
        .data = .{
            .axes = data_axes,
            .element_type = .fp8_e4m3,
            .init = .{ .fp8_quantized_data = .{
                .parent_id = parent_id,
                .granularity = .tensorwise,
                .scale_layout = .linear,
                .scale_element = .f32,
                .std_dev = std_dev,
            } },
        },
        .scale = .{
            .axes = scale_axes,
            .element_type = .f32,
            .init = .{ .fp8_quantized_scale = .{
                .parent_id = parent_id,
                .granularity = .tensorwise,
                .scale_layout = .linear,
                .scale_element = .f32,
                .std_dev = std_dev,
            } },
        },
    };
}

pub fn expertOffsets(comptime values: []const u32) TensorInput {
    return .{ .axes = &.{Axis.fixed(values.len)}, .element_type = .i32, .init = .{ .offsets = values } };
}
pub fn routing(comptime recipe: kc.Routing, comptime field: kc.Routing.Field, comptime tokens: Axis) TensorInput {
    const axis = switch (field) {
        .padded_offsets => Axis.fixed(recipe.experts + 1),
        .gather_index, .combine_sorted => tokens.derived(recipe.top_k, 0),
        .padded_order, .padded_to_src => tokens.derived(recipe.top_k, recipe.experts * recipe.alignment),
    };
    return .{ .axes = &.{axis}, .element_type = if (field == .combine_sorted) .f32 else .i32, .init = .{ .routing = .{ .recipe = recipe, .field = field } } };
}
pub fn view(comptime input: TensorInput, comptime descriptor: kc.ParentView) TensorInput {
    var t = input;
    t.view = descriptor;
    return t;
}

pub fn mxfp8Block32(
    comptime parent_id: []const u8,
    comptime axes: anytype,
    comptime std_dev: f32,
) QuantizedPair {
    if (axes.len == 3) {
        const rows = Axis.fixed(alignUp(axes[1].extent, 128));
        var pair = mxfp8Block32Axis(parent_id, .{ rows, axes[2] }, .row, std_dev);
        pair.data.axes = &.{ axes[0], rows, pair.data.axes[1] };
        pair.scale.axes = &.{ axes[0], pair.scale.axes[0], pair.scale.axes[1], Axis.fixed(32), Axis.fixed(16) };
        return pair;
    }
    return mxfp8Block32Axis(parent_id, axes, .row, std_dev);
}

pub fn mxfp8Block32Axis(
    comptime parent_id: []const u8,
    comptime axes: [2]Axis,
    comptime axis_mode: kc.Mxfp8Axis,
    comptime std_dev: f32,
) QuantizedPair {
    const padded_cols = alignUp(axes[1].extent, 128);
    const data_axes: []const Axis = &[_]Axis{ axes[0], Axis.fixed(padded_cols) };
    const scale_axes: []const Axis = &[_]Axis{
        scaledDynamicAxis(axes[0], "_blk128", 128),
        Axis.fixed(ceilDiv(padded_cols, 128)),
        Axis.fixed(32),
        Axis.fixed(16),
    };
    return .{
        .data = .{
            .axes = data_axes,
            .element_type = .fp8_e4m3,
            .init = .{ .mxfp8_quantized_data = .{
                .parent_id = parent_id,
                .axis_mode = axis_mode,
                .std_dev = std_dev,
            } },
        },
        .scale = .{
            .axes = scale_axes,
            .element_type = .e8m0,
            .init = .{ .mxfp8_quantized_scale = .{
                .parent_id = parent_id,
                .axis_mode = axis_mode,
                .std_dev = std_dev,
            } },
        },
    };
}

/// Builds an interleaved RoPE cos/sin table of shape `(rows, head_dim)` (`f32`).
pub fn ropeFreqs(comptime rows_axis: Axis, comptime head_dim: u32) TensorInput {
    const axes: []const Axis = &[_]Axis{ rows_axis, Axis.fixed(head_dim) };
    return .{
        .axes = axes,
        .element_type = .f32,
        .init = .{ .rope_freqs = .{ .head_dim = head_dim } },
    };
}

/// Builds cumulative sequence length offsets `cu_seqlens` of shape `(lengths.len + 1,)` (`i32`).
pub fn varlenSeqlens(comptime lengths: []const u32) TensorInput {
    const axes: []const Axis = &[_]Axis{Axis.fixed(lengths.len + 1)};
    return .{
        .axes = axes,
        .element_type = .i32,
        .init = .{ .varlen_seqlens = .{ .lengths = lengths } },
    };
}

/// Builds inter-sequence visibility bitmask `(num_seq, ceil(num_seq / 32))` (`i32`).
pub fn visibilityBits(comptime num_seq: u64, comptime pattern: kc.VisibilityPattern) TensorInput {
    const axes: []const Axis = &[_]Axis{ Axis.fixed(num_seq), Axis.fixed(ceilDiv(num_seq, 32)) };
    return .{
        .axes = axes,
        .element_type = .i32,
        .init = .{ .visibility_bits = .{ .pattern = pattern } },
    };
}

/// Builds cumulative visible token counts (`cu_visible_k` in forward, `cu_visible_q`
/// in backward) derived from the stored visibility bitmask row orientation.
pub fn visibleSeqlens(comptime lengths: []const u32, comptime pattern: kc.VisibilityPattern) TensorInput {
    const counts = comptime blk: {
        @setEvalBranchQuota(20_000);
        var totals: [lengths.len]u32 = @splat(0);
        for (&totals, 0..) |*total, row| {
            for (lengths, 0..) |len, col| {
                if (pattern.visible(row, col)) total.* += len;
            }
        }
        break :blk totals;
    };
    return varlenSeqlens(&counts);
}
