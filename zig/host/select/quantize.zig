//! Pure CPU kernel selection and launch configuration for FP8 and MXFP8 quantization ops.
//! Zero CUDA driver imports; all kernel symbols are verified at compile time via `opsKernelId`.

const std = @import("std");
const ops = @import("configs").ops;
const swizzled = ops.quantize_fp8_swizzled;
const linear = ops.quantize_fp8_linear;
const types = @import("types.zig");

pub const Fp8Granularity = enum(i64) {
    tensorwise = 0,
    rowwise = 1,
    block128 = 2,
    tile128 = 3,
};

pub const ScaleLayout = enum(i64) {
    linear = 0,
    swizzled_128x4 = 1,
};

pub const Mxfp8Axis = enum(i64) {
    row = 0,
    col = 1,
    dual = 2,
};

pub const Element = swizzled.Element;
pub const swizzled_threads: u32 = swizzled.threads;
pub const narrow_row_threads: u32 = swizzled.narrow_row_threads;
pub const column_mxfp8_threads: u32 = swizzled.column_threads;
pub const swizzled_chunk_values: u64 = swizzled.chunk_values;
pub const row_chunks: u64 = swizzled.row_chunks;
pub const held_rowwise_narrow_max_width: u64 = narrow_row_threads * swizzled_chunk_values; // 2048
pub const held_rowwise_mid_max_width: u64 = swizzled_threads * swizzled_chunk_values; // 4096
pub const held_rowwise_max_width: u64 = swizzled_threads * row_chunks * swizzled_chunk_values; // 16384

pub const linear_quantize_threads: u32 = linear.threads;

pub const atom_rows: u64 = 128;
pub const atom_blocks: u64 = 4;
pub const mxfp8_block: u64 = 32;
pub const block128_tile: u64 = 128;

pub const Plan = struct {
    kernel_id: u16,
    launch: types.LaunchConfig,
    held: bool = false,
};

pub const QuantizeFp8Plan = struct {
    kernel_id: u16,
    launch: types.LaunchConfig,
    held: bool = false,
    amax_kernel_id: ?u16 = null,
    amax_launch: ?types.LaunchConfig = null,
};

/// Linear kernels divide a u32 chunk index. Validate before rounding the grid up.
pub fn chunkGrid(chunks: u64, threads: u32) !u32 {
    if (chunks > std.math.maxInt(u32)) return error.GridDimOverflow;
    return types.toGridDim(types.ceilDiv(chunks, threads));
}

pub fn gridY(count: u64) !u32 {
    if (count > std.math.maxInt(u16)) return error.GridDimOverflow;
    return @intCast(count);
}

pub fn swizzledGrid(rows: u64, width: u64, block: u64) !u32 {
    const scale_rows = try types.toU32(types.alignUp(rows, atom_rows));
    const scale_width = try types.toU32(types.alignUp(width, atom_blocks * block));
    return chunkGrid(@as(u64, scale_rows) * (scale_width / swizzled_chunk_values), swizzled_threads);
}

fn swizzledId(comptime kind: swizzled.Quantizer, elem: Element, e8m0: bool) u16 {
    return switch (elem) {
        inline else => |e| if (e8m0)
            types.opsKernelId(swizzled.kernelName(kind, e, .e8m0))
        else
            types.opsKernelId(swizzled.kernelName(kind, e, .f32)),
    };
}

fn linearId(comptime kind: linear.Quantizer, elem: Element, e8m0: bool) u16 {
    return switch (elem) {
        inline else => |e| if ((kind == .block128 or kind == .tile128) and e8m0)
            types.opsKernelId(linear.kernelName(kind, @field(linear.Element, @tagName(e)), .e8m0))
        else
            types.opsKernelId(linear.kernelName(kind, @field(linear.Element, @tagName(e)), .f32)),
    };
}

fn launch(kernel_id: u16, x: u32, y: u32) types.LaunchConfig {
    return .{ .grid = .{ x, y, 1 }, .block = .{ types.ops_kernels[kernel_id].launch.threads, 1, 1 } };
}

pub fn selectQuantizeMxfp8(
    dev: types.DeviceInfo,
    axis: Mxfp8Axis,
    elem: Element,
    matrices: u64,
    rows: u64,
    width: u64,
) !Plan {
    if (dev.sm_arch < 89) return error.UnsupportedArch;
    _ = try types.toU32(rows);
    _ = try types.toU32(width);
    const kid = switch (axis) {
        .row => swizzledId(.mxfp8, elem, true),
        .col => swizzledId(.mxfp8_col, elem, true),
        .dual => swizzledId(.mxfp8_dual, elem, true),
    };
    return .{
        .kernel_id = kid,
        .launch = if (axis == .row)
            launch(kid, try swizzledGrid(rows, width, mxfp8_block), try gridY(matrices))
        else
            launch(kid, try types.toU32(types.alignUp(width, atom_rows)) / swizzled.tile, try gridY(types.alignUp(rows, atom_rows) / mxfp8_block)),
    };
}

pub fn selectQuantizeFp8(
    dev: types.DeviceInfo,
    granularity: Fp8Granularity,
    scale_layout: ScaleLayout,
    elem: Element,
    e8m0: bool,
    dynamic_tensorwise: bool,
    rows: u64,
    width: u64,
) !QuantizeFp8Plan {
    if (dev.sm_arch < 89) return error.UnsupportedArch;
    _ = try types.toU32(rows);
    _ = try types.toU32(width);
    switch (granularity) {
        .rowwise => {
            const kid = if (width <= held_rowwise_narrow_max_width)
                swizzledId(.rowwise_held_narrow, elem, false)
            else if (width <= held_rowwise_mid_max_width)
                swizzledId(.rowwise_held_mid, elem, false)
            else if (width <= held_rowwise_max_width)
                swizzledId(.rowwise_held, elem, false)
            else
                swizzledId(.rowwise, elem, false);
            const held = width <= held_rowwise_max_width;
            const grid = if (held) rows else types.ceilDiv(rows, swizzled_threads / 32);
            return .{ .kernel_id = kid, .launch = launch(kid, try types.toGridDim(grid), 1), .held = held };
        },
        .tensorwise => {
            const gx = @max(1, try chunkGrid(rows * (width / 8), linear_quantize_threads));
            const kid = linearId(.tensorwise, elem, false);
            var plan: QuantizeFp8Plan = .{ .kernel_id = kid, .launch = launch(kid, gx, 1) };
            if (dynamic_tensorwise) {
                const use_pdl = dev.sm_arch >= 90;
                const amax = linearId(.amax, elem, false);
                plan.launch.pdl = use_pdl;
                plan.amax_kernel_id = amax;
                var amax_launch = launch(amax, @intCast(@max(1, @min(gx, 8 * @as(u64, dev.sm_count)))), 1);
                amax_launch.pdl = use_pdl;
                plan.amax_launch = amax_launch;
            }
            return plan;
        },
        .block128, .tile128 => |kind| {
            const tile = kind == .tile128;
            if (scale_layout == .linear) {
                const kid = if (tile) linearId(.tile128, elem, e8m0) else linearId(.block128, elem, e8m0);
                const gx = if (tile)
                    try types.toGridDim(types.ceilDiv(rows, block128_tile) * (width / block128_tile))
                else
                    try chunkGrid(rows * (width / 8), linear_quantize_threads);
                return .{ .kernel_id = kid, .launch = launch(kid, gx, 1) };
            }
            if (tile) {
                const kid = swizzledId(.tile128, elem, e8m0);
                const gx = try types.toGridDim(atom_blocks * types.ceilDiv(width, atom_blocks * block128_tile));
                return .{ .kernel_id = kid, .launch = launch(kid, gx, try gridY(rows / block128_tile)) };
            }
            const kid = swizzledId(.block128, elem, e8m0);
            return .{ .kernel_id = kid, .launch = launch(kid, try swizzledGrid(rows, width, block128_tile), 1) };
        },
    }
}
