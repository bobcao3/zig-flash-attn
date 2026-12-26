//! Pure CPU kernel selection and launch configuration for FP8 and MXFP8 quantization ops.
//! Zero CUDA driver imports; all kernel symbols are verified at compile time via `opsKernelId`.

const std = @import("std");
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

pub const Element = enum {
    bf16,
    f32,
};

pub const swizzled_threads: u32 = 256;
pub const narrow_row_threads: u32 = 128;
pub const column_mxfp8_threads: u32 = 512;
pub const swizzled_chunk_values: u64 = 16;
pub const row_chunks: u64 = 4;
pub const held_rowwise_narrow_max_width: u64 = narrow_row_threads * swizzled_chunk_values; // 2048
pub const held_rowwise_mid_max_width: u64 = swizzled_threads * swizzled_chunk_values; // 4096
pub const held_rowwise_max_width: u64 = swizzled_threads * row_chunks * swizzled_chunk_values; // 16384

pub const linear_quantize_threads: u32 = 256;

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

fn requireSm89(dev: types.DeviceInfo) !void {
    if (dev.sm_arch < 89) return error.UnsupportedArch;
}

fn toGridDim(v: u64) !u32 {
    if (v > std.math.maxInt(u32)) return error.GridDimOverflow;
    return @intCast(v);
}

fn mxfp8KernelId(axis: Mxfp8Axis, elem: Element) u16 {
    return switch (axis) {
        .row => switch (elem) {
            .bf16 => types.opsKernelId("quantize_mxfp8_bf16"),
            .f32 => types.opsKernelId("quantize_mxfp8_f32"),
        },
        .col => switch (elem) {
            .bf16 => types.opsKernelId("quantize_mxfp8_col_bf16"),
            .f32 => types.opsKernelId("quantize_mxfp8_col_f32"),
        },
        .dual => switch (elem) {
            .bf16 => types.opsKernelId("quantize_mxfp8_dual_bf16"),
            .f32 => types.opsKernelId("quantize_mxfp8_dual_f32"),
        },
    };
}

fn fp8RowwiseHeldKernelId(elem: Element, width: u64) struct { id: u16, threads: u32 } {
    if (width <= held_rowwise_narrow_max_width) {
        return .{
            .id = switch (elem) {
                .bf16 => types.opsKernelId("quantize_fp8_rowwise_held_narrow_bf16"),
                .f32 => types.opsKernelId("quantize_fp8_rowwise_held_narrow_f32"),
            },
            .threads = narrow_row_threads,
        };
    }
    if (width <= held_rowwise_mid_max_width) {
        return .{
            .id = switch (elem) {
                .bf16 => types.opsKernelId("quantize_fp8_rowwise_held_mid_bf16"),
                .f32 => types.opsKernelId("quantize_fp8_rowwise_held_mid_f32"),
            },
            .threads = swizzled_threads,
        };
    }
    return .{
        .id = switch (elem) {
            .bf16 => types.opsKernelId("quantize_fp8_rowwise_held_bf16"),
            .f32 => types.opsKernelId("quantize_fp8_rowwise_held_f32"),
        },
        .threads = swizzled_threads,
    };
}

fn fp8SwizzledKernelId(granularity: Fp8Granularity, elem: Element, e8m0: bool, held: bool) u16 {
    return switch (granularity) {
        .block128 => switch (elem) {
            .bf16 => if (e8m0)
                types.opsKernelId("quantize_fp8_block128_swizzled_bf16_e8m0")
            else
                types.opsKernelId("quantize_fp8_block128_swizzled_bf16_f32"),
            .f32 => if (e8m0)
                types.opsKernelId("quantize_fp8_block128_swizzled_f32_e8m0")
            else
                types.opsKernelId("quantize_fp8_block128_swizzled_f32_f32"),
        },
        .tile128 => switch (elem) {
            .bf16 => if (e8m0)
                types.opsKernelId("quantize_fp8_tile128_swizzled_bf16_e8m0")
            else
                types.opsKernelId("quantize_fp8_tile128_swizzled_bf16_f32"),
            .f32 => if (e8m0)
                types.opsKernelId("quantize_fp8_tile128_swizzled_f32_e8m0")
            else
                types.opsKernelId("quantize_fp8_tile128_swizzled_f32_f32"),
        },
        .rowwise => switch (elem) {
            .bf16 => if (held)
                types.opsKernelId("quantize_fp8_rowwise_held_bf16")
            else
                types.opsKernelId("quantize_fp8_rowwise_bf16"),
            .f32 => if (held)
                types.opsKernelId("quantize_fp8_rowwise_held_f32")
            else
                types.opsKernelId("quantize_fp8_rowwise_f32"),
        },
        .tensorwise => unreachable,
    };
}

fn fp8LinearKernelId(granularity: Fp8Granularity, elem: Element, e8m0: bool) u16 {
    return switch (granularity) {
        .block128 => switch (elem) {
            .bf16 => if (e8m0)
                types.opsKernelId("quantize_fp8_linear_block128_bf16_e8m0")
            else
                types.opsKernelId("quantize_fp8_linear_block128_bf16"),
            .f32 => if (e8m0)
                types.opsKernelId("quantize_fp8_linear_block128_f32_e8m0")
            else
                types.opsKernelId("quantize_fp8_linear_block128_f32"),
        },
        .tile128 => switch (elem) {
            .bf16 => if (e8m0)
                types.opsKernelId("quantize_fp8_linear_tile128_bf16_e8m0")
            else
                types.opsKernelId("quantize_fp8_linear_tile128_bf16"),
            .f32 => if (e8m0)
                types.opsKernelId("quantize_fp8_linear_tile128_f32_e8m0")
            else
                types.opsKernelId("quantize_fp8_linear_tile128_f32"),
        },
        .tensorwise => switch (elem) {
            .bf16 => types.opsKernelId("quantize_fp8_linear_tensorwise_bf16"),
            .f32 => types.opsKernelId("quantize_fp8_linear_tensorwise_f32"),
        },
        .rowwise => unreachable,
    };
}

fn fp8AmaxKernelId(elem: Element) u16 {
    return switch (elem) {
        .bf16 => types.opsKernelId("quantize_fp8_amax_bf16"),
        .f32 => types.opsKernelId("quantize_fp8_amax_f32"),
    };
}

pub fn selectQuantizeMxfp8(
    dev: types.DeviceInfo,
    axis: Mxfp8Axis,
    elem: Element,
    matrices: u64,
    rows: u64,
    width: u64,
) !Plan {
    try requireSm89(dev);
    const kernel_id = mxfp8KernelId(axis, elem);
    const scale_rows = types.alignUp(rows, atom_rows);
    const grid: [3]u32 = switch (axis) {
        .row => blk: {
            const scale_width = types.alignUp(width, atom_blocks * mxfp8_block);
            const gx = types.ceilDiv(scale_rows * (scale_width / swizzled_chunk_values), swizzled_threads);
            break :blk .{ try toGridDim(gx), try toGridDim(matrices), 1 };
        },
        .col, .dual => blk: {
            const code_width = types.alignUp(width, atom_rows);
            break :blk .{ try toGridDim(code_width / atom_rows), try toGridDim(scale_rows / mxfp8_block), 1 };
        },
    };
    const block_threads: u32 = switch (axis) {
        .row => swizzled_threads,
        .col, .dual => column_mxfp8_threads,
    };
    return .{
        .kernel_id = kernel_id,
        .launch = .{
            .grid = grid,
            .block = .{ block_threads, 1, 1 },
        },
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
    try requireSm89(dev);
    switch (granularity) {
        .rowwise => {
            const held = width <= held_rowwise_max_width;
            if (held) {
                const pick = fp8RowwiseHeldKernelId(elem, width);
                return .{
                    .kernel_id = pick.id,
                    .launch = .{
                        .grid = .{ try toGridDim(rows), 1, 1 },
                        .block = .{ pick.threads, 1, 1 },
                    },
                    .held = true,
                };
            }
            const gx = types.ceilDiv(rows, swizzled_threads / 32);
            return .{
                .kernel_id = fp8SwizzledKernelId(.rowwise, elem, false, false),
                .launch = .{
                    .grid = .{ try toGridDim(gx), 1, 1 },
                    .block = .{ swizzled_threads, 1, 1 },
                },
                .held = false,
            };
        },
        .tensorwise => {
            const chunks = rows * (width / 8);
            const q_grid = @max(@as(u64, 1), types.ceilDiv(chunks, linear_quantize_threads));
            const kid = fp8LinearKernelId(.tensorwise, elem, false);
            if (!dynamic_tensorwise) {
                return .{
                    .kernel_id = kid,
                    .launch = .{
                        .grid = .{ try toGridDim(q_grid), 1, 1 },
                        .block = .{ linear_quantize_threads, 1, 1 },
                    },
                };
            }
            const max_amax_grid: u64 = 8 * @as(u64, dev.sm_count);
            const amax_grid = @max(@as(u64, 1), @min(types.ceilDiv(chunks, linear_quantize_threads), max_amax_grid));
            return .{
                .kernel_id = kid,
                .launch = .{
                    .grid = .{ try toGridDim(q_grid), 1, 1 },
                    .block = .{ linear_quantize_threads, 1, 1 },
                },
                .amax_kernel_id = fp8AmaxKernelId(elem),
                .amax_launch = .{
                    .grid = .{ try toGridDim(amax_grid), 1, 1 },
                    .block = .{ linear_quantize_threads, 1, 1 },
                },
            };
        },
        .block128 => switch (scale_layout) {
            .linear => {
                const chunks = rows * (width / 8);
                return .{
                    .kernel_id = fp8LinearKernelId(.block128, elem, e8m0),
                    .launch = .{
                        .grid = .{ try toGridDim(types.ceilDiv(chunks, linear_quantize_threads)), 1, 1 },
                        .block = .{ linear_quantize_threads, 1, 1 },
                    },
                };
            },
            .swizzled_128x4 => {
                const scale_rows = types.alignUp(rows, atom_rows);
                const scale_width = types.alignUp(width, atom_blocks * block128_tile);
                const gx = types.ceilDiv(scale_rows * (scale_width / swizzled_chunk_values), swizzled_threads);
                return .{
                    .kernel_id = fp8SwizzledKernelId(.block128, elem, e8m0, false),
                    .launch = .{
                        .grid = .{ try toGridDim(gx), 1, 1 },
                        .block = .{ swizzled_threads, 1, 1 },
                    },
                };
            },
        },
        .tile128 => switch (scale_layout) {
            .linear => return .{
                .kernel_id = fp8LinearKernelId(.tile128, elem, e8m0),
                .launch = .{
                    .grid = .{ try toGridDim(types.ceilDiv(rows, block128_tile) * (width / block128_tile)), 1, 1 },
                    .block = .{ linear_quantize_threads, 1, 1 },
                },
            },
            .swizzled_128x4 => {
                const scale_width = atom_blocks * types.ceilDiv(width, atom_blocks * block128_tile);
                const gy = rows / block128_tile;
                return .{
                    .kernel_id = fp8SwizzledKernelId(.tile128, elem, e8m0, false),
                    .launch = .{
                        .grid = .{ try toGridDim(scale_width), try toGridDim(gy), 1 },
                        .block = .{ swizzled_threads, 1, 1 },
                    },
                };
            },
        },
    }
}
