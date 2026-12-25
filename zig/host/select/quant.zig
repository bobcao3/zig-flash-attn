//! Pure CPU kernel selection and launch configuration for quantization, GLU, and QK-RMSNorm-RoPE ops.
//! Zero CUDA driver imports; all 46 kernel symbols are verified at compile time via `opsKernelId`.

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

pub const GluFormat = enum(i64) {
    mxfp8 = 0,
    fp8_b128_e8m0 = 1,
    fp8_b128_fp32 = 2,
    fp8_rowwise = 3,
};

pub const GluAct = enum(i64) {
    swiglu = 0,
    geglu_tanh = 1,
};

pub const Element = enum {
    bf16,
    f32,
};

pub const GluBwdMode = enum {
    mxfp8_operands,
    bf16,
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

pub const glu_threads: u32 = 256;
pub const glu_chunk_values: u64 = 16;
pub const glu_row_chunks: u64 = 6;
pub const glu_one_pass_max_hidden: u64 = glu_threads * glu_row_chunks * glu_chunk_values; // 24576

pub const glu_bwd_threads: u32 = 128;
pub const glu_bwd_operands_threads: u32 = 512;
pub const qk_rope_threads: u32 = 256;

pub const atom_rows: u64 = 128;
pub const atom_blocks: u64 = 4;
pub const mxfp8_block: u64 = 32;
pub const b128_tile: u64 = 128;

pub const Plan = struct {
    kernel_id: u16,
    launch: types.LaunchConfig,
    held: bool = false,
};

pub const Fp8QuantizePlan = struct {
    kernel_id: u16,
    launch: types.LaunchConfig,
    held: bool = false,
    amax_kernel_id: ?u16 = null,
    amax_launch: ?types.LaunchConfig = null,
};

pub const GluQuantizePlan = struct {
    kernel_id: u16,
    launch: types.LaunchConfig,
    second_kernel_id: ?u16 = null,
    second_launch: ?types.LaunchConfig = null,
    second_held: bool = false,
    workspace_bytes: u64 = 0,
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
            .bf16 => types.opsKernelId("mxfp8_quant_bf16"),
            .f32 => types.opsKernelId("mxfp8_quant_f32"),
        },
        .col => switch (elem) {
            .bf16 => types.opsKernelId("mxfp8_quant_columnwise_bf16"),
            .f32 => types.opsKernelId("mxfp8_quant_columnwise_f32"),
        },
        .dual => switch (elem) {
            .bf16 => types.opsKernelId("mxfp8_quant_dual_bf16"),
            .f32 => types.opsKernelId("mxfp8_quant_dual_f32"),
        },
    };
}

fn fp8RowwiseHeldKernelId(elem: Element, width: u64) struct { id: u16, threads: u32 } {
    if (width <= held_rowwise_narrow_max_width) {
        return .{
            .id = switch (elem) {
                .bf16 => types.opsKernelId("fp8_rowwise_quant_held_narrow_bf16"),
                .f32 => types.opsKernelId("fp8_rowwise_quant_held_narrow_f32"),
            },
            .threads = narrow_row_threads,
        };
    }
    if (width <= held_rowwise_mid_max_width) {
        return .{
            .id = switch (elem) {
                .bf16 => types.opsKernelId("fp8_rowwise_quant_held_mid_bf16"),
                .f32 => types.opsKernelId("fp8_rowwise_quant_held_mid_f32"),
            },
            .threads = swizzled_threads,
        };
    }
    return .{
        .id = switch (elem) {
            .bf16 => types.opsKernelId("fp8_rowwise_quant_held_bf16"),
            .f32 => types.opsKernelId("fp8_rowwise_quant_held_f32"),
        },
        .threads = swizzled_threads,
    };
}

fn fp8SwizzledKernelId(granularity: Fp8Granularity, elem: Element, e8m0: bool, held: bool) u16 {
    return switch (granularity) {
        .block128 => switch (elem) {
            .bf16 => if (e8m0)
                types.opsKernelId("fp8_b128_quant_bf16_e8m0")
            else
                types.opsKernelId("fp8_b128_quant_bf16_f32"),
            .f32 => if (e8m0)
                types.opsKernelId("fp8_b128_quant_f32_e8m0")
            else
                types.opsKernelId("fp8_b128_quant_f32_f32"),
        },
        .tile128 => switch (elem) {
            .bf16 => if (e8m0)
                types.opsKernelId("fp8_b128_quant_weight_bf16_e8m0")
            else
                types.opsKernelId("fp8_b128_quant_weight_bf16_f32"),
            .f32 => if (e8m0)
                types.opsKernelId("fp8_b128_quant_weight_f32_e8m0")
            else
                types.opsKernelId("fp8_b128_quant_weight_f32_f32"),
        },
        .rowwise => switch (elem) {
            .bf16 => if (held)
                types.opsKernelId("fp8_rowwise_quant_held_bf16")
            else
                types.opsKernelId("fp8_rowwise_quant_bf16"),
            .f32 => if (held)
                types.opsKernelId("fp8_rowwise_quant_held_f32")
            else
                types.opsKernelId("fp8_rowwise_quant_f32"),
        },
        .tensorwise => unreachable,
    };
}

fn fp8LinearKernelId(granularity: Fp8Granularity, elem: Element, e8m0: bool) u16 {
    return switch (granularity) {
        .block128 => switch (elem) {
            .bf16 => if (e8m0)
                types.opsKernelId("fp8_quantize_rows_bf16_e8m0")
            else
                types.opsKernelId("fp8_quantize_rows_bf16"),
            .f32 => if (e8m0)
                types.opsKernelId("fp8_quantize_rows_f32_e8m0")
            else
                types.opsKernelId("fp8_quantize_rows_f32"),
        },
        .tile128 => switch (elem) {
            .bf16 => if (e8m0)
                types.opsKernelId("fp8_quantize_tiles_bf16_e8m0")
            else
                types.opsKernelId("fp8_quantize_tiles_bf16"),
            .f32 => if (e8m0)
                types.opsKernelId("fp8_quantize_tiles_f32_e8m0")
            else
                types.opsKernelId("fp8_quantize_tiles_f32"),
        },
        .tensorwise => switch (elem) {
            .bf16 => types.opsKernelId("fp8_quantize_tensorwise_bf16"),
            .f32 => types.opsKernelId("fp8_quantize_tensorwise_f32"),
        },
        .rowwise => unreachable,
    };
}

fn fp8AmaxKernelId(elem: Element) u16 {
    return switch (elem) {
        .bf16 => types.opsKernelId("fp8_amax_bf16"),
        .f32 => types.opsKernelId("fp8_amax_f32"),
    };
}

fn gluQuantizeKernelId(format: GluFormat, act: GluAct, one_pass: bool) u16 {
    return switch (format) {
        .mxfp8 => switch (act) {
            .swiglu => types.opsKernelId("mxfp8_glu_quant_swiglu"),
            .geglu_tanh => types.opsKernelId("mxfp8_glu_quant_geglu_tanh"),
        },
        .fp8_b128_e8m0 => switch (act) {
            .swiglu => types.opsKernelId("fp8_b128_glu_quant_e8m0_swiglu"),
            .geglu_tanh => types.opsKernelId("fp8_b128_glu_quant_e8m0_geglu_tanh"),
        },
        .fp8_b128_fp32 => switch (act) {
            .swiglu => types.opsKernelId("fp8_b128_glu_quant_f32_swiglu"),
            .geglu_tanh => types.opsKernelId("fp8_b128_glu_quant_f32_geglu_tanh"),
        },
        .fp8_rowwise => if (one_pass)
            types.opsKernelId("fp8_rowwise_glu_quant_swiglu")
        else switch (act) {
            .swiglu => types.opsKernelId("fp8_rowwise_glu_bf16_swiglu"),
            .geglu_tanh => types.opsKernelId("fp8_rowwise_glu_bf16_geglu_tanh"),
        },
    };
}

fn gluBwdKernelId(mode: GluBwdMode, act: GluAct) u16 {
    return switch (mode) {
        .mxfp8_operands => switch (act) {
            .swiglu => types.opsKernelId("mxfp8_glu_backward_swiglu"),
            .geglu_tanh => types.opsKernelId("mxfp8_glu_backward_geglu_tanh"),
        },
        .bf16 => switch (act) {
            .swiglu => types.opsKernelId("mxfp8_glu_backward_bf16_swiglu"),
            .geglu_tanh => types.opsKernelId("mxfp8_glu_backward_bf16_geglu_tanh"),
        },
    };
}

fn qkRmsNormRopeKernelId(head_dim: i64) !u16 {
    return switch (head_dim) {
        64 => types.opsKernelId("qk_rms_norm_rope_d64"),
        128 => types.opsKernelId("qk_rms_norm_rope_d128"),
        256 => types.opsKernelId("qk_rms_norm_rope_d256"),
        else => error.UnsupportedHeadDim,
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
) !Fp8QuantizePlan {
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
                const scale_width = types.alignUp(width, atom_blocks * b128_tile);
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
                    .grid = .{ try toGridDim(types.ceilDiv(rows, b128_tile) * (width / b128_tile)), 1, 1 },
                    .block = .{ linear_quantize_threads, 1, 1 },
                },
            },
            .swizzled_128x4 => {
                const scale_width = atom_blocks * types.ceilDiv(width, atom_blocks * b128_tile);
                const gy = rows / b128_tile;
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

pub fn gluQuantizeWorkspaceBytes(format: GluFormat, act: GluAct, rows: u64, hidden: u64) u64 {
    if (format == .fp8_rowwise and !(act == .swiglu and hidden <= glu_one_pass_max_hidden)) {
        return rows * hidden * @sizeOf(u16);
    }
    return 0;
}

pub fn selectGluQuantize(
    dev: types.DeviceInfo,
    format: GluFormat,
    act: GluAct,
    rows: u64,
    padded: u64,
    hidden: u64,
) !GluQuantizePlan {
    try requireSm89(dev);
    _ = padded;
    const scale_rows = types.alignUp(rows, atom_rows);
    return switch (format) {
        .mxfp8 => blk: {
            const scale_width = types.alignUp(hidden, atom_blocks * mxfp8_block);
            const gx = types.ceilDiv(scale_rows * (scale_width / glu_chunk_values), glu_threads);
            break :blk .{
                .kernel_id = gluQuantizeKernelId(format, act, false),
                .launch = .{
                    .grid = .{ try toGridDim(gx), 1, 1 },
                    .block = .{ glu_threads, 1, 1 },
                },
            };
        },
        .fp8_b128_e8m0, .fp8_b128_fp32 => blk: {
            const scale_width = types.alignUp(hidden, atom_blocks * b128_tile);
            const gx = types.ceilDiv(scale_rows * (scale_width / glu_chunk_values), glu_threads);
            break :blk .{
                .kernel_id = gluQuantizeKernelId(format, act, false),
                .launch = .{
                    .grid = .{ try toGridDim(gx), 1, 1 },
                    .block = .{ glu_threads, 1, 1 },
                },
            };
        },
        .fp8_rowwise => blk: {
            if (act == .swiglu and hidden <= glu_one_pass_max_hidden) {
                break :blk .{
                    .kernel_id = gluQuantizeKernelId(.fp8_rowwise, .swiglu, true),
                    .launch = .{
                        .grid = .{ try toGridDim(rows), 1, 1 },
                        .block = .{ glu_threads, 1, 1 },
                    },
                };
            }
            const glu_gx = types.ceilDiv(rows * (hidden / glu_chunk_values), glu_threads);
            const row_plan = try selectQuantizeFp8(dev, .rowwise, .linear, .bf16, false, false, rows, hidden);
            break :blk .{
                .kernel_id = gluQuantizeKernelId(.fp8_rowwise, act, false),
                .launch = .{
                    .grid = .{ try toGridDim(glu_gx), 1, 1 },
                    .block = .{ glu_threads, 1, 1 },
                },
                .second_kernel_id = row_plan.kernel_id,
                .second_launch = row_plan.launch,
                .second_held = row_plan.held,
                .workspace_bytes = gluQuantizeWorkspaceBytes(format, act, rows, hidden),
            };
        },
    };
}

pub fn selectGluBwd(
    dev: types.DeviceInfo,
    mode: GluBwdMode,
    act: GluAct,
    rows: u64,
    hidden: u64,
) !Plan {
    try requireSm89(dev);
    const scale_rows = types.alignUp(rows, atom_rows);
    if (mode == .mxfp8_operands) {
        const padded = types.alignUp(hidden, atom_rows);
        return .{
            .kernel_id = gluBwdKernelId(mode, act),
            .launch = .{
                .grid = .{ try toGridDim(types.ceilDiv(padded, 2 * atom_rows)), try toGridDim(scale_rows / mxfp8_block), 1 },
                .block = .{ glu_bwd_operands_threads, 1, 1 },
            },
        };
    }
    const gx = types.ceilDiv((scale_rows / mxfp8_block) * (hidden / 2), glu_bwd_threads);
    return .{
        .kernel_id = gluBwdKernelId(mode, act),
        .launch = .{
            .grid = .{ try toGridDim(gx), 1, 1 },
            .block = .{ glu_bwd_threads, 1, 1 },
        },
    };
}

pub fn selectQkRmsNormRope(
    dev: types.DeviceInfo,
    head_dim: i64,
    rows: u64,
    attn_dim: u64,
) !Plan {
    try requireSm89(dev);
    const kernel_id = try qkRmsNormRopeKernelId(head_dim);
    const gx = types.ceilDiv(rows * 3 * (attn_dim / 8), qk_rope_threads);
    return .{
        .kernel_id = kernel_id,
        .launch = .{
            .grid = .{ try toGridDim(gx), 1, 1 },
            .block = .{ qk_rope_threads, 1, 1 },
        },
    };
}
