//! Pure CPU kernel selection and launch configuration for GLU activation/quantization and backward ops.
//! Zero CUDA driver imports; all kernel symbols are verified at compile time via `opsKernelId`.

const std = @import("std");
const types = @import("types.zig");
const quantize = @import("quantize.zig");

pub const GluFormat = enum(i64) {
    mxfp8 = 0,
    fp8_block128_e8m0 = 1,
    fp8_block128_f32 = 2,
    fp8_rowwise = 3,
};

pub const GluAct = enum(i64) {
    swiglu = 0,
    geglu_tanh = 1,
};

pub const GluBwdMode = enum {
    mxfp8_operands,
    bf16,
};

pub const glu_threads: u32 = 256;
pub const glu_chunk_values: u64 = 16;
pub const glu_row_chunks: u64 = 6;
pub const glu_one_pass_max_hidden: u64 = glu_threads * glu_row_chunks * glu_chunk_values; // 24576

pub const glu_bwd_threads: u32 = 128;
pub const glu_bwd_operands_threads: u32 = 512;

pub const atom_rows: u64 = quantize.atom_rows;
pub const atom_blocks: u64 = quantize.atom_blocks;
pub const mxfp8_block: u64 = quantize.mxfp8_block;
pub const block128_tile: u64 = quantize.block128_tile;

pub const Plan = struct {
    kernel_id: u16,
    launch: types.LaunchConfig,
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

fn gluQuantizeKernelId(format: GluFormat, act: GluAct, one_pass: bool) u16 {
    return switch (format) {
        .mxfp8 => switch (act) {
            .swiglu => types.opsKernelId("glu_quantize_mxfp8_swiglu"),
            .geglu_tanh => types.opsKernelId("glu_quantize_mxfp8_geglu_tanh"),
        },
        .fp8_block128_e8m0 => switch (act) {
            .swiglu => types.opsKernelId("glu_quantize_fp8_block128_e8m0_swiglu"),
            .geglu_tanh => types.opsKernelId("glu_quantize_fp8_block128_e8m0_geglu_tanh"),
        },
        .fp8_block128_f32 => switch (act) {
            .swiglu => types.opsKernelId("glu_quantize_fp8_block128_f32_swiglu"),
            .geglu_tanh => types.opsKernelId("glu_quantize_fp8_block128_f32_geglu_tanh"),
        },
        .fp8_rowwise => if (one_pass)
            types.opsKernelId("glu_quantize_fp8_rowwise_swiglu")
        else switch (act) {
            .swiglu => types.opsKernelId("glu_bf16_swiglu"),
            .geglu_tanh => types.opsKernelId("glu_bf16_geglu_tanh"),
        },
    };
}

fn gluBwdKernelId(mode: GluBwdMode, act: GluAct) u16 {
    return switch (mode) {
        .mxfp8_operands => switch (act) {
            .swiglu => types.opsKernelId("glu_quantize_mxfp8_bwd_swiglu"),
            .geglu_tanh => types.opsKernelId("glu_quantize_mxfp8_bwd_geglu_tanh"),
        },
        .bf16 => switch (act) {
            .swiglu => types.opsKernelId("glu_bwd_swiglu"),
            .geglu_tanh => types.opsKernelId("glu_bwd_geglu_tanh"),
        },
    };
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
        .fp8_block128_e8m0, .fp8_block128_f32 => blk: {
            const scale_width = types.alignUp(hidden, atom_blocks * block128_tile);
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
            const row_plan = try quantize.selectQuantizeFp8(dev, .rowwise, .linear, .bf16, false, false, rows, hidden);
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
