//! Pure CPU kernel selection and launch configuration for GLU activation/quantization and backward ops.
//! Zero CUDA driver imports; all kernels resolve to ABI-branded handles from `configs.ops`.

const ops = @import("configs").ops;
const abi = ops.abi;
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

pub const glu_threads: u32 = ops.glu_quantize.threads;
pub const glu_narrow_row_threads: u32 = ops.glu_quantize.narrow_row_threads;
pub const glu_chunk_values: u64 = ops.glu_quantize.chunk_values;
pub const glu_row_chunks: u64 = ops.glu_quantize.row_chunks;
pub const glu_one_pass_narrow_max_hidden: u64 = glu_narrow_row_threads * glu_chunk_values; // 2048
pub const glu_one_pass_mid_max_hidden: u64 = glu_threads * glu_chunk_values; // 4096
pub const glu_one_pass_max_hidden: u64 = glu_threads * glu_row_chunks * glu_chunk_values; // 24576

pub const glu_bwd_threads: u32 = ops.glu_bwd.threads;
pub const glu_bwd_operands_threads: u32 = ops.glu_bwd.operands_threads;

pub const atom_rows: u64 = quantize.atom_rows;
pub const atom_blocks: u64 = quantize.atom_blocks;
pub const mxfp8_block: u64 = quantize.mxfp8_block;
pub const block128_tile: u64 = quantize.block128_tile;

pub const GluBwdKernel = union(enum) {
    bf16: types.Kernel(abi.GluBackward),
    operands: types.Kernel(abi.GluOperands),

    pub inline fn id(self: @This()) u16 {
        return switch (self) {
            inline else => |k| k.id,
        };
    }

    pub inline fn name(self: @This()) [:0]const u8 {
        return switch (self) {
            inline else => |k| k.name(),
        };
    }
};

pub const Plan = struct {
    kernel: GluBwdKernel,
    launch: types.LaunchConfig,
};

pub const GluQuantizeKernel = union(enum) {
    block: types.Kernel(abi.GluBlock),
    row: types.Kernel(abi.GluRow),
    row_quant: types.Kernel(abi.GluRowQuant),

    pub inline fn id(self: @This()) u16 {
        return switch (self) {
            inline else => |k| k.id,
        };
    }

    pub inline fn name(self: @This()) [:0]const u8 {
        return switch (self) {
            inline else => |k| k.name(),
        };
    }

    pub inline fn launchMeta(self: @This()) types.OpsLaunch {
        return switch (self) {
            inline else => |k| k.launch(),
        };
    }
};

pub const GluQuantizePlan = struct {
    kernel: GluQuantizeKernel,
    launch: types.LaunchConfig,
    second: ?quantize.QuantizeFp8Plan = null,
    workspace_bytes: u64 = 0,
};

fn gluBlockKernel(comptime format: ops.glu_quantize.Format, act: GluAct) types.Kernel(abi.GluBlock) {
    return switch (act) {
        inline else => |a| types.kernel(.glu_quantize, ops.glu_quantize.kernelName(format, @field(ops.glu_quantize.Activation, @tagName(a)))),
    };
}

fn gluRowKernel(act: GluAct) types.Kernel(abi.GluRow) {
    return switch (act) {
        inline else => |a| types.kernel(.glu_quantize, ops.glu_quantize.kernelName(.rowwise, @field(ops.glu_quantize.Activation, @tagName(a)))),
    };
}

fn gluRowQuantKernel(comptime format: ops.glu_quantize.Format, act: GluAct) types.Kernel(abi.GluRowQuant) {
    return switch (act) {
        inline else => |a| types.kernel(.glu_quantize, ops.glu_quantize.kernelName(format, @field(ops.glu_quantize.Activation, @tagName(a)))),
    };
}

fn rowwiseOnePassKind(act: GluAct, hidden: u64) ?ops.glu_quantize.Format {
    if (hidden <= glu_one_pass_narrow_max_hidden) return .rowwise_one_pass_narrow;
    if (hidden <= glu_one_pass_mid_max_hidden) return .rowwise_one_pass_mid;
    if (act == .swiglu and hidden <= glu_one_pass_max_hidden) return .rowwise_one_pass;
    return null;
}

pub fn gluQuantizeWorkspaceBytes(format: GluFormat, act: GluAct, rows: u64, hidden: u64) u64 {
    if (format == .fp8_rowwise and rowwiseOnePassKind(act, hidden) == null) {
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
    max_workspace_bytes: u64,
) !GluQuantizePlan {
    const gen = dev.smGen() orelse return error.UnsupportedArch;
    if (!gen.resources().has_fp8) return error.UnsupportedArch;
    _ = try types.toU32(rows);
    _ = try types.toU32(padded);
    if (hidden == 0) return error.InvalidHidden;
    if (hidden > padded) return error.HiddenExceedsPadded;
    if (padded % glu_chunk_values != 0) return error.InvalidPaddedAlignment;
    if (hidden % glu_chunk_values != 0) return error.InvalidHiddenAlignment;

    const ws_bytes = gluQuantizeWorkspaceBytes(format, act, rows, hidden);
    if (ws_bytes > max_workspace_bytes) {
        return if (max_workspace_bytes == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
    }

    var second: ?quantize.QuantizeFp8Plan = null;
    const one_pass = if (format == .fp8_rowwise) rowwiseOnePassKind(act, hidden) else null;
    const gx = switch (format) {
        .mxfp8 => try quantize.swizzledGrid(rows, hidden, mxfp8_block),
        .fp8_block128_e8m0, .fp8_block128_f32 => try quantize.swizzledGrid(rows, hidden, block128_tile),
        .fp8_rowwise => blk: {
            if (one_pass != null) break :blk try types.toGridDim(rows);
            second = try quantize.selectQuantizeFp8(dev, .rowwise, .linear, .bf16, false, false, rows, hidden);
            break :blk try quantize.chunkGrid(rows * (hidden / glu_chunk_values), glu_threads);
        },
    };
    const kernel: GluQuantizeKernel = switch (format) {
        .mxfp8 => .{ .block = gluBlockKernel(.mxfp8, act) },
        .fp8_block128_e8m0 => .{ .block = gluBlockKernel(.block128_e8m0, act) },
        .fp8_block128_f32 => .{ .block = gluBlockKernel(.block128_f32, act) },
        .fp8_rowwise => if (one_pass) |kind| switch (kind) {
            .rowwise_one_pass_narrow => .{ .row_quant = gluRowQuantKernel(.rowwise_one_pass_narrow, act) },
            .rowwise_one_pass_mid => .{ .row_quant = gluRowQuantKernel(.rowwise_one_pass_mid, act) },
            .rowwise_one_pass => .{ .row_quant = types.kernel(.glu_quantize, ops.glu_quantize.kernelName(.rowwise_one_pass, .swiglu)) },
            else => unreachable,
        } else .{ .row = gluRowKernel(act) },
    };
    const block_threads = kernel.launchMeta().threads;
    return .{
        .kernel = kernel,
        .launch = .{ .grid = .{ gx, 1, 1 }, .block = .{ block_threads, 1, 1 }, .pdl = gen.resources().has_pdl },
        .second = second,
        .workspace_bytes = ws_bytes,
    };
}

pub fn selectGluBwd(
    dev: types.DeviceInfo,
    mode: GluBwdMode,
    act: GluAct,
    rows: u64,
    hidden: u64,
) !Plan {
    const gen = dev.smGen() orelse return error.UnsupportedArch;
    if (!gen.resources().has_fp8) return error.UnsupportedArch;
    _ = try types.toU32(rows);
    _ = try types.toU32(hidden);
    _ = try types.toU32(2 * hidden);
    if (hidden % 64 != 0) return error.InvalidHiddenAlignment;
    const scale_rows: u64 = try types.toU32(types.alignUp(rows, atom_rows));
    const operands = mode == .mxfp8_operands;
    return .{
        .kernel = switch (act) {
            inline else => |a| blk: {
                const activation = @field(ops.glu_bwd.Activation, @tagName(a));
                break :blk if (operands)
                    .{ .operands = types.kernel(.glu_bwd, ops.glu_bwd.kernelName(.operands, activation)) }
                else
                    .{ .bf16 = types.kernel(.glu_bwd, ops.glu_bwd.kernelName(.bf16, activation)) };
            },
        },
        .launch = .{
            .grid = if (operands)
                .{ try types.toGridDim(types.ceilDiv(hidden, atom_rows)), try quantize.gridY(scale_rows / mxfp8_block), 1 }
            else
                .{ try quantize.chunkGrid(scale_rows * (hidden / 8), glu_bwd_threads), 1, 1 },
            .block = .{ if (operands) glu_bwd_operands_threads else glu_bwd_threads, 1, 1 },
            .pdl = gen.resources().has_pdl,
        },
    };
}
