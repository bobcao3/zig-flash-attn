const std = @import("std");
const host = @import("host");
const dt = host.device_table;
const configs = @import("configs");
const ops = configs.device_module;
pub const selection = struct {
    pub const Fp8Format = ops.Fp8Format;

    pub const GluActivation = ops.GluActivation;

    pub const GluBwdMode = enum {
        mxfp8_operands,
        bf16,
    };

    pub const glu_threads: u32 = configs.activations.glu_quantize.threads;
    pub const glu_narrow_row_threads: u32 = configs.activations.glu_quantize.narrow_row_threads;
    pub const glu_chunk_values: u64 = configs.activations.glu_quantize.chunk_values;
    pub const glu_row_chunks: u64 = configs.activations.glu_quantize.row_chunks;
    pub const glu_one_pass_narrow_max_hidden: u64 = glu_narrow_row_threads * glu_chunk_values; // 2048
    pub const glu_one_pass_mid_max_hidden: u64 = glu_threads * glu_chunk_values; // 4096
    pub const glu_one_pass_max_hidden: u64 = glu_threads * glu_row_chunks * glu_chunk_values; // 24576

    pub const glu_bwd_threads: u32 = configs.activations.glu_bwd.threads;
    pub const glu_bwd_operands_threads: u32 = configs.activations.glu_bwd.operands_threads;

    pub const atom_rows: u64 = @import("quantize").selection.atom_rows;
    pub const atom_blocks: u64 = @import("quantize").selection.atom_blocks;
    pub const mxfp8_block: u64 = @import("quantize").selection.mxfp8_block;
    pub const block128_tile: u64 = @import("quantize").selection.block128_tile;

    pub const GluBwdKernel = union(enum) {
        bf16: dt.Slots(configs.activations.GluBackward),
        operands: dt.Slots(configs.activations.GluOperands),

        pub inline fn id(self: @This()) u16 {
            return switch (self) {
                inline else => |k| @backingInt(k),
            };
        }

        pub inline fn name(self: @This()) [:0]const u8 {
            return switch (self) {
                inline else => |k| dt.metadata(k).name,
            };
        }
    };

    pub const Plan = struct {
        kernel: GluBwdKernel,
        launch: dt.LaunchConfig,
    };

    pub const GluQuantizeKernel = union(enum) {
        block: dt.Slots(configs.activations.GluBlockHost),
        row: dt.Slots(configs.activations.GluRow),
        row_quant: dt.Slots(configs.activations.GluRowQuant),

        pub inline fn id(self: @This()) u16 {
            return switch (self) {
                inline else => |k| @backingInt(k),
            };
        }

        pub inline fn name(self: @This()) [:0]const u8 {
            return switch (self) {
                inline else => |k| dt.metadata(k).name,
            };
        }

        pub inline fn launchMeta(self: @This()) dt.LaunchMeta {
            return switch (self) {
                inline else => |k| dt.metadata(k).launch,
            };
        }
    };

    pub const GluQuantizePlan = struct {
        kernel: GluQuantizeKernel,
        launch: dt.LaunchConfig,
        second: ?@import("quantize").selection.QuantizeFp8Plan = null,
        workspace_bytes: u64 = 0,
    };

    fn gluBlockKernel(comptime format: configs.activations.glu_quantize.Format, act: GluActivation) dt.Slots(configs.activations.GluBlockHost) {
        return switch (act) {
            inline else => |a| dt.slot(configs.activations.glu_quantize.Key(format, @field(configs.activations.glu_quantize.Activation, @tagName(a)))),
        };
    }

    fn gluRowKernel(act: GluActivation) dt.Slots(configs.activations.GluRow) {
        return switch (act) {
            inline else => |a| dt.slot(configs.activations.glu_quantize.Key(.rowwise, @field(configs.activations.glu_quantize.Activation, @tagName(a)))),
        };
    }

    fn gluRowQuantKernel(comptime format: configs.activations.glu_quantize.Format, act: GluActivation) dt.Slots(configs.activations.GluRowQuant) {
        return switch (act) {
            inline else => |a| dt.slot(configs.activations.glu_quantize.Key(format, @field(configs.activations.glu_quantize.Activation, @tagName(a)))),
        };
    }

    fn rowwiseOnePassKind(act: GluActivation, hidden: u64) ?configs.activations.glu_quantize.Format {
        if (hidden <= glu_one_pass_narrow_max_hidden) return .rowwise_one_pass_narrow;
        if (hidden <= glu_one_pass_mid_max_hidden) return .rowwise_one_pass_mid;
        if (act == .swiglu and hidden <= glu_one_pass_max_hidden) return .rowwise_one_pass;
        return null;
    }

    pub fn gluQuantizeWorkspaceBytes(format: Fp8Format, act: GluActivation, rows: u64, hidden: u64) u64 {
        if (format == .fp8_rowwise and rowwiseOnePassKind(act, hidden) == null) {
            return rows * hidden * @sizeOf(u16);
        }
        return 0;
    }

    pub fn selectGluQuantize(
        dev: dt.DeviceInfo,
        format: Fp8Format,
        act: GluActivation,
        rows: u64,
        padded: u64,
        hidden: u64,
        max_workspace_bytes: u64,
    ) !GluQuantizePlan {
        const gen = dev.smGen() orelse return error.UnsupportedArch;
        if (!gen.resources().has_fp8) return error.UnsupportedArch;
        _ = try dt.toU32(rows);
        _ = try dt.toU32(padded);
        if (hidden == 0) return error.InvalidHidden;
        if (hidden > padded) return error.HiddenExceedsPadded;
        if (padded % glu_chunk_values != 0) return error.InvalidPaddedAlignment;
        if (hidden % glu_chunk_values != 0) return error.InvalidHiddenAlignment;

        const ws_bytes = gluQuantizeWorkspaceBytes(format, act, rows, hidden);
        if (ws_bytes > max_workspace_bytes) {
            return if (max_workspace_bytes == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
        }

        var second: ?@import("quantize").selection.QuantizeFp8Plan = null;
        const one_pass = if (format == .fp8_rowwise) rowwiseOnePassKind(act, hidden) else null;
        const gx = switch (format) {
            .mxfp8 => try @import("quantize").selection.swizzledGrid(rows, hidden, mxfp8_block),
            .fp8_block128_e8m0, .fp8_block128_f32 => try @import("quantize").selection.swizzledGrid(rows, hidden, block128_tile),
            .fp8_rowwise => blk: {
                if (one_pass != null) break :blk try dt.toGridDim(rows);
                second = try @import("quantize").selection.selectQuantizeFp8(dev, .rowwise, .linear, .bf16, false, false, rows, hidden);
                break :blk try @import("quantize").selection.chunkGrid(rows * (hidden / glu_chunk_values), glu_threads);
            },
        };
        const kernel: GluQuantizeKernel = switch (format) {
            .mxfp8 => .{ .block = gluBlockKernel(.mxfp8, act) },
            .fp8_block128_e8m0 => .{ .block = gluBlockKernel(.block128_e8m0, act) },
            .fp8_block128_f32 => .{ .block = gluBlockKernel(.block128_f32, act) },
            .fp8_rowwise => if (one_pass) |kind| switch (kind) {
                .rowwise_one_pass_narrow => .{ .row_quant = gluRowQuantKernel(.rowwise_one_pass_narrow, act) },
                .rowwise_one_pass_mid => .{ .row_quant = gluRowQuantKernel(.rowwise_one_pass_mid, act) },
                .rowwise_one_pass => .{ .row_quant = dt.slot(configs.activations.glu_quantize.Key(.rowwise_one_pass, .swiglu)) },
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
        dev: dt.DeviceInfo,
        mode: GluBwdMode,
        act: GluActivation,
        rows: u64,
        hidden: u64,
    ) !Plan {
        const gen = dev.smGen() orelse return error.UnsupportedArch;
        if (!gen.resources().has_fp8) return error.UnsupportedArch;
        _ = try dt.toU32(rows);
        _ = try dt.toU32(hidden);
        _ = try dt.toU32(2 * hidden);
        if (hidden % 64 != 0) return error.InvalidHiddenAlignment;
        const scale_rows: u64 = try dt.toU32(dt.alignUp(rows, atom_rows));
        const operands = mode == .mxfp8_operands;
        return .{
            .kernel = switch (act) {
                inline else => |a| blk: {
                    const activation = @field(configs.activations.glu_bwd.Activation, @tagName(a));
                    break :blk if (operands)
                        .{ .operands = dt.slot(configs.activations.glu_bwd.Key(.operands, activation)) }
                    else
                        .{ .bf16 = dt.slot(configs.activations.glu_bwd.Key(.bf16, activation)) };
                },
            },
            .launch = .{
                .grid = if (operands)
                    .{ try dt.toGridDim(dt.ceilDiv(hidden, atom_rows)), try @import("quantize").selection.gridY(scale_rows / mxfp8_block), 1 }
                else
                    .{ try @import("quantize").selection.chunkGrid(scale_rows * (hidden / 8), glu_bwd_threads), 1, 1 },
                .block = .{ if (operands) glu_bwd_operands_threads else glu_bwd_threads, 1, 1 },
                .pdl = gen.resources().has_pdl,
            },
        };
    }
};

pub const GluQuantizeParams = struct {
    z: host.Tensor,
    format: selection.Fp8Format,
    activation: selection.GluActivation,
    gate_first: bool,
    clamp_limit: f64,
    hidden: host.Dim,
    h_out: host.MutTensor,
    h_scale_out: host.MutTensor,
    workspace: ?host.MutTensor,
};

pub const SplitGluQuantizeParams = struct {
    z_gate: host.Tensor,
    z_up: host.Tensor,
    format: selection.Fp8Format,
    activation: selection.GluActivation,
    clamp_limit: f64,
    hidden: host.Dim,
    h_out: host.MutTensor,
    h_scale_out: host.MutTensor,
    workspace: ?host.MutTensor,
};

pub const GluQuantizeMxfp8BwdParams = struct {
    dh: host.Tensor,
    z: host.Tensor,
    activation: selection.GluActivation,
    gate_first: bool,
    clamp_limit: f64,
    dz_row: host.MutTensor,
    dz_row_scale: host.MutTensor,
    dz_col: host.MutTensor,
    dz_col_scale: host.MutTensor,
    h_col: host.MutTensor,
    h_col_scale: host.MutTensor,
};

pub const GluBwdParams = struct {
    dh: host.Tensor,
    z: host.Tensor,
    activation: selection.GluActivation,
    gate_first: bool,
    clamp_limit: f64,
    dz: host.MutTensor,
    out_dz_fp8: ?host.MutTensor,
    out_dz_scale: ?host.MutTensor,
    out_h: ?host.MutTensor,
};

fn validateGegluParams(gate_first: bool, clamp_limit: f64) !void {
    if (!gate_first) return error.GegluRequiresGateFirst;
    if (!(std.math.isPositiveInf(clamp_limit) or std.math.isNan(clamp_limit))) {
        return error.GegluForbidsClamp;
    }
}

fn clampLimitF32(clamp_limit: f64) f32 {
    if (std.math.isPositiveInf(clamp_limit)) return std.math.inf(f32);
    return @floatCast(clamp_limit);
}

const GluQuantizeWorkspace = struct {
    pub fn exactBytes(dev: host.DeviceInfo, w: anytype) !u64 {
        if (w.rows == 0 or w.hidden == 0) return 0;
        const choice = glu_quantize.select(dev, .{ .format = w.format, .activation = w.activation, .rows = w.rows, .padded = w.hidden, .hidden = w.hidden, .budget = std.math.maxInt(u64) }) catch |err| switch (err) {
            error.UnsupportedArch => return selection.gluQuantizeWorkspaceBytes(w.format, w.activation, w.rows, w.hidden),
            else => return err,
        };
        return choice.workspace_bytes;
    }

    pub fn boundBytes(eval: anytype, w: anytype) @TypeOf(eval.*).Extent {
        return if (w.format == .fp8_rowwise)
            eval.mul(eval.mul(w.rows, w.hidden), eval.constant(2))
        else
            eval.constant(0);
    }
};

pub const glu_quantize = struct {
    pub const Params = GluQuantizeParams;
    pub const Workspace = GluQuantizeWorkspace;
    const Request = struct { format: selection.Fp8Format, activation: selection.GluActivation, rows: u64, padded: u64, hidden: u64, budget: u64 };
    fn select(dev: dt.DeviceInfo, req: Request) !selection.GluQuantizePlan {
        return selection.selectGluQuantize(dev, req.format, req.activation, req.rows, req.padded, req.hidden, req.budget);
    }

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.z);
        try eval.requireElement(args.z, .bf16, error.ExpectedBf16);
        try eval.requireRank(args.z, 2);
        try eval.requirePositive(args.hidden, error.InvalidHidden);
        const rows = eval.axis(args.z, 0);
        const dev = eval.deviceOf(args.z);

        switch (args.format) {
            .mxfp8 => {
                const cw = eval.alignUp(args.hidden, 128);
                return .{
                    .h_out = eval.buffer(&.{ rows, cw }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
                    .h_scale_out = eval.mxfp8Scales2D(rows, cw, dev),
                    .workspace = null,
                };
            },
            .fp8_block128_e8m0 => {
                return .{
                    .h_out = eval.buffer(&.{ rows, args.hidden }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
                    .h_scale_out = eval.fp8SwizzledScales2D(rows, args.hidden, eval.elementLit(.e8m0), dev),
                    .workspace = null,
                };
            },
            .fp8_block128_f32 => {
                return .{
                    .h_out = eval.buffer(&.{ rows, args.hidden }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
                    .h_scale_out = eval.fp8SwizzledScales2D(rows, args.hidden, eval.elementLit(.f32), dev),
                    .workspace = null,
                };
            },
            .fp8_rowwise => {
                return .{
                    .h_out = eval.buffer(&.{ rows, args.hidden }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
                    .h_scale_out = eval.buffer(&.{ rows, eval.constant(1) }, eval.elementLit(.f32), dev, .trailing_singleton_or_1d),
                    .workspace = try eval.deviceWorkspace(
                        GluQuantizeWorkspace,
                        .{ .format = args.format, .activation = args.activation, .rows = rows, .hidden = args.hidden },
                        dev,
                    ),
                };
            },
        }
    }

    pub fn workCounts(p: Params) !host.WorkCounts {
        return .{
            .flop_count = try host.layout.checkedMulU64(4, try p.h_out.dl.checkedNumel()),
            .read_bytes = try p.z.dl.checkedNbytes(),
            .write_bytes = try host.layout.checkedAddU64(try p.h_out.dl.checkedNbytes(), try p.h_scale_out.dl.checkedNbytes()),
            .compute_unit = .none,
        };
    }

    pub const Exec = struct {
        choice: selection.GluQuantizePlan,
        half: u64,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        const z = p.z.dl;
        if (!z.isCuda()) return error.ExpectedCudaTensor;
        if (!z.isContiguous()) return error.ExpectedContiguous;
        if (!z.isBf16()) return error.ExpectedBf16;
        if (z.ndim != 2) return error.InvalidRank;
        const z_cols = z.dim(1);
        if (z_cols % 2 != 0) return error.InvalidZWidth;
        const half = z_cols / 2;
        const rows = z.dim(0);
        const padded = half;
        const format = p.format;
        const act = p.activation;
        const gate_first = p.gate_first;
        const clamp_limit = p.clamp_limit;
        const hidden_i64 = @backingInt(p.hidden);
        if (act == .geglu_tanh) try validateGegluParams(gate_first, clamp_limit);
        if (hidden_i64 <= 0) return error.InvalidHidden;
        const hidden: u64 = @intCast(hidden_i64);
        if (rows == 0) return null;
        if (z.data == null) return error.NullPointer;
        if (!dt.isAligned(z.addr(), configs.kernel_abi.pointerAlign(configs.activations.GluRowQuant, "z"))) return error.UnalignedInput;
        try validateGluOutputs(format, p.h_out, p.h_scale_out);

        const dev = env.dev;
        const ws_slice = env.workspace;
        const choice = try select(dev, .{ .format = format, .activation = act, .rows = rows, .padded = padded, .hidden = hidden, .budget = ws_slice.bytes });
        std.debug.assert(half * 2 == z_cols);
        std.debug.assert(choice.workspace_bytes <= ws_slice.bytes);
        return .{
            .choice = choice,
            .half = half,
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const choice = exec.choice;
        const z = p.z.dl;
        const half = exec.half;
        try submit(choice, ctx.workspace(), z, z.dim(0), half, 2 * half, half, p.format, p.activation, p.gate_first, p.clamp_limit, @backingInt(p.hidden), p.h_out, p.h_scale_out, ctx, false);
    }
    pub fn launchComposed(p: Params, ctx: host.Context) !void {
        const z = p.z.dl;
        if (!z.isCuda()) return error.ExpectedCudaTensor;
        if (!z.isContiguous()) return error.ExpectedContiguous;
        if (!z.isBf16()) return error.ExpectedBf16;
        if (z.ndim != 2) return error.InvalidRank;
        const z_cols = z.dim(1);
        if (z_cols % 2 != 0) return error.InvalidZWidth;
        const half = z_cols / 2;
        try compose(z, z.dim(0), half, 2 * half, half, p.format, p.activation, p.gate_first, p.clamp_limit, @backingInt(p.hidden), p.h_out, p.h_scale_out, p.workspace, ctx, true);
    }

    pub fn launchSplitComposed(p: SplitGluQuantizeParams, ctx: host.Context) !void {
        const z_gate = p.z_gate.dl;
        const z_up = p.z_up.dl;
        if (!z_gate.isCuda() or !z_up.isCuda()) return error.ExpectedCudaTensor;
        if (z_gate.device.device_id != z_up.device.device_id) return error.DeviceMismatch;
        if (!z_gate.isContiguous() or !z_up.isContiguous()) return error.ExpectedContiguous;
        if (!z_gate.isBf16() or !z_up.isBf16()) return error.ExpectedBf16;
        if (z_gate.ndim != 2 or z_up.ndim != 2) return error.InvalidRank;
        const rows = z_gate.dim(0);
        const half = z_gate.dim(1);
        if (z_up.dim(0) != rows or z_up.dim(1) != half) return error.ShapeMismatch;
        const hi_bytes = std.math.sub(u64, z_up.addr(), z_gate.addr()) catch return error.InvalidStride;
        if (hi_bytes % 16 != 0) return error.UnalignedInput;
        try compose(z_gate, rows, half, half, hi_bytes / 2, p.format, p.activation, true, p.clamp_limit, @backingInt(p.hidden), p.h_out, p.h_scale_out, p.workspace, ctx, true);
    }
    fn validateGluOutputs(format: selection.Fp8Format, h_out: host.MutTensor, h_scale_out: host.MutTensor) !void {
        const ka = configs.kernel_abi;
        if (h_out.dl.data == null or h_scale_out.dl.data == null) return error.NullPointer;
        if (!dt.isAligned(h_out.dl.addr(), ka.pointerAlign(configs.activations.GluRowQuant, "codes"))) return error.AlignmentRequired;
        if (format == .fp8_rowwise and !h_scale_out.dl.isContiguous()) return error.ExpectedContiguous;
        const sc_align: u64 = switch (format) {
            .mxfp8, .fp8_block128_e8m0 => ka.pointerAlign(configs.activations.GluBlock(u8), "scales"),
            .fp8_block128_f32 => ka.pointerAlign(configs.activations.GluBlock(f32), "scales"),
            .fp8_rowwise => ka.pointerAlign(configs.activations.GluRowQuant, "scales"),
        };
        if (!dt.isAligned(h_scale_out.dl.addr(), sc_align)) return error.AlignmentRequired;
    }
    fn compose(
        z: *const host.DLTensor,
        rows: u64,
        padded: u64,
        row_stride_elems: u64,
        hi_offset_elems: u64,
        format: selection.Fp8Format,
        act: selection.GluActivation,
        gate_first: bool,
        clamp_limit: f64,
        hidden_i64: i64,
        h_out: host.MutTensor,
        h_scale_out: host.MutTensor,
        ws_opt: ?host.MutTensor,
        ctx: host.Context,
        zero_pad: bool,
    ) !void {
        if (act == .geglu_tanh) try validateGegluParams(gate_first, clamp_limit);
        if (hidden_i64 <= 0) return error.InvalidHidden;
        const hidden: u64 = @intCast(hidden_i64);
        if (rows == 0) return;
        if (z.data == null) return error.NullPointer;
        if (!dt.isAligned(z.addr(), configs.kernel_abi.pointerAlign(configs.activations.GluRowQuant, "z"))) return error.UnalignedInput;
        try validateGluOutputs(format, h_out, h_scale_out);

        const dev = ctx.device();
        const ws_slice: host.WorkspaceSlice = if (ws_opt) |w| blk: {
            if (!w.dl.isCuda()) return error.ExpectedCudaTensor;
            if (w.dl.device.device_id != dev.device_id) return error.DeviceMismatch;
            if (!w.dl.isContiguous()) return error.ExpectedContiguous;
            const wb = try w.dl.checkedNbytes();
            if (wb == 0) break :blk .{};
            if (w.dl.data == null) return error.NullPointer;
            const wa = try w.dl.checkedAddr();
            if (!dt.isAligned(wa, 16)) return error.AlignmentRequired;
            break :blk .{ .ptr = wa, .bytes = wb };
        } else .{};
        const choice = try select(dev, .{ .format = format, .activation = act, .rows = rows, .padded = padded, .hidden = hidden, .budget = ws_slice.bytes });
        try submit(choice, ws_slice, z, rows, padded, row_stride_elems, hi_offset_elems, format, act, gate_first, clamp_limit, hidden_i64, h_out, h_scale_out, ctx, zero_pad);
    }
    fn submit(
        choice: selection.GluQuantizePlan,
        ws_slice: host.WorkspaceSlice,
        z: *const host.DLTensor,
        rows: u64,
        padded: u64,
        row_stride_elems: u64,
        hi_offset_elems: u64,
        format: selection.Fp8Format,
        _: selection.GluActivation,
        gate_first: bool,
        clamp_limit: f64,
        hidden_i64: i64,
        h_out: host.MutTensor,
        h_scale_out: host.MutTensor,
        ctx: host.Context,
        zero_pad: bool,
    ) !void {
        const hidden: u64 = @intCast(hidden_i64);
        const codes = h_out.dl.addr();
        const scales = h_scale_out.dl.addr();
        const m = try dt.toU32(rows);
        const half = try dt.toU32(padded);
        const n = try dt.toU32(hidden);
        const z_row_stride = try dt.toU32(row_stride_elems);
        const z_hi_offset = hi_offset_elems;
        std.debug.assert(row_stride_elems % 8 == 0);
        std.debug.assert(hi_offset_elems % 8 == 0);
        const gate: u32 = @intFromBool(gate_first);
        const limit = clampLimitF32(clamp_limit);

        switch (choice.kernel) {
            .block => |k| {
                const block = if (format == .mxfp8) selection.mxfp8_block else selection.block128_tile;
                const scale_width = try dt.toU32(dt.alignUp(hidden, selection.atom_blocks * block));
                try ctx.launch(k, choice.launch, .{
                    .z = z.addr(),
                    .codes = codes,
                    .scales = scales,
                    .rows = m,
                    .padded = half,
                    .hidden = n,
                    .zero_pad = @intFromBool(zero_pad),
                    .scale_width = scale_width,
                    .z_row_stride = z_row_stride,
                    .z_hi_offset = z_hi_offset,
                    .gate_first = gate,
                    .limit = limit,
                });
            },
            .row => |k| {
                const second = choice.second.?;
                if (ws_slice.bytes < choice.workspace_bytes or ws_slice.ptr == 0) {
                    return if (ws_slice.bytes == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
                }
                try ctx.launch(k, choice.launch, .{
                    .z = z.addr(),
                    .out = ws_slice.ptr,
                    .rows = m,
                    .padded = half,
                    .hidden = n,
                    .z_row_stride = z_row_stride,
                    .z_hi_offset = z_hi_offset,
                    .gate_first = gate,
                    .limit = limit,
                });
                try @import("quantize").launchRowwise(second, ws_slice.ptr, codes, scales, m, n, ctx);
            },
            .row_quant => |k| {
                try ctx.launch(k, choice.launch, .{
                    .z = z.addr(),
                    .codes = codes,
                    .scales = scales,
                    .padded = half,
                    .hidden = n,
                    .z_row_stride = z_row_stride,
                    .z_hi_offset = z_hi_offset,
                    .gate_first = gate,
                    .limit = limit,
                });
            },
        }
    }
};

pub const glu_bwd = struct {
    pub const Params = GluBwdParams;
    pub const layout_branches = .{
        .out_dz_fp8 = host.LayoutBranch.presence,
        .out_h = host.LayoutBranch.presence,
    };

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.dh);
        try eval.requireSameCudaDevice(args.dh, args.z);
        try eval.requireElement(args.dh, .bf16, error.ExpectedBf16);
        try eval.requireElement(args.z, .bf16, error.ExpectedBf16);
        try eval.requireRank(args.dh, 2);
        try eval.requireRank(args.z, 2);
        const rows = eval.axis(args.dh, 0);
        const hidden = eval.axis(args.dh, 1);
        const two_hidden = eval.mul(eval.constant(2), hidden);
        const dev = eval.deviceOf(args.dh);

        const want_dz_q = args.out_dz_fp8.presence == .requested or args.out_dz_scale.presence == .requested;
        return .{
            .dz = eval.buffer(&.{ rows, two_hidden }, eval.elementLit(.bf16), dev, .contiguous),
            .out_dz_fp8 = if (want_dz_q)
                eval.buffer(&.{ rows, two_hidden }, eval.elementLit(.fp8_e4m3), dev, .contiguous)
            else
                null,
            .out_dz_scale = if (want_dz_q)
                eval.mxfp8Scales2D(rows, two_hidden, dev)
            else
                null,
            .out_h = if (args.out_h.presence == .requested)
                eval.buffer(&.{ rows, hidden }, eval.elementLit(.bf16), dev, .contiguous)
            else
                null,
        };
    }

    pub fn workCounts(p: Params) !host.WorkCounts {
        const ca = host.layout.checkedAddU64;
        return .{
            .flop_count = try host.layout.checkedMulU64(8, try p.dh.dl.checkedNumel()),
            .read_bytes = try ca(try p.dh.dl.checkedNbytes(), try p.z.dl.checkedNbytes()),
            .write_bytes = try ca(
                try ca(try p.dz.dl.checkedNbytes(), try host.layout.checkedOptionalMutBytesDL(p.out_dz_fp8)),
                try ca(try host.layout.checkedOptionalMutBytesDL(p.out_dz_scale), try host.layout.checkedOptionalMutBytesDL(p.out_h)),
            ),
            .compute_unit = .none,
        };
    }

    pub const Exec = host.Launch(configs.activations.GluBackward);
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        const dh = p.dh.dl;
        const z = p.z.dl;
        if (!dh.isCuda() or !z.isCuda()) return error.ExpectedCudaTensor;
        if (!dh.isContiguous() or !z.isContiguous()) return error.ExpectedContiguous;
        if (!dh.isBf16() or !z.isBf16()) return error.ExpectedBf16;
        if (dh.ndim != 2 or z.ndim != 2) return error.InvalidRank;

        const act = p.activation;
        if (act == .geglu_tanh) try validateGegluParams(p.gate_first, p.clamp_limit);

        const rows = dh.dim(0);
        const hidden = dh.dim(1);
        if (rows == 0 or hidden == 0) return null;
        if (z.dim(0) != rows or z.dim(1) != 2 * hidden) return error.ShapeMismatch;
        if ((p.out_dz_fp8 == null) != (p.out_dz_scale == null)) return error.InvalidOptionalDzQuantize;
        const ka = configs.kernel_abi;
        const Abi = configs.activations.GluBackward;
        if (dh.data == null or z.data == null or p.dz.dl.data == null) return error.NullPointer;
        if (!dt.isAligned(dh.addr(), ka.pointerAlign(Abi, "dh"))) return error.UnalignedInput;
        if (!dt.isAligned(z.addr(), ka.pointerAlign(Abi, "z"))) return error.UnalignedInput;
        if (!dt.isAligned(p.dz.dl.addr(), ka.pointerAlign(Abi, "dz"))) return error.AlignmentRequired;
        if (p.out_dz_fp8) |t| {
            if (t.dl.data == null) return error.NullPointer;
            if (!dt.isAligned(t.dl.addr(), ka.pointerAlign(Abi, "dz_q"))) return error.AlignmentRequired;
        }
        if (p.out_dz_scale) |t| {
            if (t.dl.data == null) return error.NullPointer;
            if (!dt.isAligned(t.dl.addr(), ka.pointerAlign(Abi, "s_dz"))) return error.AlignmentRequired;
        }
        if (p.out_h) |t| {
            if (t.dl.data == null) return error.NullPointer;
            if (!dt.isAligned(t.dl.addr(), ka.pointerAlign(Abi, "h"))) return error.AlignmentRequired;
        }

        const dev = env.dev;
        const choice = try selection.selectGluBwd(dev, .bf16, act, rows, hidden);

        return .{ .slot = choice.kernel.bf16, .config = choice.launch, .args = .{
            .dh = dh.addr(),
            .z = z.addr(),
            .dz = p.dz.dl.addr(),
            .dz_q = if (p.out_dz_fp8) |t| t.dl.addr() else 0,
            .s_dz = if (p.out_dz_scale) |t| t.dl.addr() else 0,
            .h = if (p.out_h) |t| t.dl.addr() else 0,
            .rows = try dt.toU32(rows),
            .hidden = try dt.toU32(hidden),
            .gate_first = @intFromBool(p.gate_first),
            .limit = clampLimitF32(p.clamp_limit),
        } };
    }
    pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
        try exec.submit(ctx);
    }
};

pub const glu_quantize_mxfp8_bwd = struct {
    pub const Params = GluQuantizeMxfp8BwdParams;

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.dh);
        try eval.requireSameCudaDevice(args.dh, args.z);
        try eval.requireElement(args.dh, .bf16, error.ExpectedBf16);
        try eval.requireElement(args.z, .bf16, error.ExpectedBf16);
        try eval.requireRank(args.dh, 2);
        try eval.requireRank(args.z, 2);
        const rows = eval.axis(args.dh, 0);
        const hidden = eval.axis(args.dh, 1);
        const two_hidden = eval.mul(eval.constant(2), hidden);
        const padded_hidden = eval.alignUp(hidden, 128);
        const dev = eval.deviceOf(args.dh);

        return .{
            .dz_row = eval.buffer(&.{ rows, two_hidden }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
            .dz_row_scale = eval.mxfp8Scales2D(rows, two_hidden, dev),
            .dz_col = eval.buffer(&.{ rows, two_hidden }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
            .dz_col_scale = eval.mxfp8Scales2D(rows, two_hidden, dev),
            .h_col = eval.buffer(&.{ rows, padded_hidden }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
            .h_col_scale = eval.mxfp8Scales2D(rows, padded_hidden, dev),
        };
    }

    pub fn workCounts(p: Params) !host.WorkCounts {
        const ca = host.layout.checkedAddU64;
        return .{
            .flop_count = try host.layout.checkedMulU64(8, try p.dh.dl.checkedNumel()),
            .read_bytes = try ca(try p.dh.dl.checkedNbytes(), try p.z.dl.checkedNbytes()),
            .write_bytes = try ca(
                try ca(try p.dz_row.dl.checkedNbytes(), try p.dz_row_scale.dl.checkedNbytes()),
                try ca(
                    try ca(try p.dz_col.dl.checkedNbytes(), try p.dz_col_scale.dl.checkedNbytes()),
                    try ca(try p.h_col.dl.checkedNbytes(), try p.h_col_scale.dl.checkedNbytes()),
                ),
            ),
            .compute_unit = .none,
        };
    }

    pub const Exec = host.Launch(configs.activations.GluOperands);
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        const dh = p.dh.dl;
        const z = p.z.dl;
        if (!dh.isCuda() or !z.isCuda()) return error.ExpectedCudaTensor;
        if (!dh.isContiguous() or !z.isContiguous()) return error.ExpectedContiguous;
        if (!dh.isBf16() or !z.isBf16()) return error.ExpectedBf16;
        if (dh.ndim != 2 or z.ndim != 2) return error.InvalidRank;

        const act = p.activation;
        if (act == .geglu_tanh) try validateGegluParams(p.gate_first, p.clamp_limit);

        const rows = dh.dim(0);
        const hidden = dh.dim(1);
        if (rows == 0 or hidden == 0) return null;
        if (z.dim(0) != rows or z.dim(1) != 2 * hidden) return error.ShapeMismatch;
        const ka = configs.kernel_abi;
        const Abi = configs.activations.GluOperands;
        if (dh.data == null or z.data == null or p.dz_row.dl.data == null or p.dz_row_scale.dl.data == null or
            p.dz_col.dl.data == null or p.dz_col_scale.dl.data == null or p.h_col.dl.data == null or p.h_col_scale.dl.data == null)
        {
            return error.NullPointer;
        }
        if (!dt.isAligned(dh.addr(), ka.pointerAlign(Abi, "dh"))) return error.UnalignedInput;
        if (!dt.isAligned(z.addr(), ka.pointerAlign(Abi, "z"))) return error.UnalignedInput;
        if (!dt.isAligned(p.dz_row.dl.addr(), ka.pointerAlign(Abi, "dz_rw"))) return error.AlignmentRequired;
        if (!dt.isAligned(p.dz_row_scale.dl.addr(), ka.pointerAlign(Abi, "s_dz_rw"))) return error.AlignmentRequired;
        if (!dt.isAligned(p.dz_col.dl.addr(), ka.pointerAlign(Abi, "dz_cw"))) return error.AlignmentRequired;
        if (!dt.isAligned(p.h_col.dl.addr(), ka.pointerAlign(Abi, "h_cw"))) return error.AlignmentRequired;

        const dev = env.dev;
        const choice = try selection.selectGluBwd(dev, .mxfp8_operands, act, rows, hidden);

        return .{ .slot = choice.kernel.operands, .config = choice.launch, .args = .{
            .dh = dh.addr(),
            .z = z.addr(),
            .dz_rw = p.dz_row.dl.addr(),
            .s_dz_rw = p.dz_row_scale.dl.addr(),
            .dz_cw = p.dz_col.dl.addr(),
            .s_dz_cw = p.dz_col_scale.dl.addr(),
            .h_cw = p.h_col.dl.addr(),
            .s_h_cw = p.h_col_scale.dl.addr(),
            .rows = try dt.toU32(rows),
            .hidden = try dt.toU32(hidden),
            .padded = try dt.toU32(dt.alignUp(hidden, selection.atom_rows)),
            .gate_first = @intFromBool(p.gate_first),
            .limit = clampLimitF32(p.clamp_limit),
        } };
    }
    pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
        try exec.submit(ctx);
    }
};

test "GLU selectors enforce architecture support across SM80-SM121" {
    for ([_]u32{ 80, 86 }) |arch| {
        const dev = host.DeviceInfo.synthetic(arch, 108);
        try std.testing.expectError(error.UnsupportedArch, selection.selectGluQuantize(dev, .mxfp8, .swiglu, 128, 1024, 1024, std.math.maxInt(u64)));
        try std.testing.expectError(error.UnsupportedArch, selection.selectGluBwd(dev, .mxfp8_operands, .swiglu, 128, 1024));
    }
    for ([_]u32{ 89, 90, 100, 103, 120, 121 }) |arch| {
        const dev = host.DeviceInfo.synthetic(arch, 132);
        const p1 = try selection.selectGluQuantize(dev, .fp8_rowwise, .swiglu, 128, 2048, 2048, std.math.maxInt(u64));
        try std.testing.expectEqual(arch >= 90, p1.launch.pdl);
        const p2 = try selection.selectGluQuantize(dev, .fp8_rowwise, .geglu_tanh, 128, 8192, 8192, std.math.maxInt(u64));
        try std.testing.expectEqual(arch >= 90, p2.launch.pdl);
        if (p2.second) |s| try std.testing.expectEqual(arch >= 90, s.launch.pdl);
        const pb = try selection.selectGluBwd(dev, .mxfp8_operands, .swiglu, 128, 2048);
        try std.testing.expectEqual(arch >= 90, pb.launch.pdl);
    }
}

test "glu_quantize.plan validates z width parity and padded hidden bounds" {
    var z_shape = [_]i64{ 130, 2048 };
    var z_odd_shape = [_]i64{ 130, 2047 };
    var h_shape = [_]i64{ 130, 1024 };
    var s_shape = [_]i64{ 2, 8, 32, 16 };
    const mk = struct {
        fn dl(addr: u64, et: host.ElementType, sh: []i64) host.DLTensor {
            return .{
                .data = @ptrFromInt(addr),
                .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
                .ndim = @intCast(sh.len),
                .dtype = et.toDL(),
                .shape = sh.ptr,
                .strides = null,
                .byte_offset = 0,
            };
        }
    }.dl;
    const z_dl = mk(0x10000, .bf16, &z_shape);
    const z_odd_dl = mk(0x10000, .bf16, &z_odd_shape);
    const h_dl = mk(0x20000, .fp8_e4m3, &h_shape);
    const s_dl = mk(0x30000, .e8m0, &s_shape);
    const env: host.PlanEnv = .{ .dev = host.DeviceInfo.synthetic(89, 128) };
    const base: GluQuantizeParams = .{
        .z = .{ .dl = &z_dl },
        .format = .mxfp8,
        .activation = .swiglu,
        .gate_first = true,
        .clamp_limit = std.math.inf(f64),
        .hidden = @fromBackingInt(1024),
        .h_out = .{ .dl = &h_dl },
        .h_scale_out = .{ .dl = &s_dl },
        .workspace = null,
    };
    try std.testing.expect((try glu_quantize.plan(env, base)) != null);

    var padded = base;
    padded.hidden = @fromBackingInt(896);
    try std.testing.expect((try glu_quantize.plan(env, padded)) != null);

    var odd_z = base;
    odd_z.z = .{ .dl = &z_odd_dl };
    try std.testing.expectError(error.InvalidZWidth, glu_quantize.plan(env, odd_z));

    var zero_hidden = base;
    zero_hidden.hidden = @fromBackingInt(0);
    try std.testing.expectError(error.InvalidHidden, glu_quantize.plan(env, zero_hidden));

    var over_hidden = base;
    over_hidden.hidden = @fromBackingInt(1056);
    try std.testing.expectError(error.HiddenExceedsPadded, glu_quantize.plan(env, over_hidden));
}
