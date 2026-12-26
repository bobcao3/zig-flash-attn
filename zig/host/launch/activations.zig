//! Host launchers for `glu_quantize`, `glu_bwd`, and `glu_quantize_mxfp8_bwd`.

const std = @import("std");
const bind = @import("../abi/bind.zig");
const driver = @import("../cuda/driver.zig");
const device = @import("../cuda/device.zig");
const registry = @import("../cuda/registry.zig");
const types = @import("../select/types.zig");
const select = @import("../select/activations.zig");

pub const GluQuantizeParams = struct {
    z: bind.Tensor,
    format: select.GluFormat,
    activation: select.GluAct,
    gate_first: bool,
    clamp_limit: f64,
    hidden: i64,
    h_out: bind.MutTensor,
    h_scale_out: bind.MutTensor,
    workspace: ?bind.MutTensor,
};

pub const GluQuantizeMxfp8BwdParams = struct {
    dh: bind.Tensor,
    z: bind.Tensor,
    activation: select.GluAct,
    gate_first: bool,
    clamp_limit: f64,
    dz_row: bind.MutTensor,
    dz_row_scale: bind.MutTensor,
    dz_col: bind.MutTensor,
    dz_col_scale: bind.MutTensor,
    h_col: bind.MutTensor,
    h_col_scale: bind.MutTensor,
};

pub const GluBwdParams = struct {
    dh: bind.Tensor,
    z: bind.Tensor,
    activation: select.GluAct,
    gate_first: bool,
    clamp_limit: f64,
    dz: bind.MutTensor,
    out_dz_fp8: ?bind.MutTensor,
    out_dz_scale: ?bind.MutTensor,
    out_h: ?bind.MutTensor,
};

fn toU32(v: u64) !u32 {
    if (v > std.math.maxInt(u32)) return error.DimensionOverflow;
    return @intCast(v);
}

fn isAligned(addr: u64, alignment: u64) bool {
    return addr % alignment == 0;
}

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
    pub fn exactBytes(_: bind.DeviceInfo, w: anytype) !u64 {
        return select.gluQuantizeWorkspaceBytes(w.format, w.activation, w.rows, w.hidden);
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
    pub const extent_scalar_fields: []const []const u8 = &.{"hidden"};
    pub const layout_branches = .{
        .format = bind.LayoutBranch.enum_values,
    };

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OpOutputLayoutArgs(@TypeOf(eval.*), @This()),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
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

    pub fn workCounts(p: Params) bind.WorkCounts {
        return .{
            .flop_count = 4 * p.h_out.dl.numel(),
            .read_bytes = p.z.dl.nbytes(),
            .write_bytes = p.h_out.dl.nbytes() + p.h_scale_out.dl.nbytes(),
            .compute_unit = .none,
        };
    }

    pub fn launch(p: Params, stream: bind.CUstream) !void {
        const z = p.z.dl;
        if (!z.isCuda()) return error.ExpectedCudaTensor;
        if (!z.isContiguous()) return error.ExpectedContiguous;
        if (!z.isBf16()) return error.ExpectedBf16;
        if (z.ndim != 2) return error.InvalidRank;

        const format = p.format;
        const act = p.activation;
        if (act == .geglu_tanh) try validateGegluParams(p.gate_first, p.clamp_limit);

        const rows = z.dim(0);
        const z_cols = z.dim(1);
        if (z_cols % 2 != 0) return error.InvalidZWidth;
        const padded = z_cols / 2;
        if (p.hidden <= 0) return error.InvalidHidden;
        const hidden: u64 = @intCast(p.hidden);
        if (hidden > padded) return error.HiddenExceedsPadded;
        if (rows == 0) return;

        if (padded % select.glu_chunk_values != 0) return error.InvalidPaddedAlignment;
        if (hidden % select.glu_chunk_values != 0) return error.InvalidHiddenAlignment;
        if ((format == .fp8_block128_e8m0 or format == .fp8_block128_f32) and hidden % select.block128_tile != 0) {
            return error.InvalidHiddenAlignment;
        }
        if (!isAligned(z.addr(), 16)) return error.UnalignedInput;

        const dev = try device.getInfo(z.device.device_id);
        const plan = try select.selectGluQuantize(dev, format, act, rows, padded, hidden);

        var z_addr: u64 = z.addr();
        var h_codes_addr: u64 = p.h_out.dl.addr();
        var h_scales_addr: u64 = p.h_scale_out.dl.addr();
        var rows_u: u32 = try toU32(rows);
        var padded_u: u32 = try toU32(padded);
        var hidden_u: u32 = try toU32(hidden);
        var gate_first_u: u32 = @intFromBool(p.gate_first);
        var limit_f: f32 = clampLimitF32(p.clamp_limit);

        switch (format) {
            .mxfp8, .fp8_block128_e8m0, .fp8_block128_f32 => {
                const code_width: u64 = if (format == .mxfp8) types.alignUp(hidden, select.atom_rows) else hidden;
                const scale_width: u64 = if (format == .mxfp8)
                    types.alignUp(hidden, select.atom_blocks * select.mxfp8_block)
                else
                    types.alignUp(hidden, select.atom_blocks * select.block128_tile);
                var code_width_u: u32 = try toU32(code_width);
                var scale_width_u: u32 = try toU32(scale_width);
                const func = try registry.getOpsFunction(z.device.device_id, plan.kernel_id);
                var args = [_]?*anyopaque{
                    &z_addr,   &h_codes_addr, &h_scales_addr, &rows_u,       &padded_u,
                    &hidden_u, &code_width_u, &scale_width_u, &gate_first_u, &limit_f,
                };
                try driver.launch(func, plan.launch, &args, stream);
            },
            .fp8_rowwise => {
                if (plan.second_kernel_id == null) {
                    const func = try registry.getOpsFunction(z.device.device_id, plan.kernel_id);
                    var args = [_]?*anyopaque{
                        &z_addr, &h_codes_addr, &h_scales_addr, &padded_u, &hidden_u, &gate_first_u, &limit_f,
                    };
                    try driver.launch(func, plan.launch, &args, stream);
                } else {
                    const ws = (p.workspace orelse return error.MissingWorkspace).dl;
                    if (ws.nbytes() < plan.workspace_bytes) return error.WorkspaceTooSmall;
                    var ws_addr: u64 = ws.addr();

                    const glu_func = try registry.getOpsFunction(z.device.device_id, plan.kernel_id);
                    var glu_args = [_]?*anyopaque{
                        &z_addr, &ws_addr, &rows_u, &padded_u, &hidden_u, &gate_first_u, &limit_f,
                    };
                    try driver.launch(glu_func, plan.launch, &glu_args, stream);

                    const row_func = try registry.getOpsFunction(z.device.device_id, plan.second_kernel_id.?);
                    if (plan.second_held) {
                        var row_args = [_]?*anyopaque{ &ws_addr, &h_codes_addr, &h_scales_addr, &hidden_u };
                        try driver.launch(row_func, plan.second_launch.?, &row_args, stream);
                    } else {
                        var row_args = [_]?*anyopaque{ &ws_addr, &h_codes_addr, &h_scales_addr, &rows_u, &hidden_u };
                        try driver.launch(row_func, plan.second_launch.?, &row_args, stream);
                    }
                }
            },
        }
    }
};

pub const glu_bwd = struct {
    pub const Params = GluBwdParams;
    pub const layout_branches = .{
        .out_dz_fp8 = bind.LayoutBranch.presence,
        .out_h = bind.LayoutBranch.presence,
    };

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OpOutputLayoutArgs(@TypeOf(eval.*), @This()),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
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

    pub fn workCounts(p: Params) bind.WorkCounts {
        return .{
            .flop_count = 8 * p.dh.dl.numel(),
            .read_bytes = p.dh.dl.nbytes() + p.z.dl.nbytes(),
            .write_bytes = p.dz.dl.nbytes() +
                bind.optionalMutBytesDL(p.out_dz_fp8) +
                bind.optionalMutBytesDL(p.out_dz_scale) +
                bind.optionalMutBytesDL(p.out_h),
            .compute_unit = .none,
        };
    }

    pub fn launch(p: Params, stream: bind.CUstream) !void {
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
        if (rows == 0 or hidden == 0) return;
        if (z.dim(0) != rows or z.dim(1) != 2 * hidden) return error.ShapeMismatch;
        if (hidden % 64 != 0) return error.InvalidHiddenAlignment;
        if ((p.out_dz_fp8 == null) != (p.out_dz_scale == null)) return error.InvalidOptionalDzQuantize;

        const dev = try device.getInfo(dh.device.device_id);
        const plan = try select.selectGluBwd(dev, .bf16, act, rows, hidden);
        const func = try registry.getOpsFunction(dh.device.device_id, plan.kernel_id);

        var dh_addr: u64 = dh.addr();
        var z_addr: u64 = z.addr();
        var dz_addr: u64 = p.dz.dl.addr();
        var dz_q_addr: u64 = if (p.out_dz_fp8) |t| t.dl.addr() else 0;
        var s_dz_addr: u64 = if (p.out_dz_scale) |t| t.dl.addr() else 0;
        var h_addr: u64 = if (p.out_h) |t| t.dl.addr() else 0;
        var rows_u: u32 = try toU32(rows);
        var hidden_u: u32 = try toU32(hidden);
        var gate_first_u: u32 = @intFromBool(p.gate_first);
        var limit_f: f32 = clampLimitF32(p.clamp_limit);

        var args = [_]?*anyopaque{
            &dh_addr, &z_addr,   &dz_addr,      &dz_q_addr, &s_dz_addr, &h_addr,
            &rows_u,  &hidden_u, &gate_first_u, &limit_f,
        };
        try driver.launch(func, plan.launch, &args, stream);
    }
};

pub const glu_quantize_mxfp8_bwd = struct {
    pub const Params = GluQuantizeMxfp8BwdParams;

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OpOutputLayoutArgs(@TypeOf(eval.*), @This()),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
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

    pub fn workCounts(p: Params) bind.WorkCounts {
        return .{
            .flop_count = 8 * p.dh.dl.numel(),
            .read_bytes = p.dh.dl.nbytes() + p.z.dl.nbytes(),
            .write_bytes = p.dz_row.dl.nbytes() + p.dz_row_scale.dl.nbytes() +
                p.dz_col.dl.nbytes() + p.dz_col_scale.dl.nbytes() +
                p.h_col.dl.nbytes() + p.h_col_scale.dl.nbytes(),
            .compute_unit = .none,
        };
    }

    pub fn launch(p: Params, stream: bind.CUstream) !void {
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
        if (rows == 0 or hidden == 0) return;
        if (z.dim(0) != rows or z.dim(1) != 2 * hidden) return error.ShapeMismatch;
        if (hidden % 64 != 0) return error.InvalidHiddenAlignment;

        const dev = try device.getInfo(dh.device.device_id);
        const plan = try select.selectGluBwd(dev, .mxfp8_operands, act, rows, hidden);
        const func = try registry.getOpsFunction(dh.device.device_id, plan.kernel_id);

        var dh_addr: u64 = dh.addr();
        var z_addr: u64 = z.addr();
        var dz_rw_addr: u64 = p.dz_row.dl.addr();
        var s_dz_rw_addr: u64 = p.dz_row_scale.dl.addr();
        var dz_cw_addr: u64 = p.dz_col.dl.addr();
        var s_dz_cw_addr: u64 = p.dz_col_scale.dl.addr();
        var h_cw_addr: u64 = p.h_col.dl.addr();
        var s_h_cw_addr: u64 = p.h_col_scale.dl.addr();
        var rows_u: u32 = try toU32(rows);
        var hidden_u: u32 = try toU32(hidden);
        var padded_u: u32 = try toU32(types.alignUp(hidden, select.atom_rows));
        var gate_first_u: u32 = @intFromBool(p.gate_first);
        var limit_f: f32 = clampLimitF32(p.clamp_limit);

        var args = [_]?*anyopaque{
            &dh_addr,   &z_addr,      &dz_rw_addr, &s_dz_rw_addr, &dz_cw_addr, &s_dz_cw_addr,
            &h_cw_addr, &s_h_cw_addr, &rows_u,     &hidden_u,     &padded_u,   &gate_first_u,
            &limit_f,
        };
        try driver.launch(func, plan.launch, &args, stream);
    }
};

pub const launchGluQuantize = glu_quantize.launch;
pub const launchGluBwd = glu_bwd.launch;
pub const launchGluQuantizeMxfp8Bwd = glu_quantize_mxfp8_bwd.launch;
