//! Host launchers for `quantize_fp8`, `quantize_mxfp8`, `glu_quantize`, `glu_bwd`,
//! `glu_quantize_mxfp8_bwd`, and `qk_rms_norm_rope` (46 GPU kernels across 5 SM89 modules).

const std = @import("std");
const bind = @import("../abi/bind.zig");
const driver = @import("../cuda/driver.zig");
const device = @import("../cuda/device.zig");
const registry = @import("../cuda/registry.zig");
const types = @import("../select/types.zig");
const select = @import("../select/quant.zig");

pub const QuantizeFp8Params = struct {
    x: bind.Tensor,
    granularity: select.Fp8Granularity,
    scale_layout: select.ScaleLayout,
    static_scale: ?bind.Tensor,
    q_out: bind.MutTensor,
    scale_out: ?bind.MutTensor,
    amax_scratch: ?bind.MutTensor,
};

pub const QuantizeMxfp8Params = struct {
    x: bind.Tensor,
    axis_mode: select.Mxfp8Axis,
    q_out: bind.MutTensor,
    scale_out: bind.MutTensor,
    col_q_out: ?bind.MutTensor,
    col_scale_out: ?bind.MutTensor,
};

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

pub const QkRmsNormRopeParams = struct {
    z: bind.Tensor,
    qk_scales: bind.Tensor,
    rope: bind.Tensor,
    eps: f64,
    head_dim: i64,
    q_out: bind.MutTensor,
    kv_out: bind.MutTensor,
};

fn parseElem(dl: *const bind.DLTensor) !select.Element {
    if (dl.isBf16()) return .bf16;
    if (dl.isF32()) return .f32;
    return error.UnsupportedDtype;
}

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

pub const qk_rms_norm_rope = struct {
    pub const Params = QkRmsNormRopeParams;

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OpOutputLayoutArgs(@TypeOf(eval.*), @This()),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.z);
        try eval.requireSameCudaDevice(args.z, args.qk_scales);
        try eval.requireSameCudaDevice(args.z, args.rope);
        try eval.requireElement(args.z, .bf16, error.ExpectedBf16);
        try eval.requireElementIn(args.qk_scales, &.{ .bf16, .f32 });
        try eval.requireElement(args.rope, .f32, error.ExpectedRopeF32);
        try eval.requireMinRank(args.z, 2);

        const attn_dim = eval.divExact(eval.lastAxis(args.z), eval.constant(3));
        const q_out = try eval.leadingAxesWithLast(args.z, attn_dim, eval.elementLit(.bf16), .contiguous);
        const kv_out = try eval.leadingAxesWithLast(args.z, eval.mul(eval.constant(2), attn_dim), eval.elementLit(.bf16), .contiguous);
        return .{
            .q_out = q_out,
            .kv_out = kv_out,
        };
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        return .{
            .flop_count = 6 * p.q_out.dl.numel(),
            .read_bytes = p.z.dl.nbytes() + p.qk_scales.dl.nbytes() + p.rope.dl.nbytes(),
            .write_bytes = p.q_out.dl.nbytes() + p.kv_out.dl.nbytes(),
            .compute_unit = .none,
        };
    }

    pub fn launch(p: Params, stream: bind.CUstream) !void {
        const z = p.z.dl;
        const qk_scales = p.qk_scales.dl;
        const rope = p.rope.dl;
        if (!z.isCuda() or !qk_scales.isCuda() or !rope.isCuda()) return error.ExpectedCudaTensor;
        if (!z.isContiguous() or !qk_scales.isContiguous() or !rope.isContiguous()) return error.ExpectedContiguous;
        if (!z.isBf16()) return error.ExpectedBf16;
        if (!rope.isF32()) return error.ExpectedRopeF32;
        if (z.ndim < 2) return error.InvalidRank;

        const z_cols = z.dim(@intCast(z.ndim - 1));
        if (z_cols % 3 != 0) return error.InvalidZWidth;
        const attn_dim = z_cols / 3;
        var rows: u64 = 1;
        for (0..@intCast(z.ndim - 1)) |i| rows *= z.dim(i);
        if (rows == 0 or attn_dim == 0) return;

        if (p.head_dim != 64 and p.head_dim != 128 and p.head_dim != 256) return error.UnsupportedHeadDim;
        const head_dim_u: u64 = @intCast(p.head_dim);
        if (attn_dim % 256 != 0) return error.InvalidAttnDimAlignment;
        if (attn_dim % head_dim_u != 0) return error.InvalidAttnDimAlignment;
        const n_heads = attn_dim / head_dim_u;
        if (n_heads < 1 or n_heads > 64) return error.InvalidHeadCount;
        if (qk_scales.numel() != n_heads) return error.InvalidScaleCount;

        const scales_bf16: u32 = if (qk_scales.isBf16())
            1
        else if (qk_scales.isF32())
            0
        else
            return error.UnsupportedScaleDtype;

        const rope_numel = rope.numel();
        if (rope_numel == 0 or rope_numel % rows != 0) return error.InvalidRopeShape;
        const rope_width = rope_numel / rows;
        if (rope_width == 0 or rope_width > head_dim_u or rope_width % 2 != 0) return error.InvalidRopeWidth;

        const dev = try device.getInfo(z.device.device_id);
        const plan = try select.selectQkRmsNormRope(dev, p.head_dim, rows, attn_dim);
        const func = try registry.getOpsFunction(z.device.device_id, plan.kernel_id);

        var z_addr: u64 = z.addr();
        var q_addr: u64 = p.q_out.dl.addr();
        var kv_addr: u64 = p.kv_out.dl.addr();
        var qk_scales_addr: u64 = qk_scales.addr();
        var scales_bf16_u: u32 = scales_bf16;
        var rope_addr: u64 = rope.addr();
        var rows_u: u32 = try toU32(rows);
        var attn_dim_u: u32 = try toU32(attn_dim);
        var rope_width_u: u32 = try toU32(rope_width);
        var eps_f: f32 = @floatCast(p.eps);

        var args = [_]?*anyopaque{
            &z_addr,    &q_addr, &kv_addr,    &qk_scales_addr, &scales_bf16_u,
            &rope_addr, &rows_u, &attn_dim_u, &rope_width_u,   &eps_f,
        };
        try driver.launch(func, plan.launch, &args, stream);
    }
};

pub const quantize_fp8 = struct {
    pub const Params = QuantizeFp8Params;
    pub const layout_branches = .{
        .granularity = bind.LayoutBranch.enum_values,
        .scale_layout = bind.LayoutBranch.enum_values,
        .static_scale = bind.LayoutBranch.presence,
        .scale_out = bind.LayoutBranch{ .element_types = &.{ .f32, .e8m0 } },
    };

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OpOutputLayoutArgs(@TypeOf(eval.*), @This()),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.x);
        try eval.requireElementIn(args.x, &.{ .bf16, .f32 });
        const dev = eval.deviceOf(args.x);

        switch (args.granularity) {
            .tensorwise => {
                try eval.requireRank(args.x, 2);
                const q_out = eval.matchingShape(args.x, eval.elementLit(.fp8_e4m3), .contiguous);
                if (args.static_scale == null) {
                    return .{
                        .q_out = q_out,
                        .scale_out = eval.buffer(&.{eval.constant(1)}, eval.elementLit(.f32), dev, .contiguous),
                        .amax_scratch = eval.buffer(&.{eval.constant(1)}, eval.elementLit(.i32), dev, .contiguous),
                    };
                }
                return .{
                    .q_out = q_out,
                    .scale_out = null,
                    .amax_scratch = null,
                };
            },
            .rowwise => {
                try eval.requireMinRank(args.x, 2);
                const q_out = eval.matchingShape(args.x, eval.elementLit(.fp8_e4m3), .contiguous);
                const scale_out = try eval.leadingAxesWithLast(args.x, eval.constant(1), eval.elementLit(.f32), .trailing_singleton_or_1d);
                return .{
                    .q_out = q_out,
                    .scale_out = scale_out,
                    .amax_scratch = null,
                };
            },
            .block128 => {
                try eval.requireRank(args.x, 2);
                try eval.requireCallerElementOpt(args.scale_out, &.{ .f32, .e8m0 });
                const rows = eval.axis(args.x, 0);
                const width = eval.axis(args.x, 1);
                const sdtype = eval.callerElementOr(args.scale_out, eval.elementLit(.f32));
                const q_out = eval.matchingShape(args.x, eval.elementLit(.fp8_e4m3), .contiguous);
                const scale_out = switch (args.scale_layout) {
                    .linear => eval.columnMajor2D(rows, eval.divExact(width, eval.constant(128)), sdtype, dev),
                    .swizzled_128x4 => eval.fp8SwizzledScales2D(rows, width, sdtype, dev),
                };
                return .{
                    .q_out = q_out,
                    .scale_out = scale_out,
                    .amax_scratch = null,
                };
            },
            .tile128 => {
                try eval.requireRank(args.x, 2);
                try eval.requireCallerElementOpt(args.scale_out, &.{ .f32, .e8m0 });
                const rows = eval.axis(args.x, 0);
                const width = eval.axis(args.x, 1);
                const sdtype = eval.callerElementOr(args.scale_out, eval.elementLit(.f32));
                const q_out = eval.matchingShape(args.x, eval.elementLit(.fp8_e4m3), .contiguous);
                const scale_out = switch (args.scale_layout) {
                    .linear => eval.buffer(
                        &.{ eval.ceilDiv(rows, eval.constant(128)), eval.divExact(width, eval.constant(128)) },
                        sdtype,
                        dev,
                        .contiguous,
                    ),
                    .swizzled_128x4 => eval.buffer(
                        &.{ eval.divExact(rows, eval.constant(128)), eval.mul(eval.constant(4), eval.ceilDiv(width, eval.constant(512))) },
                        sdtype,
                        dev,
                        .contiguous,
                    ),
                };
                return .{
                    .q_out = q_out,
                    .scale_out = scale_out,
                    .amax_scratch = null,
                };
            },
        }
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        return .{
            .flop_count = 0,
            .read_bytes = p.x.dl.nbytes() + bind.optionalBytesDL(p.static_scale),
            .write_bytes = p.q_out.dl.nbytes() + bind.optionalMutBytesDL(p.scale_out) + bind.optionalMutBytesDL(p.amax_scratch),
            .compute_unit = .none,
        };
    }

    pub fn launch(p: Params, stream: bind.CUstream) !void {
        const x = p.x.dl;
        if (!x.isCuda()) return error.ExpectedCudaTensor;
        const elem = try parseElem(x);
        const granularity = p.granularity;
        const scale_layout = p.scale_layout;
        const ndim: usize = @intCast(x.ndim);

        var rows: u64 = 0;
        var width: u64 = 0;
        switch (granularity) {
            .rowwise => {
                if (!x.isContiguous()) return error.ExpectedContiguous;
                if (ndim < 2 or ndim > 8) return error.InvalidRank;
                rows = 1;
                for (0..ndim - 1) |i| rows *= x.dim(i);
                width = x.dim(ndim - 1);
                if (rows == 0 or width == 0) return;
                if (width % select.swizzled_chunk_values != 0) return error.InvalidWidthAlignment;
                if (!isAligned(x.addr(), 16)) return error.UnalignedInput;
                if (x.numel() > std.math.maxInt(u32)) return error.TensorTooLarge;
            },
            .tensorwise, .block128, .tile128 => {
                if (ndim != 2) return error.InvalidRank;
                rows = x.dim(0);
                width = x.dim(1);
                if (rows == 0 or width == 0) return;
                if (!isAligned(x.addr(), 16)) return error.UnalignedInput;
                if (granularity != .tensorwise and width % select.b128_tile != 0) return error.InvalidWidthAlignment;
                if (granularity == .tile128 and scale_layout == .swizzled_128x4 and rows % select.b128_tile != 0) {
                    return error.InvalidShapeAlignment;
                }
                if (scale_layout == .swizzled_128x4 and granularity != .tensorwise) {
                    if (!x.isContiguous()) return error.ExpectedContiguous;
                    if (x.numel() > std.math.maxInt(u32)) return error.TensorTooLarge;
                } else {
                    if (width % 8 != 0) return error.InvalidWidthAlignment;
                    if (x.stride(1) != 1) return error.ExpectedRowMajor;
                    if ((x.stride(0) * x.elemBytes()) % 16 != 0) return error.UnalignedRowStride;
                    if (rows * (width / 8) > std.math.maxInt(u32)) return error.TensorTooLarge;
                }
            },
        }

        const dynamic_tw = granularity == .tensorwise and p.static_scale == null;
        const e8m0 = if (granularity == .tensorwise or granularity == .rowwise)
            false
        else
            (p.scale_out orelse return error.MissingScalesOut).dl.isE8m0();

        const dev = try device.getInfo(x.device.device_id);
        const plan = try select.selectQuantizeFp8(dev, granularity, scale_layout, elem, e8m0, dynamic_tw, rows, width);

        var input_addr: u64 = x.addr();
        var codes_addr: u64 = p.q_out.dl.addr();
        var rows_u: u32 = try toU32(rows);
        var width_u: u32 = try toU32(width);

        switch (granularity) {
            .rowwise => {
                const sc = (p.scale_out orelse return error.MissingScalesOut).dl;
                const func = try registry.getOpsFunction(x.device.device_id, plan.kernel_id);
                var scales_addr: u64 = sc.addr();
                if (plan.held) {
                    var args = [_]?*anyopaque{ &input_addr, &codes_addr, &scales_addr, &width_u };
                    try driver.launch(func, plan.launch, &args, stream);
                } else {
                    var args = [_]?*anyopaque{ &input_addr, &codes_addr, &scales_addr, &rows_u, &width_u };
                    try driver.launch(func, plan.launch, &args, stream);
                }
            },
            .tensorwise => {
                var input_stride_u: u32 = try toU32(x.stride(0));
                var scale_addr: u64 = 0;
                var amax_addr: u64 = 0;
                if (dynamic_tw) {
                    const sc = (p.scale_out orelse return error.MissingScalesOut).dl;
                    const amax = (p.amax_scratch orelse return error.MissingAmaxScratch).dl;
                    scale_addr = sc.addr();
                    amax_addr = amax.addr();
                    try driver.memsetD32Async(amax_addr, 0, 1, stream);

                    const amax_func = try registry.getOpsFunction(x.device.device_id, plan.amax_kernel_id.?);
                    var amax_args = [_]?*anyopaque{ &input_addr, &input_stride_u, &rows_u, &width_u, &amax_addr };
                    try driver.launch(amax_func, plan.amax_launch.?, &amax_args, stream);
                } else {
                    scale_addr = p.static_scale.?.dl.addr();
                }
                const q_func = try registry.getOpsFunction(x.device.device_id, plan.kernel_id);
                var q_args = [_]?*anyopaque{
                    &input_addr, &input_stride_u, &codes_addr, &rows_u, &width_u, &scale_addr, &amax_addr,
                };
                try driver.launch(q_func, plan.launch, &q_args, stream);
            },
            .block128 => {
                const sc = (p.scale_out orelse return error.MissingScalesOut).dl;
                const func = try registry.getOpsFunction(x.device.device_id, plan.kernel_id);
                var scales_addr: u64 = sc.addr();
                if (scale_layout == .linear) {
                    var input_stride_u: u32 = try toU32(x.stride(0));
                    var scale_stride_u: u32 = try toU32(sc.stride(1));
                    var args = [_]?*anyopaque{
                        &input_addr, &input_stride_u, &codes_addr, &scales_addr, &scale_stride_u, &rows_u, &width_u,
                    };
                    try driver.launch(func, plan.launch, &args, stream);
                } else {
                    var code_rows_u: u32 = rows_u;
                    var code_width_u: u32 = width_u;
                    var scale_width_u: u32 = try toU32(types.alignUp(width, select.atom_blocks * select.b128_tile));
                    var args = [_]?*anyopaque{
                        &input_addr, &codes_addr, &scales_addr, &rows_u, &width_u, &code_rows_u, &code_width_u, &scale_width_u,
                    };
                    try driver.launch(func, plan.launch, &args, stream);
                }
            },
            .tile128 => {
                const sc = (p.scale_out orelse return error.MissingScalesOut).dl;
                const func = try registry.getOpsFunction(x.device.device_id, plan.kernel_id);
                var scales_addr: u64 = sc.addr();
                if (scale_layout == .linear) {
                    var input_stride_u: u32 = try toU32(x.stride(0));
                    var scale_stride_u: u32 = try toU32(sc.stride(0));
                    var args = [_]?*anyopaque{
                        &input_addr, &input_stride_u, &codes_addr, &scales_addr, &scale_stride_u, &rows_u, &width_u,
                    };
                    try driver.launch(func, plan.launch, &args, stream);
                } else {
                    var scale_width_u: u32 = try toU32(select.atom_blocks * types.ceilDiv(width, select.atom_blocks * select.b128_tile));
                    var args = [_]?*anyopaque{ &input_addr, &codes_addr, &scales_addr, &width_u, &scale_width_u };
                    try driver.launch(func, plan.launch, &args, stream);
                }
            },
        }
    }
};

pub const quantize_mxfp8 = struct {
    pub const Params = QuantizeMxfp8Params;
    pub const layout_branches = .{
        .axis_mode = bind.LayoutBranch.enum_values,
        .x = bind.LayoutBranch{ .ranks = &.{ 2, 3 } },
    };

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OpOutputLayoutArgs(@TypeOf(eval.*), @This()),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.x);
        try eval.requireElementIn(args.x, &.{ .bf16, .f32 });
        const dev = eval.deviceOf(args.x);

        switch (args.axis_mode) {
            .row => {
                if (eval.rankEquals(args.x, 3)) {
                    const b = eval.axis(args.x, 0);
                    const rows = eval.axis(args.x, 1);
                    const cols = eval.axis(args.x, 2);
                    const cw = eval.alignUp(cols, 128);
                    return .{
                        .q_out = eval.buffer(&.{ b, eval.alignUp(rows, 128), cw }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
                        .scale_out = eval.mxfp8Scales3D(b, rows, cw, dev),
                        .col_q_out = null,
                        .col_scale_out = null,
                    };
                }
                try eval.requireRank(args.x, 2);
                const rows = eval.axis(args.x, 0);
                const cols = eval.axis(args.x, 1);
                const cw = eval.alignUp(cols, 128);
                return .{
                    .q_out = eval.buffer(&.{ rows, cw }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
                    .scale_out = eval.mxfp8Scales2D(rows, cw, dev),
                    .col_q_out = null,
                    .col_scale_out = null,
                };
            },
            .col => {
                try eval.requireRank(args.x, 2);
                const rows = eval.axis(args.x, 0);
                const cols = eval.axis(args.x, 1);
                const cw = eval.alignUp(cols, 128);
                return .{
                    .q_out = eval.buffer(&.{ rows, cw }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
                    .scale_out = eval.mxfp8Scales2D(rows, cw, dev),
                    .col_q_out = null,
                    .col_scale_out = null,
                };
            },
            .dual => {
                try eval.requireRank(args.x, 2);
                const rows = eval.axis(args.x, 0);
                const cols = eval.axis(args.x, 1);
                const cw = eval.alignUp(cols, 128);
                return .{
                    .q_out = eval.buffer(&.{ rows, cw }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
                    .scale_out = eval.mxfp8Scales2D(rows, cw, dev),
                    .col_q_out = eval.buffer(&.{ rows, cw }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
                    .col_scale_out = eval.mxfp8Scales2D(rows, cw, dev),
                };
            },
        }
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        return .{
            .flop_count = 0,
            .read_bytes = p.x.dl.nbytes(),
            .write_bytes = p.q_out.dl.nbytes() + p.scale_out.dl.nbytes() +
                bind.optionalMutBytesDL(p.col_q_out) + bind.optionalMutBytesDL(p.col_scale_out),
            .compute_unit = .none,
        };
    }

    pub fn launch(p: Params, stream: bind.CUstream) !void {
        const x = p.x.dl;
        if (!x.isCuda()) return error.ExpectedCudaTensor;
        if (!x.isContiguous()) return error.ExpectedContiguous;
        const elem = try parseElem(x);
        const axis = p.axis_mode;
        const ndim: usize = @intCast(x.ndim);

        var matrices: u64 = 1;
        var rows: u64 = 0;
        var width: u64 = 0;
        switch (axis) {
            .row => {
                if (ndim == 2) {
                    rows = x.dim(0);
                    width = x.dim(1);
                } else if (ndim == 3) {
                    matrices = x.dim(0);
                    rows = x.dim(1);
                    width = x.dim(2);
                } else {
                    return error.InvalidRank;
                }
            },
            .col, .dual => {
                if (ndim != 2) return error.InvalidRank;
                rows = x.dim(0);
                width = x.dim(1);
            },
        }

        if (matrices == 0 or rows == 0 or width == 0) return;
        if (width % select.swizzled_chunk_values != 0) return error.InvalidWidthAlignment;
        if (!isAligned(x.addr(), 16)) return error.UnalignedInput;
        if (x.numel() > std.math.maxInt(u32)) return error.TensorTooLarge;

        const dev = try device.getInfo(x.device.device_id);
        const plan = try select.selectQuantizeMxfp8(dev, axis, elem, matrices, rows, width);
        const func = try registry.getOpsFunction(x.device.device_id, plan.kernel_id);

        var input_addr: u64 = x.addr();
        var rows_u: u32 = try toU32(rows);
        var width_u: u32 = try toU32(width);
        var code_width_u: u32 = try toU32(types.alignUp(width, select.atom_rows));

        switch (axis) {
            .row => {
                var codes_addr: u64 = p.q_out.dl.addr();
                var scales_addr: u64 = p.scale_out.dl.addr();
                const code_rows: u64 = if (ndim == 3) types.alignUp(rows, select.atom_rows) else rows;
                const scale_width: u64 = types.alignUp(width, select.atom_blocks * select.mxfp8_block);
                var code_rows_u: u32 = try toU32(code_rows);
                var scale_width_u: u32 = try toU32(scale_width);
                var args = [_]?*anyopaque{
                    &input_addr,
                    &codes_addr,
                    &scales_addr,
                    &rows_u,
                    &width_u,
                    &code_rows_u,
                    &code_width_u,
                    &scale_width_u,
                };
                try driver.launch(func, plan.launch, &args, stream);
            },
            .col => {
                var row_codes_addr: u64 = 0;
                var row_scales_addr: u64 = 0;
                var col_codes_addr: u64 = p.q_out.dl.addr();
                var col_scales_addr: u64 = p.scale_out.dl.addr();
                var args = [_]?*anyopaque{
                    &input_addr,
                    &row_codes_addr,
                    &row_scales_addr,
                    &col_codes_addr,
                    &col_scales_addr,
                    &rows_u,
                    &width_u,
                    &code_width_u,
                };
                try driver.launch(func, plan.launch, &args, stream);
            },
            .dual => {
                const cq = p.col_q_out orelse return error.MissingColumnValuesOut;
                const cs = p.col_scale_out orelse return error.MissingColumnScalesOut;
                var row_codes_addr: u64 = p.q_out.dl.addr();
                var row_scales_addr: u64 = p.scale_out.dl.addr();
                var col_codes_addr: u64 = cq.dl.addr();
                var col_scales_addr: u64 = cs.dl.addr();
                var args = [_]?*anyopaque{
                    &input_addr,
                    &row_codes_addr,
                    &row_scales_addr,
                    &col_codes_addr,
                    &col_scales_addr,
                    &rows_u,
                    &width_u,
                    &code_width_u,
                };
                try driver.launch(func, plan.launch, &args, stream);
            },
        }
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
            .fp8_b128_e8m0 => {
                return .{
                    .h_out = eval.buffer(&.{ rows, args.hidden }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
                    .h_scale_out = eval.fp8SwizzledScales2D(rows, args.hidden, eval.elementLit(.e8m0), dev),
                    .workspace = null,
                };
            },
            .fp8_b128_fp32 => {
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
        if ((format == .fp8_b128_e8m0 or format == .fp8_b128_fp32) and hidden % select.b128_tile != 0) {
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
            .mxfp8, .fp8_b128_e8m0, .fp8_b128_fp32 => {
                const code_width: u64 = if (format == .mxfp8) types.alignUp(hidden, select.atom_rows) else hidden;
                const scale_width: u64 = if (format == .mxfp8)
                    types.alignUp(hidden, select.atom_blocks * select.mxfp8_block)
                else
                    types.alignUp(hidden, select.atom_blocks * select.b128_tile);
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

pub const launchQkRmsNormRope = qk_rms_norm_rope.launch;
pub const launchQuantizeFp8 = quantize_fp8.launch;
pub const launchQuantizeMxfp8 = quantize_mxfp8.launch;
pub const launchGluQuantize = glu_quantize.launch;
pub const launchGluBwd = glu_bwd.launch;
pub const launchGluQuantizeMxfp8Bwd = glu_quantize_mxfp8_bwd.launch;
