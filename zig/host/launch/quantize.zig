//! Host launchers for `quantize_fp8` and `quantize_mxfp8`.

const std = @import("std");
const bind = @import("../abi/bind.zig");
const driver = @import("../cuda/driver.zig");
const device = @import("../cuda/device.zig");
const registry = @import("../cuda/registry.zig");
const types = @import("../select/types.zig");
const select = @import("../select/quantize.zig");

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

fn parseElem(dl: *const bind.DLTensor) !select.Element {
    if (dl.isBf16()) return .bf16;
    if (dl.isF32()) return .f32;
    return error.UnsupportedDtype;
}

pub fn launchRowwise(
    dev_id: i32,
    plan: select.QuantizeFp8Plan,
    input: u64,
    codes: u64,
    scales: u64,
    rows: u32,
    width: u32,
    stream: bind.CUstream,
) !void {
    switch (plan.kernel) {
        .held => |k| try registry.launch(dev_id, k, plan.launch, stream, .{
            .input = input,
            .codes = codes,
            .scales = scales,
            .width = width,
        }),
        .row => |k| try registry.launch(dev_id, k, plan.launch, stream, .{
            .input = input,
            .codes = codes,
            .scales = scales,
            .rows = rows,
            .width = width,
        }),
        else => unreachable,
    }
}

pub fn launchQuantizeFp8RowwiseBf16(dev_id: i32, input: u64, codes: u64, scales: u64, rows: u32, width: u32, stream: bind.CUstream) !void {
    const dev = try device.getInfo(dev_id);
    const plan = try select.selectQuantizeFp8(dev, .rowwise, .linear, .bf16, false, false, rows, width);
    try launchRowwise(dev_id, plan, input, codes, scales, rows, width, stream);
}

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
                for (0..ndim - 1) |i| rows = try std.math.mul(u64, rows, x.dim(i));
                width = x.dim(ndim - 1);
                if (rows == 0 or width == 0) return;
                if (width % select.swizzled_chunk_values != 0) return error.InvalidWidthAlignment;
                if (!types.isAligned(x.addr(), 16)) return error.UnalignedInput;
                if (x.numel() > std.math.maxInt(u32)) return error.TensorTooLarge;
            },
            .tensorwise, .block128, .tile128 => {
                if (ndim != 2) return error.InvalidRank;
                rows = x.dim(0);
                width = x.dim(1);
                if (rows == 0 or width == 0) return;
                if (!types.isAligned(x.addr(), 16)) return error.UnalignedInput;
                if (granularity != .tensorwise and width % select.block128_tile != 0) return error.InvalidWidthAlignment;
                if (granularity == .tile128 and scale_layout == .swizzled_128x4 and rows % select.block128_tile != 0) {
                    return error.InvalidShapeAlignment;
                }
                if (scale_layout == .swizzled_128x4 and granularity != .tensorwise) {
                    if (!x.isContiguous()) return error.ExpectedContiguous;
                    if (x.numel() > std.math.maxInt(u32)) return error.TensorTooLarge;
                } else {
                    if (width % 8 != 0) return error.InvalidWidthAlignment;
                    if (x.stride(1) != 1) return error.ExpectedRowMajor;
                    if ((x.stride(0) * x.elemBytes()) % 16 != 0) return error.UnalignedRowStride;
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

        const dev_id = x.device.device_id;
        const input = x.addr();
        const codes = p.q_out.dl.addr();
        const m = try types.toU32(rows);
        const n = try types.toU32(width);
        const sc = if (p.static_scale != null and granularity == .tensorwise)
            p.static_scale.?.dl
        else
            (p.scale_out orelse return error.MissingScalesOut).dl;
        switch (plan.kernel) {
            .held, .row => return launchRowwise(dev_id, plan, input, codes, sc.addr(), m, n, stream),
            .tensor => |k| {
                const stride = try types.toU32(x.stride(0));
                var amax: u64 = 0;
                if (plan.amax_kernel) |amax_k| {
                    amax = (p.amax_scratch orelse return error.MissingAmaxScratch).dl.addr();
                    try driver.memsetD32Async(amax, 0, 1, stream);
                    try registry.launch(dev_id, amax_k, plan.amax_launch.?, stream, .{
                        .input = input,
                        .input_stride = stride,
                        .rows = m,
                        .width = n,
                        .amax = amax,
                    });
                }
                try registry.launch(dev_id, k, plan.launch, stream, .{
                    .input = input,
                    .input_stride = stride,
                    .codes = codes,
                    .rows = m,
                    .width = n,
                    .scale = sc.addr(),
                    .amax = amax,
                });
            },
            .linear => |k| {
                const scale_stride = try types.toU32(sc.stride(if (granularity == .block128) 1 else 0));
                try registry.launch(dev_id, k, plan.launch, stream, .{
                    .input = input,
                    .input_stride = try types.toU32(x.stride(0)),
                    .codes = codes,
                    .scales = sc.addr(),
                    .scale_stride = scale_stride,
                    .rows = m,
                    .width = n,
                });
            },
            .block => |k| {
                const scale_width = try types.toU32(types.alignUp(width, select.atom_blocks * select.block128_tile));
                try registry.launch(dev_id, k, plan.launch, stream, .{
                    .input = input,
                    .codes = codes,
                    .scales = sc.addr(),
                    .rows = m,
                    .width = n,
                    .code_rows = m,
                    .code_width = n,
                    .scale_width = scale_width,
                });
            },
            .tile => |k| {
                try registry.launch(dev_id, k, plan.launch, stream, .{
                    .input = input,
                    .codes = codes,
                    .scales = sc.addr(),
                    .width = n,
                    .scale_width = plan.launch.grid[0],
                });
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

        if (ndim != 2 and !(axis == .row and ndim == 3)) return error.InvalidRank;
        const matrices = if (ndim == 3) x.dim(0) else 1;
        const rows = x.dim(ndim - 2);
        const width = x.dim(ndim - 1);
        if (matrices == 0 or rows == 0 or width == 0) return;
        if (width % select.swizzled_chunk_values != 0) return error.InvalidWidthAlignment;
        if (!types.isAligned(x.addr(), 16)) return error.UnalignedInput;
        if (x.numel() > std.math.maxInt(u32)) return error.TensorTooLarge;

        const dev = try device.getInfo(x.device.device_id);
        const plan = try select.selectQuantizeMxfp8(dev, axis, elem, matrices, rows, width);

        const m = try types.toU32(rows);
        const n = try types.toU32(width);
        const code_width = try types.toU32(types.alignUp(width, select.atom_rows));
        const codes = p.q_out.dl.addr();
        const scales = p.scale_out.dl.addr();
        switch (plan.kernel) {
            .block => |k| {
                const code_rows = if (ndim == 3) try types.toU32(types.alignUp(rows, select.atom_rows)) else m;
                try registry.launch(x.device.device_id, k, plan.launch, stream, .{
                    .input = x.addr(),
                    .codes = codes,
                    .scales = scales,
                    .rows = m,
                    .width = n,
                    .code_rows = code_rows,
                    .code_width = code_width,
                    .scale_width = code_width,
                });
            },
            .column => |k| {
                const dual = axis == .dual;
                const col_codes = if (dual) (p.col_q_out orelse return error.MissingColumnValuesOut).dl.addr() else codes;
                const col_scales = if (dual) (p.col_scale_out orelse return error.MissingColumnScalesOut).dl.addr() else scales;
                try registry.launch(x.device.device_id, k, plan.launch, stream, .{
                    .input = x.addr(),
                    .row_codes = if (dual) codes else 0,
                    .row_scales = if (dual) scales else 0,
                    .col_codes = col_codes,
                    .col_scales = col_scales,
                    .rows = m,
                    .width = n,
                    .code_width = code_width,
                });
            },
        }
    }
};

pub const launchQuantizeFp8 = quantize_fp8.launch;
pub const launchQuantizeMxfp8 = quantize_mxfp8.launch;
