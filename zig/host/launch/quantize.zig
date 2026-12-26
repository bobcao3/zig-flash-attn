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

fn toU32(v: u64) !u32 {
    if (v > std.math.maxInt(u32)) return error.DimensionOverflow;
    return @intCast(v);
}

fn isAligned(addr: u64, alignment: u64) bool {
    return addr % alignment == 0;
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
                    var scale_width_u: u32 = try toU32(types.alignUp(width, select.atom_blocks * select.block128_tile));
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
                    var scale_width_u: u32 = try toU32(select.atom_blocks * types.ceilDiv(width, select.atom_blocks * select.block128_tile));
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

pub const launchQuantizeFp8 = quantize_fp8.launch;
pub const launchQuantizeMxfp8 = quantize_mxfp8.launch;
