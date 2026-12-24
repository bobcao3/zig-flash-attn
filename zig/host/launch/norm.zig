//! Host validator and CUDA driver launcher for unified `rms_norm`:
//! `Y = rms_norm(X) * (a + W) [+ R]` (registers + bulk engines).

const std = @import("std");
const bind = @import("../abi/bind.zig");
const driver = @import("../cuda/driver.zig");
const device = @import("../cuda/device.zig");
const registry = @import("../cuda/registry.zig");
const sel = @import("../select/norm.zig");

pub const RmsNormParams = struct {
    x: bind.Tensor,
    weight: ?bind.Tensor,
    fp8_scale_in: ?bind.Tensor, // static scalar f32 for fp8_tensorwise
    a: f64, // fp32 scalar in (a + W)
    eps: f64,
    fp8_scaling: sel.Fp8Scaling,
    out: bind.MutTensor,
    scales_out: ?bind.MutTensor,
};

pub const RmsNormResidualParams = struct {
    x: bind.Tensor,
    residual: bind.Tensor,
    weight: ?bind.Tensor,
    fp8_scale_in: ?bind.Tensor, // static scalar f32 for fp8_tensorwise
    a: f64, // fp32 scalar in (a + W)
    eps: f64,
    fp8_scaling: sel.Fp8Scaling,
    out: bind.MutTensor,
    scales_out: ?bind.MutTensor,
};

const RmsNormArgs = struct {
    x: bind.Tensor,
    weight: ?bind.Tensor,
    residual: ?bind.Tensor,
    fp8_scale_in: ?bind.Tensor,
    a: f64,
    eps: f64,
    fp8_scaling: sel.Fp8Scaling,
    out: bind.MutTensor,
    scales_out: ?bind.MutTensor,
};

fn rmsNormOutputLayouts(
    eval: anytype,
    x: @TypeOf(eval.*).TensorDescriptor,
    weight: ?@TypeOf(eval.*).TensorDescriptor,
    residual: ?@TypeOf(eval.*).TensorDescriptor,
    fp8_scale_in: ?@TypeOf(eval.*).TensorDescriptor,
    fp8_scaling: sel.Fp8Scaling,
) !bind.OutputLayouts(@TypeOf(eval.*), RmsNormParams) {
    try eval.requireCuda(x);
    try eval.requireMinRank(x, 1);
    try eval.requireElementIn(x, &.{ .bf16, .f32 });

    if (weight) |w| {
        try eval.requireSameCudaDevice(x, w);
        try eval.requireElementIn(w, &.{ .bf16, .f32 });
        try eval.requireNotF32WithBf16Weight(x, w);
    }
    if (residual) |r| {
        try eval.requireSameCudaDevice(x, r);
        try eval.requireElementIn(r, &.{ .bf16, .f32 });
        try eval.requireNotF32WithBf16Weight(x, r);
    }

    switch (fp8_scaling) {
        .none => return .{
            .out = eval.matchingShape(x, eval.elementOf(x), .row_major_strided),
            .scales_out = null,
        },
        .tensorwise => {
            if (fp8_scale_in == null) return error.MissingFp8Scale;
            return .{
                .out = eval.matchingShape(x, eval.elementLit(.fp8_e4m3), .row_major_strided),
                .scales_out = null,
            };
        },
        .rowwise => return .{
            .out = eval.matchingShape(x, eval.elementLit(.fp8_e4m3), .row_major_strided),
            .scales_out = try eval.leadingAxesWithLast(x, eval.constant(1), eval.elementLit(.f32), .trailing_singleton_or_1d),
        },
        .block128_f32 => {
            const width = eval.lastAxis(x);
            try eval.requireDivisible(width, 128, error.InvalidWidth);
            const rows = eval.leadingAxisProduct(x);
            return .{
                .out = eval.matchingShape(x, eval.elementLit(.fp8_e4m3), .row_major_strided),
                .scales_out = eval.columnMajor2D(rows, eval.divExact(width, eval.constant(128)), eval.elementLit(.f32), eval.deviceOf(x)),
            };
        },
        .block128_e8m0 => {
            const width = eval.lastAxis(x);
            try eval.requireDivisible(width, 128, error.InvalidWidth);
            const rows = eval.leadingAxisProduct(x);
            return .{
                .out = eval.matchingShape(x, eval.elementLit(.fp8_e4m3), .row_major_strided),
                .scales_out = eval.columnMajor2D(rows, eval.divExact(width, eval.constant(128)), eval.elementLit(.e8m0), eval.deviceOf(x)),
            };
        },
    }
}

pub const rms_norm = struct {
    pub const Params = RmsNormParams;
    pub const layout_branches = .{
        .fp8_scaling = bind.LayoutBranch.enum_values,
    };

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OutputLayoutArgs(@TypeOf(eval.*), Params),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
        return rmsNormOutputLayouts(
            eval,
            args.x,
            args.weight,
            null,
            args.fp8_scale_in,
            args.fp8_scaling,
        );
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        const elems = p.x.dl.numel();
        const read_bytes = p.x.dl.nbytes() +
            bind.optionalBytesDL(p.weight) +
            bind.optionalBytesDL(p.fp8_scale_in);
        const write_bytes = p.out.dl.nbytes() + bind.optionalMutBytesDL(p.scales_out);
        return .{
            .flop_count = 4 * elems,
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = .none,
        };
    }

    pub fn launch(p: Params, stream: bind.CUstream) !void {
        return launchRmsNorm(p, stream);
    }
};

pub const rms_norm_residual = struct {
    pub const Params = RmsNormResidualParams;
    pub const layout_branches = .{
        .fp8_scaling = bind.LayoutBranch.enum_values,
    };

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OutputLayoutArgs(@TypeOf(eval.*), Params),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
        return rmsNormOutputLayouts(
            eval,
            args.x,
            args.weight,
            args.residual,
            args.fp8_scale_in,
            args.fp8_scaling,
        );
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        const elems = p.x.dl.numel();
        const read_bytes = p.x.dl.nbytes() +
            bind.optionalBytesDL(p.weight) +
            p.residual.dl.nbytes() +
            bind.optionalBytesDL(p.fp8_scale_in);
        const write_bytes = p.out.dl.nbytes() + bind.optionalMutBytesDL(p.scales_out);
        return .{
            .flop_count = 4 * elems,
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = .none,
        };
    }

    pub fn launch(p: Params, stream: bind.CUstream) !void {
        return launchRmsNormResidual(p, stream);
    }
};

const MatrixView = struct {
    rows: u32,
    width: u32,
    row_stride: u32,
};

const BroadcastView = struct {
    ptr: u64,
    stride: u32,
    group_rows: u32,
};

fn asMatrix(dl: *const bind.DLTensor) !MatrixView {
    if (dl.ndim < 1) return error.InvalidRank;
    const nd: usize = @intCast(dl.ndim);
    const width64 = dl.dim(nd - 1);
    if (width64 > std.math.maxInt(u32)) return error.InvalidShape;

    if (nd == 1) {
        return .{
            .rows = 1,
            .width = @intCast(width64),
            .row_stride = @intCast(width64),
        };
    }

    if (nd == 2) {
        const rows64 = dl.dim(0);
        if (rows64 > std.math.maxInt(u32)) return error.InvalidShape;
        if (width64 > 1 and dl.stride(1) != 1) return error.InvalidStride;
        const row_stride64 = dl.stride(0);
        if (row_stride64 > std.math.maxInt(u32)) return error.InvalidStride;
        if (rows64 > 1 and row_stride64 < width64) return error.InvalidStride;
        return .{
            .rows = @intCast(rows64),
            .width = @intCast(width64),
            .row_stride = @intCast(row_stride64),
        };
    }

    if (!dl.isContiguous()) return error.ExpectedContiguous;
    if (width64 == 0) return .{ .rows = 0, .width = 0, .row_stride = 0 };
    const total = dl.numel();
    const rows64 = total / width64;
    if (rows64 > std.math.maxInt(u32)) return error.InvalidShape;
    return .{
        .rows = @intCast(rows64),
        .width = @intCast(width64),
        .row_stride = @intCast(width64),
    };
}

fn checkSameCudaDevice(dev_id: i32, dl: *const bind.DLTensor) !void {
    if (!dl.isCuda() or dl.device.device_id != dev_id) return error.DeviceMismatch;
}

fn elementBytes(elem: sel.Element) u64 {
    return switch (elem) {
        .bf16 => 2,
        .f32 => 4,
    };
}

fn checkAligned16(dl: *const bind.DLTensor, view: MatrixView, elem_bytes: u64) !void {
    if (dl.addr() % 16 != 0) return error.AlignmentRequired;
    if (view.rows > 1 and (@as(u64, view.row_stride) * elem_bytes) % 16 != 0) {
        return error.AlignmentRequired;
    }
}

fn resolveBroadcast(
    x_dl: *const bind.DLTensor,
    x_rows: u32,
    width: u32,
    t_dl: *const bind.DLTensor,
    elem_bytes: u64,
) !BroadcastView {
    try checkSameCudaDevice(x_dl.device.device_id, t_dl);
    if (t_dl.ndim < 1) return error.InvalidRank;
    const x_nd: usize = @intCast(x_dl.ndim);
    const t_nd: usize = @intCast(t_dl.ndim);

    if (t_dl.dim(t_nd - 1) != width) return error.ShapeMismatch;
    if (width > 1 and t_dl.stride(t_nd - 1) != 1) return error.InvalidStride;
    if (t_dl.addr() % 16 != 0) return error.AlignmentRequired;

    // Case 1: 1D vector or all-1 leading dims.
    if (t_nd == 1 or t_dl.numel() == width) {
        return .{ .ptr = t_dl.addr(), .stride = 0, .group_rows = 1 };
    }

    // Case 2: Full-rank, same shape as X (or flattened 2D [x_rows, width]).
    if (t_nd == x_nd) {
        var all_match = true;
        for (0..x_nd) |i| {
            if (t_dl.dim(i) != x_dl.dim(i)) {
                all_match = false;
                break;
            }
        }
        if (all_match) {
            const t_view = try asMatrix(t_dl);
            try checkAligned16(t_dl, t_view, elem_bytes);
            return .{ .ptr = t_dl.addr(), .stride = t_view.row_stride, .group_rows = 1 };
        }
    } else if (t_nd == 2 and t_dl.dim(0) == x_rows) {
        const t_view = try asMatrix(t_dl);
        try checkAligned16(t_dl, t_view, elem_bytes);
        return .{ .ptr = t_dl.addr(), .stride = t_view.row_stride, .group_rows = 1 };
    }

    // Case 3: Adaptive prefix broadcast (B_0, ..., B_{p-1}, [1, ..., 1,] d) with t_nd <= x_nd.
    if (t_nd <= x_nd and t_nd >= 2) {
        var p: usize = t_nd - 1;
        while (p > 1 and t_dl.dim(p - 1) == 1) : (p -= 1) {}
        if (p < x_nd - 1) {
            var ok = true;
            for (0..p) |i| {
                if (t_dl.dim(i) != x_dl.dim(i)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                var i: usize = p - 1;
                while (i >= 1) : (i -= 1) {
                    if (t_dl.dim(i - 1) > 1 and t_dl.stride(i - 1) != t_dl.stride(i) * t_dl.dim(i)) {
                        return error.InvalidStride;
                    }
                }
                const row_stride64 = t_dl.stride(p - 1);
                if (row_stride64 > std.math.maxInt(u32)) return error.InvalidStride;
                if ((row_stride64 * elem_bytes) % 16 != 0) return error.AlignmentRequired;
                var num_groups: u64 = 1;
                for (0..p) |j| num_groups *= t_dl.dim(j);
                if (num_groups == 0 or x_rows % num_groups != 0) return error.ShapeMismatch;
                const group_rows: u64 = x_rows / num_groups;
                if (group_rows > std.math.maxInt(u32)) return error.InvalidShape;
                return .{
                    .ptr = t_dl.addr(),
                    .stride = @intCast(row_stride64),
                    .group_rows = @intCast(group_rows),
                };
            }
        }
    }

    return error.ShapeMismatch;
}

pub fn launchRmsNorm(p: RmsNormParams, stream: bind.CUstream) !void {
    return launchRmsNormImpl(.{
        .x = p.x,
        .weight = p.weight,
        .residual = null,
        .fp8_scale_in = p.fp8_scale_in,
        .a = p.a,
        .eps = p.eps,
        .fp8_scaling = p.fp8_scaling,
        .out = p.out,
        .scales_out = p.scales_out,
    }, stream);
}

pub fn launchRmsNormResidual(p: RmsNormResidualParams, stream: bind.CUstream) !void {
    return launchRmsNormImpl(.{
        .x = p.x,
        .weight = p.weight,
        .residual = p.residual,
        .fp8_scale_in = p.fp8_scale_in,
        .a = p.a,
        .eps = p.eps,
        .fp8_scaling = p.fp8_scaling,
        .out = p.out,
        .scales_out = p.scales_out,
    }, stream);
}

fn launchRmsNormImpl(p: RmsNormArgs, stream: bind.CUstream) !void {
    const x_dl = p.x.dl;
    if (!x_dl.isCuda()) return error.ExpectedCudaTensor;
    const dev_id = x_dl.device.device_id;

    const x_elem: sel.Element = if (x_dl.isBf16())
        .bf16
    else if (x_dl.isF32())
        .f32
    else
        return error.InvalidDtype;

    const x_view = try asMatrix(x_dl);
    const rows = x_view.rows;
    const width = x_view.width;

    const weight: sel.Weight = if (p.weight) |w| blk: {
        if (w.dl.isBf16()) {
            break :blk .bf16;
        } else if (w.dl.isF32()) {
            break :blk .f32;
        } else {
            return error.InvalidDtype;
        }
    } else .none;

    const residual: sel.Residual = if (p.residual) |r| blk: {
        if (r.dl.isBf16()) {
            break :blk .bf16;
        } else if (r.dl.isF32()) {
            break :blk .f32;
        } else {
            return error.InvalidDtype;
        }
    } else .none;

    const out_dl = p.out.dl;
    try checkSameCudaDevice(dev_id, out_dl);
    const output: sel.Output = switch (p.fp8_scaling) {
        .none => switch (x_elem) {
            .bf16 => if (out_dl.isBf16()) .bf16 else return error.InvalidDtype,
            .f32 => if (out_dl.isF32()) .f32 else return error.InvalidDtype,
        },
        .tensorwise => blk: {
            if (!out_dl.isFp8E4m3()) return error.InvalidDtype;
            break :blk .fp8_tensorwise;
        },
        .rowwise => blk: {
            if (!out_dl.isFp8E4m3()) return error.InvalidDtype;
            break :blk .fp8_rowwise;
        },
        .block128_f32 => blk: {
            if (!out_dl.isFp8E4m3()) return error.InvalidDtype;
            break :blk .fp8_blockwise;
        },
        .block128_e8m0 => blk: {
            if (!out_dl.isFp8E4m3()) return error.InvalidDtype;
            break :blk .fp8_blockwise_e8m0;
        },
    };

    if (x_elem == .f32 and (weight == .bf16 or residual == .bf16)) {
        return error.InvalidDtype;
    }

    const opts: sel.Options = .{
        .x = x_elem,
        .weight = weight,
        .residual = residual,
        .output = output,
    };

    if (sel.findInstance(opts) == null) return error.UnsupportedOptions;

    if (rows == 0) return;

    const x_bytes = elementBytes(x_elem);
    try checkAligned16(x_dl, x_view, x_bytes);

    const is_fp8 = output != .bf16 and output != .f32;
    const is_blockwise = output == .fp8_blockwise or output == .fp8_blockwise_e8m0;
    const out_view = try asMatrix(out_dl);
    if (out_view.rows != rows or out_view.width != width) return error.ShapeMismatch;
    if (is_fp8) {
        if (out_dl.addr() % 8 != 0) return error.AlignmentRequired;
        if (out_view.rows > 1 and out_view.row_stride % 8 != 0) return error.AlignmentRequired;
    } else {
        const out_bytes: u64 = if (output == .f32) 4 else 2;
        try checkAligned16(out_dl, out_view, out_bytes);
    }

    var w_ptr: u64 = 0;
    var w_stride: u32 = 0;
    var w_group_rows: u32 = 1;
    if (p.weight) |w| {
        const w_bytes: u64 = if (weight == .f32) 4 else 2;
        const wv = try resolveBroadcast(x_dl, rows, width, w.dl, w_bytes);
        // Only vector (stride == 0) arguments may differ from X dtype (up to f32).
        if (wv.stride != 0 and ((x_elem == .bf16 and weight != .bf16) or (x_elem == .f32 and weight != .f32))) {
            return error.InvalidDtype;
        }
        w_ptr = wv.ptr;
        w_stride = wv.stride;
        w_group_rows = wv.group_rows;
    }

    var r_ptr: u64 = 0;
    var r_stride: u32 = 0;
    var r_group_rows: u32 = 1;
    if (p.residual) |r| {
        const r_bytes: u64 = if (residual == .f32) 4 else 2;
        const rv = try resolveBroadcast(x_dl, rows, width, r.dl, r_bytes);
        // Only vector (stride == 0) arguments may differ from X dtype (up to f32).
        if (rv.stride != 0 and ((x_elem == .bf16 and residual != .bf16) or (x_elem == .f32 and residual != .f32))) {
            return error.InvalidDtype;
        }
        r_ptr = rv.ptr;
        r_stride = rv.stride;
        r_group_rows = rv.group_rows;
    }

    var y_scales_ptr: u64 = 0;
    var y_scale_stride: u32 = 0;
    switch (output) {
        .bf16, .f32 => {},
        .fp8_tensorwise => {
            const sc = p.fp8_scale_in orelse return error.MissingFp8Scale;
            try checkSameCudaDevice(dev_id, sc.dl);
            if (!sc.dl.isF32() or sc.dl.numel() != 1) return error.InvalidScaleShape;
            if (sc.dl.addr() % 4 != 0) return error.AlignmentRequired;
            y_scales_ptr = sc.dl.addr();
        },
        .fp8_rowwise => {
            const sc_out = p.scales_out orelse return error.MissingScalesOut;
            try checkSameCudaDevice(dev_id, sc_out.dl);
            if (!sc_out.dl.isF32()) return error.InvalidDtype;
            if (sc_out.dl.addr() % 4 != 0) return error.AlignmentRequired;
            if (sc_out.dl.ndim == 1) {
                if (sc_out.dl.dim(0) != rows) return error.ShapeMismatch;
                const st = sc_out.dl.stride(0);
                if (st > std.math.maxInt(u32)) return error.InvalidStride;
                y_scale_stride = @intCast(st);
            } else {
                const nd: usize = @intCast(sc_out.dl.ndim);
                if (sc_out.dl.dim(nd - 1) != 1) return error.ShapeMismatch;
                if (nd == 2) {
                    if (sc_out.dl.dim(0) != rows) return error.ShapeMismatch;
                    const st = sc_out.dl.stride(0);
                    if (st > std.math.maxInt(u32)) return error.InvalidStride;
                    y_scale_stride = @intCast(st);
                } else {
                    if (!sc_out.dl.isContiguous() or sc_out.dl.numel() != rows) return error.ShapeMismatch;
                    y_scale_stride = 1;
                }
            }
            y_scales_ptr = sc_out.dl.addr();
        },
        .fp8_blockwise, .fp8_blockwise_e8m0 => {
            if (!is_blockwise or width % 128 != 0) return error.InvalidWidth;
            const sc_out = p.scales_out orelse return error.MissingScalesOut;
            try checkSameCudaDevice(dev_id, sc_out.dl);
            if (output == .fp8_blockwise_e8m0) {
                if (!sc_out.dl.isE8m0()) return error.InvalidDtype;
            } else {
                if (!sc_out.dl.isF32()) return error.InvalidDtype;
                if (sc_out.dl.addr() % 4 != 0) return error.AlignmentRequired;
            }
            if (sc_out.dl.ndim != 2) return error.InvalidRank;
            const num_groups: u32 = width / 128;
            if (sc_out.dl.dim(0) != rows or sc_out.dl.dim(1) != num_groups) return error.ShapeMismatch;
            if (rows > 1 and sc_out.dl.stride(0) != 1) return error.InvalidStride;
            const col_stride = sc_out.dl.stride(1);
            if (col_stride > std.math.maxInt(u32)) return error.InvalidStride;
            if (num_groups > 1 and col_stride < rows) return error.InvalidStride;
            y_scales_ptr = sc_out.dl.addr();
            y_scale_stride = @intCast(col_stride);
        },
    }

    const dev = try device.getInfo(dev_id);
    const plan = try sel.selectRmsNorm(dev, opts, rows, width, false);
    const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
    if (plan.launch.shared_bytes > 49152) {
        try registry.ensureDynamicSmem(func, plan.launch.shared_bytes);
    }

    var x_ptr: u64 = x_dl.addr();
    var x_stride: u32 = x_view.row_stride;
    var y_ptr: u64 = out_dl.addr();
    var y_stride: u32 = out_view.row_stride;
    var rows_arg: u32 = rows;
    var width_arg: u32 = width;
    var a_arg: f32 = @floatCast(p.a);
    var eps_arg: f32 = @floatCast(p.eps);
    var stages_arg: u32 = plan.stages;

    var args: [17]?*anyopaque = .{
        @ptrCast(&x_ptr),
        @ptrCast(&x_stride),
        @ptrCast(&w_ptr),
        @ptrCast(&w_stride),
        @ptrCast(&w_group_rows),
        @ptrCast(&r_ptr),
        @ptrCast(&r_stride),
        @ptrCast(&r_group_rows),
        @ptrCast(&y_ptr),
        @ptrCast(&y_stride),
        @ptrCast(&y_scales_ptr),
        @ptrCast(&y_scale_stride),
        @ptrCast(&rows_arg),
        @ptrCast(&width_arg),
        @ptrCast(&a_arg),
        @ptrCast(&eps_arg),
        @ptrCast(&stages_arg),
    };

    const launch_args: []?*anyopaque = if (plan.engine == .bulk) args[0..17] else args[0..16];
    try driver.launch(func, plan.launch, launch_args.ptr, stream);
}
