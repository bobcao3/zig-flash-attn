//! Host launcher for elementwise operators.

const std = @import("std");
const configs = @import("configs");
const bind = @import("../abi/bind.zig");
const select = @import("../select/elementwise.zig");
const rng = @import("../rng/randn.zig");
const device = @import("../cuda/device.zig");
const driver = @import("../cuda/driver.zig");
const registry = @import("../cuda/registry.zig");

pub const RandnParams = struct {
    out: bind.MutTensor,
    key: i64,
    mean: f64,
    std_dev: f64,
};

pub const randn = struct {
    pub const Params = RandnParams;
    pub const layout_branches = .{
        .out = bind.LayoutBranch.caller_shape_and_element,
    };

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OutputLayoutArgs(@TypeOf(eval.*), Params),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
        const et = try eval.requireCallerElement(args.out);
        try eval.validateRandnElement(et);
        const dev = eval.callerDeviceOrDefault(args.out);
        try eval.requireCpuOrCuda(dev);
        return .{
            .out = try eval.bufferFromCaller(args.out, et, dev, .contiguous),
        };
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        return .{
            .flop_count = 0,
            .read_bytes = 0,
            .write_bytes = p.out.dl.nbytes(),
            .compute_unit = .none,
        };
    }

    pub const launch = launchRandn;
};

fn randnDtype(dl: *const bind.DLTensor) !select.RandnDtype {
    if (dl.isF32()) return .f32;
    if (dl.isBf16()) return .bf16;
    if (dl.isF16()) return .f16;
    if (dl.isFp8E4m3()) return .fp8_e4m3;
    if (dl.isFp8E5m2()) return .fp8_e5m2;
    return error.UnsupportedDtype;
}

pub fn launchRandn(p: RandnParams, stream: bind.CUstream) !void {
    const out_dl = p.out.dl;
    if (out_dl.ndim < 0) return error.InvalidShape;
    const nd: usize = @intCast(out_dl.ndim);
    if (nd > 0 and out_dl.shape == null) return error.InvalidShape;

    const dtype = try randnDtype(out_dl);
    if (!out_dl.isContiguous()) return error.ExpectedContiguous;

    const dims: []const i64 = if (nd == 0) &.{} else out_dl.shape.?[0..nd];
    var count: u64 = 1;
    for (dims) |d| {
        if (d < 0) return error.InvalidShape;
        count = std.math.mul(u64, count, @intCast(d)) catch return error.ShapeOverflow;
    }
    if (count == 0) return;

    const key_u64: u64 = @bitCast(p.key);
    const mean_f32: f32 = @floatCast(p.mean);
    const std_f32: f32 = @floatCast(p.std_dev);

    if (out_dl.isCpu()) {
        if (out_dl.data == null) return error.NullPointer;
        const base: [*]u8 = @ptrFromInt(out_dl.addr());
        rng.fillCpu(dtype, base, dims, key_u64, mean_f32, std_f32);
        return;
    }
    if (!out_dl.isCuda()) return error.UnsupportedDevice;
    if (out_dl.data == null) return error.NullPointer;

    const seed = configs.ops.randn.deriveSeed(key_u64, dims);
    const dev_id = out_dl.device.device_id;
    const dev = try device.getInfo(dev_id);
    const plan = try select.selectRandn(dev, dtype, count);
    const func = try registry.getOpsFunction(dev_id, plan.kernel_id);

    var out_arg: u64 = out_dl.addr();
    var count_arg: u64 = count;
    var k0_arg: u32 = seed.k0;
    var k1_arg: u32 = seed.k1;
    var n0_arg: u32 = seed.n0;
    var n1_arg: u32 = seed.n1;
    var mean_arg: f32 = mean_f32;
    var std_arg: f32 = std_f32;
    var params = [_]?*anyopaque{
        @ptrCast(&out_arg),
        @ptrCast(&count_arg),
        @ptrCast(&k0_arg),
        @ptrCast(&k1_arg),
        @ptrCast(&n0_arg),
        @ptrCast(&n1_arg),
        @ptrCast(&mean_arg),
        @ptrCast(&std_arg),
    };
    try driver.launch(func, plan.launch, &params, stream);
}

pub const AxpbyParams = struct {
    x: bind.Tensor,
    y: bind.Tensor,
    alpha: f64,
    beta: f64,
    out: bind.MutTensor,
};

pub const axpby = struct {
    pub const Params = AxpbyParams;

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OutputLayoutArgs(@TypeOf(eval.*), Params),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.x);
        try eval.requireSameCudaDevice(args.x, args.y);
        try eval.requireElementIn(args.x, &.{ .bf16, .f32 });
        try eval.requireElementIn(args.y, &.{ .bf16, .f32 });
        if (args.x.element_type != args.y.element_type) return error.DtypeMismatch;
        if (args.x.ndim != args.y.ndim) return error.InvalidRank;
        for (0..args.x.ndim) |i| {
            try eval.requireExtentEq(eval.axis(args.x, i), eval.axis(args.y, i));
        }
        return .{
            .out = eval.matchingShape(args.x, eval.elementOf(args.x), .contiguous),
        };
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        const n = p.out.dl.numel();
        const alpha_f32: f32 = @floatCast(p.alpha);
        const beta_f32: f32 = @floatCast(p.beta);
        const read_bytes: u64 =
            (if (alpha_f32 != 0.0) p.x.dl.nbytes() else 0) +
            (if (beta_f32 != 0.0) p.y.dl.nbytes() else 0);
        return .{
            .flop_count = 3 * n,
            .read_bytes = read_bytes,
            .write_bytes = p.out.dl.nbytes(),
            .compute_unit = .none,
        };
    }

    pub const launch = launchAxpby;
};

fn sameShape(a: *const bind.DLTensor, b: *const bind.DLTensor) bool {
    if (a.ndim != b.ndim) return false;
    if (a.ndim < 0) return false;
    const nd: usize = @intCast(a.ndim);
    for (0..nd) |i| {
        if (a.shape.?[i] != b.shape.?[i]) return false;
    }
    return true;
}

fn checkNoPartialOverlap(a: u64, b: u64, byte_len: u64) !void {
    if (a == b) return;
    const diff = if (a < b) b - a else a - b;
    if (diff < byte_len) return error.OverlappingTensors;
}

pub fn launchAxpby(p: AxpbyParams, stream: bind.CUstream) !void {
    const x_dl = p.x.dl;
    const y_dl = p.y.dl;
    const out_dl = p.out.dl;

    if (!x_dl.isCuda() or !y_dl.isCuda() or !out_dl.isCuda()) {
        return error.ExpectedCudaTensor;
    }
    const dev_id = out_dl.device.device_id;
    if (x_dl.device.device_id != dev_id or y_dl.device.device_id != dev_id) {
        return error.DeviceMismatch;
    }

    if (!sameShape(x_dl, out_dl) or !sameShape(y_dl, out_dl)) {
        return error.ShapeMismatch;
    }

    const elem: select.Element = if (out_dl.isBf16()) blk: {
        if (!x_dl.isBf16() or !y_dl.isBf16()) return error.DtypeMismatch;
        break :blk .bf16;
    } else if (out_dl.isF32()) blk: {
        if (!x_dl.isF32() or !y_dl.isF32()) return error.DtypeMismatch;
        break :blk .f32;
    } else {
        return error.UnsupportedDtype;
    };

    if (!x_dl.isContiguous() or !y_dl.isContiguous() or !out_dl.isContiguous()) {
        return error.ExpectedContiguous;
    }

    const count = out_dl.numel();
    if (count == 0) return;

    const alpha_f32: f32 = @floatCast(p.alpha);
    const beta_f32: f32 = @floatCast(p.beta);
    const alpha_nonzero = alpha_f32 != 0.0;
    const beta_nonzero = beta_f32 != 0.0;

    const x_ptr = x_dl.addr();
    const y_ptr = y_dl.addr();
    const out_ptr = out_dl.addr();

    if ((out_ptr & 15) != 0) return error.AlignmentRequired;
    if (alpha_nonzero and (x_ptr & 15) != 0) return error.AlignmentRequired;
    if (beta_nonzero and (y_ptr & 15) != 0) return error.AlignmentRequired;

    const byte_len = count * out_dl.elemBytes();
    if (alpha_nonzero) try checkNoPartialOverlap(out_ptr, x_ptr, byte_len);
    if (beta_nonzero) try checkNoPartialOverlap(out_ptr, y_ptr, byte_len);

    const dev = try device.getInfo(dev_id);
    const plan = try select.selectAxpby(
        dev,
        elem,
        count,
        alpha_nonzero,
        beta_nonzero,
        x_ptr == y_ptr,
        out_ptr == x_ptr,
        out_ptr == y_ptr,
    );

    const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
    if (plan.launch.shared_bytes > 49152) {
        try registry.ensureDynamicSmem(func, plan.launch.shared_bytes);
    }

    var x_arg: u64 = x_ptr;
    var y_arg: u64 = y_ptr;
    var out_arg: u64 = out_ptr;
    var count_arg: u64 = count;
    var alpha_arg: f32 = alpha_f32;
    var beta_arg: f32 = beta_f32;
    var params = [_]?*anyopaque{
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&out_arg),
        @ptrCast(&count_arg),
        @ptrCast(&alpha_arg),
        @ptrCast(&beta_arg),
    };
    try driver.launch(func, plan.launch, &params, stream);
}
