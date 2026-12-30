const std = @import("std");
const host = @import("host");
const device_table = host.device_table;
const configs = @import("configs");
const ops = configs.device_module;
pub const selection = struct {
    pub const RandnDtype = configs.elementwise.randn.Dtype;

    pub const RandnPlan = struct {
        kernel: device_table.Slots(configs.elementwise.RandnHost),
        launch: device_table.LaunchConfig,
    };

    pub fn selectRandn(dev: device_table.DeviceInfo, dtype: RandnDtype, count: u64) !RandnPlan {
        const gen = dev.smGen() orelse return error.UnsupportedArch;

        const kernel = switch (dtype) {
            inline else => |dt| device_table.slot(configs.elementwise.randn.Key(dt)),
        };

        const threads: u32 = configs.elementwise.randn.threads;
        const block: [3]u32 = .{ threads, 1, 1 };

        if (count == 0) {
            return .{
                .kernel = kernel,
                .launch = .{
                    .grid = .{ 0, 1, 1 },
                    .block = block,
                    .shared_bytes = 0,
                    .pdl = gen.resources().has_pdl,
                },
            };
        }

        const elems_per_thread: u64 = 4 * @as(u64, configs.elementwise.randn.quadsPerThread(dtype));
        const groups = device_table.ceilDiv(count, elems_per_thread);
        const gx = try device_table.toGridDim(device_table.ceilDiv(groups, @as(u64, threads)));

        return .{
            .kernel = kernel,
            .launch = .{
                .grid = .{ gx, 1, 1 },
                .block = block,
                .shared_bytes = 0,
                .pdl = gen.resources().has_pdl,
            },
        };
    }

    pub const Element = configs.elementwise.axpby.Element;

    pub const AxpbyPlan = struct {
        kernel: device_table.Slots(configs.elementwise.Axpby),
        launch: device_table.LaunchConfig,
    };

    pub fn selectAxpby(
        dev: device_table.DeviceInfo,
        elem: Element,
        count: u64,
        alpha_nonzero: bool,
        beta_nonzero: bool,
        same_xy: bool,
        out_aliases_x: bool,
        out_aliases_y: bool,
    ) !AxpbyPlan {
        const gen = dev.smGen() orelse return error.UnsupportedArch;
        const res = gen.resources();

        const kernel = switch (elem) {
            inline else => |e| device_table.slot(configs.elementwise.axpby.Key(e)),
        };

        const threads: u32 = configs.elementwise.axpby.threads;
        const chunks_per_thread: u64 = configs.elementwise.axpby.chunks_per_thread;
        const block: [3]u32 = .{ threads, 1, 1 };

        if (count == 0) {
            return .{
                .kernel = kernel,
                .launch = .{
                    .grid = .{ 0, 1, 1 },
                    .block = block,
                    .shared_bytes = 0,
                    .pdl = res.has_pdl,
                },
            };
        }

        const values_per_chunk: u64 = switch (elem) {
            .bf16 => 8,
            .f32 => 4,
        };
        const elem_bytes: u64 = switch (elem) {
            .bf16 => 2,
            .f32 => 4,
        };

        const chunks = count / values_per_chunk;
        const gx = try device_table.toGridDim(@max(@as(u64, 1), device_table.ceilDiv(chunks, @as(u64, threads) * chunks_per_thread)));

        const read_x = alpha_nonzero;
        const read_y = beta_nonzero and (!same_xy or !read_x);
        const active_reads: u64 = @as(u64, @intFromBool(read_x)) + @as(u64, @intFromBool(read_y));
        const distinct_reads: u64 = @as(u64, @intFromBool(read_x and !out_aliases_x)) + @as(u64, @intFromBool(read_y and !out_aliases_y));
        const total_bytes: u64 = (1 + distinct_reads) *| count *| elem_bytes;

        // SM-generation concurrency policy:
        // - HBM / Hopper / Blackwell (sm80, sm90, sm100, sm120): never throttle via dummy SMEM.
        //   HBM3/HBM3e need >= 12.7-27 KiB/SM in flight (Little's Law), whereas 1 CTA of 64 threads
        //   holds only 8 KiB/SM (3.1% occupancy on SM90/SM100).
        // - GDDR6 Ampere/Ada (sm86, sm89): low BW/SM (~6.8 GB/s/SM on Ada) saturates at ~3 KiB/SM;
        //   capping streaming CTAs/SM once total I/O exceeds half of L2 avoids GDDR6/L2 contention
        //   (measured +4.4% to +6.0% speedup on RTX 6000 Ada).
        const shared_bytes: u32 = switch (gen) {
            .sm80, .sm90, .sm100, .sm120 => 0,
            .sm86, .sm89 => if (active_reads > 0 and dev.l2_cache_bytes > 0 and total_bytes >= dev.l2_cache_bytes / 2) blk: {
                const cap = res.smemCapForCtas(if (active_reads == 1) 4 else 2);
                break :blk if (cap <= dev.max_shared_mem_optin) cap else 0;
            } else 0,
        };

        std.debug.assert(gx > 0);
        std.debug.assert(shared_bytes % 1024 == 0);
        std.debug.assert(shared_bytes <= dev.max_shared_mem_optin);
        return .{
            .kernel = kernel,
            .launch = .{
                .grid = .{ gx, 1, 1 },
                .block = block,
                .shared_bytes = shared_bytes,
                .pdl = res.has_pdl,
            },
        };
    }
};

pub const RandnParams = struct {
    out: host.MutTensor,
    key: i64,
    mean: f64,
    std_dev: f64,
};

pub const randn = struct {
    pub const Params = RandnParams;
    pub const layout_branches = .{
        .out = host.LayoutBranch.caller_shape_and_element,
    };

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
        const et = try eval.requireCallerElement(args.out);
        try eval.requireElementValueIn(et, &.{ .f32, .bf16, .f16, .fp8_e4m3, .fp8_e5m2 });
        const dev = eval.callerDeviceOrDefault(args.out);
        try eval.requireCpuOrCuda(dev);
        return .{
            .out = try eval.bufferFromCaller(args.out, et, dev, .contiguous),
        };
    }

    const Validated = struct {
        dtype: selection.RandnDtype,
        count: u64,
        dims: []const i64,
        addr: u64,
    };

    fn validateOut(out_dl: *const host.DLTensor) !?Validated {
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
        const nbytes = try out_dl.checkedNbytes();
        if (count == 0) return null;
        if (out_dl.data == null) return error.NullPointer;
        const addr = try out_dl.checkedAddr();
        _ = std.math.add(u64, addr, nbytes) catch return error.AddressOverflow;
        return .{ .dtype = dtype, .count = count, .dims = dims, .addr = addr };
    }

    pub fn runCpu(p: Params) !void {
        const out_dl = p.out.dl;
        if (!out_dl.isCpu()) return error.UnsupportedDevice;
        const v = try validateOut(out_dl) orelse return;
        const base: [*]u8 = @ptrFromInt(v.addr);
        fillCpu(v.dtype, base, v.dims, @bitCast(p.key), @floatCast(p.mean), @floatCast(p.std_dev));
    }

    pub const Exec = struct {
        dtype: selection.RandnDtype,
        count: u64,
        dims: []const i64,
        gpu: selection.RandnPlan,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        const out_dl = p.out.dl;
        if (!out_dl.isCuda()) return error.ExpectedCudaTensor;
        const v = try validateOut(out_dl) orelse return null;
        return .{
            .dtype = v.dtype,
            .count = v.count,
            .dims = v.dims,
            .gpu = try selection.selectRandn(env.dev, v.dtype, v.count),
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const seed = host.philox.deriveSeed(@bitCast(p.key), exec.dims);
        try ctx.launch(exec.gpu.kernel, exec.gpu.launch, .{
            .out = p.out.dl.addr(),
            .count = exec.count,
            .k0 = seed.k0,
            .k1 = seed.k1,
            .n0 = seed.n0,
            .n1 = seed.n1,
            .mean = @as(f32, @floatCast(p.mean)),
            .std_dev = @as(f32, @floatCast(p.std_dev)),
        });
    }
};

fn randnDtype(dl: *const host.DLTensor) !selection.RandnDtype {
    if (dl.isF32()) return .f32;
    if (dl.isBf16()) return .bf16;
    if (dl.isF16()) return .f16;
    if (dl.isFp8E4m3()) return .fp8_e4m3;
    if (dl.isFp8E5m2()) return .fp8_e5m2;
    return error.UnsupportedDtype;
}

pub const AxpbyParams = struct {
    x: host.Tensor,
    y: host.Tensor,
    alpha: f64,
    beta: f64,
    out: host.MutTensor,
};

pub const axpby = struct {
    pub const Params = AxpbyParams;

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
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

    pub fn workCounts(p: Params) !host.WorkCounts {
        const n = try p.out.dl.checkedNumel();
        const alpha_f32: f32 = @floatCast(p.alpha);
        const beta_f32: f32 = @floatCast(p.beta);
        const rx: u64 = if (alpha_f32 != 0.0) try p.x.dl.checkedNbytes() else 0;
        const ry: u64 = if (beta_f32 != 0.0) try p.y.dl.checkedNbytes() else 0;
        return .{
            .flop_count = try host.layout.checkedMulU64(3, n),
            .read_bytes = try host.layout.checkedAddU64(rx, ry),
            .write_bytes = try p.out.dl.checkedNbytes(),
            .compute_unit = .none,
        };
    }

    pub const Exec = host.Launch(configs.elementwise.Axpby);
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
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

        const elem: selection.Element = if (out_dl.isBf16()) blk: {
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

        const count = try out_dl.checkedNumel();
        const byte_len = try out_dl.checkedNbytes();
        if (count == 0) return null;

        const alpha_f32: f32 = @floatCast(p.alpha);
        const beta_f32: f32 = @floatCast(p.beta);
        const alpha_nonzero = alpha_f32 != 0.0;
        const beta_nonzero = beta_f32 != 0.0;

        if (out_dl.data == null) return error.NullPointer;
        if (alpha_nonzero and x_dl.data == null) return error.NullPointer;
        if (beta_nonzero and y_dl.data == null) return error.NullPointer;

        const out_ptr = try out_dl.checkedAddr();
        _ = std.math.add(u64, out_ptr, byte_len) catch return error.AddressOverflow;
        if ((out_ptr & 15) != 0) return error.AlignmentRequired;

        // Pass the validated, 16-byte-aligned output address for inactive operands so
        // non-allowzero kernel pointer parameters never receive address zero.
        const x_ptr = if (alpha_nonzero) blk: {
            const addr = try x_dl.checkedAddr();
            _ = std.math.add(u64, addr, byte_len) catch return error.AddressOverflow;
            if ((addr & 15) != 0) return error.AlignmentRequired;
            break :blk addr;
        } else out_ptr;
        const y_ptr = if (beta_nonzero) blk: {
            const addr = try y_dl.checkedAddr();
            _ = std.math.add(u64, addr, byte_len) catch return error.AddressOverflow;
            if ((addr & 15) != 0) return error.AlignmentRequired;
            break :blk addr;
        } else out_ptr;

        if (alpha_nonzero) try checkNoPartialOverlap(out_ptr, x_ptr, byte_len);
        if (beta_nonzero) try checkNoPartialOverlap(out_ptr, y_ptr, byte_len);

        const dev = env.dev;
        const choice = try selection.selectAxpby(
            dev,
            elem,
            count,
            alpha_nonzero,
            beta_nonzero,
            alpha_nonzero and beta_nonzero and x_ptr == y_ptr,
            alpha_nonzero and out_ptr == x_ptr,
            beta_nonzero and out_ptr == y_ptr,
        );

        return .{ .slot = choice.kernel, .config = choice.launch, .args = .{
            .x = x_ptr,
            .y = y_ptr,
            .out = out_ptr,
            .count = count,
            .alpha = alpha_f32,
            .beta = beta_f32,
        } };
    }
    pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
        try exec.submit(ctx);
    }
};

fn sameShape(a: *const host.DLTensor, b: *const host.DLTensor) bool {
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

const random = host.philox;

pub const Dtype = configs.elementwise.randn.Dtype;

inline fn storeElem(comptime dtype: Dtype, ptr: [*]u8, idx: usize, v: f32) void {
    switch (dtype) {
        .f32 => std.mem.writeInt(u32, ptr[idx * 4 ..][0..4], @bitCast(v), .little),
        .bf16 => std.mem.writeInt(u16, ptr[idx * 2 ..][0..2], random.f32ToBf16(v), .little),
        .f16 => std.mem.writeInt(u16, ptr[idx * 2 ..][0..2], random.f32ToF16(v), .little),
        .fp8_e4m3 => ptr[idx] = random.f32ToFp8E4m3(v),
        .fp8_e5m2 => ptr[idx] = random.f32ToFp8E5m2(v),
    }
}

fn fillTyped(
    comptime dtype: Dtype,
    ptr: [*]u8,
    count: u64,
    seed: random.Seed,
    mean: f32,
    std_dev: f32,
) void {
    const philox_key = [2]u32{ seed.k0, seed.k1 };
    const full_quads = count / 4;
    const tail = count % 4;

    var q: u64 = 0;
    while (q < full_quads) : (q += 1) {
        const r = random.philox4x32(.{ @truncate(q), @truncate(q >> 32), seed.n0, seed.n1 }, philox_key);
        const z = random.gaussianQuad(false, r, mean, std_dev);
        const base: usize = @intCast(q * 4);
        inline for (0..4) |i| {
            storeElem(dtype, ptr, base + i, z[i]);
        }
    }
    if (tail > 0) {
        const r = random.philox4x32(.{ @truncate(q), @truncate(q >> 32), seed.n0, seed.n1 }, philox_key);
        const z = random.gaussianQuad(false, r, mean, std_dev);
        const base: usize = @intCast(q * 4);
        for (0..@intCast(tail)) |i| {
            storeElem(dtype, ptr, base + i, z[i]);
        }
    }
}

pub fn fillCpu(
    dtype: Dtype,
    ptr: [*]u8,
    dims: []const i64,
    key: u64,
    mean: f32,
    std_dev: f32,
) void {
    var count: u64 = 1;
    for (dims) |d| {
        if (d <= 0) return;
        count *= @intCast(d);
    }
    if (count == 0) return;

    const seed = random.deriveSeed(key, dims);
    switch (dtype) {
        inline else => |dt| fillTyped(dt, ptr, count, seed, mean, std_dev),
    }
}

pub fn fillCpuCAbi(
    out_data: ?*anyopaque,
    dtype_code: u8,
    dtype_bits: u8,
    ndim: u32,
    shape: ?[*]const i64,
    key: u64,
    mean: f32,
    std_dev: f32,
) c_int {
    const dtype: Dtype = if (dtype_code == host.layout.kDLFloat and dtype_bits == 32)
        .f32
    else if (dtype_code == host.layout.kDLBfloat and dtype_bits == 16)
        .bf16
    else if (dtype_code == host.layout.kDLFloat and dtype_bits == 16)
        .f16
    else if (dtype_code == host.layout.kDLFloat8_e4m3fn and dtype_bits == 8)
        .fp8_e4m3
    else if (dtype_code == host.layout.kDLFloat8_e5m2 and dtype_bits == 8)
        .fp8_e5m2
    else
        return -1;

    if (ndim > 0 and shape == null) return -2;
    const dims: []const i64 = if (ndim == 0) &.{} else shape.?[0..ndim];
    var count: u64 = 1;
    for (dims) |d| {
        if (d < 0) return -2;
        count = std.math.mul(u64, count, @intCast(d)) catch return -2;
    }
    if (count == 0) return 0;
    const elem_bytes: u64 = switch (dtype) {
        .f32 => 4,
        .bf16, .f16 => 2,
        .fp8_e4m3, .fp8_e5m2 => 1,
    };
    const nbytes = std.math.mul(u64, count, elem_bytes) catch return -2;
    const ptr = out_data orelse return -3;
    _ = std.math.add(u64, @intFromPtr(ptr), nbytes) catch return -2;
    fillCpu(dtype, @ptrCast(ptr), dims, key, mean, std_dev);
    return 0;
}

test "elementwise selectors enforce arch support, full work coverage, PDL parity, and grid overflow" {
    const all_arches = [_]u32{ 80, 86, 89, 90, 100, 103, 120, 121 };
    for (all_arches) |arch| {
        const dev = host.DeviceInfo.synthetic(arch, 132);
        const axpby_count: u64 = (1 << 20) + 3; // includes scalar tail beyond full 16B chunks
        const axpby_plan = try selection.selectAxpby(dev, .bf16, axpby_count, true, true, false, false, false);
        const ax_meta = device_table.metadata(axpby_plan.kernel).launch;
        const ax_chunks_covered = @as(u64, axpby_plan.launch.grid[0]) * ax_meta.threads * ax_meta.chunks_per_thread;
        try std.testing.expect(ax_chunks_covered >= axpby_count / 8);
        try std.testing.expectEqual(arch >= 90, axpby_plan.launch.pdl);

        const randn_count: u64 = 4096 * 4096 + 7;
        const randn_plan = try selection.selectRandn(dev, .bf16, randn_count);
        const rn_meta = device_table.metadata(randn_plan.kernel).launch;
        const rn_elems_covered = @as(u64, randn_plan.launch.grid[0]) * rn_meta.threads * rn_meta.chunks_per_thread * 4;
        try std.testing.expect(rn_elems_covered >= randn_count);
        try std.testing.expectEqual(arch >= 90, randn_plan.launch.pdl);

        try std.testing.expectError(error.GridDimOverflow, selection.selectRandn(dev, .f32, @as(u64, std.math.maxInt(i32)) * 256 * 8 + 1));
        try std.testing.expectError(error.GridDimOverflow, selection.selectAxpby(dev, .f32, @as(u64, std.math.maxInt(i32)) * 64 * 4 * 4 + 16, true, true, false, false, false));
    }
    try std.testing.expectError(error.UnsupportedArch, selection.selectRandn(host.DeviceInfo.synthetic(75, 68), .bf16, 1024));
    try std.testing.expectError(error.UnsupportedArch, selection.selectAxpby(host.DeviceInfo.synthetic(75, 68), .bf16, 1024, true, true, false, false, false));
}

test "axpby.plan always supplies valid aligned non-null pointers for inactive operands across all coefficient pairs" {
    const dev89 = host.DeviceInfo.synthetic(89, 142);
    var shape = [_]i64{1027}; // odd count exercises both vector and scalar tail paths
    const mk = struct {
        fn dl(addr: u64, sh: []i64) host.DLTensor {
            return .{
                .data = if (addr == 0) null else @ptrFromInt(addr),
                .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
                .ndim = 1,
                .dtype = .{ .code = host.layout.kDLBfloat, .bits = 16, .lanes = 1 },
                .shape = sh.ptr,
                .strides = null,
                .byte_offset = 0,
            };
        }
    }.dl;
    const x_dl = mk(0x10000, &shape);
    const y_dl = mk(0x20000, &shape);
    const out_dl = mk(0x30000, &shape);
    const null_dl = mk(0, &shape);

    for ([_]f64{ 0.0, 1.5 }) |alpha| {
        for ([_]f64{ 0.0, -0.5 }) |beta| {
            const exec = (try axpby.plan(.{ .dev = dev89 }, .{
                .x = .{ .dl = if (alpha == 0.0) &null_dl else &x_dl },
                .y = .{ .dl = if (beta == 0.0) &null_dl else &y_dl },
                .alpha = alpha,
                .beta = beta,
                .out = .{ .dl = &out_dl },
            })).?;
            try std.testing.expect(exec.args.x != 0 and (exec.args.x & 15) == 0);
            try std.testing.expect(exec.args.y != 0 and (exec.args.y & 15) == 0);
            try std.testing.expectEqual(@as(u64, 0x30000), exec.args.out);
            if (alpha == 0.0) try std.testing.expectEqual(exec.args.out, exec.args.x) else try std.testing.expectEqual(@as(u64, 0x10000), exec.args.x);
            if (beta == 0.0) try std.testing.expectEqual(exec.args.out, exec.args.y) else try std.testing.expectEqual(@as(u64, 0x20000), exec.args.y);
        }
    }
    try std.testing.expectError(error.NullPointer, axpby.plan(.{ .dev = dev89 }, .{
        .x = .{ .dl = &null_dl },
        .y = .{ .dl = &y_dl },
        .alpha = 1.0,
        .beta = 0.0,
        .out = .{ .dl = &out_dl },
    }));
}

test "CPU randn runs without a GPU device, skips zero-length outputs, and overwrites deterministically" {
    const canary: f32 = -999.25;
    var dims = [_]i64{0};
    var data: [4]f32 = @splat(canary);
    var tensor: host.DLTensor = .{ .data = &data, .device = .{ .device_type = host.layout.kDLCPU, .device_id = 0 }, .ndim = 1, .dtype = .{ .code = host.layout.kDLFloat, .bits = 32, .lanes = 1 }, .shape = &dims, .strides = null, .byte_offset = 0 };
    const p: RandnParams = .{ .out = .{ .dl = &tensor }, .key = 37, .mean = 0, .std_dev = 1 };
    try randn.runCpu(p);
    for (data) |v| try std.testing.expectEqual(canary, v);
    dims[0] = data.len;
    try randn.runCpu(p);
    for (data) |v| {
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(v != canary);
    }
    var second: [4]f32 = @splat(canary);
    tensor.data = &second;
    try randn.runCpu(p);
    try std.testing.expectEqualSlices(f32, &data, &second);
    try std.testing.expectEqual(@sizeOf(@TypeOf(data)), host.byteCounts(p).write_bytes);
    try std.testing.expectError(error.ExpectedCudaTensor, randn.plan(.{ .dev = host.DeviceInfo.synthetic(89, 128) }, p));
}
