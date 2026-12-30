//! Host selector, layout contract, planner, and launcher for `pixel_shuffle_varlen` and `pixel_unshuffle_varlen`.

const std = @import("std");
const configs = @import("configs");
const host = @import("host");
const dt = host.device_table;
const kernel_abi = configs.kernel_abi;
const configurations = configs.conv.pixel_shuffle_varlen;

pub const Direction = configurations.Direction;
pub const GridMode = configurations.GridMode;
pub const VectorMode = configurations.VectorMode;

const PixelShuffleAbiScalar = configs.conv.PixelShuffleVarlen(u16);
const PixelShuffleAbiVec8 = configs.conv.PixelShuffleVarlen(@Vector(4, u32));
const max_images: u64 = configurations.max_images;

pub const ShufflePlan = struct {
    kernel: dt.Slots(PixelShuffleAbiScalar),
    launch: dt.LaunchConfig,
    grid_mode: GridMode,
    vec_mode: VectorMode,
    max_resident_ctas_per_sm: u32,
    max_blocks_per_sm: u32,
    max_warps_per_sm: u32,
};

fn resolveKernel(dir: Direction, grid_mode: GridMode, vec_mode: VectorMode) dt.Slots(PixelShuffleAbiScalar) {
    return switch (dir) {
        inline else => |d| switch (grid_mode) {
            inline else => |gm| switch (vec_mode) {
                inline else => |vm| dt.slot(configurations.Key(d, gm, vm)),
            },
        },
    };
}

pub fn selectPixelShuffle(
    dev: dt.DeviceInfo,
    dir: Direction,
    r: u32,
    c_fine: u32,
    uniform_width: u32,
    total_elems: u64,
    a_addr: u64,
    out_addr: u64,
) !ShufflePlan {
    const gen = dev.smGen() orelse return error.UnsupportedArch;
    const res = gen.resources();

    const vec8_a_align = comptime kernel_abi.pointerAlign(PixelShuffleAbiVec8, "a");
    const vec8_out_align = comptime kernel_abi.pointerAlign(PixelShuffleAbiVec8, "out");
    const grid_mode: GridMode = if (uniform_width > 0) .uniform else .varlen;
    const run: u64 = @as(u64, r) * @as(u64, c_fine);
    const can_vec8 = (run > 0) and (run % 8 == 0) and dt.isAligned(a_addr, vec8_a_align) and dt.isAligned(out_addr, vec8_out_align);
    const vec_mode: VectorMode = if (can_vec8) .vec8 else .scalar;

    const kernel = resolveKernel(dir, grid_mode, vec_mode);
    const k_launch = dt.metadata(kernel).launch;
    const threads: u32 = k_launch.threads;
    const items_per_thread: u32 = k_launch.chunks_per_thread;

    // Derive SM-generation CTA residency caps directly from `dev.smGen().?.resources()`:
    // sm80/sm90/sm100: up to 32 blocks / 64 warps per SM;
    // sm86: capped at 16 blocks / 48 warps per SM;
    // sm89/sm120: capped at 24 blocks / 48 warps per SM.
    const warps_per_cta = @max(@as(u32, 1), threads / 32);
    const warp_limited_ctas = res.max_warps_per_sm / warps_per_cta;
    const max_resident_ctas = @min(res.maxCtasForThreads(threads), @min(res.max_blocks_per_sm, warp_limited_ctas));

    const block: [3]u32 = .{ threads, 1, 1 };
    if (total_elems == 0) {
        return .{
            .kernel = kernel,
            .launch = .{
                .grid = .{ 0, 1, 1 },
                .block = block,
                .shared_bytes = 0,
                .pdl = res.has_pdl,
            },
            .grid_mode = grid_mode,
            .vec_mode = vec_mode,
            .max_resident_ctas_per_sm = max_resident_ctas,
            .max_blocks_per_sm = res.max_blocks_per_sm,
            .max_warps_per_sm = res.max_warps_per_sm,
        };
    }

    const elems_per_item: u64 = if (vec_mode == .vec8) 8 else 1;
    const total_items: u64 = total_elems / elems_per_item;
    const items_per_cta: u64 = @as(u64, threads) * @as(u64, items_per_thread);
    const gx = try dt.toGridDim(dt.ceilDiv(total_items, items_per_cta));

    // On GDDR6 sm86 (6 MiB L2, 16 blocks/SM) when streaming working sets exceed L2, cap
    // resident uniform CTAs via dynamic SMEM to curb L2/GDDR thrashing. HBM and large-L2
    // targets (sm80/sm89/sm90/sm100/sm120) stay unthrottled at full hardware residency.
    const total_bytes: u64 = total_elems *| 4;
    const shared_bytes: u32 = switch (gen) {
        .sm86 => if (grid_mode == .uniform and dev.l2_cache_bytes > 0 and total_bytes >= dev.l2_cache_bytes)
            res.smemCapForCtas(@min(max_resident_ctas, @as(u32, 4)))
        else
            0,
        .sm80, .sm89, .sm90, .sm100, .sm120 => 0,
    };

    return .{
        .kernel = kernel,
        .launch = .{
            .grid = .{ gx, 1, 1 },
            .block = block,
            .shared_bytes = shared_bytes,
            .pdl = res.has_pdl,
        },
        .grid_mode = grid_mode,
        .vec_mode = vec_mode,
        .max_resident_ctas_per_sm = max_resident_ctas,
        .max_blocks_per_sm = res.max_blocks_per_sm,
        .max_warps_per_sm = res.max_warps_per_sm,
    };
}

pub const ShuffleParams = struct {
    a: host.Tensor,
    image_sizes: host.Tensor,
    block_size: host.Dim,
    uniform_width: i64,
    out: host.MutTensor,
};

fn validateCommonInputs(eval: anytype, args: anytype) !void {
    try eval.requireCuda(args.a);
    try eval.requireSameCudaDevice(args.a, args.image_sizes);
    try eval.requireRank(args.a, 2);
    try eval.requireRank(args.image_sizes, 2);
    try eval.requireElement(args.a, .bf16, error.InvalidDtype);
    try eval.requireElement(args.image_sizes, .i32, error.InvalidDtype);
    try eval.requirePositive(eval.axis(args.image_sizes, 0), error.InvalidBatch);
    try eval.requireExtentLe(eval.axis(args.image_sizes, 0), eval.constant(max_images), error.InvalidBatch);
    try eval.requireExtentEq(eval.axis(args.image_sizes, 1), eval.constant(2));
    try eval.requirePositive(args.block_size, error.InvalidBlockSize);
    if (comptime !@TypeOf(eval.*).is_symbolic) {
        if (args.uniform_width < 0) return error.InvalidShape;
    }
}

fn planShuffle(comptime dir: Direction, env: host.PlanEnv, p: ShuffleParams) !?host.Launch(PixelShuffleAbiScalar) {
    const a_dl = p.a.dl;
    const sizes_dl = p.image_sizes.dl;
    const out_dl = p.out.dl;

    if (!a_dl.isCuda() or !sizes_dl.isCuda() or !out_dl.isCuda()) return error.ExpectedCudaTensor;
    const dev_id = a_dl.device.device_id;
    if (sizes_dl.device.device_id != dev_id or out_dl.device.device_id != dev_id) return error.DeviceMismatch;

    if (a_dl.ndim != 2 or sizes_dl.ndim != 2 or out_dl.ndim != 2) return error.InvalidRank;
    if (!a_dl.isBf16() or !out_dl.isBf16() or !sizes_dl.isI32()) return error.InvalidDtype;
    if (!a_dl.isContiguous() or !sizes_dl.isContiguous() or !out_dl.isContiguous()) return error.ExpectedContiguous;

    const num_images_u64 = sizes_dl.dim(0);
    if (num_images_u64 == 0 or num_images_u64 > max_images) return error.InvalidBatch;
    if (sizes_dl.dim(1) != 2) return error.ShapeMismatch;

    const block_size = @backingInt(p.block_size);
    if (block_size <= 0 or block_size > std.math.maxInt(u32)) return error.InvalidBlockSize;
    if (p.uniform_width < 0 or p.uniform_width > std.math.maxInt(u32)) return error.InvalidShape;

    const r: u32 = @intCast(block_size);
    const r2: u64 = std.math.mul(u64, r, r) catch return error.ShapeOverflow;
    const uniform_width: u32 = @intCast(p.uniform_width);

    const a_rows = a_dl.dim(0);
    const a_cols = a_dl.dim(1);
    const out_rows = out_dl.dim(0);
    const out_cols = out_dl.dim(1);

    const m_fine: u64 = switch (dir) {
        .to_fine => std.math.mul(u64, a_rows, r2) catch return error.ShapeOverflow,
        .to_coarse => a_rows,
    };
    const c_fine_u64: u64 = switch (dir) {
        .to_fine => blk: {
            if (a_cols % r2 != 0) return error.InvalidShape;
            const cf = a_cols / r2;
            if (out_rows != m_fine or out_cols != cf) return error.ShapeMismatch;
            break :blk cf;
        },
        .to_coarse => blk: {
            if (a_rows % r2 != 0) return error.InvalidShape;
            const mc = a_rows / r2;
            const cc = std.math.mul(u64, a_cols, r2) catch return error.ShapeOverflow;
            if (out_rows != mc or out_cols != cc) return error.ShapeMismatch;
            break :blk a_cols;
        },
    };

    if (m_fine > std.math.maxInt(u32) or c_fine_u64 > std.math.maxInt(u32)) return error.ShapeOverflow;
    const total_elems = std.math.mul(u64, a_rows, a_cols) catch return error.ShapeOverflow;
    if (total_elems == 0) return null;

    const c_fine: u32 = @intCast(c_fine_u64);
    const a_ptr = a_dl.addr();
    const out_ptr = out_dl.addr();
    const sizes_ptr = sizes_dl.addr();
    if (a_ptr == 0 or out_ptr == 0 or sizes_ptr == 0) return error.NullPointer;
    if (a_ptr == out_ptr) return error.OverlappingTensors;
    if (!dt.isAligned(a_ptr, kernel_abi.pointerAlign(PixelShuffleAbiScalar, "a")) or
        !dt.isAligned(out_ptr, kernel_abi.pointerAlign(PixelShuffleAbiScalar, "out")) or
        !dt.isAligned(sizes_ptr, kernel_abi.pointerAlign(PixelShuffleAbiScalar, "image_sizes")))
    {
        return error.AlignmentRequired;
    }

    const choice = try selectPixelShuffle(
        env.dev,
        dir,
        r,
        c_fine,
        uniform_width,
        total_elems,
        a_ptr,
        out_ptr,
    );

    return .{
        .slot = choice.kernel,
        .config = choice.launch,
        .args = .{
            .a = a_ptr,
            .out = out_ptr,
            .image_sizes = sizes_ptr,
            .num_images = @intCast(num_images_u64),
            .r = r,
            .c_fine = c_fine,
            .uniform_width = uniform_width,
            .total_elems = total_elems,
        },
    };
}

pub const pixel_shuffle_varlen = struct {
    pub const Params = ShuffleParams;
    pub const allocate_workspace = false;
    pub const Exec = host.Launch(PixelShuffleAbiScalar);

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
        try validateCommonInputs(eval, args);
        const r2 = eval.mul(args.block_size, args.block_size);
        const m_fine = eval.mul(eval.axis(args.a, 0), r2);
        const c_fine = try eval.requireDivisibleBy(eval.axis(args.a, 1), r2, error.InvalidShape);
        return .{
            .out = eval.buffer(&.{ m_fine, c_fine }, eval.elementLit(.bf16), eval.deviceOf(args.a), .contiguous),
        };
    }

    pub fn workCounts(p: Params) host.WorkCounts {
        return .{
            .flop_count = 0,
            .read_bytes = p.a.dl.nbytes(),
            .write_bytes = p.out.dl.nbytes(),
            .compute_unit = .none,
        };
    }

    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        return planShuffle(.to_fine, env, p);
    }

    pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
        try exec.submit(ctx);
    }
};

pub const pixel_unshuffle_varlen = struct {
    pub const Params = ShuffleParams;
    pub const allocate_workspace = false;
    pub const Exec = host.Launch(PixelShuffleAbiScalar);

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
        try validateCommonInputs(eval, args);
        const r2 = eval.mul(args.block_size, args.block_size);
        const m_coarse = try eval.requireDivisibleBy(eval.axis(args.a, 0), r2, error.InvalidShape);
        const c_coarse = eval.mul(eval.axis(args.a, 1), r2);
        return .{
            .out = eval.buffer(&.{ m_coarse, c_coarse }, eval.elementLit(.bf16), eval.deviceOf(args.a), .contiguous),
        };
    }

    pub fn workCounts(p: Params) host.WorkCounts {
        return .{
            .flop_count = 0,
            .read_bytes = p.a.dl.nbytes(),
            .write_bytes = p.out.dl.nbytes(),
            .compute_unit = .none,
        };
    }

    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        return planShuffle(.to_coarse, env, p);
    }

    pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
        try exec.submit(ctx);
    }
};

test "pixel_shuffle_varlen and pixel_unshuffle_varlen layouts, specialization, and SM80 vs SM86 vs SM89/SM120 residency" {
    const tensor = host.HostLayoutEvaluator.TensorDescriptor.init;

    try std.testing.expect(!pixel_shuffle_varlen.allocate_workspace);
    try std.testing.expect(!pixel_unshuffle_varlen.allocate_workspace);

    const dev89 = dt.DeviceInfo.synthetic(89, 142);
    const shuf_out = try host.resolveHostOutputLayouts(pixel_shuffle_varlen, dev89, .{
        .a = tensor(&.{ 16384, 192 }, .bf16),
        .image_sizes = tensor(&.{ 1, 2 }, .i32),
        .block_size = 8,
        .uniform_width = 128,
    });
    try std.testing.expectEqualSlices(u64, &.{ 1048576, 3 }, shuf_out.out.dims());

    const unshuf_out = try host.resolveHostOutputLayouts(pixel_unshuffle_varlen, dev89, .{
        .a = tensor(&.{ 1048576, 3 }, .bf16),
        .image_sizes = tensor(&.{ 1, 2 }, .i32),
        .block_size = 8,
        .uniform_width = 128,
    });
    try std.testing.expectEqualSlices(u64, &.{ 16384, 192 }, unshuf_out.out.dims());

    try std.testing.expectError(error.InvalidShape, host.resolveHostOutputLayouts(pixel_shuffle_varlen, dev89, .{
        .a = tensor(&.{ 16, 10 }, .bf16),
        .image_sizes = tensor(&.{ 1, 2 }, .i32),
        .block_size = 2,
        .uniform_width = 4,
    }));
    try std.testing.expectError(error.InvalidShape, host.resolveHostOutputLayouts(pixel_unshuffle_varlen, dev89, .{
        .a = tensor(&.{ 15, 3 }, .bf16),
        .image_sizes = tensor(&.{ 1, 2 }, .i32),
        .block_size = 2,
        .uniform_width = 4,
    }));
    try std.testing.expectError(error.InvalidBlockSize, host.resolveHostOutputLayouts(pixel_shuffle_varlen, dev89, .{
        .a = tensor(&.{ 16, 12 }, .bf16),
        .image_sizes = tensor(&.{ 1, 2 }, .i32),
        .block_size = 0,
        .uniform_width = 4,
    }));
    try std.testing.expectError(error.InvalidBatch, host.resolveHostOutputLayouts(pixel_shuffle_varlen, dev89, .{
        .a = tensor(&.{ 16, 12 }, .bf16),
        .image_sizes = tensor(&.{ 0, 2 }, .i32),
        .block_size = 2,
        .uniform_width = 4,
    }));

    var seen_ids: [8]u16 = undefined;
    var kidx: usize = 0;
    for ([_]Direction{ .to_fine, .to_coarse }) |dir| {
        for ([_]u32{ 128, 0 }) |uw| {
            for ([_]u32{ 8, 2 }) |r| {
                const p = try selectPixelShuffle(dev89, dir, r, 3, uw, 1024 * 12, 0x1000, 0x2000);
                try std.testing.expectEqual(if (r == 8) VectorMode.vec8 else VectorMode.scalar, p.vec_mode);
                try std.testing.expectEqual(if (uw > 0) GridMode.uniform else GridMode.varlen, p.grid_mode);
                seen_ids[kidx] = @backingInt(p.kernel);
                kidx += 1;
            }
        }
    }
    for (0..seen_ids.len) |i| {
        for (i + 1..seen_ids.len) |j| {
            try std.testing.expect(seen_ids[i] != seen_ids[j]);
        }
    }

    const dev80 = dt.DeviceInfo.synthetic(80, 108);
    const dev86 = dt.DeviceInfo.synthetic(86, 82);
    const dev120 = dt.DeviceInfo.synthetic(120, 170);

    const p80 = try selectPixelShuffle(dev80, .to_coarse, 8, 3, 256, 256 * 256 * 192, 0x1000, 0x2000);
    const p86 = try selectPixelShuffle(dev86, .to_coarse, 8, 3, 256, 256 * 256 * 192, 0x1000, 0x2000);
    const p89 = try selectPixelShuffle(dev89, .to_coarse, 8, 3, 256, 256 * 256 * 192, 0x1000, 0x2000);
    const p120 = try selectPixelShuffle(dev120, .to_coarse, 8, 3, 256, 256 * 256 * 192, 0x1000, 0x2000);

    try std.testing.expectEqual(@as(u32, 32), p80.max_blocks_per_sm);
    try std.testing.expectEqual(@as(u32, 64), p80.max_warps_per_sm);
    try std.testing.expectEqual(@as(u32, 32), p80.max_resident_ctas_per_sm);
    try std.testing.expectEqual(@as(u32, 0), p80.launch.shared_bytes);
    try std.testing.expect(!p80.launch.pdl);

    try std.testing.expectEqual(@as(u32, 16), p86.max_blocks_per_sm);
    try std.testing.expectEqual(@as(u32, 48), p86.max_warps_per_sm);
    try std.testing.expectEqual(@as(u32, 16), p86.max_resident_ctas_per_sm);
    try std.testing.expect(p86.launch.shared_bytes > 0);
    try std.testing.expect(!p86.launch.pdl);

    try std.testing.expectEqual(@as(u32, 24), p89.max_blocks_per_sm);
    try std.testing.expectEqual(@as(u32, 48), p89.max_warps_per_sm);
    try std.testing.expectEqual(@as(u32, 24), p89.max_resident_ctas_per_sm);
    try std.testing.expectEqual(@as(u32, 0), p89.launch.shared_bytes);
    try std.testing.expect(!p89.launch.pdl);

    try std.testing.expectEqual(@as(u32, 24), p120.max_blocks_per_sm);
    try std.testing.expectEqual(@as(u32, 48), p120.max_warps_per_sm);
    try std.testing.expectEqual(@as(u32, 24), p120.max_resident_ctas_per_sm);
    try std.testing.expectEqual(@as(u32, 0), p120.launch.shared_bytes);
    try std.testing.expect(p120.launch.pdl);
}
