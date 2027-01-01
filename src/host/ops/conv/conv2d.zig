//! Pure-CPU selector, layout contract, planner, and launcher for `conv2d_varlen` forward.
//! Exposes `planConv2dRaw` and `runConv2dRaw` so backward (`conv2d_varlen_bwd`) reuses the
//! forward MMA kernels directly on flipped workspace weights for `grad_a` and `grad_skip`.

const std = @import("std");
const configs = @import("configs");
const host = @import("host");
const dt = host.device_table;
const kernel_abi = configs.kernel_abi;
const cfg = configs.conv.conv2d_varlen;

pub const ConvLayout = configs.conv.ConvLayout;
pub const ConvActivation = configs.conv.ConvActivation;

pub const Plan = struct {
    kernel: dt.Slots(configs.conv.Conv2dVarlen),
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    tiles_m: u32,
    tiles_n: u32,
    panel: u32,
    by_columns: u32,
    launch: dt.LaunchConfig,
    total_workspace_bytes: u64 = 0,
};

fn k3KernelSlot(
    a_layout: ConvLayout,
    out_layout: ConvLayout,
    activation: ConvActivation,
    tiling_idx: usize,
) dt.Slots(configs.conv.Conv2dVarlen) {
    inline for (cfg.all_layouts) |al| {
        if (a_layout == al) {
            inline for (cfg.all_layouts) |ol| {
                if (out_layout == ol) {
                    inline for (std.enums.values(ConvActivation)) |act| {
                        if (activation == act) {
                            inline for (cfg.k3_tilings, 0..) |tiling, ti| {
                                if (tiling_idx == ti) {
                                    return dt.slot(cfg.Key(al, ol, act, tiling));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    unreachable;
}

const RasterChoice = struct {
    panel: u32,
    by_columns: u32,
};

/// Chooses serpentine L2 rasterization `(panel, by_columns)` sized to `dev.l2_cache_bytes`.
/// Small-L2 GPUs (`sm86`, `6 MiB`) clamp `panel` tightly while large-L2 GPUs
/// (`sm80/89/90/100/120`) sweep wider panels without thrashing L2.
fn chooseConvRaster(
    dev: dt.DeviceInfo,
    res: dt.ArchResources,
    tiles_m: u32,
    tiles_n: u32,
    tile_m: u32,
    tile_n: u32,
    c_in: u32,
) RasterChoice {
    if (tiles_m <= 1 or tiles_n <= 1) return .{ .panel = 1, .by_columns = 0 };
    const l2_bytes: u64 = if (dev.l2_cache_bytes > 0) dev.l2_cache_bytes else res.default_l2_bytes;
    const budget: u64 = (l2_bytes * 3) / 5;
    const row_bytes_a: u64 = @max(@as(u64, 1), @as(u64, tile_m) * @max(@as(u32, 1), c_in) * 2);
    const row_bytes_b: u64 = @max(@as(u64, 1), @as(u64, tile_n) * @max(@as(u32, 1), c_in) * 9 * 2);
    const wave: u64 = @max(@as(u64, 1), dev.sm_count);

    var best_panel: u32 = 1;
    var best_by_col: u32 = 0;
    var best_score: f64 = std.math.inf(f64);
    var best_ws: u64 = std.math.maxInt(u64);

    for ([_]u32{ 0, 1 }) |by_col| {
        const major_tiles = if (by_col == 1) tiles_n else tiles_m;
        const other_tiles = if (by_col == 1) tiles_m else tiles_n;
        const panel_bytes = if (by_col == 1) row_bytes_b else row_bytes_a;
        const other_bytes = if (by_col == 1) row_bytes_a else row_bytes_b;

        const max_p: u32 = @max(@as(u32, 1), @min(major_tiles, @as(u32, 64)));
        var p: u32 = 1;
        while (p <= max_p) : (p += 1) {
            const ws: u64 = @as(u64, p) * panel_bytes + other_bytes;
            if (ws > budget and p > 1) break;
            const panels = dt.ceilDiv(major_tiles, p);
            const total_reads: f64 = @as(f64, @floatFromInt(major_tiles)) * @as(f64, @floatFromInt(panel_bytes)) +
                @as(f64, @floatFromInt(panels)) * @as(f64, @floatFromInt(other_tiles)) * @as(f64, @floatFromInt(other_bytes));
            const aligned_bonus: f64 = if ((@as(u64, p) * other_tiles) % wave == 0) 0.96 else 1.0;
            const score = total_reads * aligned_bonus;
            if (score < best_score or (score == best_score and ws < best_ws)) {
                best_score = score;
                best_ws = ws;
                best_panel = p;
                best_by_col = by_col;
            }
        }
    }
    return .{ .panel = best_panel, .by_columns = best_by_col };
}

pub fn selectConv2d(
    dev: dt.DeviceInfo,
    kernel: u32,
    a_layout: ConvLayout,
    out_layout: ConvLayout,
    activation: ConvActivation,
    _: bool,
    _: bool,
    _: u64,
    tile_count: u64,
    c_in: u32,
    c_out: u32,
) !Plan {
    const gen = dev.smGen() orelse return error.UnsupportedArch;
    const res = gen.resources();
    if (kernel != 3) return error.UnsupportedKernelSize;
    if (c_out == 0) return error.InvalidShape;

    const tiles_m = try dt.toU32(tile_count);
    const max_smem = @min(dev.max_shared_mem_optin, res.smem_optin);
    const sms = @max(@as(u32, 1), dev.sm_count);

    // Filter candidates by SM opt-in SMEM (`160 KiB` unlocked only on
    // `sm80/90/100`, excluded on `99 KiB` `sm86/89/120`), then score by wave-quantized
    // per-SM column work, A-gather reuse, and multi-CTA latency hiding.
    var best_idx: ?usize = null;
    var best_cost: f64 = std.math.inf(f64);

    for (cfg.k3_tilings, 0..) |tiling, idx| {
        const smem = tiling.sharedBytes();
        if (smem > max_smem) continue;

        const tn = dt.ceilDiv(c_out, tiling.tile_n);
        const ctas: u64 = @as(u64, tiles_m) * tn;

        // Unlock `128x256x16` only when `c_out >= 256` and grid fills `sm_count`.
        if (tiling.tile_n == 256 and (c_out < 256 or ctas < sms)) continue;

        const ctas_by_threads = res.maxCtasForThreads(tiling.threads());
        const ctas_by_smem = res.smem_per_sm / (smem + 1024);
        const ctas_per_sm = @max(@as(u32, 1), @min(ctas_by_threads, ctas_by_smem));
        const warps_per_sm = ctas_per_sm * (tiling.threads() / 32);

        const max_ctas_per_sm = dt.ceilDiv(ctas, sms);
        const avg_ctas_per_sm: f64 = @as(f64, @floatFromInt(ctas)) / @as(f64, @floatFromInt(sms));
        const eff_cols_per_sm: f64 = (0.75 * @as(f64, @floatFromInt(max_ctas_per_sm)) + 0.25 * avg_ctas_per_sm) *
            @as(f64, @floatFromInt(tiling.tile_n));
        // Wider N tiles reuse gathered A taps across more output channels.
        const reuse_factor: f64 = 1.0 + 48.0 / @as(f64, @floatFromInt(tiling.tile_n));
        // Reward genuinely higher resident warp counts (> 8 warps/SM, e.g. 2 CTAs of 8 warps on SM80+).
        const occ_factor: f64 = if (warps_per_sm >= 16)
            (if (res.mem_class == .gddr) 0.92 else 0.94)
        else if (warps_per_sm >= 12)
            (if (res.mem_class == .gddr) 0.95 else 0.96)
        else
            1.0;

        const cost = eff_cols_per_sm * reuse_factor * occ_factor;
        if (cost < best_cost) {
            best_cost = cost;
            best_idx = idx;
        }
    }

    const chosen_idx = best_idx orelse return error.UnsupportedOnArch;
    const chosen = cfg.k3_tilings[chosen_idx];
    const tiles_n = dt.ceilDiv(c_out, chosen.tile_n);
    const total_ctas = try std.math.mul(u64, tiles_m, tiles_n);
    const grid_x = try dt.toGridDim(@max(@as(u64, 1), total_ctas));
    const raster = chooseConvRaster(dev, res, tiles_m, tiles_n, chosen.tile_m, chosen.tile_n, c_in);
    std.debug.assert(chosen.sharedBytes() <= max_smem);
    std.debug.assert(@as(u64, tiles_n) * chosen.tile_n >= c_out);

    return .{
        .kernel = k3KernelSlot(a_layout, out_layout, activation, chosen_idx),
        .tile_m = chosen.tile_m,
        .tile_n = chosen.tile_n,
        .tile_k = chosen.tile_k,
        .tiles_m = tiles_m,
        .tiles_n = tiles_n,
        .panel = raster.panel,
        .by_columns = raster.by_columns,
        .launch = .{
            .grid = .{ grid_x, 1, 1 },
            .block = .{ chosen.threads(), 1, 1 },
            .shared_bytes = chosen.sharedBytes(),
            .pdl = res.has_pdl,
        },
        .total_workspace_bytes = 0,
    };
}

pub const Conv2dParams = struct {
    a: host.Tensor,
    weight: host.Tensor,
    skip: ?host.Tensor,
    image_sizes: host.Tensor,
    kernel: host.Dim,
    a_layout: ConvLayout,
    a_block_size: host.Dim,
    out_layout: ConvLayout,
    out_block_size: host.Dim,
    activation: ConvActivation,
    pixels: host.Dim,
    tile_count: host.Dim,
    uniform_h: i64,
    uniform_w: i64,
    out: host.MutTensor,
    pre_act: ?host.MutTensor,
};

pub const RawLaunchArgs = struct {
    a: u64,
    weight: u64,
    skip: u64 = 0,
    out: u64,
    pre_act: u64 = 0,
    image_sizes: u64,
    num_images: u32,
    pixels: u64,
    tile_count: u64,
    kernel: u32,
    a_layout: ConvLayout,
    a_block_size: u32,
    out_layout: ConvLayout,
    out_block_size: u32,
    activation: ConvActivation = .none,
    c_a_seen: u32,
    c_b: u32 = 0,
    c_out: u32,
    uniform_h: u32 = 0,
    uniform_w: u32 = 0,
};

pub const RawExec = struct {
    choice: Plan,
    args: RawLaunchArgs,
    c_in: u32,
};

const max_kernel_pixels: u64 = std.math.maxInt(i32);
const max_kernel_c_in: u64 = std.math.maxInt(u32) / 18;
const max_kernel_c_out: u64 = std.math.maxInt(u32) - 256;

const ValidatedGeometry = struct {
    a_r2: u64,
    out_r2: u64,
    a_rows: u64,
    out_rows: u64,
};

fn validateConv2dGeometry(
    kernel: u64,
    a_layout: ConvLayout,
    a_r: u64,
    out_layout: ConvLayout,
    out_r: u64,
    num_images: u64,
    pixels: u64,
    uniform_h: i64,
    uniform_w: i64,
) !ValidatedGeometry {
    if (kernel != 3) return error.UnsupportedKernelSize;
    if (a_r == 0 or out_r == 0) return error.InvalidBlockSize;
    if (a_layout == .rows and a_r != 1) return error.InvalidBlockSize;
    if (out_layout == .rows and out_r != 1) return error.InvalidBlockSize;
    if (num_images == 0) return error.InvalidShape;
    if (num_images > std.math.maxInt(u32)) return error.ShapeOverflow;
    if (uniform_h < 0 or uniform_w < 0) return error.InvalidShape;
    if ((uniform_h == 0) != (uniform_w == 0)) return error.InvalidShape;
    if (uniform_h > std.math.maxInt(u32) or uniform_w > std.math.maxInt(u32)) return error.ShapeOverflow;

    // `conv2d_varlen_sm80` stores per-tile `row0`, `a0`, `out0` in `u32` and computes
    // signed `skip_center + dy * w + dx` in `i32`.
    if (pixels > max_kernel_pixels) return error.ShapeOverflow;

    const a_r2 = std.math.mul(u64, a_r, a_r) catch return error.ShapeOverflow;
    const out_r2 = std.math.mul(u64, out_r, out_r) catch return error.ShapeOverflow;
    if (a_r2 > std.math.maxInt(u32) or out_r2 > std.math.maxInt(u32)) return error.ShapeOverflow;

    const a_rows = switch (a_layout) {
        .rows => pixels,
        .space_to_depth => blk: {
            if (pixels % a_r2 != 0) return error.InvalidShape;
            break :blk pixels / a_r2;
        },
        .depth_to_space => std.math.mul(u64, pixels, a_r2) catch return error.ShapeOverflow,
    };
    const out_rows = switch (out_layout) {
        .rows => pixels,
        .space_to_depth => blk: {
            if (pixels % out_r2 != 0) return error.InvalidShape;
            break :blk pixels / out_r2;
        },
        .depth_to_space => std.math.mul(u64, pixels, out_r2) catch return error.ShapeOverflow,
    };
    if (a_rows > std.math.maxInt(u32) or out_rows > std.math.maxInt(u32)) return error.ShapeOverflow;

    if (uniform_h > 0) {
        const uh: u64 = @intCast(uniform_h);
        const uw: u64 = @intCast(uniform_w);
        const img_pixels = std.math.mul(u64, uh, uw) catch return error.ShapeOverflow;
        const expected_pixels = std.math.mul(u64, num_images, img_pixels) catch return error.ShapeOverflow;
        if (expected_pixels != pixels) return error.InvalidShape;
        if (a_layout == .space_to_depth and (uh % a_r != 0 or uw % a_r != 0)) {
            return error.InvalidShape;
        }
        if (out_layout == .space_to_depth and (uh % out_r != 0 or uw % out_r != 0)) {
            return error.InvalidShape;
        }
    }

    return .{
        .a_r2 = a_r2,
        .out_r2 = out_r2,
        .a_rows = a_rows,
        .out_rows = out_rows,
    };
}

pub fn planConv2dRaw(dev: dt.DeviceInfo, args: RawLaunchArgs) !?RawExec {
    const geom = try validateConv2dGeometry(
        args.kernel,
        args.a_layout,
        args.a_block_size,
        args.out_layout,
        args.out_block_size,
        args.num_images,
        args.pixels,
        args.uniform_h,
        args.uniform_w,
    );
    if (args.c_a_seen == 0) return error.InvalidShape;
    const c_in_u64 = std.math.add(u64, args.c_a_seen, args.c_b) catch return error.ShapeOverflow;
    if (c_in_u64 > max_kernel_c_in) return error.ShapeOverflow;
    if (args.c_out > max_kernel_c_out) return error.ShapeOverflow;
    if (args.a_layout == .depth_to_space and (args.c_a_seen % geom.a_r2) != 0) return error.InvalidShape;
    if (args.out_layout == .depth_to_space and (args.c_out % geom.out_r2) != 0) return error.InvalidShape;
    if (args.pixels == 0 or args.tile_count == 0 or args.c_out == 0) return null;
    if (args.a == 0 or args.weight == 0 or args.out == 0 or args.image_sizes == 0) return error.NullPointer;
    if (args.c_b > 0 and args.skip == 0) return error.NullPointer;
    const c_in: u32 = @intCast(c_in_u64);
    const choice = try selectConv2d(
        dev,
        args.kernel,
        args.a_layout,
        args.out_layout,
        args.activation,
        args.skip != 0 and args.c_b > 0,
        args.pre_act != 0,
        args.pixels,
        args.tile_count,
        c_in,
        args.c_out,
    );
    return .{
        .choice = choice,
        .args = args,
        .c_in = c_in,
    };
}

pub fn runConv2dRaw(ctx: host.Context, exec: RawExec) !void {
    const choice = exec.choice;
    const args = exec.args;
    try ctx.launch(choice.kernel, choice.launch, .{
        .a = args.a,
        .weight = args.weight,
        .skip = args.skip,
        .out = args.out,
        .pre_act = args.pre_act,
        .image_sizes = args.image_sizes,
        .num_images = args.num_images,
        .total_tiles = choice.tiles_m,
        .c_a_seen = args.c_a_seen,
        .c_b = args.c_b,
        .c_out = args.c_out,
        .a_r = args.a_block_size,
        .out_r = args.out_block_size,
        .uniform_h = args.uniform_h,
        .uniform_w = args.uniform_w,
        .panel = choice.panel,
        .by_columns = choice.by_columns,
    });
}

fn requireContiguousAligned(dl: *const host.DLTensor, alignment: u64) !void {
    if (!dl.isContiguous()) return error.ExpectedContiguous;
    if (dl.numel() == 0) return;
    if (dl.addr() == 0) return error.NullPointer;
    if (dl.addr() % alignment != 0) return error.AlignmentRequired;
}

pub const conv2d_varlen = struct {
    pub const Params = Conv2dParams;
    pub const allocate_workspace = false;
    pub const layout_branches = .{
        .out_layout = host.LayoutBranch.enum_values,
        .pre_act = host.LayoutBranch.presence,
    };
    pub const Exec = RawExec;

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.a);
        try eval.requireSameCudaDevice(args.a, args.weight);
        try eval.requireSameCudaDevice(args.a, args.image_sizes);
        try eval.requireRank(args.a, 2);
        try eval.requireRank(args.weight, 4);
        try eval.requireRank(args.image_sizes, 2);
        try eval.requireElement(args.a, .bf16, error.InvalidDtype);
        try eval.requireElement(args.weight, .bf16, error.InvalidDtype);
        try eval.requireElement(args.image_sizes, .i32, error.InvalidDtype);
        try eval.requireExtentEq(eval.axis(args.image_sizes, 1), eval.constant(2));
        try eval.requirePositive(eval.axis(args.image_sizes, 0), error.InvalidShape);
        try eval.requireExtentEq(eval.axis(args.weight, 2), args.kernel);
        try eval.requireExtentEq(eval.axis(args.weight, 3), args.kernel);
        try eval.requirePositive(args.a_block_size, error.InvalidBlockSize);
        try eval.requirePositive(args.out_block_size, error.InvalidBlockSize);
        try eval.requirePositive(args.tile_count, error.InvalidShape);

        const c_out = eval.axis(args.weight, 0);
        const out_r = args.out_block_size;
        const out_r2 = eval.mul(out_r, out_r);
        const out_rows = switch (args.out_layout) {
            .rows => args.pixels,
            .space_to_depth => try eval.requireDivisibleBy(args.pixels, out_r2, error.InvalidShape),
            .depth_to_space => eval.mul(args.pixels, out_r2),
        };
        const out_cols = switch (args.out_layout) {
            .rows => c_out,
            .space_to_depth => eval.mul(c_out, out_r2),
            .depth_to_space => try eval.requireDivisibleBy(c_out, out_r2, error.InvalidShape),
        };

        if (comptime !@TypeOf(eval.*).is_symbolic) {
            const num_images = eval.axis(args.image_sizes, 0);
            const geom = try validateConv2dGeometry(
                args.kernel,
                args.a_layout,
                args.a_block_size,
                args.out_layout,
                args.out_block_size,
                num_images,
                args.pixels,
                args.uniform_h,
                args.uniform_w,
            );
            try eval.requireExtentEq(eval.axis(args.a, 0), geom.a_rows);

            const a_cols = eval.axis(args.a, 1);
            const c_a_seen = switch (args.a_layout) {
                .rows => a_cols,
                .space_to_depth => blk: {
                    if (a_cols % geom.a_r2 != 0) return error.InvalidShape;
                    break :blk a_cols / geom.a_r2;
                },
                .depth_to_space => std.math.mul(u64, a_cols, geom.a_r2) catch return error.ShapeOverflow,
            };
            if (c_a_seen == 0) return error.InvalidShape;

            var c_b: u64 = 0;
            if (args.skip) |sk| {
                try eval.requireSameCudaDevice(args.a, sk);
                try eval.requireRank(sk, 2);
                try eval.requireElement(sk, .bf16, error.InvalidDtype);
                try eval.requireExtentEq(eval.axis(sk, 0), args.pixels);
                c_b = eval.axis(sk, 1);
            }
            const c_in = std.math.add(u64, c_a_seen, c_b) catch return error.ShapeOverflow;
            try eval.requireExtentEq(eval.axis(args.weight, 1), c_in);
            if (c_in > max_kernel_c_in) return error.ShapeOverflow;
            if (c_out > max_kernel_c_out) return error.ShapeOverflow;
            _ = try eval.requireU32(args.tile_count);
        }

        const dev = eval.deviceOf(args.a);
        const out_buf = eval.buffer(&.{ out_rows, out_cols }, eval.elementLit(.bf16), dev, .contiguous);
        const pre_act_buf = if (args.pre_act.presence == .requested)
            eval.buffer(&.{ out_rows, out_cols }, eval.elementLit(.bf16), dev, .contiguous)
        else
            null;
        return .{
            .out = out_buf,
            .pre_act = pre_act_buf,
        };
    }

    pub fn workCounts(p: Params) !host.WorkCounts {
        if (p.a.dl.ndim != 2 or p.weight.dl.ndim != 4 or p.image_sizes.dl.ndim != 2 or p.out.dl.ndim != 2) return error.InvalidRank;
        if (p.skip) |sk| if (sk.dl.ndim != 2) return error.InvalidRank;
        if (p.pre_act) |pa| if (pa.dl.ndim != 2) return error.InvalidRank;
        const pixels_i = @backingInt(p.pixels);
        const kernel_i = @backingInt(p.kernel);
        const pixels: u64 = if (pixels_i > 0) @intCast(pixels_i) else 0;
        const k: u64 = if (kernel_i > 0) @intCast(kernel_i) else 0;
        const c_out = try p.weight.dl.checkedDim(0);
        const c_in = try p.weight.dl.checkedDim(1);
        const cm = host.layout.checkedMulU64;
        const ca = host.layout.checkedAddU64;
        const read_bytes = try ca(
            try ca(try p.a.dl.checkedNbytes(), try p.weight.dl.checkedNbytes()),
            try ca(try host.layout.checkedOptionalBytesDL(p.skip), try p.image_sizes.dl.checkedNbytes()),
        );
        const write_bytes = try ca(try p.out.dl.checkedNbytes(), try host.layout.checkedOptionalMutBytesDL(p.pre_act));
        return .{
            .flop_count = try cm(try cm(try cm(try cm(try cm(2, pixels), c_out), c_in), k), k),
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = .bf16_tensor_core,
        };
    }

    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        if (!p.a.dl.isCuda() or !p.weight.dl.isCuda() or !p.image_sizes.dl.isCuda() or !p.out.dl.isCuda()) {
            return error.ExpectedCudaTensor;
        }
        try requireContiguousAligned(p.a.dl, kernel_abi.pointerAlign(configs.conv.Conv2dVarlen, "a"));
        try requireContiguousAligned(p.weight.dl, kernel_abi.pointerAlign(configs.conv.Conv2dVarlen, "weight"));
        try requireContiguousAligned(p.image_sizes.dl, kernel_abi.pointerAlign(configs.conv.Conv2dVarlen, "image_sizes"));
        try requireContiguousAligned(p.out.dl, kernel_abi.pointerAlign(configs.conv.Conv2dVarlen, "out"));
        if (p.skip) |sk| try requireContiguousAligned(sk.dl, kernel_abi.pointerAlign(configs.conv.Conv2dVarlen, "skip"));
        if (p.pre_act) |pa| try requireContiguousAligned(pa.dl, kernel_abi.pointerAlign(configs.conv.Conv2dVarlen, "pre_act"));

        const kernel_i = @backingInt(p.kernel);
        const a_r_i = @backingInt(p.a_block_size);
        const out_r_i = @backingInt(p.out_block_size);
        const pixels_i = @backingInt(p.pixels);
        const tile_count_i = @backingInt(p.tile_count);
        if (kernel_i != 3) return error.UnsupportedKernelSize;
        if (a_r_i <= 0 or out_r_i <= 0) return error.InvalidBlockSize;
        if (pixels_i < 0 or tile_count_i < 0 or p.uniform_h < 0 or p.uniform_w < 0) return error.InvalidShape;
        if (a_r_i > std.math.maxInt(u32) or out_r_i > std.math.maxInt(u32) or
            p.uniform_h > std.math.maxInt(u32) or p.uniform_w > std.math.maxInt(u32))
        {
            return error.ShapeOverflow;
        }

        const a_r: u32 = @intCast(a_r_i);
        const out_r: u32 = @intCast(out_r_i);
        const a_r2 = std.math.mul(u64, a_r, a_r) catch return error.ShapeOverflow;
        const a_cols = p.a.dl.dim(1);
        const c_a_seen_u64: u64 = switch (p.a_layout) {
            .rows => a_cols,
            .space_to_depth => blk: {
                if (a_cols % a_r2 != 0) return error.InvalidShape;
                break :blk a_cols / a_r2;
            },
            .depth_to_space => std.math.mul(u64, a_cols, a_r2) catch return error.ShapeOverflow,
        };
        if (c_a_seen_u64 > std.math.maxInt(u32)) return error.ShapeOverflow;
        const c_a_seen: u32 = @intCast(c_a_seen_u64);
        const c_b_u64: u64 = if (p.skip) |sk| sk.dl.dim(1) else 0;
        if (c_b_u64 > std.math.maxInt(u32)) return error.ShapeOverflow;
        const c_b: u32 = @intCast(c_b_u64);
        const c_out_u64 = p.weight.dl.dim(0);
        if (c_out_u64 > std.math.maxInt(u32)) return error.ShapeOverflow;
        const c_out: u32 = @intCast(c_out_u64);
        const num_images_u64 = p.image_sizes.dl.dim(0);
        if (num_images_u64 > std.math.maxInt(u32)) return error.ShapeOverflow;
        const num_images: u32 = @intCast(num_images_u64);

        return planConv2dRaw(env.dev, .{
            .a = p.a.dl.addr(),
            .weight = p.weight.dl.addr(),
            .skip = if (c_b > 0) p.skip.?.dl.addr() else 0,
            .out = p.out.dl.addr(),
            .pre_act = if (p.pre_act) |pa| pa.dl.addr() else 0,
            .image_sizes = p.image_sizes.dl.addr(),
            .num_images = num_images,
            .pixels = @intCast(pixels_i),
            .tile_count = @intCast(tile_count_i),
            .kernel = try dt.toU32(@intCast(kernel_i)),
            .a_layout = p.a_layout,
            .a_block_size = a_r,
            .out_layout = p.out_layout,
            .out_block_size = out_r,
            .activation = p.activation,
            .c_a_seen = c_a_seen,
            .c_b = c_b,
            .c_out = c_out,
            .uniform_h = @intCast(p.uniform_h),
            .uniform_w = @intCast(p.uniform_w),
        });
    }

    pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
        try runConv2dRaw(ctx, exec);
    }
};

comptime {
    std.debug.assert(!conv2d_varlen.allocate_workspace);
}

test "conv2d_varlen layouts, zero workspace, kernel=3 guard, and arch guard" {
    @setEvalBranchQuota(20_000);
    const tensor = host.HostLayoutEvaluator.TensorDescriptor.init;

    const dev89 = dt.DeviceInfo.synthetic(89, 142);
    const l_rows = try host.resolveHostOutputLayouts(conv2d_varlen, dev89, .{
        .a = tensor(&.{ 2048, 2560 }, .bf16),
        .weight = tensor(&.{ 1024, 1152, 3, 3 }, .bf16),
        .skip = tensor(&.{ 8192, 512 }, .bf16),
        .image_sizes = tensor(&.{ 2, 2 }, .i32),
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_block_size = 2,
        .out_layout = .rows,
        .out_block_size = 1,
        .activation = .silu,
        .pixels = 8192,
        .tile_count = 64,
        .uniform_h = 64,
        .uniform_w = 64,
        .pre_act = .requested,
    });
    try std.testing.expectEqualSlices(u64, &.{ 8192, 1024 }, l_rows.out.dims());
    try std.testing.expect(l_rows.pre_act != null);
    try std.testing.expectEqualSlices(u64, &.{ 8192, 1024 }, l_rows.pre_act.?.dims());

    const l_d2s = try host.resolveHostOutputLayouts(conv2d_varlen, dev89, .{
        .a = tensor(&.{ 8192, 1024 }, .bf16),
        .weight = tensor(&.{ 192, 512, 3, 3 }, .bf16),
        .skip = tensor(&.{ 32768, 256 }, .bf16),
        .image_sizes = tensor(&.{ 2, 2 }, .i32),
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_block_size = 2,
        .out_layout = .depth_to_space,
        .out_block_size = 8,
        .activation = .none,
        .pixels = 32768,
        .tile_count = 256,
        .uniform_h = 128,
        .uniform_w = 128,
    });
    try std.testing.expectEqualSlices(u64, &.{ 32768 * 64, 3 }, l_d2s.out.dims());
    try std.testing.expect(l_d2s.pre_act == null);

    const l_s2d = try host.resolveHostOutputLayouts(conv2d_varlen, dev89, .{
        .a = tensor(&.{ 512, 64 }, .bf16),
        .weight = tensor(&.{ 64, 64, 3, 3 }, .bf16),
        .image_sizes = tensor(&.{ 3, 2 }, .i32),
        .kernel = 3,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .space_to_depth,
        .out_block_size = 2,
        .activation = .none,
        .pixels = 512,
        .tile_count = 5,
        .uniform_h = 0,
        .uniform_w = 0,
    });
    try std.testing.expectEqualSlices(u64, &.{ 128, 256 }, l_s2d.out.dims());

    for (host.test_arches) |arch| {
        const dev = dt.DeviceInfo.synthetic(arch, 128);
        const p_rows = try selectConv2d(dev, 3, .space_to_depth, .rows, .silu, true, false, 32768, 256, 1152, 1024);
        const p_d2s = try selectConv2d(dev, 3, .space_to_depth, .depth_to_space, .none, true, false, 32768, 256, 512, 192);
        const p_small = try selectConv2d(dev, 3, .rows, .rows, .none, false, false, 8192, 64, 256, 64);
        try std.testing.expectEqual(@as(u64, 0), p_rows.total_workspace_bytes);
        try std.testing.expectEqual(@as(u64, 0), p_d2s.total_workspace_bytes);
        try std.testing.expectEqual(@as(u64, 0), p_small.total_workspace_bytes);
    }

    try std.testing.expectError(error.UnsupportedKernelSize, selectConv2d(dev89, 1, .rows, .rows, .none, false, false, 7936, 62, 512, 512));
    try std.testing.expectError(error.UnsupportedKernelSize, host.resolveHostOutputLayouts(conv2d_varlen, dev89, .{
        .a = tensor(&.{ 512, 64 }, .bf16),
        .weight = tensor(&.{ 64, 64, 1, 1 }, .bf16),
        .image_sizes = tensor(&.{ 2, 2 }, .i32),
        .kernel = 1,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .rows,
        .out_block_size = 1,
        .activation = .none,
        .pixels = 512,
        .tile_count = 4,
        .uniform_h = 0,
        .uniform_w = 0,
    }));
    try std.testing.expectError(error.UnsupportedArch, selectConv2d(dt.DeviceInfo.synthetic(75, 68), 3, .rows, .rows, .none, false, false, 512, 5, 64, 64));
}

test "conv2d_varlen boundary validation: c_a_seen=0, s2d divisibility, integer bounds, and uniform grid parity" {
    const tensor = host.HostLayoutEvaluator.TensorDescriptor.init;
    const dev89 = dt.DeviceInfo.synthetic(89, 142);
    const env: host.PlanEnv = .{ .dev = dev89 };

    const makeDL = struct {
        fn init(addr: u64, et: host.ElementType, sh: []i64) host.DLTensor {
            return .{
                .data = if (addr == 0) null else @ptrFromInt(addr),
                .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
                .ndim = @intCast(sh.len),
                .dtype = switch (et) {
                    .bf16 => .{ .code = host.layout.kDLBfloat, .bits = 16, .lanes = 1 },
                    .i32 => .{ .code = host.layout.kDLInt, .bits = 32, .lanes = 1 },
                    else => unreachable,
                },
                .shape = sh.ptr,
                .strides = null,
                .byte_offset = 0,
            };
        }
    }.init;

    // CONV-01: reject c_a_seen == 0 with c_b > 0 (and NULL `a`) in layouts, plan, and planConv2dRaw.
    try std.testing.expectError(error.InvalidShape, host.resolveHostOutputLayouts(conv2d_varlen, dev89, .{
        .a = tensor(&.{ 128, 0 }, .bf16),
        .weight = tensor(&.{ 64, 16, 3, 3 }, .bf16),
        .skip = tensor(&.{ 128, 16 }, .bf16),
        .image_sizes = tensor(&.{ 1, 2 }, .i32),
        .kernel = 3,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .rows,
        .out_block_size = 1,
        .activation = .none,
        .pixels = 128,
        .tile_count = 1,
        .uniform_h = 8,
        .uniform_w = 16,
    }));
    {
        var a_sh = [_]i64{ 128, 0 };
        var w_sh = [_]i64{ 64, 16, 3, 3 };
        var s_sh = [_]i64{ 128, 16 };
        var sz_sh = [_]i64{ 1, 2 };
        var o_sh = [_]i64{ 128, 64 };
        var a_dl = makeDL(0, .bf16, &a_sh);
        var w_dl = makeDL(0x1000, .bf16, &w_sh);
        var s_dl = makeDL(0x2000, .bf16, &s_sh);
        var sz_dl = makeDL(0x3000, .i32, &sz_sh);
        var o_dl = makeDL(0x4000, .bf16, &o_sh);
        try std.testing.expectError(error.InvalidShape, conv2d_varlen.plan(env, .{
            .a = .{ .dl = &a_dl },
            .weight = .{ .dl = &w_dl },
            .skip = .{ .dl = &s_dl },
            .image_sizes = .{ .dl = &sz_dl },
            .kernel = @fromBackingInt(3),
            .a_layout = .rows,
            .a_block_size = @fromBackingInt(1),
            .out_layout = .rows,
            .out_block_size = @fromBackingInt(1),
            .activation = .none,
            .pixels = @fromBackingInt(128),
            .tile_count = @fromBackingInt(1),
            .uniform_h = 8,
            .uniform_w = 16,
            .out = .{ .dl = &o_dl },
            .pre_act = null,
        }));
    }
    try std.testing.expectError(error.InvalidShape, planConv2dRaw(dev89, .{
        .a = 0,
        .weight = 0x1000,
        .skip = 0x2000,
        .out = 0x4000,
        .image_sizes = 0x3000,
        .num_images = 1,
        .pixels = 128,
        .tile_count = 1,
        .kernel = 3,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .rows,
        .out_block_size = 1,
        .c_a_seen = 0,
        .c_b = 16,
        .c_out = 64,
        .uniform_h = 8,
        .uniform_w = 16,
    }));
    try std.testing.expectError(error.NullPointer, planConv2dRaw(dev89, .{
        .a = 0x1000,
        .weight = 0x2000,
        .skip = 0,
        .out = 0x4000,
        .image_sizes = 0x3000,
        .num_images = 1,
        .pixels = 128,
        .tile_count = 1,
        .kernel = 3,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .rows,
        .out_block_size = 1,
        .c_a_seen = 16,
        .c_b = 16,
        .c_out = 64,
        .uniform_h = 8,
        .uniform_w = 16,
    }));
    try std.testing.expect((try planConv2dRaw(dev89, .{
        .a = 0x1000,
        .weight = 0x2000,
        .skip = 0x5000,
        .out = 0x4000,
        .image_sizes = 0x3000,
        .num_images = 1,
        .pixels = 128,
        .tile_count = 1,
        .kernel = 3,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .rows,
        .out_block_size = 1,
        .c_a_seen = 16,
        .c_b = 16,
        .c_out = 64,
        .uniform_h = 8,
        .uniform_w = 16,
    })) != null);

    // CONV-02: space_to_depth requires uniform_h % r == 0 AND uniform_w % r == 0 (not just pixels % r^2 == 0).
    for ([_][2]i64{ .{ 3, 4 }, .{ 4, 3 } }) |hw| {
        try std.testing.expectError(error.InvalidShape, host.resolveHostOutputLayouts(conv2d_varlen, dev89, .{
            .a = tensor(&.{ 3, 64 }, .bf16),
            .weight = tensor(&.{ 16, 16, 3, 3 }, .bf16),
            .image_sizes = tensor(&.{ 1, 2 }, .i32),
            .kernel = 3,
            .a_layout = .space_to_depth,
            .a_block_size = 2,
            .out_layout = .rows,
            .out_block_size = 1,
            .activation = .none,
            .pixels = 12,
            .tile_count = 1,
            .uniform_h = hw[0],
            .uniform_w = hw[1],
        }));
        try std.testing.expectError(error.InvalidShape, host.resolveHostOutputLayouts(conv2d_varlen, dev89, .{
            .a = tensor(&.{ 12, 16 }, .bf16),
            .weight = tensor(&.{ 16, 16, 3, 3 }, .bf16),
            .image_sizes = tensor(&.{ 1, 2 }, .i32),
            .kernel = 3,
            .a_layout = .rows,
            .a_block_size = 1,
            .out_layout = .space_to_depth,
            .out_block_size = 2,
            .activation = .none,
            .pixels = 12,
            .tile_count = 1,
            .uniform_h = hw[0],
            .uniform_w = hw[1],
        }));
        try std.testing.expectError(error.InvalidShape, planConv2dRaw(dev89, .{
            .a = 0x1000,
            .weight = 0x2000,
            .out = 0x4000,
            .image_sizes = 0x3000,
            .num_images = 1,
            .pixels = 12,
            .tile_count = 1,
            .kernel = 3,
            .a_layout = .rows,
            .a_block_size = 1,
            .out_layout = .space_to_depth,
            .out_block_size = 2,
            .c_a_seen = 16,
            .c_out = 16,
            .uniform_h = @intCast(hw[0]),
            .uniform_w = @intCast(hw[1]),
        }));
    }
    _ = try host.resolveHostOutputLayouts(conv2d_varlen, dev89, .{
        .a = tensor(&.{ 4, 64 }, .bf16),
        .weight = tensor(&.{ 16, 16, 3, 3 }, .bf16),
        .image_sizes = tensor(&.{ 1, 2 }, .i32),
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_block_size = 2,
        .out_layout = .space_to_depth,
        .out_block_size = 2,
        .activation = .none,
        .pixels = 16,
        .tile_count = 1,
        .uniform_h = 4,
        .uniform_w = 4,
    });

    // CONV-03: enforce kernel u32/i32 integer bounds on pixels, depth_to_space rows, and c_in.
    const over_i32_pixels: u64 = @as(u64, std.math.maxInt(i32)) + 1;
    try std.testing.expectError(error.ShapeOverflow, host.resolveHostOutputLayouts(conv2d_varlen, dev89, .{
        .a = tensor(&.{ over_i32_pixels, 16 }, .bf16),
        .weight = tensor(&.{ 16, 16, 3, 3 }, .bf16),
        .image_sizes = tensor(&.{ 1, 2 }, .i32),
        .kernel = 3,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .rows,
        .out_block_size = 1,
        .activation = .none,
        .pixels = over_i32_pixels,
        .tile_count = 16_777_216,
        .uniform_h = 0,
        .uniform_w = 0,
    }));
    try std.testing.expectError(error.ShapeOverflow, planConv2dRaw(dev89, .{
        .a = 0x1000,
        .weight = 0x2000,
        .out = 0x4000,
        .image_sizes = 0x3000,
        .num_images = 1,
        .pixels = over_i32_pixels,
        .tile_count = 16_777_216,
        .kernel = 3,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .rows,
        .out_block_size = 1,
        .c_a_seen = 16,
        .c_out = 16,
    }));
    // pixels <= maxInt(i32) but pixels * r^2 > maxInt(u32) for depth_to_space out and a.
    const d2s_overflow_px: u64 = 1 << 28;
    try std.testing.expectError(error.ShapeOverflow, host.resolveHostOutputLayouts(conv2d_varlen, dev89, .{
        .a = tensor(&.{ d2s_overflow_px, 16 }, .bf16),
        .weight = tensor(&.{ 64, 16, 3, 3 }, .bf16),
        .image_sizes = tensor(&.{ 1, 2 }, .i32),
        .kernel = 3,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .depth_to_space,
        .out_block_size = 8,
        .activation = .none,
        .pixels = d2s_overflow_px,
        .tile_count = 1 << 21,
        .uniform_h = 0,
        .uniform_w = 0,
    }));
    try std.testing.expectError(error.ShapeOverflow, planConv2dRaw(dev89, .{
        .a = 0x1000,
        .weight = 0x2000,
        .out = 0x4000,
        .image_sizes = 0x3000,
        .num_images = 1,
        .pixels = d2s_overflow_px,
        .tile_count = 1 << 21,
        .kernel = 3,
        .a_layout = .depth_to_space,
        .a_block_size = 8,
        .out_layout = .rows,
        .out_block_size = 1,
        .c_a_seen = 64,
        .c_out = 16,
    }));
    try std.testing.expectError(error.ShapeOverflow, planConv2dRaw(dev89, .{
        .a = 0x1000,
        .weight = 0x2000,
        .out = 0x4000,
        .image_sizes = 0x3000,
        .num_images = 1,
        .pixels = 128,
        .tile_count = 1,
        .kernel = 3,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .rows,
        .out_block_size = 1,
        .c_a_seen = @intCast(max_kernel_c_in + 1),
        .c_out = 16,
    }));
    const d2s_valid_px: u64 = 1 << 25;
    _ = try host.resolveHostOutputLayouts(conv2d_varlen, dev89, .{
        .a = tensor(&.{ d2s_valid_px, 16 }, .bf16),
        .weight = tensor(&.{ 64, 16, 3, 3 }, .bf16),
        .image_sizes = tensor(&.{ 1, 2 }, .i32),
        .kernel = 3,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .depth_to_space,
        .out_block_size = 8,
        .activation = .none,
        .pixels = d2s_valid_px,
        .tile_count = 1 << 18,
        .uniform_h = 0,
        .uniform_w = 0,
    });

    // CONV-04: uniform grid requires num_images * uniform_h * uniform_w == pixels (checked mul).
    try std.testing.expectError(error.InvalidShape, host.resolveHostOutputLayouts(conv2d_varlen, dev89, .{
        .a = tensor(&.{ 256, 16 }, .bf16),
        .weight = tensor(&.{ 16, 16, 3, 3 }, .bf16),
        .image_sizes = tensor(&.{ 2, 2 }, .i32),
        .kernel = 3,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .rows,
        .out_block_size = 1,
        .activation = .none,
        .pixels = 256,
        .tile_count = 2,
        .uniform_h = 16,
        .uniform_w = 16,
    }));
    try std.testing.expectError(error.InvalidShape, planConv2dRaw(dev89, .{
        .a = 0x1000,
        .weight = 0x2000,
        .out = 0x4000,
        .image_sizes = 0x3000,
        .num_images = 1,
        .pixels = 512,
        .tile_count = 4,
        .kernel = 3,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .rows,
        .out_block_size = 1,
        .c_a_seen = 16,
        .c_out = 16,
        .uniform_h = 16,
        .uniform_w = 16,
    }));
    try std.testing.expectError(error.ShapeOverflow, planConv2dRaw(dev89, .{
        .a = 0x1000,
        .weight = 0x2000,
        .out = 0x4000,
        .image_sizes = 0x3000,
        .num_images = 1 << 20,
        .pixels = 128,
        .tile_count = 1,
        .kernel = 3,
        .a_layout = .rows,
        .a_block_size = 1,
        .out_layout = .rows,
        .out_block_size = 1,
        .c_a_seen = 16,
        .c_out = 16,
        .uniform_h = 1 << 24,
        .uniform_w = 1 << 24,
    }));
}
