//! Pure-CPU selector, layout contract, workspace policy, planner, and launcher for `conv2d_varlen_bwd`.

const std = @import("std");
const configs = @import("configs");
const host = @import("host");
const dt = host.device_table;
const kernel_abi = configs.kernel_abi;
const cfg = configs.conv.conv2d_varlen_bwd;
const conv2d = @import("conv2d.zig");

pub const ConvLayout = configs.conv.ConvLayout;
pub const Tiling = cfg.Tiling;

pub const WeightPackPlan = struct {
    kernel: dt.Slots(configs.conv.Conv2dVarlenWeightPackBwd),
    launch: dt.LaunchConfig,
};

pub const ReducePlan = struct {
    kernel: dt.Slots(configs.conv.Conv2dVarlenGradWeightReduce),
    launch: dt.LaunchConfig,
};

pub const GradWeightPlan = struct {
    kernel: dt.Slots(configs.conv.Conv2dVarlenGradWeight),
    launch: dt.LaunchConfig,
    tiling: Tiling,
    splits: u32,
    resident_ctas: u32,
    weight_bytes: u64,
    partial_bytes: u64,
    total_workspace_bytes: u64,
};

pub const BackwardPlan = struct {
    weight_pack: WeightPackPlan,
    grad_weight: GradWeightPlan,
    reduce: ?ReducePlan,
};

pub fn residentCtasPerSm(dev: dt.DeviceInfo, tiling: Tiling) u32 {
    const gen = dev.smGen() orelse return 0;
    const res = gen.resources();
    const smem_limit = @min(dev.max_shared_mem_optin, res.smem_optin);
    const smem_bytes = tiling.sharedBytes();
    if (smem_bytes > smem_limit) return 0;
    const by_threads = res.maxCtasForThreads(tiling.threads());
    const by_smem = res.smem_per_sm / @max(smem_bytes, 1);
    return @min(by_threads, by_smem);
}

pub fn weightPackBytes(c_out: u64, c_in: u64, k: u32) u64 {
    const numel = c_out * c_in * @as(u64, k) * @as(u64, k);
    return dt.alignUp(numel * 2, @as(u64, 256));
}

pub fn selectWeightPack(dev: dt.DeviceInfo, k: u32, c_out: u64, c_in: u64) !WeightPackPlan {
    const gen = dev.smGen() orelse return error.UnsupportedArch;
    if (dev.sm_arch < 80) return error.UnsupportedArch;
    const res = gen.resources();

    return switch (k) {
        3 => .{
            .kernel = dt.slot(cfg.WeightPackKey(3)),
            .launch = .{
                .grid = .{
                    try dt.toGridDim(dt.ceilDiv(c_in, 16)),
                    try dt.toGridDim(dt.ceilDiv(c_out, 16)),
                    1,
                },
                .block = .{ cfg.prep_threads, 1, 1 },
                .pdl = res.has_pdl,
            },
        },
        1 => .{
            .kernel = dt.slot(cfg.WeightPackKey(1)),
            .launch = .{
                .grid = .{
                    try dt.toGridDim(dt.ceilDiv(c_in, 32)),
                    try dt.toGridDim(dt.ceilDiv(c_out, 32)),
                    1,
                },
                .block = .{ cfg.prep_threads, 1, 1 },
                .pdl = res.has_pdl,
            },
        },
        else => error.InvalidKernel,
    };
}

pub fn selectReduce(dev: dt.DeviceInfo, numel: u64) !ReducePlan {
    const gen = dev.smGen() orelse return error.UnsupportedArch;
    if (dev.sm_arch < 80) return error.UnsupportedArch;
    const res = gen.resources();
    const groups = dt.ceilDiv(numel, 4);
    return .{
        .kernel = dt.slot(cfg.GradWeightReduceKey),
        .launch = .{
            .grid = .{ try dt.toGridDim(dt.ceilDiv(groups, cfg.prep_threads)), 1, 1 },
            .block = .{ cfg.prep_threads, 1, 1 },
            .pdl = res.has_pdl,
        },
    };
}

fn lookupGradWeightKernel(
    k: u32,
    a_layout: ConvLayout,
    out_layout: ConvLayout,
    tiling: Tiling,
) !dt.Slots(configs.conv.Conv2dVarlenGradWeight) {
    inline for (cfg.layouts) |ol| {
        if (out_layout == ol) {
            inline for (cfg.layouts) |al| {
                if (a_layout == al) {
                    inline for (cfg.kernel_sizes) |ks| {
                        if (k == ks) {
                            inline for (cfg.tilings) |t| {
                                if (tiling.tile_n == t.tile_n and tiling.tile_c == t.tile_c and tiling.tile_m == t.tile_m) {
                                    return dt.slot(cfg.GradWeightKey(ks, al, ol, t));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return error.UnsupportedKernel;
}

/// Resource-driven SM80 vs SM86 vs SM89/SM120 tiling and split-M selection for `grad_weight`:
/// - `128x128x32` (`64 KiB` SMEM): 2 CTAs/SM on `sm80` (3 on `sm90`/`sm100`), 1 CTA/SM on `sm86`/`sm89`/`sm120`.
///   Preferred on wide `3x3` shapes (`c_out >= 256` and `c_in >= 256`) with enough CTAs to cover the SMs.
/// - `64x64x32` (`48 KiB` SMEM): 3 CTAs/SM on `sm80` (4 on `sm90`/`sm100`), 2 CTAs/SM on `sm86`/`sm89`/`sm120`.
///   Preferred on `1x1`, narrow channels (`c_out < 256` or `c_in < 256`), or low-wave `sm86` GDDR shapes
///   where dual-CTA residency hides memory latency.
/// - `splits = 1` whenever `k * k * tiles_n * tiles_c >= 2 * dev.sm_count`; otherwise `2..16` based on
///   `tile_count` and `dev.sm_count`.
pub fn selectGradWeight(
    dev: dt.DeviceInfo,
    k: u32,
    a_layout: ConvLayout,
    out_layout: ConvLayout,
    c_in: u64,
    c_out: u64,
    tile_count: u64,
) !GradWeightPlan {
    const gen = dev.smGen() orelse return error.UnsupportedArch;
    if (dev.sm_arch < 80) return error.UnsupportedArch;
    if (k != 1 and k != 3) return error.InvalidKernel;
    const res = gen.resources();

    const r128 = residentCtasPerSm(dev, cfg.tiling_128x128x32);
    const r64 = residentCtasPerSm(dev, cfg.tiling_64x64x32);
    if (r128 == 0 and r64 == 0) return error.InsufficientSharedMemory;

    const kk: u64 = @as(u64, k) * @as(u64, k);
    const tiles_n_128 = dt.ceilDiv(c_out, 128);
    const tiles_c_128 = dt.ceilDiv(c_in, 128);
    const base_ctas_128 = kk * tiles_n_128 * tiles_c_128;

    const l2_bytes = if (dev.l2_cache_bytes > 0) dev.l2_cache_bytes else res.default_l2_bytes;
    const small_l2_gddr = (res.mem_class == .gddr) and (l2_bytes <= 12 * 1024 * 1024);

    // Choose `128x128x32` on wide 3x3 shapes where it fills the SMs cleanly without N/C tail waste;
    // on narrow C, 1x1, or low-wave small-L2 GDDR (sm86) shapes prefer `64x64x32` for 2x residency.
    const waste_n_128 = tiles_n_128 * 128 - c_out;
    const waste_c_128 = tiles_c_128 * 128 - c_in;
    const low_waste = (waste_n_128 * 4 <= c_out) and (waste_c_128 * 4 <= c_in);
    const min_ctas_for_128: u64 = if (r128 >= 2)
        // sm80 / sm90 / sm100: 128x128 already achieves >= 2 resident CTAs/SM.
        dev.sm_count
    else if (small_l2_gddr)
        // sm86 (6 MiB L2, 1 CTA/SM at 128x128): prefer 64x64 dual-CTA latency hiding until >= 2 waves.
        @as(u64, 2) * dev.sm_count
    else
        // sm89 / sm120 (96 MiB L2): 128x128 hits L2 cleanly once >= 1 full wave is present.
        dev.sm_count;

    const use_128 = (r128 > 0) and
        (k == 3) and
        (c_out >= 256) and
        (c_in >= 256) and
        low_waste and
        (base_ctas_128 >= min_ctas_for_128);

    const chosen: Tiling = if (use_128 or r64 == 0) cfg.tiling_128x128x32 else cfg.tiling_64x64x32;
    const resident = if (chosen.tile_n == 128) r128 else r64;

    const tiles_n = dt.ceilDiv(c_out, chosen.tile_n);
    const tiles_c = dt.ceilDiv(c_in, chosen.tile_c);
    const base_ctas = kk * tiles_n * tiles_c;
    const total_steps = tile_count * 4;

    const splits: u32 = if (base_ctas >= @as(u64, 2) * dev.sm_count or total_steps <= 4)
        1
    else blk: {
        const target_waves: u64 = @max(@as(u64, 2), @as(u64, 2) * resident);
        const target_ctas: u64 = target_waves * dev.sm_count;
        const desired = dt.ceilDiv(target_ctas, @max(base_ctas, 1));
        const max_useful = @max(@as(u64, 1), total_steps / 4);
        break :blk @intCast(@max(@as(u64, 1), @min(@as(u64, cfg.max_splits), @min(desired, max_useful))));
    };

    const numel = c_out * c_in * kk;
    const w_bytes = weightPackBytes(c_out, c_in, k);
    const p_bytes: u64 = if (splits > 1) @as(u64, splits) * numel * 4 else 0;
    const kern = try lookupGradWeightKernel(k, a_layout, out_layout, chosen);

    return .{
        .kernel = kern,
        .launch = .{
            .grid = .{
                try dt.toGridDim(tiles_n * tiles_c),
                @intCast(kk),
                splits,
            },
            .block = .{ chosen.threads(), 1, 1 },
            .shared_bytes = chosen.sharedBytes(),
            .pdl = res.has_pdl,
        },
        .tiling = chosen,
        .splits = splits,
        .resident_ctas = resident,
        .weight_bytes = w_bytes,
        .partial_bytes = p_bytes,
        .total_workspace_bytes = w_bytes + p_bytes,
    };
}

pub fn selectBackward(
    dev: dt.DeviceInfo,
    k: u32,
    a_layout: ConvLayout,
    out_layout: ConvLayout,
    c_in: u64,
    c_out: u64,
    tile_count: u64,
) !BackwardPlan {
    const wp = try selectWeightPack(dev, k, c_out, c_in);
    const gw = try selectGradWeight(dev, k, a_layout, out_layout, c_in, c_out, tile_count);
    const numel = c_out * c_in * @as(u64, k) * @as(u64, k);
    const red: ?ReducePlan = if (gw.splits > 1) try selectReduce(dev, numel) else null;
    return .{
        .weight_pack = wp,
        .grad_weight = gw,
        .reduce = red,
    };
}

fn checkContiguous(t: anytype, alignment: u64) !void {
    if (!t.dl.isContiguous()) return error.ExpectedContiguous;
    if (t.dl.numel() == 0) return;
    if (t.dl.addr() == 0) return error.NullPointer;
    if (t.dl.addr() % alignment != 0) return error.AlignmentRequired;
}

fn checkLayoutShape(rows: u64, cols: u64, pixels: u64, layout: ConvLayout, block_size: u64) !u64 {
    if (block_size == 0) return error.InvalidBlockSize;
    const r2 = std.math.mul(u64, block_size, block_size) catch return error.ShapeOverflow;
    return switch (layout) {
        .rows => blk: {
            if (block_size != 1) return error.InvalidBlockSize;
            if (rows != pixels) return error.ShapeMismatch;
            break :blk cols;
        },
        .space_to_depth => blk: {
            if (pixels % r2 != 0) return error.InvalidShape;
            if (rows != pixels / r2) return error.ShapeMismatch;
            if (cols % r2 != 0) return error.InvalidWidth;
            break :blk cols / r2;
        },
        .depth_to_space => blk: {
            const expected_rows = std.math.mul(u64, pixels, r2) catch return error.ShapeOverflow;
            if (rows != expected_rows) return error.ShapeMismatch;
            break :blk std.math.mul(u64, cols, r2) catch return error.ShapeOverflow;
        },
    };
}

pub const Conv2dBwdParams = struct {
    grad_out: host.Tensor,
    a: host.Tensor,
    skip: ?host.Tensor,
    weight: host.Tensor,
    image_sizes: host.Tensor,
    kernel: host.Dim,
    a_layout: ConvLayout,
    a_block_size: host.Dim,
    out_layout: ConvLayout,
    out_block_size: host.Dim,
    pixels: host.Dim,
    tile_count: host.Dim,
    uniform_h: i64,
    uniform_w: i64,
    grad_a: host.MutTensor,
    grad_skip: ?host.MutTensor,
    grad_weight: host.MutTensor,
    workspace: ?host.MutTensor,
};

pub const conv2d_varlen_bwd = struct {
    pub const Params = Conv2dBwdParams;
    pub const layout_branches = .{
        .skip = host.LayoutBranch.presence,
    };
    pub const allocate_workspace = true;

    pub const Workspace = struct {
        pub fn exactBytes(dev: dt.DeviceInfo, w: anytype) !u64 {
            if (w.pixels == 0) return 0;
            const gw = try selectGradWeight(
                dev,
                @intCast(w.kernel),
                w.a_layout,
                w.out_layout,
                w.c_in,
                w.c_out,
                w.tile_count,
            );
            return gw.total_workspace_bytes;
        }

        pub fn boundBytes(eval: anytype, w: anytype) @TypeOf(eval.*).Extent {
            const kk = eval.mul(w.kernel, w.kernel);
            const numel = eval.mul(eval.mul(w.c_out, w.c_in), kk);
            const weight_bytes = eval.alignUp(eval.mul(numel, eval.constant(2)), 256);
            return eval.add(weight_bytes, eval.mul(eval.mul(eval.constant(cfg.max_splits), numel), eval.constant(4)));
        }
    };

    pub fn layouts(
        ev: anytype,
        a: host.LayoutArgs(@TypeOf(ev.*), Params),
    ) !host.LayoutResults(@TypeOf(ev.*), Params) {
        try ev.requireCuda(a.grad_out);
        try ev.requireSameCudaDevice(a.grad_out, a.a);
        try ev.requireSameCudaDevice(a.grad_out, a.weight);
        try ev.requireSameCudaDevice(a.grad_out, a.image_sizes);
        try ev.requireRank(a.grad_out, 2);
        try ev.requireRank(a.a, 2);
        try ev.requireRank(a.weight, 4);
        try ev.requireRank(a.image_sizes, 2);
        try ev.requireElement(a.grad_out, .bf16, error.InvalidDtype);
        try ev.requireElement(a.a, .bf16, error.InvalidDtype);
        try ev.requireElement(a.weight, .bf16, error.InvalidDtype);
        try ev.requireElement(a.image_sizes, .i32, error.InvalidDtype);
        try ev.requireExtentEq(ev.axis(a.image_sizes, 1), ev.constant(2));

        const num_images = ev.axis(a.image_sizes, 0);
        try ev.requirePositive(num_images, error.InvalidBatch);
        _ = try ev.requireU32(num_images);

        const c_out = ev.axis(a.weight, 0);
        const c_in = ev.axis(a.weight, 1);
        const k = a.kernel;
        try ev.requireExtentEq(ev.axis(a.weight, 2), k);
        try ev.requireExtentEq(ev.axis(a.weight, 3), k);
        try ev.requirePositive(c_out, error.InvalidWidth);
        try ev.requirePositive(c_in, error.InvalidWidth);
        try ev.requireDivisible(c_out, 8, error.InvalidWidth);
        try ev.requireDivisible(c_in, 8, error.InvalidWidth);
        _ = try ev.requireU32(c_out);
        _ = try ev.requireU32(c_in);
        try ev.requirePositive(a.a_block_size, error.InvalidBlockSize);
        try ev.requirePositive(a.out_block_size, error.InvalidBlockSize);
        _ = try ev.requireU32(a.pixels);
        _ = try ev.requireU32(a.tile_count);

        if (a.skip) |s| {
            try ev.requireSameCudaDevice(a.grad_out, s);
            try ev.requireRank(s, 2);
            try ev.requireElement(s, .bf16, error.InvalidDtype);
            try ev.requireExtentEq(ev.axis(s, 0), a.pixels);
            try ev.requireDivisible(ev.axis(s, 1), 8, error.InvalidWidth);
            _ = try ev.requireU32(ev.axis(s, 1));
        }

        if (comptime !@TypeOf(ev.*).is_symbolic) {
            if (a.kernel != 1 and a.kernel != 3) return error.InvalidKernel;
            if (a.uniform_h < 0 or a.uniform_w < 0) return error.InvalidShape;
            if ((a.uniform_h == 0) != (a.uniform_w == 0)) return error.InvalidShape;
            if (a.uniform_h > std.math.maxInt(u32) or a.uniform_w > std.math.maxInt(u32)) return error.ShapeOverflow;

            const c_a_seen = try checkLayoutShape(ev.axis(a.a, 0), ev.axis(a.a, 1), a.pixels, a.a_layout, a.a_block_size);
            const c_out_seen = try checkLayoutShape(ev.axis(a.grad_out, 0), ev.axis(a.grad_out, 1), a.pixels, a.out_layout, a.out_block_size);
            const c_b: u64 = if (a.skip) |s| ev.axis(s, 1) else 0;
            if (c_a_seen == 0 or (c_a_seen % 8) != 0) return error.InvalidWidth;
            if (c_a_seen + c_b != c_in) return error.ShapeMismatch;
            if (c_out_seen != c_out) return error.ShapeMismatch;
            const numel = std.math.mul(u64, std.math.mul(u64, c_out, c_in) catch return error.ShapeOverflow, a.kernel * a.kernel) catch return error.ShapeOverflow;
            if (numel > std.math.maxInt(u32)) return error.ShapeOverflow;
            if (a.pixels > 0 and a.tile_count == 0) return error.InvalidShape;
        }

        const dev = ev.deviceOf(a.grad_out);
        return .{
            .grad_a = ev.matchingShape(a.a, ev.elementLit(.bf16), .contiguous),
            .grad_skip = if (a.skip) |s| ev.matchingShape(s, ev.elementLit(.bf16), .contiguous) else null,
            .grad_weight = ev.matchingShape(a.weight, ev.elementLit(.bf16), .contiguous),
            .workspace = try ev.deviceWorkspace(Workspace, .{
                .kernel = k,
                .a_layout = a.a_layout,
                .out_layout = a.out_layout,
                .c_in = c_in,
                .c_out = c_out,
                .pixels = a.pixels,
                .tile_count = a.tile_count,
            }, dev),
        };
    }

    pub fn workCounts(p: Params) host.WorkCounts {
        const c_out = p.weight.dl.dim(0);
        const c_in = p.weight.dl.dim(1);
        const k: u64 = @intCast(@max(@backingInt(p.kernel), 0));
        const px: u64 = @intCast(@max(@backingInt(p.pixels), 0));
        // Backward performs both grad_inputs and grad_weight: 2 * (2 * pixels * c_out * c_in * k^2).
        const flops = 4 * px * c_out * c_in * k * k;
        const read_bytes = p.grad_out.dl.nbytes() + p.a.dl.nbytes() +
            host.layout.optionalBytesDL(p.skip) + p.weight.dl.nbytes() + p.image_sizes.dl.nbytes();
        const write_bytes = p.grad_a.dl.nbytes() + host.layout.optionalMutBytesDL(p.grad_skip) + p.grad_weight.dl.nbytes();
        return .{
            .flop_count = flops,
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = .bf16_tensor_core,
        };
    }

    pub const RunSpec = struct {
        bwd: BackwardPlan,
        grad_a_exec: ?conv2d.RawExec,
        grad_skip_exec: ?conv2d.RawExec,
        packed_weight_addr: u64,
        partials_addr: u64,
        c_a_seen: u32,
        c_b: u32,
        c_out: u32,
        c_in: u32,
        numel: u32,
    };

    pub const Exec = union(enum) {
        clear,
        compute: RunSpec,
    };

    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        if (!p.grad_out.dl.isCuda()) return error.ExpectedCudaTensor;

        const gw_align = comptime kernel_abi.pointerAlign(configs.conv.Conv2dVarlenGradWeight, "grad_out");
        const sizes_align = comptime kernel_abi.pointerAlign(configs.conv.Conv2dVarlenGradWeight, "image_sizes");
        try checkContiguous(p.grad_out, gw_align);
        try checkContiguous(p.a, gw_align);
        if (p.skip) |s| try checkContiguous(s, gw_align);
        try checkContiguous(p.weight, gw_align);
        try checkContiguous(p.image_sizes, sizes_align);
        try checkContiguous(p.grad_a, gw_align);
        if (p.grad_skip) |gs| try checkContiguous(gs, gw_align);
        try checkContiguous(p.grad_weight, gw_align);

        if (@backingInt(p.pixels) == 0) return .clear;

        const ws = p.workspace orelse return error.WorkspaceRequired;
        if (ws.dl.addr() == 0) return error.NullPointer;
        if (ws.dl.addr() % gw_align != 0) return error.AlignmentRequired;

        const k: u32 = @intCast(@backingInt(p.kernel));
        const c_out: u32 = @intCast(p.weight.dl.dim(0));
        const c_in: u32 = @intCast(p.weight.dl.dim(1));
        const c_b: u32 = if (p.skip) |s| @intCast(s.dl.dim(1)) else 0;
        const c_a_seen: u32 = c_in - c_b;
        const numel: u32 = @intCast(@as(u64, c_out) * c_in * k * k);

        const bwd = try selectBackward(
            env.dev,
            k,
            p.a_layout,
            p.out_layout,
            c_in,
            c_out,
            @intCast(@backingInt(p.tile_count)),
        );
        if (ws.dl.nbytes() < bwd.grad_weight.total_workspace_bytes) return error.WorkspaceTooSmall;

        const packed_weight_addr = ws.dl.addr();
        const partials_addr = ws.dl.addr() + bwd.grad_weight.weight_bytes;
        const num_images: u32 = @intCast(p.image_sizes.dl.dim(0));

        // Reuse forward `conv2d_varlen` MMA kernels directly on the spatially flipped,
        // transposed `[C_in, C_out, k, k]` workspace weights for `grad_a` and `grad_skip`.
        const grad_a_exec = try conv2d.planConv2dRaw(env.dev, .{
            .a = p.grad_out.dl.addr(),
            .weight = packed_weight_addr,
            .out = p.grad_a.dl.addr(),
            .image_sizes = p.image_sizes.dl.addr(),
            .num_images = num_images,
            .pixels = @intCast(@backingInt(p.pixels)),
            .tile_count = @intCast(@backingInt(p.tile_count)),
            .kernel = k,
            .a_layout = p.out_layout,
            .a_block_size = @intCast(@backingInt(p.out_block_size)),
            .out_layout = p.a_layout,
            .out_block_size = @intCast(@backingInt(p.a_block_size)),
            .c_a_seen = c_out,
            .c_out = c_a_seen,
            .uniform_h = @intCast(p.uniform_h),
            .uniform_w = @intCast(p.uniform_w),
        });
        const grad_skip_exec = if (c_b > 0) if (p.grad_skip) |gs| blk: {
            const skip_w = packed_weight_addr + @as(u64, c_a_seen) * c_out * @as(u64, k * k) * 2;
            break :blk try conv2d.planConv2dRaw(env.dev, .{
                .a = p.grad_out.dl.addr(),
                .weight = skip_w,
                .out = gs.dl.addr(),
                .image_sizes = p.image_sizes.dl.addr(),
                .num_images = num_images,
                .pixels = @intCast(@backingInt(p.pixels)),
                .tile_count = @intCast(@backingInt(p.tile_count)),
                .kernel = k,
                .a_layout = p.out_layout,
                .a_block_size = @intCast(@backingInt(p.out_block_size)),
                .out_layout = .rows,
                .out_block_size = 1,
                .c_a_seen = c_out,
                .c_out = c_b,
                .uniform_h = @intCast(p.uniform_h),
                .uniform_w = @intCast(p.uniform_w),
            });
        } else null else null;

        return .{ .compute = .{
            .bwd = bwd,
            .grad_a_exec = grad_a_exec,
            .grad_skip_exec = grad_skip_exec,
            .packed_weight_addr = packed_weight_addr,
            .partials_addr = partials_addr,
            .c_a_seen = c_a_seen,
            .c_b = c_b,
            .c_out = c_out,
            .c_in = c_in,
            .numel = numel,
        } };
    }

    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        switch (exec) {
            .clear => {
                try ctx.memsetD8(p.grad_a.dl.addr(), 0, p.grad_a.dl.nbytes());
                if (p.grad_skip) |gs| try ctx.memsetD8(gs.dl.addr(), 0, gs.dl.nbytes());
                try ctx.memsetD8(p.grad_weight.dl.addr(), 0, p.grad_weight.dl.nbytes());
            },
            .compute => |spec| {
                // 1. Pack spatially flipped & transposed weights `[C_in, C_out, k, k]` into workspace.
                try ctx.launch(spec.bwd.weight_pack.kernel, spec.bwd.weight_pack.launch, .{
                    .weight = p.weight.dl.addr(),
                    .packed_out = spec.packed_weight_addr,
                    .c_out = spec.c_out,
                    .c_in = spec.c_in,
                });

                // 2. Compute `grad_a` and optional `grad_skip` from packed backward weights.
                if (spec.grad_a_exec) |ga| try conv2d.runConv2dRaw(ctx, ga);
                if (spec.grad_skip_exec) |gs| try conv2d.runConv2dRaw(ctx, gs);

                // 3. Deterministic split-M `grad_weight` (writes BF16 directly when `splits == 1`,
                //    or FP32 partials `[splits, numel]` into workspace when `splits > 1`).
                try ctx.launch(spec.bwd.grad_weight.kernel, spec.bwd.grad_weight.launch, .{
                    .grad_out = p.grad_out.dl.addr(),
                    .a = p.a.dl.addr(),
                    .skip = if (spec.c_b > 0) p.skip.?.dl.addr() else 0,
                    .partials_or_out = if (spec.bwd.grad_weight.splits == 1) p.grad_weight.dl.addr() else spec.partials_addr,
                    .image_sizes = p.image_sizes.dl.addr(),
                    .num_images = @intCast(p.image_sizes.dl.dim(0)),
                    .total_tiles = @intCast(@backingInt(p.tile_count)),
                    .c_a_seen = spec.c_a_seen,
                    .c_b = spec.c_b,
                    .c_out = spec.c_out,
                    .a_r = @intCast(@backingInt(p.a_block_size)),
                    .out_r = @intCast(@backingInt(p.out_block_size)),
                    .uniform_h = @intCast(p.uniform_h),
                    .uniform_w = @intCast(p.uniform_w),
                    .splits = spec.bwd.grad_weight.splits,
                });

                // 4. Deterministic split reduction into BF16 `grad_weight` when `splits > 1`.
                if (spec.bwd.reduce) |red| {
                    try ctx.launch(red.kernel, red.launch, .{
                        .partials = spec.partials_addr,
                        .grad_weight = p.grad_weight.dl.addr(),
                        .splits = spec.bwd.grad_weight.splits,
                        .numel = spec.numel,
                    });
                }
            },
        }
    }
};

test "conv2d_varlen_bwd multi-arch workspace exact <= bound, SM80 vs SM86 vs SM89/SM120 selector, and PDL parity" {
    const tensor = host.HostLayoutEvaluator.TensorDescriptor.init;

    try std.testing.expect(conv2d_varlen_bwd.allocate_workspace);

    try std.testing.expectEqual(@as(u32, 2), residentCtasPerSm(dt.DeviceInfo.synthetic(80, 108), cfg.tiling_128x128x32));
    try std.testing.expectEqual(@as(u32, 3), residentCtasPerSm(dt.DeviceInfo.synthetic(80, 108), cfg.tiling_64x64x32));
    for ([_]u32{ 86, 89, 120 }) |arch| {
        const dev = dt.DeviceInfo.synthetic(arch, 142);
        try std.testing.expectEqual(@as(u32, 1), residentCtasPerSm(dev, cfg.tiling_128x128x32));
        try std.testing.expectEqual(@as(u32, 2), residentCtasPerSm(dev, cfg.tiling_64x64x32));
    }

    const dev89 = dt.DeviceInfo.synthetic(89, 142);
    const p_to16 = try selectBackward(dev89, 3, .space_to_depth, .rows, 1152, 1024, 64);
    try std.testing.expectEqual(@as(u32, 128), p_to16.grad_weight.tiling.tile_n);
    try std.testing.expectEqual(@as(u32, 1), p_to16.grad_weight.splits);
    try std.testing.expect(p_to16.reduce == null);
    try std.testing.expectEqual(@as(u64, 0), p_to16.grad_weight.partial_bytes);
    try std.testing.expect(!p_to16.weight_pack.launch.pdl);
    try std.testing.expect(!p_to16.grad_weight.launch.pdl);

    const p_to8 = try selectBackward(dev89, 3, .space_to_depth, .depth_to_space, 512, 192, 256);
    try std.testing.expectEqual(@as(u32, 64), p_to8.grad_weight.tiling.tile_n);
    try std.testing.expect(p_to8.grad_weight.splits > 1);
    try std.testing.expect(p_to8.reduce != null);
    try std.testing.expect(p_to8.grad_weight.partial_bytes > 0);

    const p_k1 = try selectBackward(dev89, 1, .rows, .rows, 512, 512, 62);
    try std.testing.expectEqual(@as(u32, 64), p_k1.grad_weight.tiling.tile_n);
    try std.testing.expect(p_k1.grad_weight.splits > 1);
    try std.testing.expect(p_k1.reduce != null);

    const p_sm80_med = try selectGradWeight(dt.DeviceInfo.synthetic(80, 84), 3, .rows, .rows, 512, 512, 64);
    const p_sm86_med = try selectGradWeight(dt.DeviceInfo.synthetic(86, 84), 3, .rows, .rows, 512, 512, 64);
    const p_sm89_med = try selectGradWeight(dt.DeviceInfo.synthetic(89, 84), 3, .rows, .rows, 512, 512, 64);
    const p_sm120_med = try selectGradWeight(dt.DeviceInfo.synthetic(120, 84), 3, .rows, .rows, 512, 512, 64);
    try std.testing.expectEqual(@as(u32, 128), p_sm80_med.tiling.tile_n);
    try std.testing.expectEqual(@as(u32, 64), p_sm86_med.tiling.tile_n);
    try std.testing.expectEqual(@as(u32, 128), p_sm89_med.tiling.tile_n);
    try std.testing.expectEqual(@as(u32, 128), p_sm120_med.tiling.tile_n);

    const Shape = struct { k: u32, c_a: u64, c_b: u64, c_out: u64, px: u64, tiles: u64, a_lay: ConvLayout, a_r: u64, out_lay: ConvLayout, out_r: u64 };
    const shapes = [_]Shape{
        .{ .k = 3, .c_a = 640, .c_b = 512, .c_out = 1024, .px = 8192, .tiles = 64, .a_lay = .space_to_depth, .a_r = 2, .out_lay = .rows, .out_r = 1 },
        .{ .k = 3, .c_a = 256, .c_b = 256, .c_out = 192, .px = 32768, .tiles = 256, .a_lay = .space_to_depth, .a_r = 2, .out_lay = .depth_to_space, .out_r = 8 },
        .{ .k = 1, .c_a = 512, .c_b = 0, .c_out = 512, .px = 7936, .tiles = 62, .a_lay = .rows, .a_r = 1, .out_lay = .rows, .out_r = 1 },
        .{ .k = 3, .c_a = 64, .c_b = 0, .c_out = 64, .px = 256, .tiles = 2, .a_lay = .depth_to_space, .a_r = 2, .out_lay = .space_to_depth, .out_r = 2 },
    };
    for (host.test_arches) |arch| {
        const expect_pdl = arch >= 90;
        for (host.test_sm_counts) |sms| {
            const dev = dt.DeviceInfo.synthetic(arch, sms);
            for (shapes) |s| {
                const c_in = s.c_a + s.c_b;
                const a_rows = switch (s.a_lay) {
                    .rows => s.px,
                    .space_to_depth => s.px / (s.a_r * s.a_r),
                    .depth_to_space => s.px * (s.a_r * s.a_r),
                };
                const a_cols = switch (s.a_lay) {
                    .rows => s.c_a,
                    .space_to_depth => s.c_a * (s.a_r * s.a_r),
                    .depth_to_space => s.c_a / (s.a_r * s.a_r),
                };
                const out_rows = switch (s.out_lay) {
                    .rows => s.px,
                    .space_to_depth => s.px / (s.out_r * s.out_r),
                    .depth_to_space => s.px * (s.out_r * s.out_r),
                };
                const out_cols = switch (s.out_lay) {
                    .rows => s.c_out,
                    .space_to_depth => s.c_out * (s.out_r * s.out_r),
                    .depth_to_space => s.c_out / (s.out_r * s.out_r),
                };
                const out_layouts = try host.resolveHostOutputLayouts(conv2d_varlen_bwd, dev, .{
                    .grad_out = tensor(&.{ out_rows, out_cols }, .bf16),
                    .a = tensor(&.{ a_rows, a_cols }, .bf16),
                    .skip = if (s.c_b > 0) tensor(&.{ s.px, s.c_b }, .bf16) else null,
                    .weight = tensor(&.{ s.c_out, c_in, s.k, s.k }, .bf16),
                    .image_sizes = tensor(&.{ 2, 2 }, .i32),
                    .kernel = s.k,
                    .a_layout = s.a_lay,
                    .a_block_size = s.a_r,
                    .out_layout = s.out_lay,
                    .out_block_size = s.out_r,
                    .pixels = s.px,
                    .tile_count = s.tiles,
                    .uniform_h = 0,
                    .uniform_w = 0,
                });
                const exact_ws = if (out_layouts.workspace) |w| try w.nbytes() else 0;
                const numel = s.c_out * c_in * s.k * s.k;
                const bound_ws = dt.alignUp(numel * 2, @as(u64, 256)) + @as(u64, cfg.max_splits) * numel * 4;
                try std.testing.expect(exact_ws <= bound_ws);
                try std.testing.expectEqual(s.c_b > 0, out_layouts.grad_skip != null);

                const p = try selectBackward(dev, s.k, s.a_lay, s.out_lay, c_in, s.c_out, s.tiles);
                try std.testing.expectEqual(expect_pdl, p.weight_pack.launch.pdl);
                try std.testing.expectEqual(expect_pdl, p.grad_weight.launch.pdl);
                if (p.reduce) |r| try std.testing.expectEqual(expect_pdl, r.launch.pdl);
            }
        }
    }
}
