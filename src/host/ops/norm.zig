const std = @import("std");
const host = @import("host");
const dt = host.device_table;
const configs = @import("configs");
const ops = configs.device_module;
pub const selection = struct {
    const norm_config = configs.norm.rms_norm;

    pub const Element = norm_config.Element;
    pub const Weight = norm_config.Weight;
    pub const Residual = norm_config.Residual;
    pub const Output = norm_config.Output;
    pub const Options = norm_config.Options;
    pub const Size = norm_config.Size;
    pub const instances = norm_config.instances;
    pub const sizesOf = norm_config.sizesOf;
    pub const Key = norm_config.Key;

    pub const NormScaling = enum(i64) { none = 0, tensorwise = 1, rowwise = 2, block128_f32 = 3, block128_e8m0 = 4, mxfp8 = 5, rowwise_e8m0 = 6 };
    pub const VarlenNormScaling = enum(i64) { none = 0, rowwise = 2, block128_f32 = 3, block128_e8m0 = 4, mxfp8 = 5, rowwise_e8m0 = 6 };
    pub const ResidualFp8Scaling = enum(i64) {
        none = 0,
        tensorwise = 1,
        rowwise = 2,
        block128_f32 = 3,
        block128_e8m0 = 4,
    };

    comptime {
        std.debug.assert(!@hasField(ResidualFp8Scaling, "mxfp8"));
        std.debug.assert(!@hasField(ResidualFp8Scaling, "rowwise_e8m0"));
    }

    pub const RmsNormPlan = struct {
        kernel: dt.Slots(configs.norm.RmsNormHost),
        instance_idx: u16,
        chunks_per_thread: u32,
        launch: dt.LaunchConfig,
    };

    const max_sizes: usize = blk: {
        var m: usize = 0;
        for (instances) |opts| {
            m = @max(m, sizesOf(opts).len);
        }
        break :blk m;
    };

    const kernel_table: [instances.len][max_sizes]?dt.Slots(configs.norm.RmsNormHost) = blk: {
        @setEvalBranchQuota(2_000_000);
        var table: [instances.len][max_sizes]?dt.Slots(configs.norm.RmsNormHost) = @splat(@splat(null));
        for (instances, 0..) |opts, i_idx| {
            const opts_sizes = sizesOf(opts);
            for (opts_sizes, 0..) |size, s_idx| {
                table[i_idx][s_idx] = dt.slot(Key(opts, size));
            }
        }
        break :blk table;
    };

    /// Returns the total number of `norm_config` kernels verified in `kernel_table`.
    pub const verified_kernel_count: usize = blk: {
        var total: usize = 0;
        for (instances) |opts| {
            total += sizesOf(opts).len;
        }
        break :blk total;
    };

    pub fn lookupKernel(instance_idx: u16, size_idx: usize) dt.Slots(configs.norm.RmsNormHost) {
        return kernel_table[instance_idx][size_idx].?;
    }

    pub fn findInstance(opts: Options) ?u16 {
        for (instances, 0..) |cand, i| {
            if (cand.x == opts.x and
                cand.weight == opts.weight and
                cand.residual == opts.residual and
                cand.output == opts.output)
            {
                return @intCast(i);
            }
        }
        return null;
    }

    const RowLayout = struct {
        threads_per_row: u32,
        rows_per_wg: u32,
    };

    pub fn rowLayout(width: u32, chunks_per_thread: u32) RowLayout {
        const chunks = width / norm_config.values_per_chunk;
        const t = dt.ceilDiv(chunks, chunks_per_thread);
        const threads_per_row: u32 = if (t <= 32)
            std.math.ceilPowerOfTwo(u32, @max(1, t)) catch 32
        else
            dt.alignUp(t, 32);
        const rows_per_wg: u32 = @max(1, 128 / threads_per_row);
        return .{
            .threads_per_row = threads_per_row,
            .rows_per_wg = rows_per_wg,
        };
    }

    /// Explicit SM-generation preferred `chunks_per_thread` table. Never depends on `rows`.
    /// Separates datacenter Blackwell (`sm100`: 64 warps/SM, HBM3e, hardware `f32x2`, `.maxnreg 96`)
    /// from workstation/consumer Blackwell (`sm120`: 48 warps/SM, GDDR7, scalarized `f32x2`)
    /// and prevents Ada (`sm89`) `fp8_tensorwise` from landing on 128-reg `c8` (33% occupancy).
    pub fn preferredChunks(gen: dt.SmGen, opts: Options, width: u32) ?u32 {
        if (!norm_config.isFp8(opts.output)) {
            return switch (gen) {
                .sm100 => if (width >= 128 and width < 256) 2 else null,
                .sm80, .sm86, .sm89, .sm90, .sm120 => null,
            };
        }
        if (!gen.resources().has_fp8) return null;
        if (opts.residual != .none) return 4;

        const chunks = width / norm_config.values_per_chunk;
        const is_blockwise = opts.output == .fp8_blockwise or opts.output == .fp8_blockwise_e8m0;
        const candidates: []const u32 = switch (gen) {
            .sm100 => &.{ 8, 4, 6, 2 },
            .sm89, .sm90, .sm120 => &.{ 4, 6, 2 },
            .sm80, .sm86 => return null,
        };

        for (candidates) |c| {
            if (chunks % c != 0) continue;
            const layout = rowLayout(width, c);
            if (c >= 8 and layout.threads_per_row < 16) continue;
            if (is_blockwise and layout.threads_per_row % 16 != 0) continue;
            if (opts.output == .mxfp8 and layout.threads_per_row % 4 != 0) continue;
            return c;
        }
        return 4;
    }

    fn pickSize(sizes: []const Size, gen: dt.SmGen, opts: Options, width: u32) !usize {
        const is_blockwise = opts.output == .fp8_blockwise or opts.output == .fp8_blockwise_e8m0;
        const min_chunks: u32 = if (width >= 256) 2 else 1;
        const pref = preferredChunks(gen, opts, width);

        if (pref) |target_c| {
            for (sizes, 0..) |sz, idx| {
                if (sz.chunks_per_thread != target_c or sz.maxWidth() < width) continue;
                const layout = rowLayout(width, sz.chunks_per_thread);
                if (is_blockwise and layout.threads_per_row % 16 != 0) continue;
                if (opts.output == .mxfp8 and layout.threads_per_row % 4 != 0) continue;
                return idx;
            }
        }

        for (sizes, 0..) |sz, idx| {
            if (sz.chunks_per_thread < min_chunks or sz.maxWidth() < width) continue;
            const layout = rowLayout(width, sz.chunks_per_thread);
            if (is_blockwise and layout.threads_per_row % 16 != 0) continue;
            if (opts.output == .mxfp8 and layout.threads_per_row % 4 != 0) continue;
            return idx;
        }

        for (sizes, 0..) |sz, idx| {
            if (sz.maxWidth() < width) continue;
            const layout = rowLayout(width, sz.chunks_per_thread);
            if (is_blockwise and layout.threads_per_row % 16 != 0) continue;
            if (opts.output == .mxfp8 and layout.threads_per_row % 4 != 0) continue;
            return idx;
        }

        return error.WidthExceedsKernelLimit;
    }

    fn pickSizeForInstance(instance_idx: u16, gen: dt.SmGen, opts: Options, width: u32) !struct { size_idx: usize, size: Size } {
        inline for (instances, 0..) |inst_opts, i| {
            if (i == instance_idx) {
                const opts_sizes = sizesOf(inst_opts);
                const idx = try pickSize(opts_sizes, gen, opts, width);
                return .{ .size_idx = idx, .size = opts_sizes[idx] };
            }
        }
        return error.UnsupportedOptions;
    }

    pub fn selectRmsNorm(
        dev: dt.DeviceInfo,
        opts: Options,
        rows: u32,
        width: u32,
    ) !RmsNormPlan {
        const instance_idx = findInstance(opts) orelse return error.UnsupportedOptions;
        const gen = dev.smGen() orelse return error.UnsupportedArch;
        if (norm_config.isFp8(opts.output) and !gen.resources().has_fp8) return error.UnsupportedArch;

        const is_blockwise = opts.output == .fp8_blockwise or opts.output == .fp8_blockwise_e8m0;
        if (width == 0 or width % norm_config.values_per_chunk != 0) return error.InvalidWidth;
        if ((is_blockwise or opts.output == .mxfp8) and width % norm_config.scale_group != 0) return error.InvalidWidth;

        const chosen = try pickSizeForInstance(instance_idx, gen, opts, width);
        const layout = rowLayout(width, chosen.size.chunks_per_thread);

        const gx = try dt.toGridDim(dt.ceilDiv(@as(u64, rows), layout.rows_per_wg));
        if (@as(u64, gx) * layout.rows_per_wg > std.math.maxInt(u32)) return error.GridDimOverflow;

        const x_bytes: u64 = if (opts.x == .f32) 4 else 2;
        const r_bytes: u64 = switch (opts.residual) {
            .none => 0,
            .bf16 => 2,
            .f32 => 4,
        };
        const y_bytes: u64 = switch (opts.output) {
            .bf16 => 2,
            .f32 => 4,
            .fp8_tensorwise, .fp8_rowwise, .fp8_blockwise, .fp8_blockwise_e8m0, .fp8_rowwise_e8m0, .mxfp8 => 1,
        };
        const total_io: u64 = @as(u64, rows) * @as(u64, width) * (x_bytes + r_bytes + y_bytes);

        // SM-generation concurrency policy:
        // - sm80, sm90, sm100, sm120: unthrottled (0 dynamic SMEM).
        // - sm86, sm89 (GDDR6): once total I/O exceeds L2, cap streaming CTAs/SM to 1 for
        //   residual norms (2 rows/CTA) and 2 for non-residual norms (measured +2.5% to +5.0%
        //   on RTX 6000 Ada vs unthrottled).
        const dyn_smem: u32 = switch (gen) {
            .sm80, .sm90, .sm100, .sm120 => 0,
            .sm86, .sm89 => if (dev.l2_cache_bytes > 0 and total_io > dev.l2_cache_bytes) blk: {
                const cap = gen.resources().smemCapForCtas(if (opts.residual != .none) 1 else 2);
                break :blk if (cap <= dev.max_shared_mem_optin) cap else 0;
            } else 0,
        };
        return .{
            .kernel = lookupKernel(instance_idx, chosen.size_idx),
            .instance_idx = instance_idx,
            .chunks_per_thread = chosen.size.chunks_per_thread,
            .launch = .{
                .grid = .{ gx, 1, 1 },
                .block = .{ layout.threads_per_row, layout.rows_per_wg, 1 },
                .cluster = .{ 1, 1, 1 },
                .shared_bytes = dyn_smem,
                .pdl = gen.resources().has_pdl,
            },
        };
    }

    pub const RmsNormVarlenPlan = struct {
        kernel: dt.Slots(configs.norm.RmsNormVarlenHost),
        instance_idx: u16,
        chunks_per_thread: u32,
        launch: dt.LaunchConfig,
    };

    pub fn selectRmsNormVarlen(dev: dt.DeviceInfo, opts: Options, rows: u32, width: u32) !RmsNormVarlenPlan {
        @setEvalBranchQuota(2_000_000);
        const packed_norm = configs.norm.rms_norm_varlen;
        const plan = try selectRmsNorm(dev, opts, rows, width);
        inline for (packed_norm.instances, 0..) |instance, i| {
            if (std.meta.eql(instance, opts)) {
                inline for (comptime sizesOf(instance)) |size| {
                    if (plan.chunks_per_thread == size.chunks_per_thread) {
                        return .{
                            .kernel = dt.slot(packed_norm.Key(instance, size)),
                            .instance_idx = i,
                            .chunks_per_thread = plan.chunks_per_thread,
                            .launch = plan.launch,
                        };
                    }
                }
            }
        }
        return error.UnsupportedOptions;
    }

    pub const qk_rope_threads: u32 = configs.norm.qk_rms_norm_rope.threads;

    pub fn ropeWidth(rope_numel: u64, rows: u64, head_dim: u64) !u32 {
        if (rows == 0 or rope_numel == 0 or rope_numel % rows != 0) return error.InvalidRopeShape;
        const width = rope_numel / rows;
        if (width > head_dim or width % 2 != 0) return error.InvalidRopeWidth;
        return dt.toU32(width);
    }

    pub const QkRmsNormRopePlan = struct {
        kernel: dt.Slots(configs.norm.QkRope),
        launch: dt.LaunchConfig,
    };

    fn qkRmsNormRopeKernel(head_dim: i64) !dt.Slots(configs.norm.QkRope) {
        const cfg = configs.norm.qk_rms_norm_rope;
        inline for (cfg.head_dims) |d| {
            if (head_dim == d) return dt.slot(cfg.Key(d));
        }
        return error.UnsupportedHeadDim;
    }

    pub fn selectQkRmsNormRope(
        dev: dt.DeviceInfo,
        head_dim: i64,
        rows: u64,
        attn_dim: u64,
    ) !QkRmsNormRopePlan {
        const gen = dev.smGen() orelse return error.UnsupportedArch;
        if (!gen.resources().has_fp8) return error.UnsupportedArch;
        const kernel = try qkRmsNormRopeKernel(head_dim);
        _ = try dt.toU32(rows);
        _ = try dt.toU32(attn_dim);
        if (attn_dim % @as(u64, @intCast(head_dim)) != 0) return error.InvalidAttnDimAlignment;
        const gx = try dt.chunkGrid(rows * 3 * (attn_dim / 8), qk_rope_threads);
        return .{
            .kernel = kernel,
            .launch = .{
                .grid = .{ gx, 1, 1 },
                .block = .{ qk_rope_threads, 1, 1 },
                .pdl = gen.resources().has_pdl,
            },
        };
    }
};

pub const RmsNormParams = struct {
    x: host.Tensor,
    weight: ?host.Tensor,
    fp8_scale_in: ?host.Tensor, // static scalar f32 for fp8_tensorwise
    a: f64, // fp32 scalar in (a + W)
    eps: f64,
    fp8_scaling: selection.NormScaling,
    out: host.MutTensor,
    scales_out: ?host.MutTensor,
};

pub const RmsNormResidualParams = struct {
    x: host.Tensor,
    residual: host.Tensor,
    weight: ?host.Tensor,
    fp8_scale_in: ?host.Tensor, // static scalar f32 for fp8_tensorwise
    a: f64, // fp32 scalar in (a + W)
    eps: f64,
    fp8_scaling: selection.ResidualFp8Scaling,
    out: host.MutTensor,
    scales_out: ?host.MutTensor,
};

const RmsNormArgs = struct {
    cu_seqlens: ?host.Tensor = null,
    x: host.Tensor,
    weight: ?host.Tensor,
    residual: ?host.Tensor,
    fp8_scale_in: ?host.Tensor,
    a: f64,
    eps: f64,
    fp8_scaling: selection.NormScaling,
    out: host.MutTensor,
    scales_out: ?host.MutTensor,
};

fn rmsNormOutputLayouts(
    eval: anytype,
    x: @TypeOf(eval.*).TensorDescriptor,
    weight: ?@TypeOf(eval.*).TensorDescriptor,
    residual: ?@TypeOf(eval.*).TensorDescriptor,
    fp8_scale_in: ?@TypeOf(eval.*).TensorDescriptor,
    fp8_scaling: selection.NormScaling,
) !host.LayoutResults(@TypeOf(eval.*), RmsNormParams) {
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

    if (fp8_scaling != .none) try eval.requireElement(x, .bf16, error.InvalidDtype);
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
        .mxfp8 => {
            const width = eval.lastAxis(x);
            try eval.requireDivisible(width, 128, error.InvalidWidth);
            return .{
                .out = eval.matchingShape(x, eval.elementLit(.fp8_e4m3), .row_major_strided),
                .scales_out = eval.mxfp8Scales2D(eval.leadingAxisProduct(x), width, eval.deviceOf(x)),
            };
        },
        .rowwise_e8m0 => return .{
            .out = eval.matchingShape(x, eval.elementLit(.fp8_e4m3), .row_major_strided),
            .scales_out = try eval.leadingAxesWithLast(x, eval.constant(1), eval.elementLit(.e8m0), .trailing_singleton_or_1d),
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

fn residualToNormScaling(scaling: selection.ResidualFp8Scaling) selection.NormScaling {
    return switch (scaling) {
        .none => .none,
        .tensorwise => .tensorwise,
        .rowwise => .rowwise,
        .block128_f32 => .block128_f32,
        .block128_e8m0 => .block128_e8m0,
    };
}

fn varlenToNormScaling(scaling: selection.VarlenNormScaling) selection.NormScaling {
    return switch (scaling) {
        .none => .none,
        .rowwise => .rowwise,
        .block128_f32 => .block128_f32,
        .block128_e8m0 => .block128_e8m0,
        .mxfp8 => .mxfp8,
        .rowwise_e8m0 => .rowwise_e8m0,
    };
}

pub const rms_norm = struct {
    pub const Params = RmsNormParams;

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
        return rmsNormOutputLayouts(
            eval,
            args.x,
            args.weight,
            null,
            args.fp8_scale_in,
            args.fp8_scaling,
        );
    }

    pub fn workCounts(p: Params) !host.WorkCounts {
        const elems = try p.x.dl.checkedNumel();
        const ca = host.layout.checkedAddU64;
        const read_bytes = try ca(
            try ca(try p.x.dl.checkedNbytes(), try host.layout.checkedOptionalBytesDL(p.weight)),
            try host.layout.checkedOptionalBytesDL(p.fp8_scale_in),
        );
        const write_bytes = try ca(try p.out.dl.checkedNbytes(), try host.layout.checkedOptionalMutBytesDL(p.scales_out));
        return .{
            .flop_count = try host.layout.checkedMulU64(4, elems),
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = .none,
        };
    }

    pub const Exec = NormExec;
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        if (!p.x.dl.isCuda()) return error.ExpectedCudaTensor;
        return planRms(env, .{
            .x = p.x,
            .weight = p.weight,
            .residual = null,
            .fp8_scale_in = p.fp8_scale_in,
            .a = p.a,
            .eps = p.eps,
            .fp8_scaling = p.fp8_scaling,
            .out = p.out,
            .scales_out = p.scales_out,
        });
    }
    pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
        switch (exec) {
            inline else => |e| try e.submit(ctx),
        }
    }
};

pub const rms_norm_varlen = struct {
    pub const Params = struct { x: host.Tensor, weight: host.Tensor, cu_seqlens: host.Tensor, a: f64, eps: f64, fp8_scaling: selection.VarlenNormScaling, out: host.MutTensor, scales_out: ?host.MutTensor };

    pub fn layouts(eval: anytype, args: host.LayoutArgs(@TypeOf(eval.*), Params)) !host.LayoutResults(@TypeOf(eval.*), Params) {
        try eval.requireRank(args.x, 2);
        try eval.requireRank(args.weight, 2);
        try eval.requireRank(args.cu_seqlens, 1);
        try eval.requireSameCudaDevice(args.x, args.cu_seqlens);
        try eval.requireElement(args.cu_seqlens, .i32, error.InvalidDtype);
        const b = eval.axis(args.weight, 0);
        try eval.requirePositive(b, error.InvalidBatch);
        _ = try eval.requireU32(b);
        try eval.requireExtentEq(eval.axis(args.cu_seqlens, 0), eval.add(b, eval.constant(1)));
        try eval.requireExtentEq(eval.lastAxis(args.x), eval.lastAxis(args.weight));
        try eval.requireDivisible(eval.lastAxis(args.x), 8, error.InvalidWidth);
        const outputs = try rmsNormOutputLayouts(eval, args.x, args.weight, null, null, varlenToNormScaling(args.fp8_scaling));
        return .{ .out = outputs.out, .scales_out = outputs.scales_out };
    }
    pub fn workCounts(p: Params) !host.WorkCounts {
        const ca = host.layout.checkedAddU64;
        return .{
            .flop_count = try host.layout.checkedMulU64(4, try p.x.dl.checkedNumel()),
            .read_bytes = try ca(try ca(try p.x.dl.checkedNbytes(), try p.weight.dl.checkedNbytes()), try p.cu_seqlens.dl.checkedNbytes()),
            .write_bytes = try ca(try p.out.dl.checkedNbytes(), try host.layout.checkedOptionalMutBytesDL(p.scales_out)),
            .compute_unit = .none,
        };
    }
    pub const Exec = NormExec;
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        if (!p.x.dl.isCuda()) return error.ExpectedCudaTensor;
        if (!p.cu_seqlens.dl.isContiguous()) return error.InvalidStride;
        if (p.cu_seqlens.dl.data == null) return error.NullPointer;
        const cu_addr = try p.cu_seqlens.dl.checkedAddr();
        if (cu_addr % 4 != 0) return error.InvalidStride;
        return planRms(env, .{
            .x = p.x,
            .weight = p.weight,
            .cu_seqlens = p.cu_seqlens,
            .a = p.a,
            .eps = p.eps,
            .out = p.out,
            .scales_out = p.scales_out,
            .fp8_scale_in = null,
            .residual = null,
            .fp8_scaling = varlenToNormScaling(p.fp8_scaling),
        });
    }
    pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
        switch (exec) {
            inline else => |e| try e.submit(ctx),
        }
    }
};

pub const rms_norm_residual = struct {
    pub const Params = RmsNormResidualParams;

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
        return rmsNormOutputLayouts(
            eval,
            args.x,
            args.weight,
            args.residual,
            args.fp8_scale_in,
            residualToNormScaling(args.fp8_scaling),
        );
    }

    pub fn workCounts(p: Params) !host.WorkCounts {
        const elems = try p.x.dl.checkedNumel();
        const ca = host.layout.checkedAddU64;
        const read_bytes = try ca(
            try ca(try p.x.dl.checkedNbytes(), try host.layout.checkedOptionalBytesDL(p.weight)),
            try ca(try p.residual.dl.checkedNbytes(), try host.layout.checkedOptionalBytesDL(p.fp8_scale_in)),
        );
        const write_bytes = try ca(try p.out.dl.checkedNbytes(), try host.layout.checkedOptionalMutBytesDL(p.scales_out));
        return .{
            .flop_count = try host.layout.checkedMulU64(4, elems),
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = .none,
        };
    }

    pub const Exec = NormExec;
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        if (!p.x.dl.isCuda()) return error.ExpectedCudaTensor;
        return planRms(env, .{
            .x = p.x,
            .weight = p.weight,
            .residual = p.residual,
            .fp8_scale_in = p.fp8_scale_in,
            .a = p.a,
            .eps = p.eps,
            .fp8_scaling = residualToNormScaling(p.fp8_scaling),
            .out = p.out,
            .scales_out = p.scales_out,
        });
    }
    pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
        switch (exec) {
            inline else => |e| try e.submit(ctx),
        }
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

fn asMatrix(dl: *const host.DLTensor) !MatrixView {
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

fn checkSameCudaDevice(dev_id: i32, dl: *const host.DLTensor) !void {
    if (!dl.isCuda() or dl.device.device_id != dev_id) return error.DeviceMismatch;
}

fn elementBytes(elem: selection.Element) u64 {
    return switch (elem) {
        .bf16 => 2,
        .f32 => 4,
    };
}

fn checkAligned16(dl: *const host.DLTensor, view: MatrixView, elem_bytes: u64) !void {
    if (dl.addr() % 16 != 0) return error.AlignmentRequired;
    if (view.rows > 1 and (@as(u64, view.row_stride) * elem_bytes) % 16 != 0) {
        return error.AlignmentRequired;
    }
}

fn resolveBroadcast(
    x_dl: *const host.DLTensor,
    x_rows: u32,
    width: u32,
    t_dl: *const host.DLTensor,
    elem_bytes: u64,
) !BroadcastView {
    try checkSameCudaDevice(x_dl.device.device_id, t_dl);
    if (t_dl.ndim < 1) return error.InvalidRank;
    const x_nd: usize = @intCast(x_dl.ndim);
    const t_nd: usize = @intCast(t_dl.ndim);

    if (t_dl.dim(t_nd - 1) != width) return error.ShapeMismatch;
    if (t_dl.strides) |strides| {
        if (strides[t_nd - 1] < 0) return error.InvalidStride;
    }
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
                if (t_dl.strides) |strides| {
                    if (strides[p - 1] < 0) return error.InvalidStride;
                }
                const row_stride64 = t_dl.stride(p - 1);
                if (row_stride64 > std.math.maxInt(u32)) return error.InvalidStride;
                if ((row_stride64 * elem_bytes) % 16 != 0) return error.AlignmentRequired;
                var expected_stride: u64 = row_stride64;
                var i: usize = p;
                while (i > 0) {
                    i -= 1;
                    const d = t_dl.dim(i);
                    if (d > 1) {
                        if (t_dl.strides) |strides| {
                            if (strides[i] < 0) return error.InvalidStride;
                        }
                        if (t_dl.stride(i) != expected_stride) {
                            return error.InvalidStride;
                        }
                        expected_stride = std.math.mul(u64, expected_stride, d) catch return error.InvalidStride;
                    }
                }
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

const NormExec = union(enum) { packed_rows: host.Launch(configs.norm.RmsNormVarlenHost), dense: host.Launch(configs.norm.RmsNormHost) };
fn planRms(env: host.PlanEnv, p: RmsNormArgs) !?NormExec {
    const x_dl = p.x.dl;
    if (!x_dl.isCuda()) return error.ExpectedCudaTensor;
    const dev_id = x_dl.device.device_id;

    const x_elem: selection.Element = if (x_dl.isBf16())
        .bf16
    else if (x_dl.isF32())
        .f32
    else
        return error.InvalidDtype;

    const x_view = try asMatrix(x_dl);
    const rows = x_view.rows;
    const width = x_view.width;

    const weight: selection.Weight = if (p.weight) |w| blk: {
        if (w.dl.isBf16()) {
            break :blk .bf16;
        } else if (w.dl.isF32()) {
            break :blk .f32;
        } else {
            return error.InvalidDtype;
        }
    } else .none;

    const residual: selection.Residual = if (p.residual) |r| blk: {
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
    const output: selection.Output = switch (p.fp8_scaling) {
        .none => switch (x_elem) {
            .bf16 => if (out_dl.isBf16()) .bf16 else return error.InvalidDtype,
            .f32 => if (out_dl.isF32()) .f32 else return error.InvalidDtype,
        },
        .mxfp8 => if (out_dl.isFp8E4m3()) .mxfp8 else return error.InvalidDtype,
        .rowwise_e8m0 => if (out_dl.isFp8E4m3()) .fp8_rowwise_e8m0 else return error.InvalidDtype,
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

    const opts: selection.Options = .{
        .x = x_elem,
        .weight = weight,
        .residual = residual,
        .output = output,
    };

    if (selection.findInstance(opts) == null) return error.UnsupportedOptions;

    const x_bytes = elementBytes(x_elem);
    if (rows > 0) try checkAligned16(x_dl, x_view, x_bytes);

    const is_fp8 = output != .bf16 and output != .f32;
    const is_blockwise = output == .fp8_blockwise or output == .fp8_blockwise_e8m0;
    const out_view = try asMatrix(out_dl);
    if (out_view.rows != rows or out_view.width != width) return error.ShapeMismatch;
    if (rows > 0) {
        if (is_fp8) {
            if (out_dl.addr() % 8 != 0) return error.AlignmentRequired;
            if (out_view.rows > 1 and out_view.row_stride % 8 != 0) return error.AlignmentRequired;
        } else {
            const out_bytes: u64 = if (output == .f32) 4 else 2;
            try checkAligned16(out_dl, out_view, out_bytes);
        }
    }

    var w_ptr: u64 = 0;
    var w_stride: u32 = 0;
    var w_group_rows: u32 = 1;
    if (p.weight) |w| {
        const w_bytes: u64 = if (weight == .f32) 4 else 2;
        const wv: BroadcastView = if (p.cu_seqlens != null) blk: {
            const mat = try asMatrix(w.dl);
            try checkAligned16(w.dl, mat, w_bytes);
            break :blk .{ .ptr = w.dl.addr(), .stride = mat.row_stride, .group_rows = 1 };
        } else try resolveBroadcast(x_dl, rows, width, w.dl, w_bytes);
        // Only vector (stride == 0) arguments may differ from X dtype (up to f32).
        if (residual != .none and wv.stride != 0 and ((x_elem == .bf16 and weight != .bf16) or (x_elem == .f32 and weight != .f32))) {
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
            if (sc.dl.data == null) return error.NullPointer;
            if (sc.dl.addr() % 4 != 0) return error.AlignmentRequired;
            y_scales_ptr = sc.dl.addr();
        },
        .mxfp8 => {
            const sc = (p.scales_out orelse return error.MissingScalesOut).dl;
            if (!sc.isE8m0() or !sc.isContiguous() or (rows > 0 and sc.addr() % 4 != 0)) return error.InvalidScaleShape;
            y_scales_ptr = sc.addr();
        },
        .fp8_rowwise, .fp8_rowwise_e8m0 => {
            const sc_out = p.scales_out orelse return error.MissingScalesOut;
            try checkSameCudaDevice(dev_id, sc_out.dl);
            if (output == .fp8_rowwise_e8m0) {
                if (!sc_out.dl.isE8m0()) return error.InvalidDtype;
            } else {
                if (!sc_out.dl.isF32()) return error.InvalidDtype;
                if (rows > 0 and sc_out.dl.addr() % 4 != 0) return error.AlignmentRequired;
            }
            if (sc_out.dl.ndim == 1) {
                if (sc_out.dl.dim(0) != rows) return error.ShapeMismatch;
                const st = sc_out.dl.stride(0);
                if (st > std.math.maxInt(u32)) return error.InvalidStride;
                if (rows > 1 and st == 0) return error.InvalidStride;
                y_scale_stride = @intCast(st);
            } else {
                const nd: usize = @intCast(sc_out.dl.ndim);
                if (sc_out.dl.dim(nd - 1) != 1) return error.ShapeMismatch;
                if (nd == 2) {
                    if (sc_out.dl.dim(0) != rows) return error.ShapeMismatch;
                    const st = sc_out.dl.stride(0);
                    if (st > std.math.maxInt(u32)) return error.InvalidStride;
                    if (rows > 1 and st == 0) return error.InvalidStride;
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

    const dev = env.dev;
    if (p.cu_seqlens) |cu| {
        const plan = try selection.selectRmsNormVarlen(dev, opts, rows, width);
        if (rows == 0) return null;
        return .{ .packed_rows = .{ .slot = plan.kernel, .config = plan.launch, .args = .{
            .x = x_dl.addr(),
            .x_stride = x_view.row_stride,
            .w = w_ptr,
            .w_stride = w_stride,
            .cu_seqlens = cu.dl.addr(),
            .batch = @intCast(p.weight.?.dl.dim(0)),
            .y = out_dl.addr(),
            .y_stride = out_view.row_stride,
            .y_scales = y_scales_ptr,
            .y_scale_stride = y_scale_stride,
            .rows = rows,
            .width = width,
            .a = @floatCast(p.a),
            .eps = @floatCast(p.eps),
        } } };
    }
    const plan = try selection.selectRmsNorm(dev, opts, rows, width);
    if (rows == 0) return null;
    return .{ .dense = .{ .slot = plan.kernel, .config = plan.launch, .args = .{
        .x = x_dl.addr(),
        .x_stride = x_view.row_stride,
        .w = w_ptr,
        .w_stride = w_stride,
        .w_group_rows = w_group_rows,
        .r = r_ptr,
        .r_stride = r_stride,
        .r_group_rows = r_group_rows,
        .y = out_dl.addr(),
        .y_stride = out_view.row_stride,
        .y_scales = y_scales_ptr,
        .y_scale_stride = y_scale_stride,
        .rows = rows,
        .width = width,
        .a = @floatCast(p.a),
        .eps = @floatCast(p.eps),
    } } };
}

pub const QkRmsNormRopeParams = struct {
    z: host.Tensor,
    qk_scales: host.Tensor,
    rope: host.Tensor,
    eps: f64,
    head_dim: i64,
    q_out: host.MutTensor,
    kv_out: host.MutTensor,
};

pub const qk_rms_norm_rope = struct {
    pub const Params = QkRmsNormRopeParams;

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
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

    pub fn workCounts(p: Params) !host.WorkCounts {
        const ca = host.layout.checkedAddU64;
        return .{
            .flop_count = try host.layout.checkedMulU64(6, try p.q_out.dl.checkedNumel()),
            .read_bytes = try ca(try ca(try p.z.dl.checkedNbytes(), try p.qk_scales.dl.checkedNbytes()), try p.rope.dl.checkedNbytes()),
            .write_bytes = try ca(try p.q_out.dl.checkedNbytes(), try p.kv_out.dl.checkedNbytes()),
            .compute_unit = .none,
        };
    }

    pub const Exec = host.Launch(configs.norm.QkRope);
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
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
        if (rows == 0 or attn_dim == 0) return null;

        if (p.head_dim != 64 and p.head_dim != 128 and p.head_dim != 256) return error.UnsupportedHeadDim;
        const head_dim_u: u64 = @intCast(p.head_dim);
        if (attn_dim % head_dim_u != 0) return error.InvalidAttnDimAlignment;
        const n_heads = attn_dim / head_dim_u;
        if (qk_scales.numel() != n_heads) return error.InvalidScaleCount;

        const scales_bf16: u32 = if (qk_scales.isBf16())
            1
        else if (qk_scales.isF32())
            0
        else
            return error.UnsupportedScaleDtype;

        const rope_width = try selection.ropeWidth(rope.numel(), rows, head_dim_u);
        const ka = configs.kernel_abi;
        if (z.data == null or p.q_out.dl.data == null or p.kv_out.dl.data == null or rope.data == null or qk_scales.data == null) {
            return error.NullPointer;
        }
        if (!dt.isAligned(z.addr(), ka.pointerAlign(configs.norm.QkRope, "z"))) return error.UnalignedInput;
        if (!dt.isAligned(p.q_out.dl.addr(), ka.pointerAlign(configs.norm.QkRope, "q"))) return error.AlignmentRequired;
        if (!dt.isAligned(p.kv_out.dl.addr(), ka.pointerAlign(configs.norm.QkRope, "kv"))) return error.AlignmentRequired;
        if (!dt.isAligned(rope.addr(), ka.pointerAlign(configs.norm.QkRope, "rope"))) return error.AlignmentRequired;
        const qk_scale_align: u64 = if (scales_bf16 != 0) ka.pointerAlign(configs.norm.QkRope, "qk_scales") else @alignOf(f32);
        if (!dt.isAligned(qk_scales.addr(), qk_scale_align)) return error.AlignmentRequired;

        const dev = env.dev;
        const choice = try selection.selectQkRmsNormRope(dev, p.head_dim, rows, attn_dim);
        return .{ .slot = choice.kernel, .config = choice.launch, .args = .{
            .z = z.addr(),
            .q = p.q_out.dl.addr(),
            .kv = p.kv_out.dl.addr(),
            .qk_scales = qk_scales.addr(),
            .scales_bf16 = scales_bf16,
            .rope = rope.addr(),
            .rows = try dt.toU32(rows),
            .attn_dim = try dt.toU32(attn_dim),
            .rope_width = rope_width,
            .eps = @floatCast(p.eps),
        } };
    }
    pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
        try exec.submit(ctx);
    }
};

const DeviceInfo = host.DeviceInfo;
const HostEval = host.HostLayoutEvaluator;

test "packed normalization validation and arch guards" {
    const Op = @This().rms_norm_varlen;
    const dev = DeviceInfo.synthetic(89, 128);
    const tensor = HostEval.TensorDescriptor.init;
    var args: host.LayoutArgs(HostEval, Op.Params) = .{
        .x = tensor(&.{ 0, 128 }, .bf16),
        .weight = tensor(&.{ 3, 128 }, .f32),
        .cu_seqlens = tensor(&.{4}, .i32),
        .fp8_scaling = .mxfp8,
        .a = 1,
        .eps = 1e-6,
    };
    const layouts = try host.resolveHostOutputLayouts(Op, dev, args);
    try std.testing.expectEqual(0, try layouts.out.nbytes());
    args.weight = tensor(&.{ 0, 128 }, .bf16);
    try std.testing.expectError(error.InvalidBatch, host.resolveHostOutputLayouts(Op, dev, args));
    args.weight = tensor(&.{ 4, 128 }, .bf16);
    try std.testing.expectError(error.ShapeMismatch, host.resolveHostOutputLayouts(Op, dev, args));
    args.x = tensor(&.{ 31, 136 }, .bf16);
    args.weight = tensor(&.{ 3, 136 }, .bf16);
    try std.testing.expectError(error.InvalidWidth, host.resolveHostOutputLayouts(Op, dev, args));
    args.fp8_scaling = .block128_f32;
    try std.testing.expectError(error.InvalidWidth, host.resolveHostOutputLayouts(Op, dev, args));
    args.fp8_scaling = .rowwise_e8m0;
    const row = try host.resolveHostOutputLayouts(Op, dev, args);
    try std.testing.expectEqual(31, try row.scales_out.?.nbytes());

    const opts_fp8_b128: selection.Options = .{ .x = .bf16, .weight = .bf16, .residual = .none, .output = .fp8_blockwise_e8m0 };
    for ([_]u32{ 80, 86 }) |arch| {
        const old_dev = DeviceInfo.synthetic(arch, 108);
        try std.testing.expectError(error.UnsupportedArch, selection.selectRmsNorm(old_dev, opts_fp8_b128, 1024, 4096));
        try std.testing.expectError(error.UnsupportedArch, selection.selectQkRmsNormRope(old_dev, 128, 1024, 4096));
    }
    for ([_]u32{ 89, 90, 100, 103, 120, 121 }) |arch| {
        const fp8_dev = DeviceInfo.synthetic(arch, 132);
        const rn = try selection.selectRmsNorm(fp8_dev, opts_fp8_b128, 1024, 4096);
        try std.testing.expectEqual(arch >= 90, rn.launch.pdl);
        const qk = try selection.selectQkRmsNormRope(fp8_dev, 128, 1024, 4096);
        try std.testing.expectEqual(arch >= 90, qk.launch.pdl);
    }
}

test "rms_norm broadcast stride validation across interior size-1 dimensions" {
    const mk = struct {
        fn dl(addr: u64, et: host.ElementType, sh: []i64, st: ?[]i64) host.DLTensor {
            return .{
                .data = @ptrFromInt(addr),
                .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
                .ndim = @intCast(sh.len),
                .dtype = et.toDL(),
                .shape = sh.ptr,
                .strides = if (st) |s| s.ptr else null,
                .byte_offset = 0,
            };
        }
    }.dl;

    const env: host.PlanEnv = .{ .dev = DeviceInfo.synthetic(89, 128) };
    var x_sh = [_]i64{ 2, 1, 3, 4, 128 };
    const x_dl = mk(0x10000, .bf16, &x_sh, null);
    const out_dl = mk(0x20000, .bf16, &x_sh, null);

    const planWith = struct {
        fn call(e: host.PlanEnv, x: *const host.DLTensor, out: *const host.DLTensor, w: *const host.DLTensor) !?NormExec {
            return rms_norm.plan(e, .{
                .x = .{ .dl = x },
                .weight = .{ .dl = w },
                .fp8_scale_in = null,
                .a = 1.0,
                .eps = 1e-6,
                .fp8_scaling = .none,
                .out = .{ .dl = out },
                .scales_out = null,
            });
        }
    }.call;

    // Invalid Case 3: interior size-1 dim breaks naive adjacent-axis stride check.
    var bad_sh = [_]i64{ 2, 1, 3, 128 };
    var as_strided_zero_st = [_]i64{ 0, 0, 128, 1 };
    const bad_zero_dl = mk(0x30000, .bf16, &bad_sh, &as_strided_zero_st);
    try std.testing.expectError(error.InvalidStride, planWith(env, &x_dl, &out_dl, &bad_zero_dl));

    // Invalid Case 3: strided slice `full[:, ::8, :, :]` from (2, 8, 3, 128).
    var sliced_st = [_]i64{ 3072, 3072, 128, 1 };
    const bad_slice_dl = mk(0x30000, .bf16, &bad_sh, &sliced_st);
    try std.testing.expectError(error.InvalidStride, planWith(env, &x_dl, &out_dl, &bad_slice_dl));

    // Invalid Case 3: mixed zero inner stride with non-zero outer stride.
    var mixed_zero_st = [_]i64{ 384, 0, 0, 1 };
    const bad_mixed_dl = mk(0x30000, .bf16, &bad_sh, &mixed_zero_st);
    try std.testing.expectError(error.InvalidStride, planWith(env, &x_dl, &out_dl, &bad_mixed_dl));

    // Invalid Case 3: trailing size-1 dim plus interior size-1 dim with broken outer stride.
    var bad_trail_sh = [_]i64{ 2, 1, 3, 1, 128 };
    var bad_trail_st = [_]i64{ 3072, 3072, 128, 128, 1 };
    const bad_trail_dl = mk(0x30000, .bf16, &bad_trail_sh, &bad_trail_st);
    try std.testing.expectError(error.InvalidStride, planWith(env, &x_dl, &out_dl, &bad_trail_dl));

    // Invalid Case 3: consecutive interior size-1 dims.
    var x6_sh = [_]i64{ 2, 1, 1, 3, 4, 128 };
    const x6_dl = mk(0x10000, .bf16, &x6_sh, null);
    const out6_dl = mk(0x20000, .bf16, &x6_sh, null);
    var bad5_sh = [_]i64{ 2, 1, 1, 3, 128 };
    var bad5_st = [_]i64{ 0, 0, 0, 128, 1 };
    const bad5_dl = mk(0x30000, .bf16, &bad5_sh, &bad5_st);
    try std.testing.expectError(error.InvalidStride, planWith(env, &x6_dl, &out6_dl, &bad5_dl));

    // Valid Case 1: 1D weight [D].
    var w1d_sh = [_]i64{128};
    const w1d_dl = mk(0x30000, .bf16, &w1d_sh, null);
    const exec_1d = (try planWith(env, &x_dl, &out_dl, &w1d_dl)).?.dense;
    try std.testing.expectEqual(@as(u32, 0), exec_1d.args.w_stride);
    try std.testing.expectEqual(@as(u32, 1), exec_1d.args.w_group_rows);

    // Valid Case 2: contiguous full-rank [..., D].
    const w_full_dl = mk(0x30000, .bf16, &x_sh, null);
    const exec_full = (try planWith(env, &x_dl, &out_dl, &w_full_dl)).?.dense;
    try std.testing.expectEqual(@as(u32, 128), exec_full.args.w_stride);
    try std.testing.expectEqual(@as(u32, 1), exec_full.args.w_group_rows);

    // Valid Case 3: prefix broadcast across interior size-1 dim (arbitrary stride on size-1 axis).
    var ok_contig_st = [_]i64{ 384, 0, 128, 1 };
    const ok_contig_dl = mk(0x30000, .bf16, &bad_sh, &ok_contig_st);
    const exec_contig = (try planWith(env, &x_dl, &out_dl, &ok_contig_dl)).?.dense;
    try std.testing.expectEqual(@as(u32, 128), exec_contig.args.w_stride);
    try std.testing.expectEqual(@as(u32, 4), exec_contig.args.w_group_rows);

    // Valid Case 3: aligned padded inner row stride preserved across interior size-1 dim.
    var ok_padded_st = [_]i64{ 768, 999, 256, 1 };
    const ok_padded_dl = mk(0x30000, .bf16, &bad_sh, &ok_padded_st);
    const exec_padded = (try planWith(env, &x_dl, &out_dl, &ok_padded_dl)).?.dense;
    try std.testing.expectEqual(@as(u32, 256), exec_padded.args.w_stride);
    try std.testing.expectEqual(@as(u32, 4), exec_padded.args.w_group_rows);

    // Valid Case 3: true broadcast (stride == 0 across all prefix dims).
    var ok_bcast_st = [_]i64{ 0, 0, 0, 1 };
    const ok_bcast_dl = mk(0x30000, .bf16, &bad_sh, &ok_bcast_st);
    const exec_bcast = (try planWith(env, &x_dl, &out_dl, &ok_bcast_dl)).?.dense;
    try std.testing.expectEqual(@as(u32, 0), exec_bcast.args.w_stride);
    try std.testing.expectEqual(@as(u32, 4), exec_bcast.args.w_group_rows);
}
