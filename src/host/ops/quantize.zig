const std = @import("std");
const host = @import("host");
const dt = host.device_table;
const configs = @import("configs");
const ops = configs.device_module;
pub const selection = struct {
    const swizzled = configs.quantize.quantize_fp8_swizzled;
    const linear = configs.quantize.quantize_fp8_linear;

    pub const Fp8Granularity = host.layout.Fp8Granularity;
    pub const ScaleLayout = host.layout.ScaleLayout;
    pub const Mxfp8Axis = host.layout.Mxfp8Axis;

    pub const Element = swizzled.Element;
    pub const swizzled_threads: u32 = swizzled.threads;
    pub const narrow_row_threads: u32 = swizzled.narrow_row_threads;
    pub const column_mxfp8_threads: u32 = swizzled.column_threads;
    pub const swizzled_chunk_values: u64 = swizzled.chunk_values;
    pub const row_chunks: u64 = swizzled.row_chunks;
    pub const held_rowwise_narrow_max_width: u64 = narrow_row_threads * swizzled_chunk_values; // 2048
    pub const held_rowwise_mid_max_width: u64 = swizzled_threads * swizzled_chunk_values; // 4096
    pub const held_rowwise_max_width: u64 = swizzled_threads * row_chunks * swizzled_chunk_values; // 16384

    pub const linear_quantize_threads: u32 = linear.threads;

    pub const atom_rows: u64 = 128;
    pub const atom_blocks: u64 = 4;
    pub const mxfp8_block: u64 = 32;
    pub const block128_tile: u64 = 128;

    pub const Mxfp8Kernel = union(enum) {
        block: dt.Slots(configs.quantize.QuantizeBlockHost),
        column: dt.Slots(configs.quantize.QuantizeColumnHost),

        pub fn id(self: Mxfp8Kernel) u16 {
            return switch (self) {
                inline else => |k| @backingInt(k),
            };
        }

        pub fn name(self: Mxfp8Kernel) []const u8 {
            return switch (self) {
                inline else => |k| dt.metadata(k).name,
            };
        }

        pub fn launchMeta(self: Mxfp8Kernel) ops.LaunchMeta {
            return switch (self) {
                inline else => |k| dt.metadata(k).launch,
            };
        }
    };

    pub const Fp8Kernel = union(enum) {
        tensor: dt.Slots(configs.quantize.QuantizeTensor),
        linear: dt.Slots(configs.quantize.QuantizeLinearHost),
        block: dt.Slots(configs.quantize.QuantizeBlockHost),
        tile: dt.Slots(configs.quantize.QuantizeTileHost),
        row: dt.Slots(configs.quantize.QuantizeRow),
        held: dt.Slots(configs.quantize.QuantizeHeld),

        pub fn id(self: Fp8Kernel) u16 {
            return switch (self) {
                inline else => |k| @backingInt(k),
            };
        }

        pub fn name(self: Fp8Kernel) []const u8 {
            return switch (self) {
                inline else => |k| dt.metadata(k).name,
            };
        }

        pub fn launchMeta(self: Fp8Kernel) ops.LaunchMeta {
            return switch (self) {
                inline else => |k| dt.metadata(k).launch,
            };
        }
    };

    pub const Plan = struct {
        kernel: Mxfp8Kernel,
        launch: dt.LaunchConfig,
    };

    pub const QuantizeFp8Plan = struct {
        kernel: Fp8Kernel,
        launch: dt.LaunchConfig,
        amax_kernel: ?dt.Slots(configs.quantize.Amax) = null,
        amax_launch: ?dt.LaunchConfig = null,
    };

    /// Linear kernels divide a u32 chunk index. Validate before rounding the grid up.
    pub const chunkGrid = dt.chunkGrid;

    pub fn gridY(count: u64) !u32 {
        if (count > std.math.maxInt(u16)) return error.GridDimOverflow;
        return @intCast(count);
    }

    pub fn swizzledGrid(rows: u64, width: u64, block: u64) !u32 {
        const scale_rows = try dt.toU32(dt.alignUp(rows, atom_rows));
        const scale_width = try dt.toU32(dt.alignUp(width, atom_blocks * block));
        return chunkGrid(@as(u64, scale_rows) * (scale_width / swizzled_chunk_values), swizzled_threads);
    }

    /// Grid size for `BlockQuantizer`: on HBM Blackwell (`has_f32x2`, sm_100+), BF16 threads quantize
    /// 32 elements each via 2x 256-bit loads and 1x 256-bit streaming store.
    pub fn blockQuantizerGrid(gen: dt.SmGen, elem: Element, rows: u64, width: u64, block: u64) !u32 {
        const scale_rows = try dt.toU32(dt.alignUp(rows, atom_rows));
        const scale_width = try dt.toU32(dt.alignUp(width, atom_blocks * block));
        const thread_values: u64 = if (gen.resources().has_f32x2 and elem == .bf16) 32 else swizzled_chunk_values;
        return chunkGrid(@as(u64, scale_rows) * (scale_width / thread_values), swizzled_threads);
    }

    fn swizzledKernel(
        comptime kind: swizzled.Quantizer,
        elem: Element,
        e8m0: bool,
    ) @TypeOf(dt.slot(swizzled.Key(kind, .bf16, swizzled.formatsOf(kind)[0]))) {
        const fmts = comptime swizzled.formatsOf(kind);
        return switch (elem) {
            inline else => |e| if (comptime fmts.len == 1)
                dt.slot(swizzled.Key(kind, e, fmts[0]))
            else if (e8m0)
                dt.slot(swizzled.Key(kind, e, .e8m0))
            else
                dt.slot(swizzled.Key(kind, e, .f32)),
        };
    }

    fn linearKernel(
        comptime kind: linear.Quantizer,
        elem: Element,
        e8m0: bool,
    ) @TypeOf(dt.slot(linear.Key(kind, .bf16, .f32))) {
        return switch (elem) {
            inline else => |e| if (comptime (kind == .block128 or kind == .tile128))
                if (e8m0)
                    dt.slot(linear.Key(kind, @field(linear.Element, @tagName(e)), .e8m0))
                else
                    dt.slot(linear.Key(kind, @field(linear.Element, @tagName(e)), .f32))
            else
                dt.slot(linear.Key(kind, @field(linear.Element, @tagName(e)), .f32)),
        };
    }

    fn launch(meta: ops.LaunchMeta, x: u32, y: u32, pdl: bool) dt.LaunchConfig {
        return .{
            .grid = .{ x, y, 1 },
            .block = .{ meta.threads, 1, 1 },
            .pdl = pdl,
        };
    }

    pub fn selectQuantizeMxfp8(
        dev: dt.DeviceInfo,
        axis: Mxfp8Axis,
        elem: Element,
        matrices: u64,
        rows: u64,
        width: u64,
    ) !Plan {
        const gen = dev.smGen() orelse return error.UnsupportedArch;
        const res = gen.resources();
        if (!res.has_fp8) return error.UnsupportedArch;
        _ = try dt.toU32(rows);
        _ = try dt.toU32(width);
        const k: Mxfp8Kernel = switch (axis) {
            .row => .{ .block = swizzledKernel(.mxfp8, elem, true) },
            .col => .{ .column = swizzledKernel(.mxfp8_col, elem, true) },
            .dual => .{ .column = swizzledKernel(.mxfp8_dual, elem, true) },
        };
        return .{
            .kernel = k,
            .launch = if (axis == .row)
                launch(k.launchMeta(), try blockQuantizerGrid(gen, elem, rows, width, mxfp8_block), try gridY(matrices), res.has_pdl)
            else
                launch(k.launchMeta(), try dt.toU32(dt.alignUp(width, atom_rows)) / swizzled.tile, try gridY(dt.alignUp(rows, atom_rows) / mxfp8_block), res.has_pdl),
        };
    }

    pub fn selectQuantizeFp8(
        dev: dt.DeviceInfo,
        granularity: Fp8Granularity,
        scale_layout: ScaleLayout,
        elem: Element,
        e8m0: bool,
        dynamic_tensorwise: bool,
        rows: u64,
        width: u64,
    ) !QuantizeFp8Plan {
        const gen = dev.smGen() orelse return error.UnsupportedArch;
        const res = gen.resources();
        if (!res.has_fp8) return error.UnsupportedArch;
        _ = try dt.toU32(rows);
        _ = try dt.toU32(width);
        switch (granularity) {
            .rowwise => {
                const k: Fp8Kernel = if (width <= held_rowwise_narrow_max_width)
                    .{ .held = swizzledKernel(.rowwise_held_narrow, elem, false) }
                else if (width <= held_rowwise_mid_max_width)
                    .{ .held = swizzledKernel(.rowwise_held_mid, elem, false) }
                else if (width <= held_rowwise_max_width)
                    .{ .held = swizzledKernel(.rowwise_held, elem, false) }
                else
                    .{ .row = swizzledKernel(.rowwise, elem, false) };
                const grid = if (k == .held) rows else dt.ceilDiv(rows, swizzled_threads / 32);
                return .{ .kernel = k, .launch = launch(k.launchMeta(), try dt.toGridDim(grid), 1, res.has_pdl) };
            },
            .tensorwise => {
                const gx = @max(1, try chunkGrid(rows * (width / 8), linear_quantize_threads));
                const k: Fp8Kernel = .{ .tensor = linearKernel(.tensorwise, elem, false) };
                var plan: QuantizeFp8Plan = .{ .kernel = k, .launch = launch(k.launchMeta(), gx, 1, res.has_pdl) };
                if (dynamic_tensorwise) {
                    const amax = linearKernel(.amax, elem, false);
                    plan.amax_kernel = amax;
                    const amax_wave_ctas = @as(u64, res.maxCtasForThreads(linear_quantize_threads)) * @as(u64, @max(1, dev.sm_count));
                    const amax_gx: u32 = @intCast(@max(1, @min(gx, amax_wave_ctas)));
                    std.debug.assert(amax_gx >= 1);
                    std.debug.assert(amax_gx <= gx);
                    std.debug.assert(amax_gx <= amax_wave_ctas);
                    plan.amax_launch = launch(dt.metadata(amax).launch, amax_gx, 1, res.has_pdl);
                }
                return plan;
            },
            .block128, .tile128 => |kind| {
                const tile = kind == .tile128;
                if (scale_layout == .linear) {
                    const k: Fp8Kernel = .{ .linear = if (tile) linearKernel(.tile128, elem, e8m0) else linearKernel(.block128, elem, e8m0) };
                    const gx = if (tile)
                        try dt.toGridDim(dt.ceilDiv(rows, block128_tile) * (width / block128_tile))
                    else
                        try chunkGrid(rows * (width / 8), linear_quantize_threads);
                    return .{ .kernel = k, .launch = launch(k.launchMeta(), gx, 1, res.has_pdl) };
                }
                if (tile) {
                    if (rows % block128_tile != 0) return error.InvalidShapeAlignment;
                    const k: Fp8Kernel = .{ .tile = swizzledKernel(.tile128, elem, e8m0) };
                    const gx = try dt.toGridDim(atom_blocks * dt.ceilDiv(width, atom_blocks * block128_tile));
                    return .{ .kernel = k, .launch = launch(k.launchMeta(), gx, try gridY(rows / block128_tile), res.has_pdl) };
                }
                const k: Fp8Kernel = .{ .block = swizzledKernel(.block128, elem, e8m0) };
                return .{ .kernel = k, .launch = launch(k.launchMeta(), try blockQuantizerGrid(gen, elem, rows, width, block128_tile), 1, res.has_pdl) };
            },
        }
    }
};

pub const QuantizeFp8Params = struct {
    x: host.Tensor,
    granularity: selection.Fp8Granularity,
    scale_layout: selection.ScaleLayout,
    static_scale: ?host.Tensor,
    q_out: host.MutTensor,
    scale_out: ?host.MutTensor,
    amax_scratch: ?host.MutTensor,
};

pub const QuantizeMxfp8Params = struct {
    x: host.Tensor,
    axis_mode: selection.Mxfp8Axis,
    q_out: host.MutTensor,
    scale_out: host.MutTensor,
    col_q_out: ?host.MutTensor,
    col_scale_out: ?host.MutTensor,
};

fn parseElem(dl: *const host.DLTensor) !selection.Element {
    if (dl.isBf16()) return .bf16;
    if (dl.isF32()) return .f32;
    return error.UnsupportedDtype;
}

pub fn launchRowwise(
    plan: selection.QuantizeFp8Plan,
    input: u64,
    codes: u64,
    scales: u64,
    rows: u32,
    width: u32,
    ctx: host.Context,
) !void {
    switch (plan.kernel) {
        .held => |k| try ctx.launch(k, plan.launch, .{
            .input = input,
            .codes = codes,
            .scales = scales,
            .width = width,
        }),
        .row => |k| try ctx.launch(k, plan.launch, .{
            .input = input,
            .codes = codes,
            .scales = scales,
            .rows = rows,
            .width = width,
        }),
        else => unreachable,
    }
}

pub fn launchQuantizeFp8RowwiseBf16(input: u64, codes: u64, scales: u64, rows: u32, width: u32, ctx: host.Context) !void {
    const dev = ctx.device();
    const plan = try selection.selectQuantizeFp8(dev, .rowwise, .linear, .bf16, false, false, rows, width);
    try launchRowwise(plan, input, codes, scales, rows, width, ctx);
}

pub const quantize_fp8 = struct {
    pub const Params = QuantizeFp8Params;
    pub const layout_branches = .{
        .static_scale = host.LayoutBranch.presence,
        .scale_out = host.LayoutBranch{ .element_types = &.{ .f32, .e8m0 } },
    };

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.x);
        try eval.requireElementIn(args.x, &.{ .bf16, .f32 });
        const dev = eval.deviceOf(args.x);

        switch (args.granularity) {
            .tensorwise => {
                try eval.requireRank(args.x, 2);
                const q_out = eval.matchingShape(args.x, eval.elementLit(.fp8_e4m3), .contiguous);
                if (args.static_scale) |ss| {
                    try eval.requireSameCudaDevice(args.x, ss);
                    try eval.requireElement(ss, .f32, error.InvalidScaleDtype);
                    return .{
                        .q_out = q_out,
                        .scale_out = null,
                        .amax_scratch = null,
                    };
                }
                return .{
                    .q_out = q_out,
                    .scale_out = eval.buffer(&.{eval.constant(1)}, eval.elementLit(.f32), dev, .contiguous),
                    .amax_scratch = eval.buffer(&.{eval.constant(1)}, eval.elementLit(.i32), dev, .contiguous),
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

    pub const Exec = struct {
        choice: selection.QuantizeFp8Plan,
        x: *const host.DLTensor,
        rows: u64,
        width: u64,
        granularity: selection.Fp8Granularity,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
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
                if (rows == 0 or width == 0) return null;
                if (width % selection.swizzled_chunk_values != 0) return error.InvalidWidthAlignment;
                if (!dt.isAligned(x.addr(), 16)) return error.UnalignedInput;
                if (x.numel() > std.math.maxInt(u32)) return error.TensorTooLarge;
            },
            .tensorwise, .block128, .tile128 => {
                if (ndim != 2) return error.InvalidRank;
                rows = x.dim(0);
                width = x.dim(1);
                if (rows == 0 or width == 0) return null;
                if (!dt.isAligned(x.addr(), 16)) return error.UnalignedInput;
                if (granularity != .tensorwise and width % selection.block128_tile != 0) return error.InvalidWidthAlignment;
                if (granularity == .tile128 and scale_layout == .swizzled_128x4 and rows % selection.block128_tile != 0) {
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
        if (granularity == .tensorwise) {
            if (p.static_scale) |ss| {
                if (!ss.dl.isCuda()) return error.ExpectedCudaTensor;
                if (ss.dl.device.device_id != x.device.device_id) return error.DeviceMismatch;
                if (!ss.dl.isF32()) return error.InvalidScaleDtype;
                if (ss.dl.numel() != 1) return error.InvalidScaleShape;
                if (ss.dl.data == null) return error.NullPointer;
                if (!dt.isAligned(ss.dl.addr(), 4)) return error.AlignmentRequired;
            } else {
                const sc_dl = (p.scale_out orelse return error.MissingScalesOut).dl;
                if (!dt.isAligned(sc_dl.addr(), 4)) return error.AlignmentRequired;
                const amax_dl = (p.amax_scratch orelse return error.MissingAmaxScratch).dl;
                if (!dt.isAligned(amax_dl.addr(), 4)) return error.AlignmentRequired;
            }
        }
        const e8m0 = if (granularity == .tensorwise or granularity == .rowwise)
            false
        else
            (p.scale_out orelse return error.MissingScalesOut).dl.isE8m0();
        if (granularity == .rowwise) {
            const sc_dl = (p.scale_out orelse return error.MissingScalesOut).dl;
            if (!sc_dl.isContiguous()) return error.ExpectedContiguous;
            if (!dt.isAligned(sc_dl.addr(), 4)) return error.AlignmentRequired;
        } else if (granularity == .block128 or granularity == .tile128) {
            const sc_dl = (p.scale_out orelse return error.MissingScalesOut).dl;
            const sc_align: u64 = if (granularity == .block128 and scale_layout == .swizzled_128x4)
                (if (e8m0) configs.kernel_abi.pointerAlign(configs.quantize.QuantizeBlock(u8), "scales") else configs.kernel_abi.pointerAlign(configs.quantize.QuantizeBlock(f32), "scales"))
            else if (granularity == .tile128)
                (if (e8m0) configs.kernel_abi.pointerAlign(configs.quantize.QuantizeTile(u8), "scales") else configs.kernel_abi.pointerAlign(configs.quantize.QuantizeTile(f32), "scales"))
            else
                (if (e8m0) 1 else 4);
            if (!dt.isAligned(sc_dl.addr(), sc_align)) return error.AlignmentRequired;
        }
        const q_align: u64 = if (granularity == .rowwise or (scale_layout == .swizzled_128x4 and granularity != .tensorwise)) 16 else 8;
        if (!dt.isAligned(p.q_out.dl.addr(), q_align)) return error.AlignmentRequired;

        const dev = env.dev;
        const choice = try selection.selectQuantizeFp8(dev, granularity, scale_layout, elem, e8m0, dynamic_tw, rows, width);
        return .{
            .choice = choice,
            .x = x,
            .rows = rows,
            .width = width,
            .granularity = granularity,
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const choice = exec.choice;
        const x = exec.x;
        const rows = exec.rows;
        const width = exec.width;
        const granularity = exec.granularity;
        const input = x.addr();
        const codes = p.q_out.dl.addr();
        const m = try dt.toU32(rows);
        const n = try dt.toU32(width);
        const sc = if (p.static_scale != null and granularity == .tensorwise)
            p.static_scale.?.dl
        else
            (p.scale_out orelse return error.MissingScalesOut).dl;
        switch (choice.kernel) {
            .held, .row => return launchRowwise(choice, input, codes, sc.addr(), m, n, ctx),
            .tensor => |k| {
                const stride = try dt.toU32(x.stride(0));
                var amax: u64 = 0;
                if (choice.amax_kernel) |amax_k| {
                    amax = (p.amax_scratch orelse return error.MissingAmaxScratch).dl.addr();
                    try ctx.memsetD32(amax, 0, 1);
                    try ctx.launch(amax_k, choice.amax_launch.?, .{
                        .input = input,
                        .input_stride = stride,
                        .rows = m,
                        .width = n,
                        .amax = amax,
                    });
                }
                try ctx.launch(k, choice.launch, .{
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
                const scale_stride = try dt.toU32(sc.stride(if (granularity == .block128) 1 else 0));
                try ctx.launch(k, choice.launch, .{
                    .input = input,
                    .input_stride = try dt.toU32(x.stride(0)),
                    .codes = codes,
                    .scales = sc.addr(),
                    .scale_stride = scale_stride,
                    .rows = m,
                    .width = n,
                });
            },
            .block => |k| {
                const scale_width = try dt.toU32(dt.alignUp(width, selection.atom_blocks * selection.block128_tile));
                try ctx.launch(k, choice.launch, .{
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
                try ctx.launch(k, choice.launch, .{
                    .input = input,
                    .codes = codes,
                    .scales = sc.addr(),
                    .width = n,
                    .scale_width = choice.launch.grid[0],
                });
            },
        }
    }
};

pub const quantize_mxfp8 = struct {
    pub const Params = QuantizeMxfp8Params;
    pub const layout_branches = .{
        .x = host.LayoutBranch{ .ranks = &.{ 2, 3 } },
    };

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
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

    pub const Exec = struct {
        choice: selection.Plan,
        x: *const host.DLTensor,
        rows: u64,
        width: u64,
        ndim: usize,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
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
        if (matrices == 0 or rows == 0 or width == 0) return null;
        if (width % selection.swizzled_chunk_values != 0) return error.InvalidWidthAlignment;
        if (!dt.isAligned(x.addr(), 16)) return error.UnalignedInput;
        if (x.numel() > std.math.maxInt(u32)) return error.TensorTooLarge;
        if (!dt.isAligned(p.q_out.dl.addr(), 16)) return error.AlignmentRequired;
        if (!dt.isAligned(p.scale_out.dl.addr(), 4)) return error.AlignmentRequired;
        if (axis == .dual) {
            const col_q = (p.col_q_out orelse return error.MissingColumnValuesOut).dl;
            const col_s = (p.col_scale_out orelse return error.MissingColumnScalesOut).dl;
            if (!dt.isAligned(col_q.addr(), 16)) return error.AlignmentRequired;
            if (!dt.isAligned(col_s.addr(), 4)) return error.AlignmentRequired;
        }

        const dev = env.dev;
        const choice = try selection.selectQuantizeMxfp8(dev, axis, elem, matrices, rows, width);
        return .{
            .choice = choice,
            .x = x,
            .rows = rows,
            .width = width,
            .ndim = ndim,
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const choice = exec.choice;
        const x = exec.x;
        const rows = exec.rows;
        const width = exec.width;
        const ndim = exec.ndim;
        const m = try dt.toU32(rows);
        const n = try dt.toU32(width);
        const code_width = try dt.toU32(dt.alignUp(width, selection.atom_rows));
        const codes = p.q_out.dl.addr();
        const scales = p.scale_out.dl.addr();
        switch (choice.kernel) {
            .block => |k| {
                const code_rows = if (ndim == 3) try dt.toU32(dt.alignUp(rows, selection.atom_rows)) else m;
                try ctx.launch(k, choice.launch, .{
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
                const dual = p.axis_mode == .dual;
                const col_codes = if (dual) (p.col_q_out orelse return error.MissingColumnValuesOut).dl.addr() else codes;
                const col_scales = if (dual) (p.col_scale_out orelse return error.MissingColumnScalesOut).dl.addr() else scales;
                try ctx.launch(k, choice.launch, .{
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

test "amax launch caps waves by the thread limit" {
    // selectQuantizeFp8: Amax wave cap matches SM-generation maxCtasForThreads(256) (6 on 48-warp SM89/120, 8 on 64-warp SM90/100).
    const q89_tw = try selection.selectQuantizeFp8(host.DeviceInfo.synthetic(89, 142), .tensorwise, .linear, .bf16, false, true, 4096, 4096);
    try std.testing.expectEqual(@as(u32, 6 * 142), q89_tw.amax_launch.?.grid[0]);
    try std.testing.expect(!q89_tw.launch.pdl);
    const q90_tw = try selection.selectQuantizeFp8(host.DeviceInfo.synthetic(90, 132), .tensorwise, .linear, .bf16, false, true, 4096, 4096);
    try std.testing.expectEqual(@as(u32, 8 * 132), q90_tw.amax_launch.?.grid[0]);
    try std.testing.expect(q90_tw.launch.pdl);
    const q100_tw = try selection.selectQuantizeFp8(host.DeviceInfo.synthetic(100, 148), .tensorwise, .linear, .bf16, false, true, 4096, 4096);
    try std.testing.expectEqual(@as(u32, 8 * 148), q100_tw.amax_launch.?.grid[0]);
    try std.testing.expect(q100_tw.launch.pdl);
    const q120_tw = try selection.selectQuantizeFp8(host.DeviceInfo.synthetic(120, 170), .tensorwise, .linear, .bf16, false, true, 4096, 4096);
    try std.testing.expectEqual(@as(u32, 6 * 170), q120_tw.amax_launch.?.grid[0]);
    try std.testing.expect(q120_tw.launch.pdl);
    try std.testing.expectError(error.InvalidShapeAlignment, selection.selectQuantizeFp8(host.DeviceInfo.synthetic(89, 142), .tile128, .swizzled_128x4, .bf16, true, false, 130, 512));
}

test "quantize_fp8 rejects invalid static_scale, strided rowwise scales, and misaligned outputs" {
    const dev = host.DeviceInfo.synthetic(89, 142);
    const env: host.PlanEnv = .{ .dev = dev };
    const mk = struct {
        fn dl(addr: u64, et: host.ElementType, sh: []i64, st: ?[]i64, dev_type: i32, dev_id: i32) host.DLTensor {
            return .{
                .data = if (addr == 0) null else @ptrFromInt(addr),
                .device = .{ .device_type = dev_type, .device_id = dev_id },
                .ndim = @intCast(sh.len),
                .dtype = et.toDL(),
                .shape = sh.ptr,
                .strides = if (st) |s| s.ptr else null,
                .byte_offset = 0,
            };
        }
    }.dl;
    var x_sh = [_]i64{ 16, 128 };
    var s1_sh = [_]i64{1};
    var s2_sh = [_]i64{2};
    var row_s_sh = [_]i64{ 16, 1 };
    var row_s_st_bad = [_]i64{ 2, 1 };
    var row_s_st_ok = [_]i64{ 1, 1 };

    const x_dl = mk(0x10000, .bf16, &x_sh, null, host.layout.kDLCUDA, 0);
    const q_dl = mk(0x20000, .fp8_e4m3, &x_sh, null, host.layout.kDLCUDA, 0);
    const q_bad_align = mk(0x20004, .fp8_e4m3, &x_sh, null, host.layout.kDLCUDA, 0);

    const ss_cpu = mk(0x30000, .f32, &s1_sh, null, host.layout.kDLCPU, 0);
    const ss_dev1 = mk(0x30000, .f32, &s1_sh, null, host.layout.kDLCUDA, 1);
    const ss_bf16 = mk(0x30000, .bf16, &s1_sh, null, host.layout.kDLCUDA, 0);
    const ss_len2 = mk(0x30000, .f32, &s2_sh, null, host.layout.kDLCUDA, 0);
    const ss_null = mk(0, .f32, &s1_sh, null, host.layout.kDLCUDA, 0);
    const ss_unaligned = mk(0x30002, .f32, &s1_sh, null, host.layout.kDLCUDA, 0);
    const ss_ok = mk(0x30000, .f32, &s1_sh, null, host.layout.kDLCUDA, 0);

    const base_tw: QuantizeFp8Params = .{
        .x = .{ .dl = &x_dl },
        .granularity = .tensorwise,
        .scale_layout = .linear,
        .static_scale = .{ .dl = &ss_ok },
        .q_out = .{ .dl = &q_dl },
        .scale_out = null,
        .amax_scratch = null,
    };
    try std.testing.expect((try quantize_fp8.plan(env, base_tw)) != null);
    var bad = base_tw;
    bad.static_scale = .{ .dl = &ss_cpu };
    try std.testing.expectError(error.ExpectedCudaTensor, quantize_fp8.plan(env, bad));
    bad.static_scale = .{ .dl = &ss_dev1 };
    try std.testing.expectError(error.DeviceMismatch, quantize_fp8.plan(env, bad));
    bad.static_scale = .{ .dl = &ss_bf16 };
    try std.testing.expectError(error.InvalidScaleDtype, quantize_fp8.plan(env, bad));
    bad.static_scale = .{ .dl = &ss_len2 };
    try std.testing.expectError(error.InvalidScaleShape, quantize_fp8.plan(env, bad));
    bad.static_scale = .{ .dl = &ss_null };
    try std.testing.expectError(error.NullPointer, quantize_fp8.plan(env, bad));
    bad.static_scale = .{ .dl = &ss_unaligned };
    try std.testing.expectError(error.AlignmentRequired, quantize_fp8.plan(env, bad));

    const sc_bad_stride = mk(0x40000, .f32, &row_s_sh, &row_s_st_bad, host.layout.kDLCUDA, 0);
    const sc_ok = mk(0x40000, .f32, &row_s_sh, &row_s_st_ok, host.layout.kDLCUDA, 0);
    const base_rw: QuantizeFp8Params = .{
        .x = .{ .dl = &x_dl },
        .granularity = .rowwise,
        .scale_layout = .linear,
        .static_scale = null,
        .q_out = .{ .dl = &q_dl },
        .scale_out = .{ .dl = &sc_ok },
        .amax_scratch = null,
    };
    try std.testing.expect((try quantize_fp8.plan(env, base_rw)) != null);
    var bad_rw = base_rw;
    bad_rw.scale_out = .{ .dl = &sc_bad_stride };
    try std.testing.expectError(error.ExpectedContiguous, quantize_fp8.plan(env, bad_rw));
    bad_rw = base_rw;
    bad_rw.q_out = .{ .dl = &q_bad_align };
    try std.testing.expectError(error.AlignmentRequired, quantize_fp8.plan(env, bad_rw));
}
