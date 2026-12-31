const std = @import("std");
const host = @import("host");
const configs = @import("configs");
const dt = host.device_table;
const selection = @import("root.zig").selection;
const gemmFp8PlanIsSplitK = @import("root.zig").gemmFp8PlanIsSplitK;
const ScaleDescriptor = @import("root.zig").ScaleDescriptor;
const validateScaleShapes = @import("root.zig").validateScaleShapes;
const validateRuntimeScale = @import("root.zig").validateRuntimeScale;
const sm120TailScaleAOffset = @import("root.zig").sm120TailScaleAOffset;
const offset = @import("root.zig").offset;
const optMutAddr = @import("root.zig").optMutAddr;
const requireWorkspaceSlice = @import("root.zig").requireWorkspaceSlice;
const prodLeadingDims = @import("root.zig").prodLeadingDims;
const lastDim = @import("root.zig").lastDim;
const checkedFlattenedRowStride = @import("root.zig").checkedFlattenedRowStride;
const Sm89Workspace = @import("root.zig").Sm89Workspace;
const fp8Map = @import("root.zig").fp8Map;
const scaleMap = @import("root.zig").scaleMap;
const project = @import("root.zig").project;
const workspaceBytes = @import("root.zig").workspaceBytes;

pub const GemmMxfp8QkRmsNormRopeParams = struct {
    a: host.Tensor,
    b: host.Tensor,
    a_scale: host.Tensor,
    b_scale: host.Tensor,
    qk_scales: host.Tensor,
    rope: host.Tensor,
    eps: f64,
    head_dim: i64,
    fast_accum: bool,
    q_out: host.MutTensor,
    kv_out: host.MutTensor,
    z_out: ?host.MutTensor,
    workspace: ?host.MutTensor,
};

pub const gemm_mxfp8_qk_rms_norm_rope = struct {
    pub const Params = GemmMxfp8QkRmsNormRopeParams;
    pub const layout_branches = .{
        .z_out = host.LayoutBranch.presence,
    };

    const Request = struct {
        m: u32,
        dim: u32,
        k: u32,
        head_dim: u32,
        has_z: bool,
        fast: bool,
        budget: u64,
    };
    fn select(dev: dt.DeviceInfo, req: Request) !selection.ProjectionPlan {
        return selection.selectGemmMxfp8QkRmsNormRope(dev, req.m, req.dim, req.k, req.head_dim, req.has_z, req.fast, req.budget);
    }
    pub const Workspace = struct {
        pub fn exactBytes(dev: host.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.attn_dim == 0 or w.k == 0) return 0;
            if (w.head_dim <= 0 or w.head_dim > std.math.maxInt(u32)) return error.UnsupportedHeadDim;

            return workspaceBytes(select(dev, .{
                .m = try dt.toU32(w.m),
                .dim = try dt.toU32(w.attn_dim),
                .k = try dt.toU32(w.k),
                .head_dim = @intCast(w.head_dim),
                .has_z = w.has_z,
                .fast = w.fast_accum,
                .budget = std.math.maxInt(u64),
            }));
        }

        pub fn boundBytes(eval: anytype, w: anytype) @TypeOf(eval.*).Extent {
            const three_attn = eval.mul(eval.constant(3), w.attn_dim);
            const z_bytes = if (w.has_z)
                eval.constant(0)
            else
                eval.alignUp(eval.mul(w.m, eval.mul(eval.constant(6), w.attn_dim)), 16);
            const mm_bytes = @import("root.zig").gemmFp8WorkspaceBoundBytes(eval, w.m, three_attn);
            return eval.add(z_bytes, mm_bytes);
        }
    };

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.a);
        try eval.requireSameCudaDevice(args.a, args.b);
        try eval.requireSameCudaDevice(args.a, args.a_scale);
        try eval.requireSameCudaDevice(args.a, args.b_scale);
        try eval.requireSameCudaDevice(args.a, args.qk_scales);
        try eval.requireSameCudaDevice(args.a, args.rope);
        try eval.requireRank(args.a, 2);
        try eval.requireRank(args.b, 2);
        try eval.requireElement(args.a, .fp8_e4m3, error.InvalidDtype);
        try eval.requireElement(args.b, .fp8_e4m3, error.InvalidDtype);
        try eval.requireElementIn(args.qk_scales, &.{ .bf16, .f32 });
        try eval.requireElement(args.rope, .f32, error.ExpectedRopeF32);

        const m = eval.axis(args.a, 0);
        const k = eval.axis(args.a, 1);
        const b_rows = eval.axis(args.b, 0);
        try eval.requireDivisible(b_rows, 3, error.InvalidShape);
        try eval.requireExtentEq(k, eval.axis(args.b, 1));
        const attn_dim = eval.divExact(b_rows, eval.constant(3));

        const dev = eval.deviceOf(args.a);
        const has_z = args.z_out.presence == .requested;
        return .{
            .q_out = eval.buffer(&.{ m, attn_dim }, eval.elementLit(.bf16), dev, .contiguous),
            .kv_out = eval.buffer(&.{ m, eval.mul(eval.constant(2), attn_dim) }, eval.elementLit(.bf16), dev, .contiguous),
            .z_out = if (has_z) eval.buffer(&.{ m, b_rows }, eval.elementLit(.bf16), dev, .contiguous) else null,
            .workspace = try eval.deviceWorkspace(Workspace, .{
                .m = m,
                .attn_dim = attn_dim,
                .k = k,
                .head_dim = args.head_dim,
                .has_z = has_z,
                .fast_accum = args.fast_accum,
            }, dev),
        };
    }

    pub fn workCounts(p: Params) !host.WorkCounts {
        if (p.a.dl.ndim != 2 or p.b.dl.ndim != 2 or p.q_out.dl.ndim != 2) return error.InvalidRank;
        const m = try host.layout.checkedLeadingAxisProductDL(p.a.dl);
        const k = try host.layout.checkedLastAxisDL(p.a.dl);
        const attn_dim = try host.layout.checkedLastAxisDL(p.q_out.dl);
        const cm = host.layout.checkedMulU64;
        const ca = host.layout.checkedAddU64;
        const read_bytes = try ca(
            try ca(
                try ca(try p.a.dl.checkedNbytes(), try p.b.dl.checkedNbytes()),
                try ca(try p.a_scale.dl.checkedNbytes(), try p.b_scale.dl.checkedNbytes()),
            ),
            try ca(try p.qk_scales.dl.checkedNbytes(), try p.rope.dl.checkedNbytes()),
        );
        const write_bytes = try ca(
            try ca(try p.q_out.dl.checkedNbytes(), try p.kv_out.dl.checkedNbytes()),
            try host.layout.checkedOptionalMutBytesDL(p.z_out),
        );
        return .{
            .flop_count = try cm(try cm(try cm(6, m), attn_dim), k),
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = .mxfp8_tensor_core,
        };
    }

    pub fn isSplitK(dev: host.DeviceInfo, p: Params, max_workspace_bytes: u64) bool {
        const m = prodLeadingDims(p.a.dl);
        const k = lastDim(p.a.dl);
        const attn_dim = lastDim(p.q_out.dl);
        if (m == 0 or attn_dim == 0 or k == 0 or p.head_dim <= 0) return false;
        const head_dim: u32 = @intCast(p.head_dim);
        const choice = select(dev, .{
            .m = m,
            .dim = attn_dim,
            .k = k,
            .head_dim = head_dim,
            .has_z = p.z_out != null,
            .fast = p.fast_accum,
            .budget = max_workspace_bytes,
        }) catch return false;
        if (choice.sm89_plan) |sp| return sp.data_parallel_tiles < sp.tiles_m * sp.tiles_n;
        return if (choice.mm_plan) |mp| gemmFp8PlanIsSplitK(mp) else false;
    }

    pub const Exec = struct {
        choice: selection.ProjectionPlan,
        ws: u64,
        m: u32,
        k: u32,
        dim: u32,
        head_dim: u32,
        width: u32,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        if (!p.a.dl.isCuda() or !p.b.dl.isCuda() or !p.q_out.dl.isCuda() or !p.kv_out.dl.isCuda() or !p.qk_scales.dl.isCuda() or !p.rope.dl.isCuda()) {
            return error.ExpectedCudaTensor;
        }
        const dev_id = p.a.dl.device.device_id;
        if (p.b.dl.device.device_id != dev_id or p.q_out.dl.device.device_id != dev_id or p.kv_out.dl.device.device_id != dev_id or
            p.qk_scales.dl.device.device_id != dev_id or p.rope.dl.device.device_id != dev_id)
        {
            return error.DeviceMismatch;
        }
        if (p.z_out) |zo| {
            if (!zo.dl.isCuda()) return error.ExpectedCudaTensor;
            if (zo.dl.device.device_id != dev_id) return error.DeviceMismatch;
            if (zo.dl.ndim != 2) return error.InvalidRank;
        }
        if (p.a.dl.ndim != 2 or p.b.dl.ndim != 2 or p.q_out.dl.ndim != 2 or p.kv_out.dl.ndim != 2) {
            return error.InvalidRank;
        }
        const dev = env.dev;
        const m = try dt.toU32(try host.layout.checkedLeadingAxisProductDL(p.a.dl));
        const k = try dt.toU32(try host.layout.checkedLastAxisDL(p.a.dl));
        const dim = try dt.toU32(try host.layout.checkedLastAxisDL(p.q_out.dl));
        const n_total = try dt.toU32(std.math.mul(u64, 3, dim) catch return error.InvalidShape);
        if ((try p.b.dl.checkedDim(0)) != n_total) return error.ShapeMismatch;
        if (m == 0 or dim == 0 or k == 0) return null;
        if (p.a.dl.data == null or p.b.dl.data == null or p.q_out.dl.data == null or p.kv_out.dl.data == null or
            p.qk_scales.dl.data == null or p.rope.dl.data == null)
        {
            return error.NullPointer;
        }
        const a_stride = try checkedFlattenedRowStride(p.a.dl);
        const b_stride = try checkedFlattenedRowStride(p.b.dl);
        if ((m > 1 or a_stride != k) and a_stride % 16 != 0) return error.InvalidStride;
        if ((n_total > 1 or b_stride != k) and b_stride % 16 != 0) return error.InvalidStride;
        if (!dt.isAligned(try p.a.dl.checkedAddr(), 16) or !dt.isAligned(try p.b.dl.checkedAddr(), 16)) return error.AlignmentRequired;
        if (p.z_out) |zo| if (zo.dl.data == null) return error.NullPointer;
        if (p.head_dim <= 0) return error.UnsupportedHeadDim;
        const head_dim = try dt.toU32(@intCast(p.head_dim));
        if (!p.rope.dl.isContiguous() or !p.qk_scales.dl.isContiguous()) return error.ExpectedContiguous;
        if (dim % head_dim != 0 or (try p.qk_scales.dl.checkedNumel()) != dim / head_dim) return error.InvalidScaleCount;
        try validateRuntimeScale(dev_id, p.a_scale.dl);
        try validateRuntimeScale(dev_id, p.b_scale.dl);
        if (!p.a_scale.dl.isE8m0() or !p.b_scale.dl.isE8m0()) return error.InvalidScaleDtype;
        if (!p.a_scale.dl.isContiguous() or !p.b_scale.dl.isContiguous()) return error.ExpectedContiguous;
        const sa = try ScaleDescriptor.fromDL(p.a_scale.dl);
        const sb = try ScaleDescriptor.fromDL(p.b_scale.dl);
        try validateScaleShapes(.mxfp8, sa, sb, null, m, n_total, k, false);
        try @import("root.zig").validatePackedScaleLayout(.mxfp8, false, p.a_scale.dl, p.b_scale.dl, null, m, n_total, k);
        const ka = configs.kernel_abi;
        if (!dt.isAligned(try p.q_out.dl.checkedAddr(), ka.pointerAlign(configs.gemm.Sm89Qkv, "q"))) return error.AlignmentRequired;
        if (!dt.isAligned(try p.kv_out.dl.checkedAddr(), ka.pointerAlign(configs.gemm.Sm89Qkv, "kv"))) return error.AlignmentRequired;
        if (p.z_out) |zo| if (!dt.isAligned(try zo.dl.checkedAddr(), ka.pointerAlign(configs.gemm.Sm89Qkv, "z"))) return error.AlignmentRequired;
        if (!dt.isAligned(try p.rope.dl.checkedAddr(), ka.pointerAlign(configs.gemm.Sm89Qkv, "rope"))) return error.AlignmentRequired;
        const qk_scale_align: u64 = if (p.qk_scales.dl.isBf16())
            ka.pointerAlign(configs.gemm.Sm89Qkv, "qk_scales")
        else if (p.qk_scales.dl.isF32())
            @alignOf(f32)
        else
            return error.UnsupportedScaleDtype;
        if (!dt.isAligned(try p.qk_scales.dl.checkedAddr(), qk_scale_align)) return error.AlignmentRequired;
        const width = try @import("norm").selection.ropeWidth(try p.rope.dl.checkedNumel(), m, head_dim);
        const ws_slice = env.workspace;
        const choice = try select(dev, .{
            .m = m,
            .dim = dim,
            .k = k,
            .head_dim = head_dim,
            .has_z = p.z_out != null,
            .fast = p.fast_accum,
            .budget = ws_slice.bytes,
        });
        const ws = try requireWorkspaceSlice(ws_slice, choice.total_workspace_bytes);
        return .{
            .choice = choice,
            .ws = ws,
            .m = m,
            .k = k,
            .dim = dim,
            .head_dim = head_dim,
            .width = width,
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const choice = exec.choice;
        const ws = exec.ws;
        const m = exec.m;
        const k = exec.k;
        const dim = exec.dim;
        const width = exec.width;
        const dev = ctx.device();
        if (!choice.fused) {
            var shape = [_]i64{ m, 3 * dim };
            const z = try project(choice, p, p.b, p.b_scale, &shape, ws, ctx);
            return ctx.call(@import("norm").qk_rms_norm_rope, .{
                .z = .{ .dl = &z },
                .qk_scales = p.qk_scales,
                .rope = p.rope,
                .eps = p.eps,
                .head_dim = p.head_dim,
                .q_out = p.q_out,
                .kv_out = p.kv_out,
            });
        }

        const q = p.q_out.dl.addr();
        const kv = p.kv_out.dl.addr();
        const z = optMutAddr(p.z_out);
        const scales = p.qk_scales.dl.addr();
        const rope = p.rope.dl.addr();
        const bf16: u32 = @intFromBool(p.qk_scales.dl.isBf16());
        const eps: f32 = @floatCast(p.eps);
        const a_stride = try checkedFlattenedRowStride(p.a.dl);
        const b_stride = try checkedFlattenedRowStride(p.b.dl);
        switch (choice.kernel) {
            .sm89_qkv => |kern| {
                const sp = choice.sm89_plan.?;
                const scratch = try Sm89Workspace.prepare(sp, ws, ctx);
                return ctx.launch(kern, choice.launch, .{
                    .a = p.a.dl.addr(),
                    .b = p.b.dl.addr(),
                    .scale_a = p.a_scale.dl.addr(),
                    .scale_b = p.b_scale.dl.addr(),
                    .q = q,
                    .kv = kv,
                    .z = z,
                    .qk_scales = scales,
                    .rope = rope,
                    .workspace = scratch.partials,
                    .counters = scratch.counters,
                    .a_stride = a_stride,
                    .b_stride = b_stride,
                    .scales_bf16 = bf16,
                    .m = m,
                    .attn_dim = dim,
                    .k = k,
                    .rope_width = width,
                    .eps = eps,
                    .panel = sp.panel,
                    .along_m = sp.along_m,
                    .dp_tiles = sp.data_parallel_tiles,
                });
            },
            .sm100_qkv => |kern| {
                const gen = dev.smGen() orelse return error.UnsupportedOnArch;
                const a_map = try fp8Map(ctx, p.a.dl.addr(), m, k, a_stride, 128);
                const b_map = try fp8Map(ctx, p.b.dl.addr(), 3 * dim, k, b_stride, gen.resources().qkv_b_map_rows);
                return ctx.launch(kern, choice.launch, .{
                    .a_map = a_map,
                    .b_map = b_map,
                    .a_scale_map = try scaleMap(ctx, p.a_scale),
                    .b_scale_map = try scaleMap(ctx, p.b_scale),
                    .q = q,
                    .kv = kv,
                    .z = z,
                    .qk_scales = scales,
                    .rope = rope,
                    .scales_bf16 = bf16,
                    .rows = m,
                    .attn_dim = dim,
                    .k_blocks = dt.ceilDiv(k, 128),
                    .tiles_m = dt.ceilDiv(m, 256),
                    .tiles_n = dt.ceilDiv(3 * dim, 256),
                    .rope_width = width,
                    .eps = eps,
                    .panel = choice.panel,
                    .by_columns = choice.by_columns,
                });
            },
            .sm120_qkv => |kern| {
                const kl = dt.metadata(kern).launch;
                const bands = dt.ceilDiv(m, 128);
                const split_row = (bands - choice.tail_bands) * 128;
                const main_m = @min(m, split_row);
                const a_addr = p.a.dl.addr();
                const b_addr = p.b.dl.addr();
                const sa = p.a_scale.dl.addr();
                const sb = p.b_scale.dl.addr();
                const a_map = try fp8Map(ctx, a_addr, main_m, k, a_stride, 128);
                const b_map = try fp8Map(ctx, b_addr, 3 * dim, k, b_stride, kl.tile_n);
                try ctx.launch(kern, choice.launch, .{
                    .a_map = a_map,
                    .b_map = b_map,
                    .q = q,
                    .kv = kv,
                    .z = z,
                    .scale_a = sa,
                    .scale_b = sb,
                    .qk_scales = scales,
                    .rope = rope,
                    .scales_bf16 = bf16,
                    .m = main_m,
                    .attn_dim = dim,
                    .k = k,
                    .rope_width = width,
                    .eps = eps,
                    .panel = choice.panel,
                    .by_columns = choice.by_columns,
                });
                if (choice.tail_kernel) |tail_proj| {
                    const tail_kern = tail_proj.sm120_qkv;
                    const tail_kl = dt.metadata(tail_kern).launch;
                    const rows = m - split_row;
                    const sa_offset = sm120TailScaleAOffset(.mxfp8, p.a_scale.dl, split_row);
                    const q_bytes = @as(u64, split_row) * dim * 2;
                    const kv_bytes = @as(u64, split_row) * (2 * dim) * 2;
                    const z_bytes = @as(u64, split_row) * (3 * dim) * 2;
                    const rope_bytes = @as(u64, split_row) * width * @sizeOf(f32);
                    const tail_a = try fp8Map(ctx, a_addr + @as(u64, split_row) * a_stride, rows, k, a_stride, 128);
                    const tail_b = try fp8Map(ctx, b_addr, 3 * dim, k, b_stride, tail_kl.tile_n);
                    try ctx.launch(tail_kern, choice.tail_launch, .{
                        .a_map = tail_a,
                        .b_map = tail_b,
                        .q = q + q_bytes,
                        .kv = kv + kv_bytes,
                        .z = offset(z, z_bytes),
                        .scale_a = sa + sa_offset,
                        .scale_b = sb,
                        .qk_scales = scales,
                        .rope = rope + rope_bytes,
                        .scales_bf16 = bf16,
                        .m = rows,
                        .attn_dim = dim,
                        .k = k,
                        .rope_width = width,
                        .eps = eps,
                        .panel = choice.tail_panel,
                        .by_columns = choice.tail_by_columns,
                    });
                }
                return;
            },
            .composed, .sm89_glu, .sm90_glu, .sm100_glu, .sm120_glu => unreachable,
        }
    }
};
