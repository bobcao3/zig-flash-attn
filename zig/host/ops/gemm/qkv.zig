const std = @import("std");
const host = @import("host");
const types = host.device_table;
const bind = host.layout;
const selection = @import("root.zig").selection;
const gemmFp8PlanIsSplitK = @import("root.zig").gemmFp8PlanIsSplitK;
const optMutAddr = @import("root.zig").optMutAddr;
const requireWorkspaceSlice = @import("root.zig").requireWorkspaceSlice;
const prodLeadingDims = @import("root.zig").prodLeadingDims;
const lastDim = @import("root.zig").lastDim;
const rowStrideElems = @import("root.zig").rowStrideElems;
const Sm89Workspace = @import("root.zig").Sm89Workspace;
const fp8Map = @import("root.zig").fp8Map;
const scaleMap = @import("root.zig").scaleMap;
const project = @import("root.zig").project;
const workspaceBytes = @import("root.zig").workspaceBytes;

pub const GemmMxfp8QkRmsNormRopeParams = struct {
    a: bind.Tensor,
    b: bind.Tensor,
    a_scale: bind.Tensor,
    b_scale: bind.Tensor,
    qk_scales: bind.Tensor,
    rope: bind.Tensor,
    eps: f64,
    head_dim: i64,
    fast_accum: bool,
    q_out: bind.MutTensor,
    kv_out: bind.MutTensor,
    z_out: ?bind.MutTensor,
    workspace: ?bind.MutTensor,
};

pub const gemm_mxfp8_qk_rms_norm_rope = struct {
    pub const Params = GemmMxfp8QkRmsNormRopeParams;
    pub const layout_branches = .{
        .z_out = bind.LayoutBranch.presence,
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
    fn select(dev: types.DeviceInfo, req: Request) !selection.ProjectionPlan {
        return selection.selectGemmMxfp8QkRmsNormRope(dev, req.m, req.dim, req.k, req.head_dim, req.has_z, req.fast, req.budget);
    }
    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.attn_dim == 0 or w.k == 0) return 0;
            if (w.head_dim <= 0 or w.head_dim > std.math.maxInt(u32)) return error.UnsupportedHeadDim;

            return workspaceBytes(select(dev, .{
                .m = try types.toU32(w.m),
                .dim = try types.toU32(w.attn_dim),
                .k = try types.toU32(w.k),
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
            const mm_bytes = bind.gemmFp8WorkspaceBoundBytes(eval, w.m, three_attn);
            return eval.add(z_bytes, mm_bytes);
        }
    };

    pub fn layouts(
        eval: anytype,
        args: bind.OutputLayoutArgs(@TypeOf(eval.*), Params),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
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

    pub fn workCounts(p: Params) bind.WorkCounts {
        const m = bind.leadingAxisProductDL(p.a.dl);
        const k = bind.lastAxisDL(p.a.dl);
        const attn_dim = bind.lastAxisDL(p.q_out.dl);
        const read_bytes = p.a.dl.nbytes() + p.b.dl.nbytes() +
            p.a_scale.dl.nbytes() + p.b_scale.dl.nbytes() +
            p.qk_scales.dl.nbytes() + p.rope.dl.nbytes();
        const write_bytes = p.q_out.dl.nbytes() + p.kv_out.dl.nbytes() +
            bind.optionalMutBytesDL(p.z_out);
        return .{
            .flop_count = 2 * m * (3 * attn_dim) * k,
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = .mxfp8_tensor_core,
        };
    }

    pub fn isSplitK(dev: bind.DeviceInfo, p: Params, max_workspace_bytes: u64) bool {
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
        if (!p.a.dl.isCuda() or !p.b.dl.isCuda() or !p.q_out.dl.isCuda() or !p.kv_out.dl.isCuda()) return error.ExpectedCudaTensor;
        const dev = env.dev;
        const m = try types.toU32(bind.leadingAxisProductDL(p.a.dl));
        const k = try types.toU32(bind.lastAxisDL(p.a.dl));
        const dim = try types.toU32(bind.lastAxisDL(p.q_out.dl));
        if (m == 0 or dim == 0 or k == 0) return null;
        if (p.head_dim <= 0) return error.UnsupportedHeadDim;
        const head_dim = try types.toU32(@intCast(p.head_dim));
        if (!p.rope.dl.isContiguous() or !p.qk_scales.dl.isContiguous()) return error.ExpectedContiguous;
        if (dim % head_dim != 0 or p.qk_scales.dl.numel() != dim / head_dim) return error.InvalidScaleCount;
        const width = try @import("norm").selection.ropeWidth(p.rope.dl.numel(), m, head_dim);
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
            const z = try project(dev, choice, p, p.b, p.b_scale, &shape, ws, ctx);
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
                    .a_stride = rowStrideElems(p.a.dl),
                    .b_stride = rowStrideElems(p.b.dl),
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
                const a_map = try fp8Map(ctx, p.a.dl.addr(), m, k, 128);
                const b_map = try fp8Map(ctx, p.b.dl.addr(), 3 * dim, k, gen.resources().qkv_b_map_rows);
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
                    .k_blocks = types.ceilDiv(k, 128),
                    .tiles_m = types.ceilDiv(m, 256),
                    .tiles_n = types.ceilDiv(3 * dim, 256),
                    .rope_width = width,
                    .eps = eps,
                    .panel = choice.panel,
                    .by_columns = choice.by_columns,
                });
            },
            .sm120_qkv => |kern| {
                const gen = dev.smGen() orelse return error.UnsupportedOnArch;
                const a_map = try fp8Map(ctx, p.a.dl.addr(), m, k, 128);
                const b_map = try fp8Map(ctx, p.b.dl.addr(), 3 * dim, k, gen.resources().qkv_b_map_rows);
                return ctx.launch(kern, choice.launch, .{
                    .a_map = a_map,
                    .b_map = b_map,
                    .q = q,
                    .kv = kv,
                    .z = z,
                    .scale_a = p.a_scale.dl.addr(),
                    .scale_b = p.b_scale.dl.addr(),
                    .qk_scales = scales,
                    .rope = rope,
                    .scales_bf16 = bf16,
                    .m = m,
                    .attn_dim = dim,
                    .k = k,
                    .rope_width = width,
                    .eps = eps,
                    .panel = choice.panel,
                    .by_columns = choice.by_columns,
                });
            },
            .composed, .sm89_glu, .sm90_glu, .sm100_glu, .sm120_glu => unreachable,
        }
    }
};
