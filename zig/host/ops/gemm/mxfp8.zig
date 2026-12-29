const std = @import("std");
const host = @import("host");
const types = host.device_table;
const bind = host.layout;
const selection = @import("root.zig").selection;
const gemmFp8PlanIsSplitK = @import("root.zig").gemmFp8PlanIsSplitK;
const requireWorkspaceSlice = @import("root.zig").requireWorkspaceSlice;
const prodLeadingDims = @import("root.zig").prodLeadingDims;
const lastDim = @import("root.zig").lastDim;
const rowStrideElems = @import("root.zig").rowStrideElems;
const residualStride = @import("root.zig").residualStride;
const launchProduct = @import("root.zig").launchProduct;
const workspaceBytes = @import("root.zig").workspaceBytes;

pub const GemmMxfp8Params = struct {
    a: bind.Tensor,
    b: bind.Tensor,
    a_scale: bind.Tensor,
    b_scale: bind.Tensor,
    bias: ?bind.Tensor,
    residual: ?bind.Tensor,
    low: ?bind.Tensor,
    up: ?bind.Tensor,
    transpose_a: bool,
    fast_accum: bool,
    out: bind.MutTensor,
    workspace: ?bind.MutTensor,
};

pub const gemm_mxfp8 = struct {
    pub const Params = GemmMxfp8Params;
    pub const layout_branches = .{
        .transpose_a = bind.LayoutBranch.bool_values,
        .out = bind.LayoutBranch.last_extent_override,
    };

    const Request = struct {
        format: selection.Fp8Format,
        m: u32,
        n: u32,
        padded_n: u32,
        k: u32,
        bias: bool,
        residual: bool,
        low_rank: bool,
        transpose: bool,
        fast: bool,
        budget: u64,
    };
    fn select(dev: types.DeviceInfo, req: Request) !selection.GemmFp8Plan {
        return selection.selectGemmFp8(dev, req.format, req.m, req.n, req.padded_n, req.k, req.bias, req.residual, req.low_rank, req.transpose, req.fast, req.budget);
    }
    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.n == 0 or w.k == 0) return 0;

            return workspaceBytes(select(dev, .{
                .format = .mxfp8,
                .m = try types.toU32(w.m),
                .n = try types.toU32(w.n),
                .padded_n = try types.toU32(w.padded_n),
                .k = try types.toU32(w.k),
                .bias = w.args.bias != null,
                .residual = w.args.residual != null,
                .low_rank = w.args.low != null and w.args.up != null,
                .transpose = false,
                .fast = w.args.fast_accum,
                .budget = std.math.maxInt(u64),
            }));
        }

        pub fn boundBytes(eval: anytype, w: anytype) @TypeOf(eval.*).Extent {
            return bind.gemmFp8WorkspaceBoundBytes(eval, w.m, w.padded_n);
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
        try eval.requireElement(args.a, .fp8_e4m3, error.InvalidDtype);
        try eval.requireElement(args.b, .fp8_e4m3, error.InvalidDtype);
        try eval.requireCallerElementOpt(args.out, &.{.bf16});

        const dev = eval.deviceOf(args.a);
        if (args.transpose_a) {
            try eval.requireRank(args.a, 2);
            try eval.requireRank(args.b, 2);
            const k = eval.axis(args.a, 0);
            const m = eval.axis(args.a, 1);
            const n = eval.axis(args.b, 1);
            try eval.requireExtentEq(k, eval.axis(args.b, 0));
            return .{
                .out = eval.buffer(&.{ m, n }, eval.elementLit(.bf16), dev, .row_major_strided),
                .workspace = null,
            };
        }

        try eval.requireMinRank(args.a, 2);
        try eval.requireRank(args.b, 2);
        const m = eval.leadingAxisProduct(args.a);
        const k = eval.lastAxis(args.a);
        const padded_n = eval.axis(args.b, 0);
        try eval.requireExtentEq(k, eval.axis(args.b, 1));
        const n = eval.callerLastExtentOr(args.out, padded_n);
        try eval.requireExtentLe(n, padded_n, error.ShapeMismatch);

        return .{
            .out = try eval.leadingAxesWithLast(args.a, n, eval.elementLit(.bf16), .row_major_strided),
            .workspace = try eval.deviceWorkspace(Workspace, .{
                .args = args,
                .m = m,
                .n = n,
                .padded_n = padded_n,
                .k = k,
            }, dev),
        };
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        const m = if (p.transpose_a) bind.lastAxisDL(p.a.dl) else bind.leadingAxisProductDL(p.a.dl);
        const k = if (p.transpose_a) bind.leadingAxisProductDL(p.a.dl) else bind.lastAxisDL(p.a.dl);
        const n = bind.lastAxisDL(p.out.dl);
        const lr_flops: u64 = if (p.low != null and p.up != null)
            2 * m * n * bind.lastAxisDL(p.low.?.dl)
        else
            0;
        const read_bytes = p.a.dl.nbytes() + p.b.dl.nbytes() +
            p.a_scale.dl.nbytes() + p.b_scale.dl.nbytes() +
            bind.optionalBytesDL(p.bias) +
            bind.optionalBytesDL(p.residual) +
            bind.optionalBytesDL(p.low) +
            bind.optionalBytesDL(p.up);
        return .{
            .flop_count = 2 * m * n * k + lr_flops,
            .read_bytes = read_bytes,
            .write_bytes = p.out.dl.nbytes(),
            .compute_unit = .mxfp8_tensor_core,
        };
    }

    pub fn isSplitK(dev: bind.DeviceInfo, p: Params, max_workspace_bytes: u64) bool {
        if (p.transpose_a) return false;
        const m = prodLeadingDims(p.a.dl);
        const k = lastDim(p.a.dl);
        const padded_n = prodLeadingDims(p.b.dl);
        const n = lastDim(p.out.dl);
        if (m == 0 or n == 0 or k == 0) return false;
        const choice = select(dev, .{
            .format = .mxfp8,
            .m = m,
            .n = n,
            .padded_n = padded_n,
            .k = k,
            .bias = p.bias != null,
            .residual = p.residual != null,
            .low_rank = p.low != null and p.up != null,
            .transpose = false,
            .fast = p.fast_accum,
            .budget = max_workspace_bytes,
        }) catch return false;
        return gemmFp8PlanIsSplitK(choice);
    }

    pub const Exec = struct {
        choice: selection.GemmFp8Plan,
        ws: u64,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        if (!p.a.dl.isCuda() or !p.b.dl.isCuda() or !p.out.dl.isCuda()) return error.ExpectedCudaTensor;
        const dev = env.dev;
        const m = if (p.transpose_a) lastDim(p.a.dl) else prodLeadingDims(p.a.dl);
        const k = if (p.transpose_a) prodLeadingDims(p.a.dl) else lastDim(p.a.dl);
        const padded_n = if (p.transpose_a) lastDim(p.b.dl) else prodLeadingDims(p.b.dl);
        const n = lastDim(p.out.dl);
        if (m == 0 or n == 0 or k == 0) return null;
        if ((p.low == null) != (p.up == null)) return error.MissingLowRank;
        const ws_slice = env.workspace;
        const choice = try select(dev, .{
            .format = .mxfp8,
            .m = m,
            .n = n,
            .padded_n = padded_n,
            .k = k,
            .bias = p.bias != null,
            .residual = p.residual != null,
            .low_rank = p.low != null,
            .transpose = p.transpose_a,
            .fast = p.fast_accum,
            .budget = ws_slice.bytes,
        });
        const ws = try requireWorkspaceSlice(ws_slice, choice.total_workspace_bytes);
        if (choice.sm89_plan == null) try selection.validateStrides(choice, n, rowStrideElems(p.out.dl), residualStride(p.residual));
        return .{
            .choice = choice,
            .ws = ws,
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const choice = exec.choice;
        const ws = exec.ws;
        const dev = ctx.device();
        return launchProduct(dev, choice, .{
            .a = p.a,
            .b = p.b,
            .a_scale = p.a_scale,
            .b_scale = p.b_scale,
            .bias = p.bias,
            .residual = p.residual,
            .low = p.low,
            .up = p.up,
            .out = p.out,
        }, ws, ctx);
    }
};
