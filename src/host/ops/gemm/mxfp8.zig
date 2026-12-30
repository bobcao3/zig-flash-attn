const std = @import("std");
const host = @import("host");
const configs = @import("configs");
const dt = host.device_table;
const selection = @import("root.zig").selection;
const gemmFp8PlanIsSplitK = @import("root.zig").gemmFp8PlanIsSplitK;
const ScaleDescriptor = @import("root.zig").ScaleDescriptor;
const validateScaleShapes = @import("root.zig").validateScaleShapes;
const validateRuntimeScale = @import("root.zig").validateRuntimeScale;
const requiredBiasAlign = @import("root.zig").requiredBiasAlign;
const validateOptionalBiasResidual = @import("root.zig").validateOptionalBiasResidual;
const requireWorkspaceSlice = @import("root.zig").requireWorkspaceSlice;
const prodLeadingDims = @import("root.zig").prodLeadingDims;
const lastDim = @import("root.zig").lastDim;
const checkedProdLeadingDims = @import("root.zig").checkedProdLeadingDims;
const checkedLastDim = @import("root.zig").checkedLastDim;
const checkedFlattenedRowStride = @import("root.zig").checkedFlattenedRowStride;
const checkedScaleRowsCols = @import("root.zig").checkedScaleRowsCols;
const launchProduct = @import("root.zig").launchProduct;
const workspaceBytes = @import("root.zig").workspaceBytes;

pub const GemmMxfp8Params = struct {
    a: host.Tensor,
    b: host.Tensor,
    a_scale: host.Tensor,
    b_scale: host.Tensor,
    bias: ?host.Tensor,
    residual: ?host.Tensor,
    low: ?host.Tensor,
    up: ?host.Tensor,
    transpose_a: bool,
    fast_accum: bool,
    out: host.MutTensor,
    workspace: ?host.MutTensor,
};

pub const gemm_mxfp8 = struct {
    pub const Params = GemmMxfp8Params;
    pub const layout_branches = .{
        .transpose_a = host.LayoutBranch.bool_values,
        .out = host.LayoutBranch.last_extent_override,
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
    fn select(dev: dt.DeviceInfo, req: Request) !selection.GemmFp8Plan {
        return selection.selectGemmFp8(dev, req.format, req.m, req.n, req.padded_n, req.k, req.bias, req.residual, req.low_rank, req.transpose, req.fast, req.budget);
    }
    pub const Workspace = struct {
        pub fn exactBytes(dev: host.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.n == 0 or w.k == 0) return 0;

            return workspaceBytes(select(dev, .{
                .format = .mxfp8,
                .m = try dt.toU32(w.m),
                .n = try dt.toU32(w.n),
                .padded_n = try dt.toU32(w.padded_n),
                .k = try dt.toU32(w.k),
                .bias = w.args.bias != null,
                .residual = w.args.residual != null,
                .low_rank = w.args.low != null and w.args.up != null,
                .transpose = false,
                .fast = w.args.fast_accum,
                .budget = std.math.maxInt(u64),
            }));
        }

        pub fn boundBytes(eval: anytype, w: anytype) @TypeOf(eval.*).Extent {
            return @import("root.zig").gemmFp8WorkspaceBoundBytes(eval, w.m, w.padded_n);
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

    pub fn workCounts(p: Params) !host.WorkCounts {
        if (p.transpose_a) {
            if (p.a.dl.ndim != 2 or p.b.dl.ndim != 2 or p.out.dl.ndim != 2) return error.InvalidRank;
        } else {
            if (p.a.dl.ndim < 2 or p.b.dl.ndim != 2 or p.out.dl.ndim < 2) return error.InvalidRank;
        }
        const m = if (p.transpose_a) try host.layout.checkedLastAxisDL(p.a.dl) else try host.layout.checkedLeadingAxisProductDL(p.a.dl);
        const k = if (p.transpose_a) try host.layout.checkedLeadingAxisProductDL(p.a.dl) else try host.layout.checkedLastAxisDL(p.a.dl);
        const n = try host.layout.checkedLastAxisDL(p.out.dl);
        const cm = host.layout.checkedMulU64;
        const ca = host.layout.checkedAddU64;
        const lr_flops: u64 = if (p.low != null and p.up != null) blk: {
            if (p.low.?.dl.ndim < 2) return error.InvalidRank;
            break :blk try cm(try cm(try cm(2, m), n), try host.layout.checkedLastAxisDL(p.low.?.dl));
        } else 0;
        const read_bytes = try ca(
            try ca(
                try ca(try p.a.dl.checkedNbytes(), try p.b.dl.checkedNbytes()),
                try ca(try p.a_scale.dl.checkedNbytes(), try p.b_scale.dl.checkedNbytes()),
            ),
            try ca(
                try ca(try host.layout.checkedOptionalBytesDL(p.bias), try host.layout.checkedOptionalBytesDL(p.residual)),
                try ca(try host.layout.checkedOptionalBytesDL(p.low), try host.layout.checkedOptionalBytesDL(p.up)),
            ),
        );
        return .{
            .flop_count = try ca(try cm(try cm(try cm(2, m), n), k), lr_flops),
            .read_bytes = read_bytes,
            .write_bytes = try p.out.dl.checkedNbytes(),
            .compute_unit = .mxfp8_tensor_core,
        };
    }

    pub fn isSplitK(dev: host.DeviceInfo, p: Params, max_workspace_bytes: u64) bool {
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
        const dev_id = p.a.dl.device.device_id;
        if (p.b.dl.device.device_id != dev_id or p.out.dl.device.device_id != dev_id) return error.DeviceMismatch;
        if (p.transpose_a) {
            if (p.a.dl.ndim != 2 or p.b.dl.ndim != 2 or p.out.dl.ndim != 2) return error.InvalidRank;
        } else {
            if (p.a.dl.ndim < 2 or p.b.dl.ndim != 2 or p.out.dl.ndim < 2) return error.InvalidRank;
        }
        const dev = env.dev;
        const m = if (p.transpose_a) try checkedLastDim(p.a.dl) else try checkedProdLeadingDims(p.a.dl);
        const k = if (p.transpose_a) try checkedProdLeadingDims(p.a.dl) else try checkedLastDim(p.a.dl);
        const padded_n = if (p.transpose_a) try checkedLastDim(p.b.dl) else try checkedProdLeadingDims(p.b.dl);
        const n = try checkedLastDim(p.out.dl);
        if (m == 0 or n == 0 or k == 0) return null;
        if (p.a.dl.data == null or p.b.dl.data == null or p.out.dl.data == null) return error.NullPointer;
        const a_stride = try checkedFlattenedRowStride(p.a.dl);
        const b_stride = try checkedFlattenedRowStride(p.b.dl);
        const out_row_stride = try checkedFlattenedRowStride(p.out.dl);
        const a_rows = if (p.transpose_a) k else m;
        const a_cols = if (p.transpose_a) m else k;
        const b_rows = if (p.transpose_a) k else padded_n;
        const b_cols = if (p.transpose_a) padded_n else k;
        if ((a_rows > 1 or a_stride != a_cols) and a_stride % 16 != 0) return error.InvalidStride;
        if ((b_rows > 1 or b_stride != b_cols) and b_stride % 16 != 0) return error.InvalidStride;
        if (!dt.isAligned(try p.a.dl.checkedAddr(), 16) or
            !dt.isAligned(try p.b.dl.checkedAddr(), 16) or
            !dt.isAligned(try p.out.dl.checkedAddr(), 16))
        {
            return error.AlignmentRequired;
        }
        if ((p.low == null) != (p.up == null)) return error.MissingLowRank;
        try validateRuntimeScale(dev_id, p.a_scale.dl);
        try validateRuntimeScale(dev_id, p.b_scale.dl);
        if (!p.a_scale.dl.isE8m0() or !p.b_scale.dl.isE8m0()) return error.InvalidScaleDtype;
        const sa = try ScaleDescriptor.fromDL(p.a_scale.dl);
        const sb = try ScaleDescriptor.fromDL(p.b_scale.dl);
        try validateScaleShapes(.mxfp8, sa, sb, null, m, padded_n, k, p.transpose_a);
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
        try validateOptionalBiasResidual(dev_id, p.bias, null, p.residual, m, n, choice.sm89_plan != null, requiredBiasAlign(choice));
        if (p.low) |low| {
            const up = p.up.?;
            const is_sm100_lr = choice.sm89_plan == null and choice.kernel == .sm100_low_rank;
            const lr_align: u64 = if (is_sm100_lr) 16 else 4;
            inline for (.{ low.dl, up.dl }) |dl| {
                if (!dl.isCuda()) return error.ExpectedCudaTensor;
                if (dl.device.device_id != dev_id) return error.DeviceMismatch;
                if (dl.data == null) return error.NullPointer;
                if (!dl.isBf16()) return error.InvalidDtype;
                if (!dl.isContiguous()) return error.ExpectedContiguous;
                if (!dt.isAligned(try dl.checkedAddr(), lr_align)) return error.AlignmentRequired;
            }
            if (low.dl.ndim < 2 or up.dl.ndim != 2) return error.InvalidRank;
            if ((try checkedProdLeadingDims(low.dl)) != m) return error.ShapeMismatch;
            const rank = try checkedLastDim(low.dl);
            if (rank == 0) return error.InvalidShape;
            if ((try dt.toU32(try up.dl.checkedDim(0))) != n or (try checkedLastDim(up.dl)) != rank) return error.ShapeMismatch;
            if (is_sm100_lr and rank % configs.gemm.gemm_fp8_sm100.rank_step != 0) return error.InvalidShape;
        }
        const ws = try requireWorkspaceSlice(ws_slice, choice.total_workspace_bytes);
        const res_stride: u32 = if (p.residual) |r| try checkedFlattenedRowStride(r.dl) else 0;
        try @import("root.zig").validatePackedScaleLayout(.mxfp8, p.transpose_a, p.a_scale.dl, p.b_scale.dl, null, m, padded_n, k);
        if (choice.sm89_plan != null) {
            _ = try checkedScaleRowsCols(p.a_scale, k, false, false);
            _ = try checkedScaleRowsCols(p.b_scale, k, false, false);
            if (m > 1 and (out_row_stride < n or out_row_stride % 8 != 0)) return error.InvalidStride;
            if (p.residual) |r| {
                if (m > 1 and (res_stride < n or (!r.dl.isF32() and res_stride % 8 != 0))) return error.InvalidStride;
            }
        } else {
            try selection.validateStrides(choice, n, out_row_stride, res_stride);
        }
        return .{
            .choice = choice,
            .ws = ws,
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const choice = exec.choice;
        const ws = exec.ws;
        return launchProduct(choice, .{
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
