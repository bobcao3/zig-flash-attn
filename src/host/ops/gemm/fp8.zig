const std = @import("std");
const host = @import("host");
const dt = host.device_table;
const selection = @import("root.zig").selection;
const gemmFp8PlanIsSplitK = @import("root.zig").gemmFp8PlanIsSplitK;
const ScaleDescriptor = @import("root.zig").ScaleDescriptor;
const inferScaling = @import("root.zig").inferScaling;
const validateScaleShapes = @import("root.zig").validateScaleShapes;
const validateRuntimeScale = @import("root.zig").validateRuntimeScale;
const requiredBiasAlign = @import("root.zig").requiredBiasAlign;
const requiredBScaleAlign = @import("root.zig").requiredBScaleAlign;
const validateOptionalBiasResidual = @import("root.zig").validateOptionalBiasResidual;
const requireWorkspaceSlice = @import("root.zig").requireWorkspaceSlice;
const prodLeadingDims = @import("root.zig").prodLeadingDims;
const lastDim = @import("root.zig").lastDim;
const checkedProdLeadingDims = @import("root.zig").checkedProdLeadingDims;
const checkedLastDim = @import("root.zig").checkedLastDim;
const checkedFlattenedRowStride = @import("root.zig").checkedFlattenedRowStride;
const checkedScaleRowsCols = @import("root.zig").checkedScaleRowsCols;
const isScale4DAtom = @import("root.zig").isScale4DAtom;
const Product = @import("root.zig").Product;
const launchSm89 = @import("root.zig").launchSm89;
const launchProduct = @import("root.zig").launchProduct;

pub const GemmFp8Params = struct {
    a: host.Tensor,
    b: host.Tensor,
    b_up: ?host.Tensor,
    a_scale: host.Tensor,
    b_scale: host.Tensor,
    up_scale: ?host.Tensor,
    bias: ?host.Tensor,
    bias_up: ?host.Tensor,
    residual: ?host.Tensor,
    activation: selection.Activation,
    fast_accum: bool,
    out: host.MutTensor,
    workspace: ?host.MutTensor,
};

pub const gemm_fp8 = struct {
    pub const Params = GemmFp8Params;
    pub const layout_branches = .{
        .b_up = host.LayoutBranch.presence,
        .out = host.LayoutBranch.last_extent_override,
    };

    // Layout inference, split-K reporting and dispatch must agree on the scaling
    // recipe, logical output width and entry point.
    fn select(dev: dt.DeviceInfo, req: anytype) !selection.GemmFp8Plan {
        const args = req.args;
        const m: u32 = req.m;
        const n: u32 = req.n;
        const padded_n: u32 = req.padded_n;
        const k: u32 = req.k;
        const max_workspace_bytes: u64 = req.budget;
        const runtime = @TypeOf(args) == Params;
        const sa = if (runtime) try ScaleDescriptor.fromDL(args.a_scale.dl) else args.a_scale;
        const sb = if (runtime) try ScaleDescriptor.fromDL(args.b_scale.dl) else args.b_scale;
        const scaling = try inferScaling(sa, sb, padded_n, k);
        if ((scaling == .rowwise or scaling == .tensorwise) and (sa.element_type != .f32 or sb.element_type != .f32)) {
            return error.InvalidScaleDtype;
        }
        if (scaling.isBlock128()) {
            const a_e8m0 = sa.element_type.isE8m0Compatible();
            const b_e8m0 = sb.element_type.isE8m0Compatible();
            if ((!a_e8m0 and sa.element_type != .f32) or (!b_e8m0 and sb.element_type != .f32) or a_e8m0 != b_e8m0) {
                return error.InvalidScaleDtype;
            }
        }
        if (scaling == .mxfp8 and (!sa.element_type.isE8m0Compatible() or !sb.element_type.isE8m0Compatible())) {
            return error.InvalidScaleDtype;
        }
        if (runtime) {
            if (args.up_scale) |us| {
                if ((scaling == .rowwise or scaling == .tensorwise) and !us.dl.isF32()) {
                    return error.InvalidScaleDtype;
                }
                if (scaling.isBlock128()) {
                    const up_e8m0 = us.dl.isE8m0();
                    if ((!up_e8m0 and !us.dl.isF32()) or up_e8m0 != sa.element_type.isE8m0Compatible()) {
                        return error.InvalidScaleDtype;
                    }
                }
                if (scaling == .mxfp8 and !us.dl.isE8m0()) {
                    return error.InvalidScaleDtype;
                }
            }
        }
        const up_desc: ?ScaleDescriptor = if (runtime)
            (if (args.up_scale) |us| try ScaleDescriptor.fromDL(us.dl) else null)
        else
            args.up_scale;
        if (args.b_up != null and up_desc == null) return error.MissingUpScale;
        try validateScaleShapes(scaling, sa, sb, up_desc, m, padded_n, k, false);
        const recipe: selection.Fp8Format = switch (scaling) {
            .rowwise, .tensorwise => .fp8_rowwise,
            .block128_e8m0 => .fp8_block128_e8m0,
            .block128_f32 => .fp8_block128_f32,
            .mxfp8 => .mxfp8,
        };
        const gated = args.b_up != null;
        if (!gated and args.activation == .none and (scaling == .rowwise or (scaling.isBlock128() and sa.is4DScaleAtom())))
            return selection.selectGemmFp8(dev, recipe, m, n, padded_n, k, args.bias != null, args.residual != null, false, false, args.fast_accum, max_workspace_bytes);

        const sp = try selection.selectGemmFp8Sm89(dev, scaling, if (gated) .gated else .store, args.activation, args.fast_accum, true, m, n, k, max_workspace_bytes);
        return selection.fromSm89(sp, recipe, false);
    }

    pub const Workspace = struct {
        pub fn exactBytes(dev: host.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.n == 0 or w.k == 0) return 0;

            return @import("root.zig").workspaceBytes(select(dev, .{
                .args = w.args,
                .m = try dt.toU32(w.m),
                .n = try dt.toU32(w.n),
                .padded_n = try dt.toU32(w.padded_n),
                .k = try dt.toU32(w.k),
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
        try eval.requireMinRank(args.a, 2);
        try eval.requireRank(args.b, 2);
        try eval.requireElement(args.a, .fp8_e4m3, error.InvalidDtype);
        try eval.requireElement(args.b, .fp8_e4m3, error.InvalidDtype);
        try eval.requireCallerElementOpt(args.out, &.{.bf16});

        const m = eval.leadingAxisProduct(args.a);
        const k = eval.lastAxis(args.a);
        const padded_n = eval.axis(args.b, 0);
        try eval.requireExtentEq(k, eval.axis(args.b, 1));

        if (args.b_up) |bu| {
            try eval.requireSameCudaDevice(args.a, bu);
            try eval.requireRank(bu, 2);
            try eval.requireElement(bu, .fp8_e4m3, error.InvalidDtype);
            try eval.requireExtentEq(padded_n, eval.axis(bu, 0));
            try eval.requireExtentEq(k, eval.axis(bu, 1));
        }

        const n = eval.callerLastExtentOr(args.out, padded_n);
        try eval.requireExtentLe(n, padded_n, error.ShapeMismatch);

        const dev = eval.deviceOf(args.a);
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
        if (p.a.dl.ndim < 2 or p.b.dl.ndim != 2 or p.out.dl.ndim < 2) return error.InvalidRank;
        const m = try host.layout.checkedLeadingAxisProductDL(p.a.dl);
        const k = try host.layout.checkedLastAxisDL(p.a.dl);
        const n = try host.layout.checkedLastAxisDL(p.out.dl);
        const factor: u64 = if (p.b_up != null) 4 else 2;
        const cm = host.layout.checkedMulU64;
        const ca = host.layout.checkedAddU64;
        const read_bytes = try ca(
            try ca(
                try ca(try p.a.dl.checkedNbytes(), try p.b.dl.checkedNbytes()),
                try ca(try host.layout.checkedOptionalBytesDL(p.b_up), try p.a_scale.dl.checkedNbytes()),
            ),
            try ca(
                try ca(try p.b_scale.dl.checkedNbytes(), try host.layout.checkedOptionalBytesDL(p.up_scale)),
                try ca(
                    try ca(try host.layout.checkedOptionalBytesDL(p.bias), try host.layout.checkedOptionalBytesDL(p.bias_up)),
                    try host.layout.checkedOptionalBytesDL(p.residual),
                ),
            ),
        );
        return .{
            .flop_count = try cm(try cm(try cm(factor, m), n), k),
            .read_bytes = read_bytes,
            .write_bytes = try p.out.dl.checkedNbytes(),
            .compute_unit = .fp8_tensor_core,
        };
    }

    pub fn isSplitK(dev: host.DeviceInfo, p: Params, max_workspace_bytes: u64) bool {
        const m = prodLeadingDims(p.a.dl);
        const k = lastDim(p.a.dl);
        const padded_n = prodLeadingDims(p.b.dl);
        const n = lastDim(p.out.dl);
        if (m == 0 or n == 0 or k == 0) return false;

        const choice = select(dev, .{
            .args = p,
            .m = m,
            .n = n,
            .padded_n = padded_n,
            .k = k,
            .budget = max_workspace_bytes,
        }) catch return false;
        return gemmFp8PlanIsSplitK(choice);
    }

    pub const Exec = struct {
        choice: selection.GemmFp8Plan,
        ws: u64,
        product: Product,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        if (!p.a.dl.isCuda() or !p.b.dl.isCuda() or !p.out.dl.isCuda()) return error.ExpectedCudaTensor;
        const dev_id = p.a.dl.device.device_id;
        if (p.b.dl.device.device_id != dev_id or p.out.dl.device.device_id != dev_id) return error.DeviceMismatch;
        if (p.a.dl.ndim < 2 or p.b.dl.ndim != 2 or p.out.dl.ndim < 2) return error.InvalidRank;
        const dev = env.dev;
        const m = try checkedProdLeadingDims(p.a.dl);
        const k = try checkedLastDim(p.a.dl);
        const n = try checkedLastDim(p.out.dl);
        const padded_n = try checkedProdLeadingDims(p.b.dl);
        if (m == 0 or n == 0 or k == 0) return null;
        if (k % 16 != 0 or n % 8 != 0) return error.InvalidShape;
        if (p.a.dl.data == null or p.b.dl.data == null or p.out.dl.data == null) return error.NullPointer;
        const a_stride = try checkedFlattenedRowStride(p.a.dl);
        const b_stride = try checkedFlattenedRowStride(p.b.dl);
        const out_row_stride = try checkedFlattenedRowStride(p.out.dl);
        if (a_stride % 16 != 0) return error.InvalidStride;
        if (b_stride % 16 != 0) return error.InvalidStride;
        if (!dt.isAligned(try p.a.dl.checkedAddr(), 16) or
            !dt.isAligned(try p.b.dl.checkedAddr(), 16) or
            !dt.isAligned(try p.out.dl.checkedAddr(), 16))
        {
            return error.AlignmentRequired;
        }
        if (p.b_up) |bu| {
            if (!bu.dl.isCuda()) return error.ExpectedCudaTensor;
            if (bu.dl.device.device_id != dev_id) return error.DeviceMismatch;
            if (bu.dl.ndim != 2) return error.InvalidRank;
            if (bu.dl.data == null) return error.NullPointer;
            const bu_stride = try checkedFlattenedRowStride(bu.dl);
            if (bu_stride % 16 != 0 or bu_stride != b_stride) return error.InvalidStride;
            if (!dt.isAligned(try bu.dl.checkedAddr(), 16)) return error.AlignmentRequired;
        }
        try validateRuntimeScale(dev_id, p.a_scale.dl);
        try validateRuntimeScale(dev_id, p.b_scale.dl);
        if (p.up_scale) |us| try validateRuntimeScale(dev_id, us.dl);
        const product: Product = .{
            .a = p.a,
            .b = p.b,
            .a_scale = p.a_scale,
            .b_scale = p.b_scale,
            .bias = p.bias,
            .residual = p.residual,
            .out = p.out,
        };
        const ws_slice = env.workspace;
        const choice = try select(dev, .{
            .args = p,
            .m = m,
            .n = n,
            .padded_n = padded_n,
            .k = k,
            .budget = ws_slice.bytes,
        });
        try validateOptionalBiasResidual(dev_id, p.bias, p.bias_up, p.residual, m, n, choice.recipe == .mxfp8 and choice.sm89_plan != null, requiredBiasAlign(choice));
        if (!dt.isAligned(try p.b_scale.dl.checkedAddr(), requiredBScaleAlign(choice))) return error.AlignmentRequired;
        const ws = try requireWorkspaceSlice(ws_slice, choice.total_workspace_bytes);
        const res_stride: u32 = if (p.residual) |r| try checkedFlattenedRowStride(r.dl) else 0;
        if (choice.sm89_plan) |sp| {
            if (sp.scaling == .mxfp8 or sp.low_rank_kernel != null) {
                try @import("root.zig").validatePackedScaleLayout(.mxfp8, false, p.a_scale.dl, p.b_scale.dl, p.up_scale, m, padded_n, k);
            }
            const block = sp.scaling.isBlock128();
            const atom = block and isScale4DAtom(p.a_scale);
            if (atom) {
                try @import("root.zig").validateSwizzledAtomPitch(p.a_scale.dl, dt.ceilDiv(m, 128), dt.ceilDiv(k, 512));
            }
            _ = try checkedScaleRowsCols(p.a_scale, k, block, atom);
            _ = try checkedScaleRowsCols(p.b_scale, k, block, false);
            if (p.up_scale) |us| _ = try checkedScaleRowsCols(us, k, block, false);
            if (out_row_stride < n or out_row_stride % 8 != 0) return error.InvalidStride;
            if (p.residual) |r| {
                const res_align: u32 = if (r.dl.isF32()) 2 else 8;
                if (res_stride < n or (m > 1 and res_stride % res_align != 0)) return error.InvalidStride;
            }
        } else {
            // Non-SM89 FP8/MXFP8 kernels take packed scales with fixed K pitch and no stride parameters.
            try @import("root.zig").validatePackedScaleLayout(choice.recipe, choice.transpose_a, p.a_scale.dl, p.b_scale.dl, p.up_scale, m, padded_n, k);
            try selection.validateStrides(choice, n, out_row_stride, res_stride);
        }
        return .{
            .choice = choice,
            .ws = ws,
            .product = product,
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const choice = exec.choice;
        const ws = exec.ws;
        const product = exec.product;
        if (choice.sm89_plan) |sp| return launchSm89(sp, product, p, ws, ctx);
        return launchProduct(choice, product, ws, ctx);
    }
};
