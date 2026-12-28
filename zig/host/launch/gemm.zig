//! Host CUDA Driver launchers for all BF16 and FP8 GEMM, decode, fused-GLU,
//! and fused-QK-RMSNorm-RoPE families across SM80/SM89/SM90/SM100/SM120.

const std = @import("std");
const bind = @import("../abi/bind.zig");
const driver = @import("../cuda/driver.zig");
const device = @import("../cuda/device.zig");
const registry = @import("../cuda/registry.zig");
const tma = @import("../cuda/tma.zig");
const workspace = @import("../cuda/workspace.zig");
const types = @import("../select/types.zig");
const norm = @import("norm.zig");
const activations = @import("activations.zig");
const quantize = @import("quantize.zig");
const sel = @import("../select/gemm.zig");

pub const GemmBf16Params = struct {
    a: bind.Tensor,
    b: bind.Tensor,
    b_up: ?bind.Tensor,
    bias: ?bind.Tensor,
    bias_up: ?bind.Tensor,
    residual: ?bind.Tensor,
    activation: sel.Activation,
    out: bind.MutTensor,
    workspace: ?bind.MutTensor,
};

pub const GemmFp8Params = struct {
    a: bind.Tensor,
    b: bind.Tensor,
    b_up: ?bind.Tensor,
    a_scale: bind.Tensor,
    b_scale: bind.Tensor,
    up_scale: ?bind.Tensor,
    bias: ?bind.Tensor,
    bias_up: ?bind.Tensor,
    residual: ?bind.Tensor,
    activation: sel.Activation,
    fast_accum: bool,
    out: bind.MutTensor,
    workspace: ?bind.MutTensor,
};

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

pub const GemmGluQuantizeParams = struct {
    a: bind.Tensor,
    w1: bind.Tensor,
    a_scale: bind.Tensor,
    w1_scale: bind.Tensor,
    format: sel.Recipe,
    activation: sel.GluAct,
    gate_first: bool,
    clamp_limit: f64,
    hidden: i64,
    fast_accum: bool,
    h_out: bind.MutTensor,
    h_scale_out: bind.MutTensor,
    z_out: ?bind.MutTensor,
    workspace: ?bind.MutTensor,
};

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

fn gemmFp8PlanIsSplitK(plan: sel.GemmFp8Plan) bool {
    return switch (plan.path) {
        .sm89_tiled => if (plan.sm89_plan) |sp| sp.data_parallel_tiles < sp.tiles_m * sp.tiles_n else false,
        .sm90_decode, .sm100_decode, .sm120_decode => plan.reduce_kernel != null,
        .sm90_split, .sm120_split => plan.splits > 1,
        .sm90_tiled, .sm100_tiled, .sm120_tiled => false,
    };
}

const ScaleDescriptor = bind.HostLayoutEvaluator.TensorDescriptor;

pub fn inferScaling(scale_a: ScaleDescriptor, scale_b: ScaleDescriptor, padded_n: u32, k: u32) !sel.GemmFp8Scaling {
    if (scale_a.numel() == 1 and scale_b.numel() == 1) return .tensorwise;
    if (scale_a.is4DScaleAtom()) {
        if (scale_a.element_type.isE8m0Compatible()) {
            const blocks_per_row: u64 = scale_a.shape[1] * 4;
            if (blocks_per_row == types.ceilDiv(k, 32)) return .mxfp8;
        }
        return .block128;
    }
    if (k >= 128) {
        const k_blocks = types.ceilDiv(k, 128);
        if (scale_a.ndim == 2 and scale_a.shape[1] == k_blocks) {
            if (k_blocks > 1) return .block128;
            const n_blocks = types.ceilDiv(padded_n, 128);
            const b_is_block = scale_b.ndim == 2 and scale_b.shape[0] == n_blocks and scale_b.shape[1] == 1;
            const b_is_rowwise = scale_b.shape[0] == padded_n and
                (scale_b.ndim == 1 or (scale_b.ndim == 2 and scale_b.shape[1] == 1));
            if (b_is_block and !b_is_rowwise) return .block128;
            if (b_is_rowwise and !b_is_block) return .rowwise;
            if (b_is_block and b_is_rowwise) {
                return if (scale_a.element_type.isE8m0Compatible() or scale_b.element_type.isE8m0Compatible())
                    .block128
                else
                    .rowwise;
            }
            return error.InvalidScaleShape;
        }
    }
    return .rowwise;
}

pub const gemm_bf16 = struct {
    pub const Params = GemmBf16Params;
    pub const layout_branches = .{
        .b_up = bind.LayoutBranch.presence,
        .out = bind.LayoutBranch{ .element_types = &.{ .bf16, .f32 } },
    };

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.n == 0 or w.k == 0) return 0;
            if (w.m > std.math.maxInt(u32) or w.n > std.math.maxInt(u32) or w.k > std.math.maxInt(u32)) {
                return error.InvalidShape;
            }
            const kind: sel.GemmKind = if (w.gated)
                .gated
            else if (w.out_et == .f32)
                .store_f32
            else
                .store_bf16;
            return sel.gemmWorkspaceBytes(dev, kind, @intCast(w.m), @intCast(w.n), @intCast(w.k), std.math.maxInt(u64));
        }

        pub fn boundBytes(eval: anytype, w: anytype) @TypeOf(eval.*).Extent {
            const factor = if (w.gated) eval.constant(64) else eval.constant(32);
            const m_pad = eval.add(w.m, eval.constant(255));
            const n_pad = eval.add(w.n, eval.constant(255));
            const partials = eval.mul(factor, eval.mul(m_pad, n_pad));
            const counters = eval.mul(
                eval.mul(eval.ceilDiv(w.m, eval.constant(64)), eval.ceilDiv(w.n, eval.constant(32))),
                eval.constant(4),
            );
            return eval.add(eval.add(partials, counters), eval.constant(256));
        }
    };

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OutputLayoutArgs(@TypeOf(eval.*), Params),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.a);
        try eval.requireSameCudaDevice(args.a, args.b);
        try eval.requireMinRank(args.a, 2);
        try eval.requireRank(args.b, 2);
        try eval.requireElement(args.a, .bf16, error.InvalidDtype);
        try eval.requireElement(args.b, .bf16, error.InvalidDtype);

        const m = eval.leadingAxisProduct(args.a);
        const k = eval.lastAxis(args.a);
        const n = eval.axis(args.b, 0);
        try eval.requireExtentEq(k, eval.axis(args.b, 1));

        const gated = args.b_up != null;
        if (args.b_up) |bu| {
            try eval.requireSameCudaDevice(args.a, bu);
            try eval.requireRank(bu, 2);
            try eval.requireElement(bu, .bf16, error.InvalidDtype);
            try eval.requireExtentEq(n, eval.axis(bu, 0));
            try eval.requireExtentEq(k, eval.axis(bu, 1));
        }

        const out_et = if (gated) blk: {
            try eval.requireCallerElementOpt(args.out, &.{.bf16});
            break :blk eval.elementLit(.bf16);
        } else blk: {
            try eval.requireCallerElementOpt(args.out, &.{ .bf16, .f32 });
            break :blk eval.callerElementOr(args.out, eval.elementLit(.bf16));
        };

        const dev = eval.deviceOf(args.a);
        return .{
            .out = try eval.leadingAxesWithLast(args.a, n, out_et, .row_major_strided),
            .workspace = try eval.deviceWorkspace(Workspace, .{
                .gated = gated,
                .out_et = out_et,
                .m = m,
                .n = n,
                .k = k,
            }, dev),
        };
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        const m = bind.leadingAxisProductDL(p.a.dl);
        const k = bind.lastAxisDL(p.a.dl);
        const n = bind.lastAxisDL(p.out.dl);
        const factor: u64 = if (p.b_up != null) 4 else 2;
        const read_bytes = p.a.dl.nbytes() + p.b.dl.nbytes() +
            bind.optionalBytesDL(p.b_up) +
            bind.optionalBytesDL(p.bias) +
            bind.optionalBytesDL(p.bias_up) +
            bind.optionalBytesDL(p.residual);
        return .{
            .flop_count = factor * m * n * k,
            .read_bytes = read_bytes,
            .write_bytes = p.out.dl.nbytes(),
            .compute_unit = .bf16_tensor_core,
        };
    }

    pub fn isSplitK(dev: bind.DeviceInfo, p: Params, max_workspace_bytes: u64) bool {
        const m = prodLeadingDims(p.a.dl);
        const k = lastDim(p.a.dl);
        const n = lastDim(p.out.dl);
        if (m == 0 or n == 0 or k == 0) return false;
        const kind: sel.GemmKind = if (p.b_up != null)
            .gated
        else if (p.out.dl.isF32())
            .store_f32
        else
            .store_bf16;
        const plan = sel.selectGemmSm80(dev, kind, p.activation, m, n, k, max_workspace_bytes);
        return plan.splits > 1 or plan.dp_tiles < plan.tiles_m * plan.tiles_n;
    }

    pub const launch = launchGemmBf16;
};

pub const gemm_fp8 = struct {
    pub const Params = GemmFp8Params;
    pub const layout_branches = .{
        .b_up = bind.LayoutBranch.presence,
        .out = bind.LayoutBranch.last_extent_override,
    };

    // Layout inference, split-K reporting and dispatch must agree on the scaling
    // recipe, logical output width and entry point.
    fn select(dev: bind.DeviceInfo, args: anytype, m: u32, n: u32, padded_n: u32, k: u32, max_workspace_bytes: u64) !sel.GemmFp8Plan {
        const runtime = @TypeOf(args) == Params;
        const sa = if (runtime) try ScaleDescriptor.fromDL(args.a_scale.dl) else args.a_scale;
        const sb = if (runtime) try ScaleDescriptor.fromDL(args.b_scale.dl) else args.b_scale;
        const scaling = try inferScaling(sa, sb, padded_n, k);
        if ((scaling == .rowwise or scaling == .tensorwise) and (sa.element_type != .f32 or sb.element_type != .f32)) {
            return error.InvalidScaleDtype;
        }
        if (runtime) {
            if (args.up_scale) |us| {
                if ((scaling == .rowwise or scaling == .tensorwise) and !us.dl.isF32()) {
                    return error.InvalidScaleDtype;
                }
            }
        }
        const recipe: sel.Recipe = switch (scaling) {
            .rowwise, .tensorwise => .fp8_rowwise,
            .block128 => if (sa.element_type.isE8m0Compatible()) .fp8_block128_e8m0 else .fp8_block128_f32,
            .mxfp8 => .mxfp8,
        };
        const gated = args.b_up != null;
        if (!gated and args.activation == .none and (scaling == .rowwise or (scaling == .block128 and sa.is4DScaleAtom())))
            return sel.selectGemmFp8(dev, recipe, m, n, padded_n, k, args.bias != null, args.residual != null, false, false, args.fast_accum, max_workspace_bytes);

        const sp = try sel.selectGemmFp8Sm89(dev, scaling, if (gated) .gated else .store, args.activation, args.fast_accum, true, m, n, k, max_workspace_bytes);
        return sel.fromSm89(sp, recipe, false);
    }

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.n == 0 or w.k == 0) return 0;
            const plan = try select(dev, w.args, try types.toU32(w.m), try types.toU32(w.n), try types.toU32(w.padded_n), try types.toU32(w.k), std.math.maxInt(u64));
            return plan.total_workspace_bytes;
        }

        pub fn boundBytes(eval: anytype, w: anytype) @TypeOf(eval.*).Extent {
            return bind.gemmFp8WorkspaceBoundBytes(eval, w.m, w.padded_n);
        }
    };

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OutputLayoutArgs(@TypeOf(eval.*), Params),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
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

    pub fn workCounts(p: Params) bind.WorkCounts {
        const m = bind.leadingAxisProductDL(p.a.dl);
        const k = bind.lastAxisDL(p.a.dl);
        const n = bind.lastAxisDL(p.out.dl);
        const factor: u64 = if (p.b_up != null) 4 else 2;
        const read_bytes = p.a.dl.nbytes() + p.b.dl.nbytes() +
            bind.optionalBytesDL(p.b_up) +
            p.a_scale.dl.nbytes() + p.b_scale.dl.nbytes() +
            bind.optionalBytesDL(p.up_scale) +
            bind.optionalBytesDL(p.bias) +
            bind.optionalBytesDL(p.bias_up) +
            bind.optionalBytesDL(p.residual);
        return .{
            .flop_count = factor * m * n * k,
            .read_bytes = read_bytes,
            .write_bytes = p.out.dl.nbytes(),
            .compute_unit = .fp8_tensor_core,
        };
    }

    pub fn isSplitK(dev: bind.DeviceInfo, p: Params, max_workspace_bytes: u64) bool {
        const m = prodLeadingDims(p.a.dl);
        const k = lastDim(p.a.dl);
        const padded_n = prodLeadingDims(p.b.dl);
        const n = lastDim(p.out.dl);
        if (m == 0 or n == 0 or k == 0) return false;

        const plan = select(dev, p, m, n, padded_n, k, max_workspace_bytes) catch return false;
        return gemmFp8PlanIsSplitK(plan);
    }

    pub const launch = launchGemmFp8;
};

/// Layouts can be queried for architectures without a native MXFP8 entry.
/// Surface invalid dimensions and schedules before any output is allocated.
fn workspaceBytes(result: anytype) !u64 {
    const plan = result catch |err| switch (err) {
        error.UnsupportedOnArch => return 0,
        else => return err,
    };
    return plan.total_workspace_bytes;
}

pub const gemm_mxfp8 = struct {
    pub const Params = GemmMxfp8Params;
    pub const layout_branches = .{
        .transpose_a = bind.LayoutBranch.bool_values,
        .out = bind.LayoutBranch.last_extent_override,
    };

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.n == 0 or w.k == 0) return 0;
            const res = dev.resources() orelse return error.UnsupportedOnArch;
            if (!res.has_fp8) return error.UnsupportedOnArch;
            return workspaceBytes(sel.selectGemmFp8(
                dev,
                .mxfp8,
                try types.toU32(w.m),
                try types.toU32(w.n),
                try types.toU32(w.padded_n),
                try types.toU32(w.k),
                w.args.bias != null,
                w.args.residual != null,
                w.args.low != null and w.args.up != null,
                false,
                w.args.fast_accum,
                std.math.maxInt(u64),
            ));
        }

        pub fn boundBytes(eval: anytype, w: anytype) @TypeOf(eval.*).Extent {
            return bind.gemmFp8WorkspaceBoundBytes(eval, w.m, w.padded_n);
        }
    };

    pub fn outputLayouts(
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
        const plan = sel.selectGemmFp8(
            dev,
            .mxfp8,
            m,
            n,
            padded_n,
            k,
            p.bias != null,
            p.residual != null,
            p.low != null and p.up != null,
            false,
            p.fast_accum,
            max_workspace_bytes,
        ) catch return false;
        return gemmFp8PlanIsSplitK(plan);
    }

    pub const launch = launchGemmMxfp8;
};

pub const gemm_glu_quantize = GluProjection(false);
pub const gemm_glu_quantize_views = GluProjection(true);

fn GluProjection(comptime views: bool) type {
    return struct {
        pub const Params = if (views) struct {
            a: bind.Tensor,
            w1: bind.Tensor,
            w_up: bind.Tensor,
            a_scale: bind.Tensor,
            w1_scale: bind.Tensor,
            up_scale: bind.Tensor,
            format: sel.Recipe,
            activation: sel.GluAct,
            gate_first: bool,
            clamp_limit: f64,
            hidden: i64,
            fast_accum: bool,
            h_out: bind.MutTensor,
            h_scale_out: bind.MutTensor,
            z_out: ?bind.MutTensor,
            workspace: ?bind.MutTensor,
        } else GemmGluQuantizeParams;
        pub const extent_scalar_fields: []const []const u8 = &.{"hidden"};
        pub const layout_branches = .{
            .format = bind.LayoutBranch.enum_values,
            .z_out = bind.LayoutBranch.presence,
        };

        pub const Workspace = struct {
            pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
                if (w.m == 0 or w.half == 0 or w.hidden == 0 or w.k == 0) return 0;
                const res = dev.resources() orelse return error.UnsupportedOnArch;
                if (!res.has_fp8) return error.UnsupportedOnArch;
                return workspaceBytes(sel.selectGemmGluQuantizeEx(
                    dev,
                    w.format,
                    w.activation,
                    try types.toU32(w.m),
                    try types.toU32(w.half),
                    try types.toU32(w.hidden),
                    try types.toU32(w.k),
                    w.has_z,
                    w.fast_accum,
                    views,
                    std.math.maxInt(u64),
                ));
            }

            pub fn boundBytes(eval: anytype, w: anytype) @TypeOf(eval.*).Extent {
                const two_half = eval.mul(eval.constant(2), w.half);
                const z_bytes = if (w.has_z)
                    eval.constant(0)
                else
                    eval.alignUp(eval.mul(w.m, eval.mul(eval.constant(4), w.half)), 16);
                const h_bytes = if (w.format == .fp8_rowwise)
                    eval.alignUp(eval.mul(w.m, eval.mul(eval.constant(2), w.hidden)), 16)
                else
                    eval.constant(0);
                const mm_bytes = bind.gemmFp8WorkspaceBoundBytes(eval, w.m, if (views) w.half else two_half);
                return eval.add(eval.add(z_bytes, h_bytes), mm_bytes);
            }
        };

        pub fn outputLayouts(
            eval: anytype,
            args: bind.OpOutputLayoutArgs(@TypeOf(eval.*), @This()),
        ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
            try eval.requireCuda(args.a);
            try eval.requireSameCudaDevice(args.a, args.w1);
            try eval.requireSameCudaDevice(args.a, args.a_scale);
            try eval.requireSameCudaDevice(args.a, args.w1_scale);
            try eval.requireRank(args.a, 2);
            try eval.requireRank(args.w1, 2);
            try eval.requireElement(args.a, .fp8_e4m3, error.InvalidDtype);
            try eval.requireElement(args.w1, .fp8_e4m3, error.InvalidDtype);

            const m = eval.axis(args.a, 0);
            const k = eval.axis(args.a, 1);
            const w1_rows = if (views) eval.mul(eval.axis(args.w1, 0), eval.constant(2)) else eval.axis(args.w1, 0);
            if (views) {
                try eval.requireSameCudaDevice(args.a, args.w_up);
                try eval.requireSameCudaDevice(args.a, args.up_scale);
                try eval.requireElement(args.w_up, .fp8_e4m3, error.InvalidDtype);
                try eval.requireRank(args.w_up, 2);
                try eval.requireExtentEq(eval.axis(args.w_up, 0), eval.axis(args.w1, 0));
                try eval.requireExtentEq(eval.axis(args.w_up, 1), k);
            }
            try eval.requireDivisible(w1_rows, 2, error.InvalidShape);
            try eval.requireExtentEq(k, eval.axis(args.w1, 1));
            const half = eval.divExact(w1_rows, eval.constant(2));
            const hidden = args.hidden;
            try eval.requirePositive(hidden, error.InvalidHidden);
            try eval.requireExtentLe(hidden, half, error.HiddenExceedsPadded);
            try eval.requireDivisible(half, 16, error.InvalidPaddedAlignment);
            try eval.requireDivisible(hidden, 16, error.InvalidHiddenAlignment);

            const dev = eval.deviceOf(args.a);
            const has_z = args.z_out.presence == .requested;
            if (views and has_z) return error.UnsupportedOptions;
            const h_out = switch (args.format) {
                .mxfp8 => eval.buffer(&.{ m, eval.alignUp(hidden, 128) }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
                .fp8_block128_e8m0, .fp8_block128_f32, .fp8_rowwise => eval.buffer(&.{ m, hidden }, eval.elementLit(.fp8_e4m3), dev, .contiguous),
            };
            const h_scale_out = switch (args.format) {
                .mxfp8 => eval.mxfp8Scales2D(m, eval.alignUp(hidden, 128), dev),
                .fp8_block128_e8m0 => eval.fp8SwizzledScales2D(m, hidden, eval.elementLit(.e8m0), dev),
                .fp8_block128_f32 => eval.fp8SwizzledScales2D(m, hidden, eval.elementLit(.f32), dev),
                .fp8_rowwise => eval.buffer(&.{ m, eval.constant(1) }, eval.elementLit(.f32), dev, .trailing_singleton_or_1d),
            };
            const z_out = if (has_z)
                eval.buffer(&.{ m, w1_rows }, eval.elementLit(.bf16), dev, .contiguous)
            else
                null;

            return .{
                .h_out = h_out,
                .h_scale_out = h_scale_out,
                .z_out = z_out,
                .workspace = try eval.deviceWorkspace(Workspace, .{
                    .format = args.format,
                    .activation = args.activation,
                    .has_z = has_z,
                    .fast_accum = args.fast_accum,
                    .m = m,
                    .half = half,
                    .hidden = hidden,
                    .k = k,
                }, dev),
            };
        }

        pub fn workCounts(p: Params) bind.WorkCounts {
            const m = bind.leadingAxisProductDL(p.a.dl);
            const k = bind.lastAxisDL(p.a.dl);
            const half = bind.leadingAxisProductDL(p.w1.dl) / (if (views) @as(u32, 1) else 2);
            const read_bytes = p.a.dl.nbytes() + p.w1.dl.nbytes() +
                p.a_scale.dl.nbytes() + p.w1_scale.dl.nbytes() + (if (views) p.w_up.dl.nbytes() + p.up_scale.dl.nbytes() else 0);
            const write_bytes = p.h_out.dl.nbytes() + p.h_scale_out.dl.nbytes() +
                bind.optionalMutBytesDL(p.z_out);
            return .{
                .flop_count = 2 * m * (2 * half) * k,
                .read_bytes = read_bytes,
                .write_bytes = write_bytes,
                .compute_unit = if (p.format == .mxfp8) .mxfp8_tensor_core else .fp8_tensor_core,
            };
        }

        pub fn isSplitK(dev: bind.DeviceInfo, p: Params, max_workspace_bytes: u64) bool {
            const m = prodLeadingDims(p.a.dl);
            const k = lastDim(p.a.dl);
            const half = prodLeadingDims(p.w1.dl) / (if (views) @as(u32, 1) else 2);
            if (m == 0 or half == 0 or k == 0 or p.hidden <= 0) return false;
            const hidden: u32 = @intCast(p.hidden);
            const plan = sel.selectGemmGluQuantizeEx(dev, p.format, p.activation, m, half, hidden, k, p.z_out != null, p.fast_accum, views, max_workspace_bytes) catch return false;
            if (plan.sm89_plan) |sp| return sp.data_parallel_tiles < sp.tiles_m * sp.tiles_n;
            return if (plan.mm_plan) |mp| gemmFp8PlanIsSplitK(mp) else false;
        }

        pub fn launch(p: Params, stream: bind.CUstream) !void {
            if (!p.a.dl.isCuda() or !p.w1.dl.isCuda() or !p.h_out.dl.isCuda()) return error.ExpectedCudaTensor;
            const dev = try device.getInfo(p.a.dl.device.device_id);
            const k = bind.lastAxisDL(p.a.dl);
            try validateGluScale(p.a_scale, p.format, p.a.dl.dim(0), k, true);
            try validateGluScale(p.w1_scale, p.format, p.w1.dl.dim(0), k, false);
            if (views) {
                const layouts = try bind.resolveHostOutputLayouts(@This(), dev, try bind.layoutArgsFromParams(@This(), p));
                try layouts.h_out.validateDL(p.h_out.dl);
                try layouts.h_scale_out.validateDL(p.h_scale_out.dl);
                if (p.z_out != null or !p.gate_first) return error.UnsupportedOptions;
                inline for (.{ p.a, p.w1, p.w_up }) |t| {
                    if (t.dl.numel() != 0) {
                        if (t.dl.stride(1) != 1 or (t.dl.dim(0) > 1 and t.dl.stride(0) < k) or (t.dl.dim(0) > 1 and t.dl.stride(0) % 16 != 0) or t.dl.addr() % 16 != 0) return error.InvalidStride;
                        _ = try types.toU32(t.dl.stride(0));
                    }
                }
                if (p.w1.dl.dim(0) > 1 and p.w1.dl.stride(0) != p.w_up.dl.stride(0)) return error.InvalidStride;
                if (p.w1_scale.dl.numel() != p.up_scale.dl.numel()) return error.InvalidScaleShape;
                try validateGluScale(p.up_scale, p.format, p.w_up.dl.dim(0), k, false);
            }
            try launchGemmGluQuantize(views, p, stream);
        }
    };
}

fn validateGluScale(s: bind.Tensor, format: sel.Recipe, rows: u64, k: u64, input: bool) !void {
    const dl = s.dl;
    if (!dl.isCuda()) return error.ExpectedCudaTensor;
    if (format == .mxfp8 or format == .fp8_block128_e8m0) {
        if (!dl.isE8m0()) return error.InvalidScaleDtype;
    } else if (!dl.isF32()) {
        return error.InvalidScaleDtype;
    }
    if (rows == 0 or k == 0) return;
    if (format == .fp8_rowwise) {
        if (!dl.isContiguous()) return error.InvalidStride;
        if (dl.numel() == 1) return;
        if ((dl.ndim != 1 and dl.ndim != 2) or dl.dim(0) != rows or dl.numel() != rows) return error.InvalidScaleShape;
    } else if (format == .mxfp8) {
        if (!dl.isContiguous()) return error.InvalidStride;
        const cols = types.ceilDiv(k, 128);
        if (!isScale4DAtom(s) or dl.dim(0) != types.ceilDiv(rows, 128) or dl.dim(1) != cols) return error.InvalidScaleShape;
    } else if (input) {
        if (isScale4DAtom(s)) {
            if (!dl.isContiguous()) return error.InvalidStride;
            if (dl.dim(0) != types.ceilDiv(rows, 128) or dl.dim(1) != types.ceilDiv(k, 512)) return error.InvalidScaleShape;
        } else if (dl.ndim != 2 or dl.dim(0) != rows or dl.dim(1) != types.ceilDiv(k, 128)) {
            return error.InvalidScaleShape;
        }
    } else {
        if (!dl.isContiguous()) return error.InvalidStride;
        const k_swz = 4 * types.ceilDiv(k, 512);
        const k_lin = types.ceilDiv(k, 128);
        if (dl.ndim != 2 or dl.dim(0) != types.ceilDiv(rows, 128) or (dl.dim(1) != k_swz and dl.dim(1) != k_lin)) {
            return error.InvalidScaleShape;
        }
    }
}

pub const gemm_mxfp8_qk_rms_norm_rope = struct {
    pub const Params = GemmMxfp8QkRmsNormRopeParams;
    pub const layout_branches = .{
        .z_out = bind.LayoutBranch.presence,
    };

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.attn_dim == 0 or w.k == 0) return 0;
            if (w.head_dim <= 0 or w.head_dim > std.math.maxInt(u32)) return error.UnsupportedHeadDim;
            const res = dev.resources() orelse return error.UnsupportedOnArch;
            if (!res.has_fp8) return error.UnsupportedOnArch;
            return workspaceBytes(sel.selectGemmMxfp8QkRmsNormRope(
                dev,
                try types.toU32(w.m),
                try types.toU32(w.attn_dim),
                try types.toU32(w.k),
                @intCast(w.head_dim),
                w.has_z,
                w.fast_accum,
                std.math.maxInt(u64),
            ));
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

    pub fn outputLayouts(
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
        const plan = sel.selectGemmMxfp8QkRmsNormRope(dev, m, attn_dim, k, head_dim, p.z_out != null, p.fast_accum, max_workspace_bytes) catch return false;
        if (plan.sm89_plan) |sp| return sp.data_parallel_tiles < sp.tiles_m * sp.tiles_n;
        return if (plan.mm_plan) |mp| gemmFp8PlanIsSplitK(mp) else false;
    }

    pub const launch = launchGemmMxfp8QkRmsNormRope;
};

fn optAddr(t: ?bind.Tensor) u64 {
    return if (t) |x| x.dl.addr() else 0;
}

fn optMutAddr(t: ?bind.MutTensor) u64 {
    return if (t) |x| x.dl.addr() else 0;
}

fn requireWorkspaceSlice(ws: workspace.Slice, required: u64) !u64 {
    if (required == 0) return 0;
    if (ws.bytes < required or ws.ptr == 0) {
        return if (ws.bytes == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
    }
    return ws.ptr;
}

fn prodLeadingDims(dl: *const bind.DLTensor) u32 {
    if (dl.ndim < 2) return 1;
    var rows: u64 = 1;
    const lead: usize = @intCast(dl.ndim - 1);
    for (0..lead) |i| rows *= dl.dim(i);
    return @intCast(rows);
}

fn lastDim(dl: *const bind.DLTensor) u32 {
    if (dl.ndim == 0) return 0;
    return @intCast(dl.dim(@intCast(dl.ndim - 1)));
}

fn rowStrideElems(dl: *const bind.DLTensor) u32 {
    if (dl.ndim < 2) return 0;
    return @intCast(dl.stride(@intCast(dl.ndim - 2)));
}

fn isScale4DAtom(t: bind.Tensor) bool {
    return t.dl.ndim == 4 and t.dl.dim(2) == 32 and t.dl.dim(3) == 16;
}

fn scaleRowsCols(t: bind.Tensor, k: u32, is_block: bool, is_atom_a: bool) struct { rows: u32, blocks: u32 } {
    if (t.dl.numel() == 1) return .{ .rows = 0, .blocks = 0 };
    if (is_atom_a) return .{ .rows = 16, .blocks = types.ceilDiv(k, 512) };
    if (t.dl.ndim == 4) {
        return .{ .rows = @intCast(t.dl.dim(0)), .blocks = @intCast(t.dl.dim(1) * 4) };
    }
    if (t.dl.ndim == 2) {
        if (is_block) {
            return .{ .rows = @intCast(t.dl.stride(0)), .blocks = @intCast(t.dl.stride(1)) };
        }
        return .{ .rows = @intCast(t.dl.stride(0)), .blocks = 0 };
    }
    return .{ .rows = 1, .blocks = 0 };
}

fn offset(addr: u64, bytes: u64) u64 {
    return if (addr == 0) 0 else addr + bytes;
}

fn residualStride(residual: ?bind.Tensor) u32 {
    return if (residual) |r| rowStrideElems(r.dl) else 0;
}

pub fn launchGemmBf16(p: GemmBf16Params, stream: bind.CUstream) !void {
    if (!p.a.dl.isCuda() or !p.b.dl.isCuda() or !p.out.dl.isCuda()) return error.ExpectedCudaTensor;
    const dev = try device.getInfo(p.a.dl.device.device_id);
    const m = prodLeadingDims(p.a.dl);
    const k = lastDim(p.a.dl);
    const n = lastDim(p.out.dl);
    if (m == 0 or n == 0 or k == 0) return;

    const kind: sel.GemmKind = if (p.b_up != null) .gated else if (p.out.dl.isF32()) .store_f32 else .store_bf16;
    const ws_slice = try workspace.resolve(dev.device_id, stream, p.workspace);
    const plan = sel.selectGemmSm80(dev, kind, p.activation, m, n, k, ws_slice.bytes);
    const tiles = plan.tiles_m * plan.tiles_n;
    const ws = try requireWorkspaceSlice(ws_slice, plan.total_workspace_bytes);
    const counters = offset(ws, plan.counters_offset);
    if (ws != 0) {
        try driver.memsetD32Async(counters, 0, if (plan.splits > 1) tiles else tiles - plan.dp_tiles, stream);
    }

    const a = p.a.dl.addr();
    const b = p.b.dl.addr();
    const out = p.out.dl.addr();
    const bias = optAddr(p.bias);
    const res = optAddr(p.residual);
    const a_stride = rowStrideElems(p.a.dl);
    const b_stride = rowStrideElems(p.b.dl);
    const out_stride = rowStrideElems(p.out.dl);
    const res_stride = residualStride(p.residual);
    switch (plan.kernel) {
        .bf16 => |kern| {
            const width = n - plan.tail_n;
            try registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .a = a,
                .b = b,
                .out = out,
                .bias = bias,
                .residual = res,
                .partials = ws,
                .counters = counters,
                .a_stride = a_stride,
                .b_stride = b_stride,
                .out_stride = out_stride,
                .res_stride = res_stride,
                .m = m,
                .n = width,
                .k = k,
                .panel = plan.panel,
                .by_columns = plan.by_columns,
                .splits = plan.splits,
                .dp_tiles = plan.dp_tiles,
            });
            const tail_kern = plan.tail_kernel orelse return;
            const bytes = @as(u64, width) * 2;
            try registry.launch(dev.device_id, tail_kern, plan.tail_launch, stream, .{
                .a = a,
                .b = b + bytes * b_stride,
                .out = out + bytes,
                .bias = offset(bias, bytes),
                .residual = offset(res, bytes),
                .partials = 0,
                .counters = 0,
                .a_stride = a_stride,
                .b_stride = b_stride,
                .out_stride = out_stride,
                .res_stride = res_stride,
                .m = m,
                .n = plan.tail_n,
                .k = k,
                .panel = plan.tail_panel,
                .by_columns = plan.tail_by_columns,
                .splits = 1,
                .dp_tiles = plan.tail_tiles_m * plan.tail_tiles_n,
            });
        },
        .f32 => |kern| try registry.launch(dev.device_id, kern, plan.launch, stream, .{
            .a = a,
            .b = b,
            .out = out,
            .bias = bias,
            .partials = ws,
            .counters = counters,
            .a_stride = a_stride,
            .b_stride = b_stride,
            .out_stride = out_stride,
            .m = m,
            .n = n,
            .k = k,
            .panel = plan.panel,
            .by_columns = plan.by_columns,
            .splits = plan.splits,
            .dp_tiles = plan.dp_tiles,
        }),
        .gated => |kern| try registry.launch(dev.device_id, kern, plan.launch, stream, .{
            .a = a,
            .b = b,
            .b_up = p.b_up.?.dl.addr(),
            .out = out,
            .bias = bias,
            .bias_up = optAddr(p.bias_up),
            .residual = res,
            .partials = ws,
            .counters = counters,
            .a_stride = a_stride,
            .b_stride = b_stride,
            .out_stride = out_stride,
            .res_stride = res_stride,
            .m = m,
            .n = n,
            .k = k,
            .panel = plan.panel,
            .by_columns = plan.by_columns,
            .splits = plan.splits,
            .dp_tiles = plan.dp_tiles,
        }),
    }
}

const Sm89Workspace = struct {
    partials: u64 = 0,
    counters: u64 = 0,

    fn prepare(plan: sel.GemmFp8Sm89Plan, addr: u64, stream: bind.CUstream) !Sm89Workspace {
        const count = plan.tiles_m * plan.tiles_n - plan.data_parallel_tiles;
        if (count == 0) return .{};
        const counters = addr + plan.counters_offset;
        try driver.memsetD32Async(counters, 0, count, stream);
        return .{ .partials = addr, .counters = counters };
    }
};

const Product = struct {
    a: bind.Tensor,
    b: bind.Tensor,
    a_scale: bind.Tensor,
    b_scale: bind.Tensor,
    out: bind.MutTensor,
    bias: ?bind.Tensor = null,
    residual: ?bind.Tensor = null,
    low: ?bind.Tensor = null,
    up: ?bind.Tensor = null,
};

fn launchSm89(dev_id: i32, plan: sel.GemmFp8Sm89Plan, p: Product, epilogue: ?GemmFp8Params, ws_ptr: u64, stream: bind.CUstream) !void {
    const m = prodLeadingDims(p.a.dl);
    const k = lastDim(p.a.dl);
    const n = lastDim(p.out.dl);
    const ws = try Sm89Workspace.prepare(plan, ws_ptr, stream);
    if ((plan.scaling == .rowwise or plan.scaling == .tensorwise) and (!p.a_scale.dl.isF32() or !p.b_scale.dl.isF32())) {
        return error.InvalidScaleDtype;
    }
    const block = plan.scaling == .block128;
    const atom = block and isScale4DAtom(p.a_scale);
    const sa = scaleRowsCols(p.a_scale, k, block, atom);
    const sb = scaleRowsCols(p.b_scale, k, block, false);
    var flags: u32 = 0;
    if (p.a_scale.dl.isE8m0()) flags |= 1;
    if (p.b_scale.dl.isE8m0()) flags |= 2;
    if (atom) flags |= 16;
    if (plan.scaling == .mxfp8 and p.residual != null and p.residual.?.dl.isF32()) flags |= 8;

    const a = p.a.dl.addr();
    const b = p.b.dl.addr();
    const scale_a = p.a_scale.dl.addr();
    const scale_b = p.b_scale.dl.addr();
    const out = p.out.dl.addr();
    const bias = optAddr(p.bias);
    const res = optAddr(p.residual);
    const a_stride = rowStrideElems(p.a.dl);
    const b_stride = rowStrideElems(p.b.dl);
    const out_stride = rowStrideElems(p.out.dl);
    const res_stride = residualStride(p.residual);
    const low_rank = p.low != null and p.up != null;
    if (low_rank) {
        return registry.launch(dev_id, plan.low_rank_kernel.?, plan.launch, stream, .{
            .a = a,
            .b = b,
            .scale_a = scale_a,
            .scale_b = scale_b,
            .out = out,
            .bias = bias,
            .residual = res,
            .low = optAddr(p.low),
            .up = optAddr(p.up),
            .workspace = ws.partials,
            .counters = ws.counters,
            .a_stride = a_stride,
            .b_stride = b_stride,
            .sa_rows = sa.rows,
            .sa_blocks = sa.blocks,
            .sb_rows = sb.rows,
            .sb_blocks = sb.blocks,
            .flags = flags,
            .out_stride = out_stride,
            .res_stride = res_stride,
            .m = m,
            .n = n,
            .k = k,
            .rank = lastDim(p.low.?.dl),
            .panel = plan.panel,
            .along_m = plan.along_m,
            .dp_tiles = plan.data_parallel_tiles,
        });
    }
    switch (plan.kernel) {
        .gated => |kern| {
            const e = epilogue.?;
            const up_scale = e.up_scale orelse return error.MissingScaleUp;
            if ((plan.scaling == .rowwise or plan.scaling == .tensorwise) and !up_scale.dl.isF32()) {
                return error.InvalidScaleDtype;
            }
            const su = scaleRowsCols(up_scale, k, block, false);
            if (up_scale.dl.isE8m0()) flags |= 4;
            return registry.launch(dev_id, kern, plan.launch, stream, .{
                .a = a,
                .gate = b,
                .up = e.b_up.?.dl.addr(),
                .scale_a = scale_a,
                .scale_gate = scale_b,
                .scale_up = up_scale.dl.addr(),
                .out = out,
                .bias_gate = bias,
                .bias_up = optAddr(e.bias_up),
                .residual = res,
                .workspace = ws.partials,
                .counters = ws.counters,
                .a_stride = a_stride,
                .b_stride = b_stride,
                .sa_rows = sa.rows,
                .sa_blocks = sa.blocks,
                .sg_rows = sb.rows,
                .sg_blocks = sb.blocks,
                .su_rows = su.rows,
                .su_blocks = su.blocks,
                .flags = flags,
                .out_stride = out_stride,
                .res_stride = res_stride,
                .m = m,
                .n = n,
                .k = k,
                .panel = plan.panel,
                .along_m = plan.along_m,
                .dp_tiles = plan.data_parallel_tiles,
            });
        },
        .store => |kern| {
            const width = n - plan.tail_n;
            try registry.launch(dev_id, kern, plan.launch, stream, .{
                .a = a,
                .b = b,
                .scale_a = scale_a,
                .scale_b = scale_b,
                .out = out,
                .bias = bias,
                .residual = res,
                .workspace = ws.partials,
                .counters = ws.counters,
                .a_stride = a_stride,
                .b_stride = b_stride,
                .sa_rows = sa.rows,
                .sa_blocks = sa.blocks,
                .sb_rows = sb.rows,
                .sb_blocks = sb.blocks,
                .flags = flags,
                .out_stride = out_stride,
                .res_stride = res_stride,
                .m = m,
                .n = width,
                .k = k,
                .panel = plan.panel,
                .along_m = plan.along_m,
                .dp_tiles = plan.data_parallel_tiles,
            });
            const tail_kern = plan.tail_kernel orelse return;
            const scale_row: u64 = if (block) width / 128 else width;
            const scale_offset = scale_row * sb.rows * p.b_scale.dl.elemBytes();
            const bytes = @as(u64, width) * 2;
            try registry.launch(dev_id, tail_kern, plan.tail_launch, stream, .{
                .a = a,
                .b = b + @as(u64, width) * b_stride,
                .scale_a = scale_a,
                .scale_b = scale_b + scale_offset,
                .out = out + bytes,
                .bias = offset(bias, bytes),
                .residual = offset(res, bytes),
                .workspace = 0,
                .counters = 0,
                .a_stride = a_stride,
                .b_stride = b_stride,
                .sa_rows = sa.rows,
                .sa_blocks = sa.blocks,
                .sb_rows = sb.rows,
                .sb_blocks = sb.blocks,
                .flags = flags,
                .out_stride = out_stride,
                .res_stride = res_stride,
                .m = m,
                .n = plan.tail_n,
                .k = k,
                .panel = plan.tail_panel,
                .along_m = plan.tail_along_m,
                .dp_tiles = plan.tail_tiles_m * plan.tail_tiles_n,
            });
        },
        .glu, .qkv => unreachable,
    }
}

pub fn launchGemmFp8(p: GemmFp8Params, stream: bind.CUstream) !void {
    if (!p.a.dl.isCuda() or !p.b.dl.isCuda() or !p.out.dl.isCuda()) return error.ExpectedCudaTensor;
    const dev = try device.getInfo(p.a.dl.device.device_id);
    const m = prodLeadingDims(p.a.dl);
    const k = lastDim(p.a.dl);
    const n = lastDim(p.out.dl);
    if (m == 0 or n == 0 or k == 0) return;
    const product: Product = .{
        .a = p.a,
        .b = p.b,
        .a_scale = p.a_scale,
        .b_scale = p.b_scale,
        .bias = p.bias,
        .residual = p.residual,
        .out = p.out,
    };
    const ws_slice = try workspace.resolve(dev.device_id, stream, p.workspace);
    const plan = try gemm_fp8.select(dev, p, m, n, prodLeadingDims(p.b.dl), k, ws_slice.bytes);
    const ws = try requireWorkspaceSlice(ws_slice, plan.total_workspace_bytes);
    if (plan.sm89_plan) |sp| return launchSm89(dev.device_id, sp, product, p, ws, stream);
    return launchProduct(dev, plan, product, ws, stream);
}

pub fn launchGemmMxfp8(p: GemmMxfp8Params, stream: bind.CUstream) !void {
    if (!p.a.dl.isCuda() or !p.b.dl.isCuda() or !p.out.dl.isCuda()) return error.ExpectedCudaTensor;
    const dev = try device.getInfo(p.a.dl.device.device_id);
    const m = if (p.transpose_a) lastDim(p.a.dl) else prodLeadingDims(p.a.dl);
    const k = if (p.transpose_a) prodLeadingDims(p.a.dl) else lastDim(p.a.dl);
    const padded_n = if (p.transpose_a) lastDim(p.b.dl) else prodLeadingDims(p.b.dl);
    const n = lastDim(p.out.dl);
    if (m == 0 or n == 0 or k == 0) return;
    if ((p.low == null) != (p.up == null)) return error.MissingLowRank;
    const ws_slice = try workspace.resolve(dev.device_id, stream, p.workspace);
    const plan = try sel.selectGemmFp8(dev, .mxfp8, m, n, padded_n, k, p.bias != null, p.residual != null, p.low != null, p.transpose_a, p.fast_accum, ws_slice.bytes);
    return launchProduct(dev, plan, .{
        .a = p.a,
        .b = p.b,
        .a_scale = p.a_scale,
        .b_scale = p.b_scale,
        .bias = p.bias,
        .residual = p.residual,
        .low = p.low,
        .up = p.up,
        .out = p.out,
    }, try requireWorkspaceSlice(ws_slice, plan.total_workspace_bytes), stream);
}

fn fp8Map(addr: u64, rows: u32, cols: u32, tile_rows: u32) !driver.CUtensorMap {
    return tma.encode2D(tma.DATA_TYPE_UINT8, addr, rows, cols, cols, tile_rows, 128, tma.SWIZZLE_128B);
}

fn scaleMap(scale: bind.Tensor) !driver.CUtensorMap {
    return tma.encodeScaleAtoms(scale.dl.addr(), scale.dl.nbytes() / 512);
}

fn launchProduct(dev: types.DeviceInfo, plan: sel.GemmFp8Plan, p: Product, ws: u64, stream: bind.CUstream) !void {
    if (plan.sm89_plan) |sp| return launchSm89(dev.device_id, sp, p, null, ws, stream);

    const m = if (plan.transpose_a) lastDim(p.a.dl) else prodLeadingDims(p.a.dl);
    const k = if (plan.transpose_a) prodLeadingDims(p.a.dl) else lastDim(p.a.dl);
    const padded_n = if (plan.transpose_a) lastDim(p.b.dl) else prodLeadingDims(p.b.dl);
    const n = lastDim(p.out.dl);
    const k_blocks = types.ceilDiv(k, 128);
    const scale_blocks = 4 * types.ceilDiv(k, 512);
    const out_stride = rowStrideElems(p.out.dl);
    const res_stride = residualStride(p.residual);
    try sel.validateStrides(plan, n, out_stride, res_stride);
    const a = p.a.dl.addr();
    const b = p.b.dl.addr();
    const sa = p.a_scale.dl.addr();
    const sb = p.b_scale.dl.addr();
    const out = p.out.dl.addr();
    const bias = optAddr(p.bias);
    const res = optAddr(p.residual);
    switch (plan.kernel) {
        .sm89_store, .sm89_gated, .sm89_low_rank => unreachable,
        .sm90_decode => |kern| {
            const w_map = try fp8Map(b, padded_n, k, 128);
            const x_map = try fp8Map(a, m, k, plan.token_tile);
            try registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .w_map = w_map,
                .a_map = x_map,
                .y = out,
                .workspace = ws,
                .s_a = sa,
                .s_w = sb,
                .bias = bias,
                .m = m,
                .n = n,
                .tiles = padded_n / 128,
                .k_blocks = k_blocks,
                .scale_blocks = scale_blocks,
            });
        },
        .sm100_decode => |kern| {
            const w_map = try fp8Map(b, padded_n, k, 128);
            const x_map = try fp8Map(a, m, k, plan.token_tile);
            const x_scale = if (plan.recipe == .fp8_rowwise) x_map else try scaleMap(p.a_scale);
            const w_scale = if (plan.recipe == .mxfp8) try scaleMap(p.b_scale) else x_scale;
            const blocks = if (plan.recipe == .fp8_block128_e8m0) scale_blocks / 4 else k_blocks;
            try registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .weight_map = w_map,
                .activation_map = x_map,
                .weight_scale_map = w_scale,
                .activation_scale_map = x_scale,
                .weight_words = sb,
                .row_scales = sa,
                .column_scales = sb,
                .bias = bias,
                .residual = res,
                .y = out,
                .workspace = ws,
                .m = m,
                .n = n,
                .k_blocks = k_blocks,
                .tiles = padded_n / 128,
                .scale_blocks = blocks,
                .y_stride = out_stride,
                .residual_stride = res_stride,
            });
        },
        .sm120_decode => |kern| {
            const w_map = try fp8Map(b, padded_n, k, 128);
            const x_map = try fp8Map(a, m, k, plan.token_tile);
            try registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .map_w = w_map,
                .map_x = x_map,
                .out = out,
                .bias = bias,
                .residual = res,
                .scale_x = sa,
                .scale_w = sb,
                .partials = ws,
                .m = m,
                .n = n,
                .padded_n = padded_n,
                .k = k,
                .ctas = plan.ctas,
            });
        },
        .sm90_store => |kern| {
            const a_map = try fp8Map(a, m, k, plan.tile_m);
            const b_map = try fp8Map(b, padded_n, k, plan.tile_n / 2);
            const tiles_n = types.ceilDiv(padded_n, plan.tile_n);
            return registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .a_map = a_map,
                .b_map = b_map,
                .y = out,
                .s_a = sa,
                .s_b = sb,
                .bias = bias,
                .m = m,
                .width = n,
                .k_blocks = k_blocks,
                .scale_blocks = scale_blocks,
                .tiles_n = tiles_n,
                .panel = plan.panel,
                .by_columns = plan.by_columns,
            });
        },
        .sm90_split => |kern| {
            const a_map = try fp8Map(a, m, k, plan.tile_m);
            const b_map = try fp8Map(b, padded_n, k, plan.tile_n / 2);
            const tiles_n = types.ceilDiv(padded_n, plan.tile_n);
            const counters = ws + plan.counters_offset;
            const pairs_m = types.ceilDiv(m, 2 * plan.tile_m);
            const groups = (pairs_m * tiles_n - plan.whole) * 2 * (plan.tile_m / 64);
            try driver.memsetD32Async(counters, 0, groups, stream);
            return registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .a_map = a_map,
                .b_map = b_map,
                .y = out,
                .s_a = sa,
                .s_b = sb,
                .partials = ws,
                .counters = counters,
                .m = m,
                .width = n,
                .k_blocks = k_blocks,
                .scale_blocks = scale_blocks,
                .tiles_n = tiles_n,
                .whole = plan.whole,
                .splits = plan.splits,
                .panel = plan.panel,
                .by_columns = plan.by_columns,
            });
        },
        .sm100_low_rank => |kern| {
            const a_map = try fp8Map(a, m, k, 128);
            const b_map = try fp8Map(b, padded_n, k, 128);
            const a_scale = try scaleMap(p.a_scale);
            const b_scale = try scaleMap(p.b_scale);
            const y_map = try tma.encode2D(tma.DATA_TYPE_BFLOAT16, out, m, n, @as(u64, out_stride) * 2, 32, 64, tma.SWIZZLE_128B);
            const tm = types.ceilDiv(m, 256);
            const tn = types.ceilDiv(n, 256);
            const rank = lastDim(p.low.?.dl);
            const rank_step = @import("configs").ops.gemm_fp8_sm100.rank_step;
            if (rank == 0 or rank % rank_step != 0 or rank != lastDim(p.up.?.dl)) return error.InvalidShape;
            const stride = @as(u64, rank) * 2;
            const low = try tma.encode2D(tma.DATA_TYPE_BFLOAT16, optAddr(p.low), m, rank, stride, 128, 64, tma.SWIZZLE_128B);
            const up = try tma.encode2D(tma.DATA_TYPE_BFLOAT16, optAddr(p.up), n, rank, stride, 128, 64, tma.SWIZZLE_128B);
            return registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .a_map = a_map,
                .b_map = b_map,
                .a_scale_map = a_scale,
                .b_scale_map = b_scale,
                .y_map = y_map,
                .low_map = low,
                .up_map = up,
                .bias = bias,
                .residual = res,
                .rows = m,
                .width = n,
                .k_blocks = k_blocks,
                .tiles_m = tm,
                .tiles_n = tn,
                .scale_blocks = k_blocks,
                .rank_steps = rank / rank_step,
                .panel = plan.panel,
                .by_columns = plan.by_columns,
            });
        },
        .sm100_store => |kern| {
            const a_map = if (plan.transpose_a) try fp8Map(a, k, m, 128) else try fp8Map(a, m, k, 128);
            const b_map = if (plan.transpose_a) try fp8Map(b, k, n, 128) else try fp8Map(b, padded_n, k, 128);
            const a_scale = if (plan.recipe == .fp8_rowwise) a_map else try scaleMap(p.a_scale);
            const b_scale = if (plan.recipe == .mxfp8) try scaleMap(p.b_scale) else a_scale;
            const y_map = try tma.encode2D(tma.DATA_TYPE_BFLOAT16, out, m, n, @as(u64, out_stride) * 2, 32, 64, tma.SWIZZLE_128B);
            const tm = types.ceilDiv(m, 256);
            const tn = types.ceilDiv(n, 256);
            const blocks = if (plan.recipe == .fp8_block128_e8m0) scale_blocks / 4 else if (plan.transpose_a) types.ceilDiv(m, 128) else k_blocks;
            return registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .a_map = a_map,
                .b_map = b_map,
                .a_scale_map = a_scale,
                .b_scale_map = b_scale,
                .y_map = y_map,
                .weight_scales = sb,
                .row_scales = sa,
                .column_scales = sb,
                .bias = bias,
                .residual = res,
                .rows = m,
                .width = n,
                .k_blocks = k_blocks,
                .tiles_m = tm,
                .tiles_n = tn,
                .scale_blocks = blocks,
                .b_blocks = types.ceilDiv(padded_n, 128),
                .residual_stride = res_stride,
                .panel = plan.panel,
                .by_columns = plan.by_columns,
            });
        },
        .sm120_split => |kern| {
            const a_map = try fp8Map(a, m, k, 128);
            const b_map = try fp8Map(b, padded_n, k, 256);
            try registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .map_a = a_map,
                .map_b = b_map,
                .out = out,
                .bias = bias,
                .residual = res,
                .scale_a = sa,
                .scale_b = sb,
                .m = m,
                .n = n,
                .padded_n = padded_n,
                .k = k,
                .partials = ws,
                .splits = plan.splits,
                .panel = plan.panel,
                .by_columns = plan.by_columns,
            });
        },
        .sm120_low_rank => |kern| {
            const a_map = try fp8Map(a, m, k, 128);
            const b_map = try fp8Map(b, padded_n, k, 256);
            return registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .map_a = a_map,
                .map_b = b_map,
                .out = out,
                .bias = bias,
                .residual = res,
                .scale_a = sa,
                .scale_b = sb,
                .m = m,
                .n = n,
                .padded_n = padded_n,
                .k = k,
                .low = optAddr(p.low),
                .up = optAddr(p.up),
                .rank = lastDim(p.low.?.dl),
                .panel = plan.panel,
                .by_columns = plan.by_columns,
            });
        },
        .sm120_store => |kern| {
            const a_map = try fp8Map(a, m, k, 128);
            const b_map = try fp8Map(b, padded_n, k, 256);
            const split_row = (plan.bands - plan.tail_bands) * 128;
            try registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .map_a = a_map,
                .map_b = b_map,
                .out = out,
                .bias = bias,
                .residual = res,
                .scale_a = sa,
                .scale_b = sb,
                .m = @min(m, split_row),
                .n = n,
                .padded_n = padded_n,
                .k = k,
                .panel = plan.panel,
                .by_columns = plan.by_columns,
            });
            if (plan.tail_kernel) |tail_kern| {
                const rows = m - split_row;
                const bytes = @as(u64, split_row) * n * 2;
                const sa_offset = if (plan.recipe == .fp8_rowwise)
                    @as(u64, split_row) * 4
                else
                    @as(u64, split_row / 128) * (p.a_scale.dl.nbytes() / plan.bands);
                const kl = tail_kern.launch();
                const cfg: types.LaunchConfig = .{
                    .grid = .{ plan.tail_bands * types.ceilDiv(n, 128), 1, 1 },
                    .block = .{ kl.threads, 1, 1 },
                    .shared_bytes = kl.shared_bytes,
                    .pdl = plan.launch.pdl,
                };
                const tail_a = try fp8Map(a + @as(u64, split_row) * k, rows, k, 128);
                const tail_b = try fp8Map(b, padded_n, k, 128);
                try registry.launch(dev.device_id, tail_kern, cfg, stream, .{
                    .map_a = tail_a,
                    .map_b = tail_b,
                    .out = out + bytes,
                    .bias = bias,
                    .residual = offset(res, bytes),
                    .scale_a = sa + sa_offset,
                    .scale_b = sb,
                    .m = rows,
                    .n = n,
                    .padded_n = padded_n,
                    .k = k,
                    .panel = plan.tail_panel,
                    .by_columns = plan.tail_by_columns,
                });
            }
        },
    }

    if (plan.reduce_kernel) |reduce_kern| {
        const start: u64 = if (plan.path == .sm120_split) (plan.bands - 1) * 128 else 0;
        const rows = m - @as(u32, @intCast(start));
        const bytes = start * n * 2;
        const row_scales = if (plan.recipe == .fp8_rowwise) sa + start * 4 else sa;
        try registry.launch(dev.device_id, reduce_kern, .{
            .grid = .{ padded_n / 128, types.ceilDiv(rows, 4), 1 },
            .block = .{ 128, 1, 1 },
            .pdl = plan.launch.pdl,
        }, stream, .{
            .partials = ws,
            .y = out + bytes,
            .bias = bias,
            .residual = offset(res, bytes),
            .scale_a = row_scales,
            .scale_w = sb,
            .m = rows,
            .n = n,
            .padded_n = padded_n,
            .k = k,
            .ctas = plan.ctas,
            .token_tile = plan.token_tile,
        });
    }
}

/// Both composed operations materialize their full-width BF16 projection
/// in the caller's saved output or in a prefix of the workspace.
fn project(dev: types.DeviceInfo, plan: sel.ProjectionPlan, p: anytype, b: bind.Tensor, b_scale: bind.Tensor, shape: *[2]i64, ws: u64, stream: bind.CUstream) !bind.DLTensor {
    const z: bind.DLTensor = .{
        .data = @ptrFromInt(if (p.z_out) |saved| saved.dl.addr() else ws),
        .device = p.a.dl.device,
        .ndim = 2,
        .dtype = .{ .code = bind.kDLBfloat, .bits = 16, .lanes = 1 },
        .shape = shape,
        .strides = null,
        .byte_offset = 0,
    };
    try launchProduct(dev, plan.mm_plan.?, .{
        .a = p.a,
        .b = b,
        .a_scale = p.a_scale,
        .b_scale = b_scale,
        .out = .{ .dl = &z },
    }, ws + plan.scratchOffset(), stream);
    return z;
}

fn launchGemmGluQuantize(comptime views: bool, p: anytype, stream: bind.CUstream) !void {
    if (!p.a.dl.isCuda() or !p.w1.dl.isCuda() or !p.h_out.dl.isCuda()) return error.ExpectedCudaTensor;
    const dev = try device.getInfo(p.a.dl.device.device_id);
    const m = try types.toU32(bind.leadingAxisProductDL(p.a.dl));
    const k = try types.toU32(bind.lastAxisDL(p.a.dl));
    const half = try types.toU32(bind.leadingAxisProductDL(p.w1.dl) / (if (views) @as(u32, 1) else 2));
    if (p.hidden <= 0) return error.InvalidHidden;
    const hidden = try types.toU32(@intCast(p.hidden));
    if (m == 0 or half == 0 or k == 0) return;

    const ws_slice = try workspace.resolve(dev.device_id, stream, p.workspace);
    const plan = try sel.selectGemmGluQuantizeEx(dev, p.format, p.activation, m, half, hidden, k, p.z_out != null, p.fast_accum, views, ws_slice.bytes);
    const ws = try requireWorkspaceSlice(ws_slice, plan.total_workspace_bytes);
    if (!plan.fused) {
        if (views) {
            var half_shape = [_]i64{ m, half };
            const z_half_bytes: u64 = @as(u64, m) * half * 2;
            const z_gate: bind.DLTensor = .{
                .data = @ptrFromInt(ws),
                .device = p.a.dl.device,
                .ndim = 2,
                .dtype = .{ .code = bind.kDLBfloat, .bits = 16, .lanes = 1 },
                .shape = &half_shape,
                .strides = null,
                .byte_offset = 0,
            };
            const z_up: bind.DLTensor = .{
                .data = @ptrFromInt(ws + z_half_bytes),
                .device = p.a.dl.device,
                .ndim = 2,
                .dtype = .{ .code = bind.kDLBfloat, .bits = 16, .lanes = 1 },
                .shape = &half_shape,
                .strides = null,
                .byte_offset = 0,
            };
            const scratch = ws + plan.scratchOffset();
            try launchProduct(dev, plan.mm_plan.?, .{
                .a = p.a,
                .b = p.w1,
                .a_scale = p.a_scale,
                .b_scale = p.w1_scale,
                .out = .{ .dl = &z_gate },
            }, scratch, stream);
            try launchProduct(dev, plan.mm_plan.?, .{
                .a = p.a,
                .b = p.w_up,
                .a_scale = p.a_scale,
                .b_scale = p.up_scale,
                .out = .{ .dl = &z_up },
            }, scratch, stream);

            var h_size = [_]i64{@intCast(plan.h_bytes)};
            const h: bind.DLTensor = .{
                .data = @ptrFromInt(ws + plan.z_bytes),
                .device = p.a.dl.device,
                .ndim = 1,
                .dtype = .{ .code = bind.kDLUInt, .bits = 8, .lanes = 1 },
                .shape = &h_size,
                .strides = null,
                .byte_offset = 0,
            };
            return activations.glu_quantize.launchSplitComposed(.{
                .z_gate = .{ .dl = &z_gate },
                .z_up = .{ .dl = &z_up },
                .format = p.format,
                .activation = p.activation,
                .clamp_limit = p.clamp_limit,
                .hidden = p.hidden,
                .h_out = p.h_out,
                .h_scale_out = p.h_scale_out,
                .workspace = if (plan.h_bytes > 0) .{ .dl = &h } else null,
            }, stream);
        }

        var shape = [_]i64{ m, 2 * half };
        const z = try project(dev, plan, p, p.w1, p.w1_scale, &shape, ws, stream);
        var h_size = [_]i64{@intCast(plan.h_bytes)};
        const h: bind.DLTensor = .{
            .data = @ptrFromInt(ws + plan.z_bytes),
            .device = z.device,
            .ndim = 1,
            .dtype = .{ .code = bind.kDLUInt, .bits = 8, .lanes = 1 },
            .shape = &h_size,
            .strides = null,
            .byte_offset = 0,
        };
        return activations.glu_quantize.launchComposed(.{
            .z = .{ .dl = &z },
            .format = p.format,
            .activation = p.activation,
            .gate_first = p.gate_first,
            .clamp_limit = p.clamp_limit,
            .hidden = p.hidden,
            .h_out = p.h_out,
            .h_scale_out = p.h_scale_out,
            .workspace = if (plan.h_bytes > 0) .{ .dl = &h } else null,
        }, stream);
    }

    const codes = if (plan.h_bytes != 0) ws + plan.z_bytes else p.h_out.dl.addr();
    const scales = p.h_scale_out.dl.addr();
    const z = optMutAddr(p.z_out);
    const gate: u32 = @intFromBool(p.gate_first);
    const limit: f32 = @floatCast(p.clamp_limit);
    const a = p.a.dl.addr();
    const b = p.w1.dl.addr();
    const sa = p.a_scale.dl.addr();
    const sb = p.w1_scale.dl.addr();
    switch (plan.kernel) {
        .sm89_glu => |kern| {
            const sp = plan.sm89_plan.?;
            const scratch = try Sm89Workspace.prepare(sp, ws + plan.scratchOffset(), stream);
            const block = sp.scaling == .block128;
            const atom = block and isScale4DAtom(p.a_scale);
            const x = scaleRowsCols(p.a_scale, k, block, atom);
            const w = scaleRowsCols(p.w1_scale, k, block, false);
            const wu_scale = if (views) scaleRowsCols(p.up_scale, k, block, false) else w;
            var flags: u32 = 0;
            if (p.a_scale.dl.isE8m0()) flags |= 1;
            if (views) {
                if (p.w1_scale.dl.isE8m0()) flags |= 2;
                if (p.up_scale.dl.isE8m0()) flags |= 4;
            } else {
                if (p.w1_scale.dl.isE8m0()) flags |= 6;
            }
            if (atom) flags |= 16;

            const b2 = if (views) p.w_up.dl.addr() else b + @as(u64, half) * k;
            const sb2 = if (views) p.up_scale.dl.addr() else sb + p.w1_scale.dl.nbytes() / 2;
            const spans = if (p.format == .mxfp8) hidden / 128 else types.ceilDiv(hidden, 512);
            try registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .a = a,
                .gate = if (p.gate_first) b else b2,
                .up = if (p.gate_first) b2 else b,
                .scale_a = sa,
                .scale_gate = if (p.gate_first) sb else sb2,
                .scale_up = if (p.gate_first) sb2 else sb,
                .z_gate = 0,
                .z_up = 0,
                .codes = codes,
                .h_scales = scales,
                .workspace = scratch.partials,
                .counters = scratch.counters,
                .a_stride = rowStrideElems(p.a.dl),
                .b_stride = rowStrideElems(p.w1.dl),
                .sa_rows = x.rows,
                .sa_blocks = x.blocks,
                .sg_rows = w.rows,
                .sg_blocks = w.blocks,
                .su_rows = wu_scale.rows,
                .su_blocks = wu_scale.blocks,
                .flags = flags,
                .z_stride = 0,
                .code_stride = lastDim(p.h_out.dl),
                .scale_span = spans,
                .m = m,
                .half = half,
                .hidden = hidden,
                .k = k,
                .limit = limit,
                .panel = sp.panel,
                .along_m = sp.along_m,
                .dp_tiles = sp.data_parallel_tiles,
            });
        },
        .sm90_glu => |kern| {
            const gen = dev.smGen() orelse return error.UnsupportedOnArch;
            const a_map = try fp8Map(a, m, k, 128);
            const b_map = try fp8Map(b, 2 * half, k, gen.resources().glu_b_map_rows);
            try registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .a_map = a_map,
                .b_map = b_map,
                .codes = codes,
                .h_scales = scales,
                .z = z,
                .s_a = sa,
                .s_b = sb,
                .m = m,
                .half = half,
                .hidden = hidden,
                .k_blocks = types.ceilDiv(k, 128),
                .scale_blocks = 4 * types.ceilDiv(k, 512),
                .gate_first = gate,
                .limit = limit,
                .panel = plan.panel,
                .by_columns = plan.by_columns,
            });
        },
        .sm100_glu => |kern| {
            const gen = dev.smGen() orelse return error.UnsupportedOnArch;
            const a_map = try fp8Map(a, m, k, 128);
            const b_map = try fp8Map(b, 2 * half, k, gen.resources().glu_b_map_rows);
            const stride = @as(u64, half) * 2;
            const z_map = if (z != 0)
                try tma.encode3D(tma.DATA_TYPE_BFLOAT16, z, m, 2, half, 2 * stride, stride, 32, 1, 64, tma.SWIZZLE_128B)
            else
                a_map;
            try registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .a_map = a_map,
                .b_map = b_map,
                .a_scale_map = try scaleMap(p.a_scale),
                .b_scale_map = try scaleMap(p.w1_scale),
                .z_map = z_map,
                .codes = codes,
                .h_scales = scales,
                .z = z,
                .rows = m,
                .hidden = hidden,
                .k_blocks = types.ceilDiv(k, 128),
                .tiles_m = types.ceilDiv(m, 256),
                .tiles_n = half / 128,
                .b_blocks = half / 128,
                .gate_first = gate,
                .limit = limit,
                .panel = plan.panel,
                .by_columns = plan.by_columns,
            });
        },
        .sm120_glu => |kern| {
            const gen = dev.smGen() orelse return error.UnsupportedOnArch;
            const a_map = try fp8Map(a, m, k, 128);
            const b_map = try fp8Map(b, 2 * half, k, gen.resources().glu_b_map_rows);
            try registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .map_a = a_map,
                .map_b = b_map,
                .codes = codes,
                .h_scales = scales,
                .z = z,
                .scale_a = sa,
                .scale_b = sb,
                .m = m,
                .half = half,
                .hidden = hidden,
                .k = k,
                .gate_first = gate,
                .limit = limit,
                .panel = plan.panel,
                .by_columns = plan.by_columns,
            });
        },
        .composed, .sm89_qkv, .sm100_qkv, .sm120_qkv => unreachable,
    }
    if (plan.h_bytes != 0)
        try quantize.launchQuantizeFp8RowwiseBf16(dev.device_id, codes, p.h_out.dl.addr(), scales, m, hidden, stream);
}

pub fn launchGemmMxfp8QkRmsNormRope(p: GemmMxfp8QkRmsNormRopeParams, stream: bind.CUstream) !void {
    if (!p.a.dl.isCuda() or !p.b.dl.isCuda() or !p.q_out.dl.isCuda() or !p.kv_out.dl.isCuda()) return error.ExpectedCudaTensor;
    const dev = try device.getInfo(p.a.dl.device.device_id);
    const m = try types.toU32(bind.leadingAxisProductDL(p.a.dl));
    const k = try types.toU32(bind.lastAxisDL(p.a.dl));
    const dim = try types.toU32(bind.lastAxisDL(p.q_out.dl));
    if (m == 0 or dim == 0 or k == 0) return;
    if (p.head_dim <= 0) return error.UnsupportedHeadDim;
    const head_dim = try types.toU32(@intCast(p.head_dim));
    if (!p.rope.dl.isContiguous() or !p.qk_scales.dl.isContiguous()) return error.ExpectedContiguous;
    if (dim % head_dim != 0 or p.qk_scales.dl.numel() != dim / head_dim) return error.InvalidScaleCount;
    const width = try @import("../select/norm.zig").ropeWidth(p.rope.dl.numel(), m, head_dim);
    const ws_slice = try workspace.resolve(dev.device_id, stream, p.workspace);
    const plan = try sel.selectGemmMxfp8QkRmsNormRope(dev, m, dim, k, head_dim, p.z_out != null, p.fast_accum, ws_slice.bytes);
    const ws = try requireWorkspaceSlice(ws_slice, plan.total_workspace_bytes);
    if (!plan.fused) {
        var shape = [_]i64{ m, 3 * dim };
        const z = try project(dev, plan, p, p.b, p.b_scale, &shape, ws, stream);
        return norm.qk_rms_norm_rope.launch(.{
            .z = .{ .dl = &z },
            .qk_scales = p.qk_scales,
            .rope = p.rope,
            .eps = p.eps,
            .head_dim = p.head_dim,
            .q_out = p.q_out,
            .kv_out = p.kv_out,
        }, stream);
    }

    const q = p.q_out.dl.addr();
    const kv = p.kv_out.dl.addr();
    const z = optMutAddr(p.z_out);
    const scales = p.qk_scales.dl.addr();
    const rope = p.rope.dl.addr();
    const bf16: u32 = @intFromBool(p.qk_scales.dl.isBf16());
    const eps: f32 = @floatCast(p.eps);
    switch (plan.kernel) {
        .sm89_qkv => |kern| {
            const sp = plan.sm89_plan.?;
            const scratch = try Sm89Workspace.prepare(sp, ws, stream);
            return registry.launch(dev.device_id, kern, plan.launch, stream, .{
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
            const a_map = try fp8Map(p.a.dl.addr(), m, k, 128);
            const b_map = try fp8Map(p.b.dl.addr(), 3 * dim, k, gen.resources().qkv_b_map_rows);
            return registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .a_map = a_map,
                .b_map = b_map,
                .a_scale_map = try scaleMap(p.a_scale),
                .b_scale_map = try scaleMap(p.b_scale),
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
                .panel = plan.panel,
                .by_columns = plan.by_columns,
            });
        },
        .sm120_qkv => |kern| {
            const gen = dev.smGen() orelse return error.UnsupportedOnArch;
            const a_map = try fp8Map(p.a.dl.addr(), m, k, 128);
            const b_map = try fp8Map(p.b.dl.addr(), 3 * dim, k, gen.resources().qkv_b_map_rows);
            return registry.launch(dev.device_id, kern, plan.launch, stream, .{
                .map_a = a_map,
                .map_b = b_map,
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
                .panel = plan.panel,
                .by_columns = plan.by_columns,
            });
        },
        .composed, .sm89_glu, .sm90_glu, .sm100_glu, .sm120_glu => unreachable,
    }
}
