//! Host CUDA Driver launchers for all BF16 and FP8 GEMM, decode, fused-GLU,
//! and fused-QK-RMSNorm-RoPE families across SM80/SM89/SM90/SM100/SM120.
//! Self-contained: looks up composed helper kernels directly via `types.opsKernelId`.

const std = @import("std");
const bind = @import("../abi/bind.zig");
const driver = @import("../cuda/driver.zig");
const device = @import("../cuda/device.zig");
const registry = @import("../cuda/registry.zig");
const tma = @import("../cuda/tma.zig");
const types = @import("../select/types.zig");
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
        .sm90_decode, .sm100_decode, .sm120_decode => plan.has_reduce,
        .sm90_split, .sm120_split => plan.splits > 1,
        .sm90_tiled, .sm100_tiled, .sm120_tiled => false,
    };
}

fn inferSm89ScalingFromDesc(scale_a: bind.HostLayoutEvaluator.TensorDescriptor, scale_b: bind.HostLayoutEvaluator.TensorDescriptor, k: u32) sel.GemmFp8Scaling {
    if (scale_a.numel() == 1 and scale_b.numel() == 1) return .tensorwise;
    if (scale_a.is4DScaleAtom()) {
        if (scale_a.element_type.isE8m0Compatible()) {
            const blocks_per_row: u64 = scale_a.shape[1] * 4;
            if (blocks_per_row == types.ceilDiv(k, 32)) return .mxfp8;
        }
        return .block128;
    }
    if (scale_a.ndim == 2 and scale_a.shape[1] == types.ceilDiv(k, 128) and k >= 128) return .block128;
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
            return sel.gemmWorkspaceBytes(dev, kind, @intCast(w.m), @intCast(w.n), @intCast(w.k));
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

    pub fn isSplitK(dev: bind.DeviceInfo, p: Params) bool {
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
        const plan = sel.selectGemmSm80(dev, kind, m, n, k);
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

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.n == 0 or w.k == 0) return 0;
            if (w.m > std.math.maxInt(u32) or w.n > std.math.maxInt(u32) or
                w.padded_n > std.math.maxInt(u32) or w.k > std.math.maxInt(u32))
            {
                return error.InvalidShape;
            }
            const m_u32: u32 = @intCast(w.m);
            const n_u32: u32 = @intCast(w.n);
            const padded_n_u32: u32 = @intCast(w.padded_n);
            const k_u32: u32 = @intCast(w.k);
            const scaling = inferSm89ScalingFromDesc(w.args.a_scale, w.args.b_scale, k_u32);
            const is_gated = w.args.b_up != null;
            const is_atom_a = w.args.a_scale.is4DScaleAtom();

            if (!is_gated and w.args.activation == .none and (scaling == .rowwise or (scaling == .block128 and is_atom_a))) {
                const recipe: sel.Recipe = if (scaling == .rowwise)
                    .fp8_rowwise
                else if (w.args.a_scale.element_type.isE8m0Compatible())
                    .fp8_block128_e8m0
                else
                    .fp8_block128_f32;
                return sel.gemmFp8WorkspaceBytes(
                    dev,
                    recipe,
                    m_u32,
                    n_u32,
                    padded_n_u32,
                    k_u32,
                    w.args.bias != null,
                    w.args.residual != null,
                    false,
                    false,
                    w.args.fast_accum,
                );
            }
            return sel.gemmFp8Sm89WorkspaceBytes(dev, scaling, is_gated, w.args.fast_accum, m_u32, n_u32, k_u32);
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

    pub fn isSplitK(dev: bind.DeviceInfo, p: Params) bool {
        const m = prodLeadingDims(p.a.dl);
        const k = lastDim(p.a.dl);
        const padded_n = prodLeadingDims(p.b.dl);
        const n = lastDim(p.out.dl);
        if (m == 0 or n == 0 or k == 0) return false;

        const scaling = inferSm89Scaling(p.a_scale, p.b_scale, k);
        const is_gated = p.b_up != null;
        const is_atom_a = isScale4DAtom(p.a_scale);

        if (!is_gated and p.activation == .none and (scaling == .rowwise or (scaling == .block128 and is_atom_a))) {
            const recipe: sel.Recipe = if (scaling == .rowwise)
                .fp8_rowwise
            else if (p.a_scale.dl.isE8m0())
                .fp8_block128_e8m0
            else
                .fp8_block128_f32;
            const plan = sel.selectGemmFp8(
                dev,
                recipe,
                m,
                n,
                padded_n,
                k,
                p.bias != null,
                p.residual != null,
                false,
                false,
                p.fast_accum,
            ) catch return false;
            return gemmFp8PlanIsSplitK(plan);
        }

        const plan = sel.selectGemmFp8Sm89(dev, scaling, if (is_gated) .gated else .store, p.fast_accum, true, m, n, k);
        return plan.data_parallel_tiles < plan.tiles_m * plan.tiles_n;
    }

    pub const launch = launchGemmFp8;
};

pub const gemm_mxfp8 = struct {
    pub const Params = GemmMxfp8Params;
    pub const layout_branches = .{
        .transpose_a = bind.LayoutBranch.bool_values,
        .out = bind.LayoutBranch.last_extent_override,
    };

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.n == 0 or w.k == 0) return 0;
            if (w.m > std.math.maxInt(u32) or w.n > std.math.maxInt(u32) or
                w.padded_n > std.math.maxInt(u32) or w.k > std.math.maxInt(u32))
            {
                return error.InvalidShape;
            }
            return sel.gemmFp8WorkspaceBytes(
                dev,
                .mxfp8,
                @intCast(w.m),
                @intCast(w.n),
                @intCast(w.padded_n),
                @intCast(w.k),
                w.args.bias != null,
                w.args.residual != null,
                w.args.low != null and w.args.up != null,
                false,
                w.args.fast_accum,
            );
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

    pub fn isSplitK(dev: bind.DeviceInfo, p: Params) bool {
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
        ) catch return false;
        return gemmFp8PlanIsSplitK(plan);
    }

    pub const launch = launchGemmMxfp8;
};

pub const gemm_glu_quantize = struct {
    pub const Params = GemmGluQuantizeParams;
    pub const extent_scalar_fields: []const []const u8 = &.{"hidden"};
    pub const layout_branches = .{
        .format = bind.LayoutBranch.enum_values,
        .z_out = bind.LayoutBranch.presence,
    };

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.half == 0 or w.hidden == 0 or w.k == 0) return 0;
            if (w.m > std.math.maxInt(u32) or w.half > std.math.maxInt(u32) or
                w.hidden > std.math.maxInt(u32) or w.k > std.math.maxInt(u32))
            {
                return error.InvalidShape;
            }
            return sel.gemmGluQuantizeWorkspaceBytes(
                dev,
                w.format,
                w.activation,
                @intCast(w.m),
                @intCast(w.half),
                @intCast(w.hidden),
                @intCast(w.k),
                w.has_z,
                w.fast_accum,
            );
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
            const mm_bytes = bind.gemmFp8WorkspaceBoundBytes(eval, w.m, two_half);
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
        const w1_rows = eval.axis(args.w1, 0);
        try eval.requireDivisible(w1_rows, 2, error.InvalidShape);
        try eval.requireExtentEq(k, eval.axis(args.w1, 1));
        const half = eval.divExact(w1_rows, eval.constant(2));
        const hidden = args.hidden;
        try eval.requirePositive(hidden, error.InvalidHidden);
        try eval.requireExtentLe(hidden, half, error.HiddenExceedsPadded);

        const dev = eval.deviceOf(args.a);
        const has_z = args.z_out.presence == .requested;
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
        const half = bind.leadingAxisProductDL(p.w1.dl) / 2;
        const read_bytes = p.a.dl.nbytes() + p.w1.dl.nbytes() +
            p.a_scale.dl.nbytes() + p.w1_scale.dl.nbytes();
        const write_bytes = p.h_out.dl.nbytes() + p.h_scale_out.dl.nbytes() +
            bind.optionalMutBytesDL(p.z_out);
        return .{
            .flop_count = 2 * m * (2 * half) * k,
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = if (p.format == .mxfp8) .mxfp8_tensor_core else .fp8_tensor_core,
        };
    }

    pub fn isSplitK(dev: bind.DeviceInfo, p: Params) bool {
        const m = prodLeadingDims(p.a.dl);
        const k = lastDim(p.a.dl);
        const half = prodLeadingDims(p.w1.dl) / 2;
        if (m == 0 or half == 0 or k == 0 or p.hidden <= 0) return false;
        const hidden: u32 = @intCast(p.hidden);
        const plan = sel.selectGemmGluQuantize(dev, p.format, p.activation, m, half, hidden, k, p.z_out != null, p.fast_accum) catch return false;
        if (plan.sm89_plan) |sp| return sp.data_parallel_tiles < sp.tiles_m * sp.tiles_n;
        return if (plan.mm_plan) |mp| gemmFp8PlanIsSplitK(mp) else false;
    }

    pub const launch = launchGemmGluQuantize;
};

pub const gemm_mxfp8_qk_rms_norm_rope = struct {
    pub const Params = GemmMxfp8QkRmsNormRopeParams;
    pub const layout_branches = .{
        .z_out = bind.LayoutBranch.presence,
    };

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.attn_dim == 0 or w.k == 0) return 0;
            if (w.m > std.math.maxInt(u32) or w.attn_dim > std.math.maxInt(u32) or w.k > std.math.maxInt(u32)) {
                return error.InvalidShape;
            }
            if (w.head_dim <= 0 or w.head_dim > std.math.maxInt(u32)) return error.UnsupportedHeadDim;
            return sel.gemmMxfp8QkRmsNormRopeWorkspaceBytes(
                dev,
                @intCast(w.m),
                @intCast(w.attn_dim),
                @intCast(w.k),
                @intCast(w.head_dim),
                w.has_z,
                w.fast_accum,
            );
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

    pub fn isSplitK(dev: bind.DeviceInfo, p: Params) bool {
        const m = prodLeadingDims(p.a.dl);
        const k = lastDim(p.a.dl);
        const attn_dim = lastDim(p.q_out.dl);
        if (m == 0 or attn_dim == 0 or k == 0 or p.head_dim <= 0) return false;
        const head_dim: u32 = @intCast(p.head_dim);
        const plan = sel.selectGemmMxfp8QkRmsNormRope(dev, m, attn_dim, k, head_dim, p.z_out != null, p.fast_accum) catch return false;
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

fn requireWorkspace(ws: ?bind.MutTensor, required: u64) !u64 {
    if (required == 0) return 0;
    const w = ws orelse return error.WorkspaceTooSmall;
    if (w.dl.nbytes() < required) return error.WorkspaceTooSmall;
    return w.dl.addr();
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

fn inferSm89Scaling(scale_a: bind.Tensor, scale_b: bind.Tensor, k: u32) sel.GemmFp8Scaling {
    if (scale_a.dl.numel() == 1 and scale_b.dl.numel() == 1) return .tensorwise;
    if (isScale4DAtom(scale_a)) {
        if (scale_a.dl.isE8m0()) {
            const blocks_per_row: u32 = @intCast(scale_a.dl.dim(1) * 4);
            if (blocks_per_row == types.ceilDiv(k, 32)) return .mxfp8;
        }
        return .block128;
    }
    if (scale_a.dl.ndim == 2 and scale_a.dl.dim(1) == types.ceilDiv(k, 128) and k >= 128) return .block128;
    return .rowwise;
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

fn launchDecodeReduce(
    device_id: i32,
    dev: types.DeviceInfo,
    kernel_id: u16,
    partials_addr: u64,
    y_addr: u64,
    bias_addr: u64,
    residual_addr: u64,
    scale_a_addr: u64,
    scale_w_addr: u64,
    m: u32,
    n: u32,
    padded_n: u32,
    k: u32,
    ctas: u32,
    token_tile: u32,
    stream: bind.CUstream,
) !void {
    const func = try registry.getOpsFunction(device_id, kernel_id);
    var p_partials = partials_addr;
    var p_y = y_addr;
    var p_bias = bias_addr;
    var p_res = residual_addr;
    var p_sa = scale_a_addr;
    var p_sw = scale_w_addr;
    var p_m = m;
    var p_n = n;
    var p_pn = padded_n;
    var p_k = k;
    var p_ctas = ctas;
    var p_tt = token_tile;
    var args = [_]?*anyopaque{
        &p_partials,
        &p_y,
        &p_bias,
        &p_res,
        &p_sa,
        &p_sw,
        &p_m,
        &p_n,
        &p_pn,
        &p_k,
        &p_ctas,
        &p_tt,
    };
    const cfg: types.LaunchConfig = .{
        .grid = .{ padded_n / 128, types.ceilDiv(m, 4), 1 },
        .block = .{ 128, 1, 1 },
        .pdl = (dev.sm_arch >= 90),
    };
    try driver.launch(func, cfg, &args, stream);
}

pub fn launchGemmBf16(p: GemmBf16Params, stream: bind.CUstream) !void {
    if (!p.a.dl.isCuda() or !p.b.dl.isCuda() or !p.out.dl.isCuda()) return error.ExpectedCudaTensor;
    const dev_id = p.a.dl.device.device_id;
    const dev = try device.getInfo(dev_id);

    const m = prodLeadingDims(p.a.dl);
    const k = lastDim(p.a.dl);
    const n = lastDim(p.out.dl);
    if (m == 0 or n == 0 or k == 0) return;

    const kind: sel.GemmKind = if (p.b_up != null)
        .gated
    else if (p.out.dl.isF32())
        .store_f32
    else
        .store_bf16;

    const plan = sel.selectGemmSm80(dev, kind, m, n, k);
    const total_tiles = plan.tiles_m * plan.tiles_n;
    const is_sk = plan.splits == 1 and plan.dp_tiles < total_tiles;
    const uses_ws = plan.splits > 1 or is_sk;
    const ws_addr = try requireWorkspace(p.workspace, plan.total_workspace_bytes);
    const partials_addr: u64 = if (uses_ws) ws_addr else 0;
    const counters_addr: u64 = if (uses_ws) ws_addr + plan.counters_offset else 0;

    if (uses_ws) {
        const num_counters: usize = if (is_sk)
            @as(usize, total_tiles - plan.dp_tiles)
        else
            @as(usize, total_tiles);
        try driver.memsetD32Async(counters_addr, 0, num_counters, stream);
    }

    const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
    var p_a = p.a.dl.addr();
    var p_b = p.b.dl.addr();
    var p_out = p.out.dl.addr();
    var p_bias = optAddr(p.bias);
    var p_res = optAddr(p.residual);
    var p_partials = partials_addr;
    var p_counters = counters_addr;
    var p_as = rowStrideElems(p.a.dl);
    var p_bs = rowStrideElems(p.b.dl);
    var p_os = rowStrideElems(p.out.dl);
    var p_rs: u32 = if (p.residual) |r| rowStrideElems(r.dl) else 0;
    const body_n: u32 = n - plan.tail_n;
    var p_m = m;
    var p_n = body_n;
    var p_k = k;
    var p_panel = plan.panel;
    var p_by_col = plan.by_columns;
    var p_splits = plan.splits;
    var p_dp_tiles = plan.dp_tiles;
    var p_act: u32 = @intCast(@backingInt(p.activation));

    switch (kind) {
        .store_bf16 => {
            var args = [_]?*anyopaque{
                &p_a,     &p_b,      &p_out,    &p_bias,     &p_res, &p_partials, &p_counters,
                &p_as,    &p_bs,     &p_os,     &p_rs,       &p_m,   &p_n,        &p_k,
                &p_panel, &p_by_col, &p_splits, &p_dp_tiles, &p_act,
            };
            try driver.launch(func, plan.launch, &args, stream);
            if (plan.tail_n > 0) {
                const tail_func = try registry.getOpsFunction(dev_id, plan.tail_kernel_id);
                var t_b = p_b + @as(u64, body_n) * p_bs * 2;
                var t_out = p_out + @as(u64, body_n) * 2;
                var t_bias: u64 = if (p_bias != 0) p_bias + @as(u64, body_n) * 2 else 0;
                var t_res: u64 = if (p_res != 0) p_res + @as(u64, body_n) * 2 else 0;
                var t_partials: u64 = 0;
                var t_counters: u64 = 0;
                var t_n = plan.tail_n;
                var t_panel = plan.tail_panel;
                var t_by_col = plan.tail_by_columns;
                var t_splits: u32 = 1;
                var t_dp_tiles = plan.tail_tiles_m * plan.tail_tiles_n;
                var t_args = [_]?*anyopaque{
                    &p_a,     &t_b,      &t_out,    &t_bias,     &t_res, &t_partials, &t_counters,
                    &p_as,    &p_bs,     &p_os,     &p_rs,       &p_m,   &t_n,        &p_k,
                    &t_panel, &t_by_col, &t_splits, &t_dp_tiles, &p_act,
                };
                try driver.launch(tail_func, plan.tail_launch, &t_args, stream);
            }
        },
        .store_f32 => {
            var args = [_]?*anyopaque{
                &p_a,     &p_b,      &p_out,    &p_bias,     &p_partials, &p_counters,
                &p_as,    &p_bs,     &p_os,     &p_m,        &p_n,        &p_k,
                &p_panel, &p_by_col, &p_splits, &p_dp_tiles,
            };
            try driver.launch(func, plan.launch, &args, stream);
        },
        .gated => {
            var p_up = p.b_up.?.dl.addr();
            var p_bup = optAddr(p.bias_up);
            var args = [_]?*anyopaque{
                &p_a,        &p_b,        &p_up,    &p_out,    &p_bias,   &p_bup,      &p_res,
                &p_partials, &p_counters, &p_as,    &p_bs,     &p_os,     &p_rs,       &p_m,
                &p_n,        &p_k,        &p_panel, &p_by_col, &p_splits, &p_dp_tiles, &p_act,
            };
            try driver.launch(func, plan.launch, &args, stream);
        },
    }
}

fn launchGemmFp8Sm89Store(
    dev_id: i32,
    plan: sel.GemmFp8Sm89Plan,
    a: bind.Tensor,
    b: bind.Tensor,
    scale_a: bind.Tensor,
    scale_b: bind.Tensor,
    bias: ?bind.Tensor,
    residual: ?bind.Tensor,
    low: ?bind.Tensor,
    up: ?bind.Tensor,
    activation: u32,
    out: bind.MutTensor,
    ws_addr: u64,
    stream: bind.CUstream,
) !void {
    const m = prodLeadingDims(a.dl);
    const k = lastDim(a.dl);
    const n = lastDim(out.dl);
    const tiles = plan.tiles_m * plan.tiles_n;
    const use_sk = plan.data_parallel_tiles < tiles;
    const partials_addr: u64 = if (use_sk) ws_addr else 0;
    const counters_addr: u64 = if (use_sk) ws_addr + plan.counters_offset else 0;

    if (use_sk) {
        try driver.memsetD32Async(counters_addr, 0, tiles - plan.data_parallel_tiles, stream);
    }

    const is_block = (plan.scaling == .block128);
    const is_atom_a = (is_block and isScale4DAtom(scale_a));
    const sa_rc = scaleRowsCols(scale_a, k, is_block, is_atom_a);
    const sb_rc = scaleRowsCols(scale_b, k, is_block, false);

    var e8m0: u32 = 0;
    if (scale_a.dl.isE8m0()) e8m0 |= 1;
    if (scale_b.dl.isE8m0()) e8m0 |= 2;
    if (residual) |r| {
        if (plan.scaling == .mxfp8 and r.dl.isF32()) e8m0 |= 8;
    }
    if (is_atom_a) e8m0 |= 16;

    const use_lr = (low != null and up != null and plan.scaling == .mxfp8);
    const kid = if (use_lr) plan.low_rank_kernel_id else plan.kernel_id;
    const func = try registry.getOpsFunction(dev_id, kid);

    var p_a = a.dl.addr();
    var p_b = b.dl.addr();
    var p_sa = scale_a.dl.addr();
    var p_sb = scale_b.dl.addr();
    var p_out = out.dl.addr();
    var p_bias = optAddr(bias);
    var p_res = optAddr(residual);
    var p_ws = partials_addr;
    var p_cnt = counters_addr;
    var p_as = rowStrideElems(a.dl);
    var p_bs = rowStrideElems(b.dl);
    var p_sar = sa_rc.rows;
    var p_sab = sa_rc.blocks;
    var p_sbr = sb_rc.rows;
    var p_sbb = sb_rc.blocks;
    var p_e8 = e8m0;
    var p_os = rowStrideElems(out.dl);
    var p_rs: u32 = if (residual) |r| rowStrideElems(r.dl) else 0;
    const body_n: u32 = n - plan.tail_n;
    var p_m = m;
    var p_n = body_n;
    var p_k = k;
    var p_act = activation;
    var p_panel = plan.panel;
    var p_along_m = plan.along_m;
    var p_dp = plan.data_parallel_tiles;

    if (use_lr) {
        var p_low = low.?.dl.addr();
        var p_up = up.?.dl.addr();
        var p_rank = lastDim(low.?.dl);
        var args = [_]?*anyopaque{
            &p_a,   &p_b,   &p_sa,  &p_sb,   &p_out,   &p_bias,    &p_res,
            &p_low, &p_up,  &p_ws,  &p_cnt,  &p_as,    &p_bs,      &p_sar,
            &p_sab, &p_sbr, &p_sbb, &p_e8,   &p_os,    &p_rs,      &p_m,
            &p_n,   &p_k,   &p_act, &p_rank, &p_panel, &p_along_m, &p_dp,
        };
        try driver.launch(func, plan.launch, &args, stream);
    } else {
        var args = [_]?*anyopaque{
            &p_a,   &p_b,     &p_sa,      &p_sb, &p_out, &p_bias, &p_res,
            &p_ws,  &p_cnt,   &p_as,      &p_bs, &p_sar, &p_sab,  &p_sbr,
            &p_sbb, &p_e8,    &p_os,      &p_rs, &p_m,   &p_n,    &p_k,
            &p_act, &p_panel, &p_along_m, &p_dp,
        };
        try driver.launch(func, plan.launch, &args, stream);

        if (plan.tail_n > 0) {
            const tail_func = try registry.getOpsFunction(dev_id, plan.tail_kernel_id);
            const sb_elem_bytes: u64 = if (scale_b.dl.isE8m0()) 1 else 4;
            const sb_off: u64 = if (scale_b.dl.numel() == 1)
                0
            else if (is_block)
                @as(u64, body_n / 128) * sb_rc.rows * sb_elem_bytes
            else
                @as(u64, body_n) * sb_rc.rows * sb_elem_bytes;
            var t_b = p_b + @as(u64, body_n) * p_bs;
            var t_sb = p_sb + sb_off;
            var t_out = p_out + @as(u64, body_n) * 2;
            var t_bias: u64 = if (bias != null) p_bias + @as(u64, body_n) * 2 else 0;
            var t_res: u64 = if (residual != null) p_res + @as(u64, body_n) * 2 else 0;
            var t_ws: u64 = 0;
            var t_cnt: u64 = 0;
            var t_n = plan.tail_n;
            var t_panel = plan.tail_panel;
            var t_along_m = plan.tail_along_m;
            var t_dp = plan.tail_tiles_m * plan.tail_tiles_n;
            var t_args = [_]?*anyopaque{
                &p_a,   &t_b,     &p_sa,      &t_sb, &t_out, &t_bias, &t_res,
                &t_ws,  &t_cnt,   &p_as,      &p_bs, &p_sar, &p_sab,  &p_sbr,
                &p_sbb, &p_e8,    &p_os,      &p_rs, &p_m,   &t_n,    &p_k,
                &p_act, &t_panel, &t_along_m, &t_dp,
            };
            try driver.launch(tail_func, plan.tail_launch, &t_args, stream);
        }
    }
}

pub fn launchGemmFp8(p: GemmFp8Params, stream: bind.CUstream) !void {
    if (!p.a.dl.isCuda() or !p.b.dl.isCuda() or !p.out.dl.isCuda()) return error.ExpectedCudaTensor;
    const dev_id = p.a.dl.device.device_id;
    const dev = try device.getInfo(dev_id);

    const m = prodLeadingDims(p.a.dl);
    const k = lastDim(p.a.dl);
    const padded_n = prodLeadingDims(p.b.dl);
    const n = lastDim(p.out.dl);
    if (m == 0 or n == 0 or k == 0) return;

    const scaling = inferSm89Scaling(p.a_scale, p.b_scale, k);
    const is_gated = (p.b_up != null);
    const is_atom_a = isScale4DAtom(p.a_scale);

    // Cross-arch path for rowwise and swizzled_128x4 block128 without gated/activation epilogues.
    if (!is_gated and p.activation == .none and (scaling == .rowwise or (scaling == .block128 and is_atom_a))) {
        const recipe: sel.Recipe = if (scaling == .rowwise)
            .fp8_rowwise
        else if (p.a_scale.dl.isE8m0())
            .fp8_block128_e8m0
        else
            .fp8_block128_f32;
        const plan = try sel.selectGemmFp8(
            dev,
            recipe,
            m,
            n,
            padded_n,
            k,
            p.bias != null,
            p.residual != null,
            false,
            false,
            p.fast_accum,
        );
        const ws_addr = try requireWorkspace(p.workspace, plan.total_workspace_bytes);
        return launchGemmFp8WithPlan(
            dev_id,
            dev,
            plan,
            p.a,
            p.a_scale,
            p.b,
            p.b_scale,
            p.bias,
            p.residual,
            null,
            null,
            p.out,
            ws_addr,
            stream,
        );
    }

    const plan = sel.selectGemmFp8Sm89(dev, scaling, if (is_gated) .gated else .store, p.fast_accum, true, m, n, k);
    const ws_addr = try requireWorkspace(p.workspace, plan.total_workspace_bytes);

    if (!is_gated) {
        return launchGemmFp8Sm89Store(
            dev_id,
            plan,
            p.a,
            p.b,
            p.a_scale,
            p.b_scale,
            p.bias,
            p.residual,
            null,
            null,
            @intCast(@backingInt(p.activation)),
            p.out,
            ws_addr,
            stream,
        );
    }

    const scale_up = p.up_scale orelse return error.MissingScaleUp;
    const tiles = plan.tiles_m * plan.tiles_n;
    const use_sk = plan.data_parallel_tiles < tiles;
    const partials_addr: u64 = if (use_sk) ws_addr else 0;
    const counters_addr: u64 = if (use_sk) ws_addr + plan.counters_offset else 0;
    if (use_sk) {
        try driver.memsetD32Async(counters_addr, 0, tiles - plan.data_parallel_tiles, stream);
    }

    const is_block = (scaling == .block128);
    const sa_rc = scaleRowsCols(p.a_scale, k, is_block, is_block and is_atom_a);
    const sg_rc = scaleRowsCols(p.b_scale, k, is_block, false);
    const su_rc = scaleRowsCols(scale_up, k, is_block, false);

    var e8m0: u32 = 0;
    if (p.a_scale.dl.isE8m0()) e8m0 |= 1;
    if (p.b_scale.dl.isE8m0()) e8m0 |= 2;
    if (scale_up.dl.isE8m0()) e8m0 |= 4;
    if (is_block and is_atom_a) e8m0 |= 16;

    const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
    var p_a = p.a.dl.addr();
    var p_g = p.b.dl.addr();
    var p_u = p.b_up.?.dl.addr();
    var p_sa = p.a_scale.dl.addr();
    var p_sg = p.b_scale.dl.addr();
    var p_su = scale_up.dl.addr();
    var p_out = p.out.dl.addr();
    var p_bg = optAddr(p.bias);
    var p_bu = optAddr(p.bias_up);
    var p_res = optAddr(p.residual);
    var p_ws = partials_addr;
    var p_cnt = counters_addr;
    var p_as = rowStrideElems(p.a.dl);
    var p_bs = rowStrideElems(p.b.dl);
    var p_sar = sa_rc.rows;
    var p_sab = sa_rc.blocks;
    var p_sgr = sg_rc.rows;
    var p_sgb = sg_rc.blocks;
    var p_sur = su_rc.rows;
    var p_sub = su_rc.blocks;
    var p_e8 = e8m0;
    var p_os = rowStrideElems(p.out.dl);
    var p_rs: u32 = if (p.residual) |r| rowStrideElems(r.dl) else 0;
    var p_m = m;
    var p_f = n;
    var p_k = k;
    var p_act: u32 = @intCast(@backingInt(p.activation));
    var p_panel = plan.panel;
    var p_along_m = plan.along_m;
    var p_dp = plan.data_parallel_tiles;

    var args = [_]?*anyopaque{
        &p_a,   &p_g,   &p_u,   &p_sa,    &p_sg,      &p_su, &p_out, &p_bg,
        &p_bu,  &p_res, &p_ws,  &p_cnt,   &p_as,      &p_bs, &p_sar, &p_sab,
        &p_sgr, &p_sgb, &p_sur, &p_sub,   &p_e8,      &p_os, &p_rs,  &p_m,
        &p_f,   &p_k,   &p_act, &p_panel, &p_along_m, &p_dp,
    };
    try driver.launch(func, plan.launch, &args, stream);
}

fn launchGemmFp8WithPlan(
    dev_id: i32,
    dev: types.DeviceInfo,
    plan: sel.GemmFp8Plan,
    a: bind.Tensor,
    s_a: bind.Tensor,
    b: bind.Tensor,
    s_b: bind.Tensor,
    bias: ?bind.Tensor,
    residual: ?bind.Tensor,
    low: ?bind.Tensor,
    up: ?bind.Tensor,
    out: bind.MutTensor,
    ws_addr: u64,
    stream: bind.CUstream,
) !void {
    const m: u32 = if (plan.transpose_a) lastDim(a.dl) else prodLeadingDims(a.dl);
    const k: u32 = if (plan.transpose_a) prodLeadingDims(a.dl) else lastDim(a.dl);
    const padded_n: u32 = if (plan.transpose_a) lastDim(b.dl) else prodLeadingDims(b.dl);
    const n: u32 = lastDim(out.dl);
    const k_blocks = types.ceilDiv(k, 128);
    const scale_blocks = 4 * types.ceilDiv(k, 512);
    const b_blocks = types.ceilDiv(padded_n, 128);

    switch (plan.path) {
        .sm89_tiled => {
            return launchGemmFp8Sm89Store(
                dev_id,
                plan.sm89_plan.?,
                a,
                b,
                s_a,
                s_b,
                bias,
                residual,
                low,
                up,
                0,
                out,
                ws_addr,
                stream,
            );
        },
        .sm90_decode => {
            const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
            const w_map = try tma.encode2D(tma.DATA_TYPE_UINT8, b.dl.addr(), padded_n, k, k, 128, 128, tma.SWIZZLE_128B);
            const a_map = try tma.encode2D(tma.DATA_TYPE_UINT8, a.dl.addr(), m, k, k, plan.token_tile, 128, tma.SWIZZLE_128B);
            var p_wm = w_map;
            var p_am = a_map;
            var p_y = out.dl.addr();
            var p_ws = ws_addr;
            var p_sa = s_a.dl.addr();
            var p_sw = s_b.dl.addr();
            var p_bias = optAddr(bias);
            var p_m = m;
            var p_n = n;
            var p_tiles = padded_n / 128;
            var p_kb = k_blocks;
            var p_sb = scale_blocks;
            var args = [_]?*anyopaque{
                &p_wm, &p_am, &p_y, &p_ws, &p_sa, &p_sw, &p_bias, &p_m, &p_n, &p_tiles, &p_kb, &p_sb,
            };
            try driver.launch(func, plan.launch, &args, stream);
            if (plan.has_reduce) {
                try launchDecodeReduce(
                    dev_id,
                    dev,
                    plan.reduce_kernel_id,
                    ws_addr,
                    out.dl.addr(),
                    optAddr(bias),
                    0,
                    s_a.dl.addr(),
                    s_b.dl.addr(),
                    m,
                    n,
                    padded_n,
                    k,
                    plan.ctas,
                    plan.token_tile,
                    stream,
                );
            }
        },
        .sm90_tiled => {
            const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
            const a_map = try tma.encode2D(tma.DATA_TYPE_UINT8, a.dl.addr(), m, k, k, plan.tile_m, 128, tma.SWIZZLE_128B);
            const b_map = try tma.encode2D(tma.DATA_TYPE_UINT8, b.dl.addr(), padded_n, k, k, plan.tile_n / 2, 128, tma.SWIZZLE_128B);
            var p_am = a_map;
            var p_bm = b_map;
            var p_y = out.dl.addr();
            var p_sa = s_a.dl.addr();
            var p_sb = s_b.dl.addr();
            var p_bias = optAddr(bias);
            var p_m = m;
            var p_w = n;
            var p_kb = k_blocks;
            var p_scb = scale_blocks;
            var p_tn = types.ceilDiv(padded_n, plan.tile_n);
            var p_panel = plan.panel;
            var p_by_col = plan.by_columns;
            var args = [_]?*anyopaque{
                &p_am, &p_bm, &p_y,   &p_sa, &p_sb,    &p_bias,   &p_m,
                &p_w,  &p_kb, &p_scb, &p_tn, &p_panel, &p_by_col,
            };
            try driver.launch(func, plan.launch, &args, stream);
        },
        .sm90_split => {
            const counters_addr = ws_addr + plan.counters_offset;
            const tiles_n = types.ceilDiv(padded_n, plan.tile_n);
            const pairs_m = types.ceilDiv(m, 2 * plan.tile_m);
            const groups: usize = @as(usize, pairs_m * tiles_n - plan.whole) * 2 * (plan.tile_m / 64);
            // gemm_fp8_sm90 split does not reset counters on completion; always zero before launch.
            try driver.memsetD32Async(counters_addr, 0, groups, stream);

            const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
            const a_map = try tma.encode2D(tma.DATA_TYPE_UINT8, a.dl.addr(), m, k, k, plan.tile_m, 128, tma.SWIZZLE_128B);
            const b_map = try tma.encode2D(tma.DATA_TYPE_UINT8, b.dl.addr(), padded_n, k, k, plan.tile_n / 2, 128, tma.SWIZZLE_128B);
            var p_am = a_map;
            var p_bm = b_map;
            var p_y = out.dl.addr();
            var p_sa = s_a.dl.addr();
            var p_sb = s_b.dl.addr();
            var p_part = ws_addr;
            var p_cnt = counters_addr;
            var p_m = m;
            var p_w = n;
            var p_kb = k_blocks;
            var p_scb = scale_blocks;
            var p_tn = tiles_n;
            var p_whole = plan.whole;
            var p_splits = plan.splits;
            var p_panel = plan.panel;
            var p_by_col = plan.by_columns;
            var args = [_]?*anyopaque{
                &p_am,    &p_bm,     &p_y,  &p_sa,  &p_sb, &p_part,  &p_cnt,
                &p_m,     &p_w,      &p_kb, &p_scb, &p_tn, &p_whole, &p_splits,
                &p_panel, &p_by_col,
            };
            try driver.launch(func, plan.launch, &args, stream);
        },
        .sm100_decode => {
            const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
            const w_map = try tma.encode2D(tma.DATA_TYPE_UINT8, b.dl.addr(), padded_n, k, k, 128, 128, tma.SWIZZLE_128B);
            const a_map = try tma.encode2D(tma.DATA_TYPE_UINT8, a.dl.addr(), m, k, k, plan.token_tile, 128, tma.SWIZZLE_128B);
            const a_scale_map = if (plan.recipe == .fp8_rowwise)
                a_map
            else
                try tma.encodeScaleAtoms(s_a.dl.addr(), s_a.dl.nbytes() / 512);
            const w_scale_map = if (plan.recipe == .mxfp8)
                try tma.encodeScaleAtoms(s_b.dl.addr(), s_b.dl.nbytes() / 512)
            else
                a_scale_map;
            var p_wm = w_map;
            var p_am = a_map;
            var p_wsm = w_scale_map;
            var p_asm = a_scale_map;
            var p_ww = s_b.dl.addr();
            var p_rs = s_a.dl.addr();
            var p_cs = s_b.dl.addr();
            var p_bias = optAddr(bias);
            var p_res = optAddr(residual);
            var p_y = out.dl.addr();
            var p_ws = ws_addr;
            var p_m = m;
            var p_n = n;
            var p_kb = k_blocks;
            var p_tiles = padded_n / 128;
            const sm100_scale_blocks: u32 = switch (plan.recipe) {
                .fp8_block128_e8m0 => types.ceilDiv(k, 512),
                .mxfp8, .fp8_rowwise, .fp8_block128_f32 => k_blocks,
            };
            var p_sb = sm100_scale_blocks;
            var p_ys = rowStrideElems(out.dl);
            var p_res_s: u32 = if (residual) |r| rowStrideElems(r.dl) else 0;
            var args = [_]?*anyopaque{
                &p_wm, &p_am, &p_wsm, &p_asm, &p_ww, &p_rs,    &p_cs, &p_bias, &p_res,
                &p_y,  &p_ws, &p_m,   &p_n,   &p_kb, &p_tiles, &p_sb, &p_ys,   &p_res_s,
            };
            try driver.launch(func, plan.launch, &args, stream);
            if (plan.has_reduce) {
                try launchDecodeReduce(
                    dev_id,
                    dev,
                    plan.reduce_kernel_id,
                    ws_addr,
                    out.dl.addr(),
                    optAddr(bias),
                    optAddr(residual),
                    s_a.dl.addr(),
                    s_b.dl.addr(),
                    m,
                    n,
                    padded_n,
                    k,
                    plan.ctas,
                    plan.token_tile,
                    stream,
                );
            }
        },
        .sm100_tiled => {
            const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
            const a_map = if (plan.transpose_a)
                try tma.encode2D(tma.DATA_TYPE_UINT8, a.dl.addr(), k, m, m, 128, 128, tma.SWIZZLE_128B)
            else
                try tma.encode2D(tma.DATA_TYPE_UINT8, a.dl.addr(), m, k, k, 128, 128, tma.SWIZZLE_128B);
            const b_map = if (plan.transpose_a)
                try tma.encode2D(tma.DATA_TYPE_UINT8, b.dl.addr(), k, n, n, 128, 128, tma.SWIZZLE_128B)
            else
                try tma.encode2D(tma.DATA_TYPE_UINT8, b.dl.addr(), padded_n, k, k, 128, 128, tma.SWIZZLE_128B);
            const a_scale_map = if (plan.recipe == .fp8_rowwise)
                a_map
            else
                try tma.encodeScaleAtoms(s_a.dl.addr(), s_a.dl.nbytes() / 512);
            const b_scale_map = if (plan.recipe == .mxfp8)
                try tma.encodeScaleAtoms(s_b.dl.addr(), s_b.dl.nbytes() / 512)
            else
                a_scale_map;
            const y_map = try tma.encode2D(tma.DATA_TYPE_BFLOAT16, out.dl.addr(), m, n, @as(u64, rowStrideElems(out.dl)) * 2, 32, 64, tma.SWIZZLE_128B);

            const tiles_m = types.ceilDiv(m, 256);
            const tiles_n = types.ceilDiv(n, 256);

            var p_am = a_map;
            var p_bm = b_map;
            var p_asm = a_scale_map;
            var p_bsm = b_scale_map;
            var p_ym = y_map;
            var p_bias = optAddr(bias);
            var p_res = optAddr(residual);
            var p_m = m;
            var p_n = n;
            var p_kb = k_blocks;
            var p_tm = tiles_m;
            var p_tn = tiles_n;
            const sm100_scale_blocks: u32 = switch (plan.recipe) {
                .fp8_block128_e8m0 => types.ceilDiv(k, 512),
                .mxfp8 => if (plan.transpose_a) types.ceilDiv(m, 128) else k_blocks,
                .fp8_rowwise, .fp8_block128_f32 => k_blocks,
            };
            var p_sb = sm100_scale_blocks;
            var p_panel = plan.panel;
            var p_by_col = plan.by_columns;

            if (plan.has_low_rank) {
                const l = low orelse return error.MissingLowRank;
                const u = up orelse return error.MissingLowRank;
                const rank = lastDim(l.dl);
                const low_map = try tma.encode2D(tma.DATA_TYPE_BFLOAT16, l.dl.addr(), m, rank, @as(u64, rank) * 2, 128, 64, tma.SWIZZLE_128B);
                const up_map = try tma.encode2D(tma.DATA_TYPE_BFLOAT16, u.dl.addr(), n, rank, @as(u64, rank) * 2, 128, 64, tma.SWIZZLE_128B);
                var p_lm = low_map;
                var p_um = up_map;
                var p_rs = rank / 16;
                var args = [_]?*anyopaque{
                    &p_am, &p_bm, &p_asm, &p_bsm, &p_ym, &p_lm, &p_um, &p_bias,  &p_res,
                    &p_m,  &p_n,  &p_kb,  &p_tm,  &p_tn, &p_sb, &p_rs, &p_panel, &p_by_col,
                };
                try driver.launch(func, plan.launch, &args, stream);
            } else {
                var p_ws = s_b.dl.addr();
                var p_rows = s_a.dl.addr();
                var p_cols = s_b.dl.addr();
                var p_bb = b_blocks;
                var p_res_s: u32 = if (residual) |r| rowStrideElems(r.dl) else 0;
                var args = [_]?*anyopaque{
                    &p_am,   &p_bm,    &p_asm,   &p_bsm,    &p_ym, &p_ws, &p_rows, &p_cols,
                    &p_bias, &p_res,   &p_m,     &p_n,      &p_kb, &p_tm, &p_tn,   &p_sb,
                    &p_bb,   &p_res_s, &p_panel, &p_by_col,
                };
                try driver.launch(func, plan.launch, &args, stream);
            }
        },
        .sm120_decode => {
            const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
            const map_w = try tma.encode2D(tma.DATA_TYPE_UINT8, b.dl.addr(), padded_n, k, k, 128, 128, tma.SWIZZLE_128B);
            const map_x = try tma.encode2D(tma.DATA_TYPE_UINT8, a.dl.addr(), m, k, k, plan.token_tile, 128, tma.SWIZZLE_128B);
            var p_mw = map_w;
            var p_mx = map_x;
            var p_out = out.dl.addr();
            var p_bias = optAddr(bias);
            var p_res = optAddr(residual);
            var p_sx = s_a.dl.addr();
            var p_sw = s_b.dl.addr();
            var p_part = ws_addr;
            var p_m = m;
            var p_n = n;
            var p_pn = padded_n;
            var p_k = k;
            var p_ctas = plan.ctas;
            var args = [_]?*anyopaque{
                &p_mw, &p_mx, &p_out, &p_bias, &p_res,  &p_sx, &p_sw, &p_part,
                &p_m,  &p_n,  &p_pn,  &p_k,    &p_ctas,
            };
            try driver.launch(func, plan.launch, &args, stream);
            if (plan.has_reduce) {
                try launchDecodeReduce(
                    dev_id,
                    dev,
                    plan.reduce_kernel_id,
                    ws_addr,
                    out.dl.addr(),
                    optAddr(bias),
                    optAddr(residual),
                    s_a.dl.addr(),
                    s_b.dl.addr(),
                    m,
                    n,
                    padded_n,
                    k,
                    plan.ctas,
                    plan.token_tile,
                    stream,
                );
            }
        },
        .sm120_tiled => {
            const wide_bands = plan.bands - plan.tail_bands;
            const split_row = wide_bands * 128;
            const map_a = try tma.encode2D(tma.DATA_TYPE_UINT8, a.dl.addr(), m, k, k, 128, 128, tma.SWIZZLE_128B);
            const map_b = try tma.encode2D(tma.DATA_TYPE_UINT8, b.dl.addr(), padded_n, k, k, 256, 128, tma.SWIZZLE_128B);

            if (wide_bands > 0) {
                const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
                const wm: u32 = @min(m, split_row);
                var p_ma = map_a;
                var p_mb = map_b;
                var p_out = out.dl.addr();
                var p_bias = optAddr(bias);
                var p_res = optAddr(residual);
                var p_sa = s_a.dl.addr();
                var p_sb = s_b.dl.addr();
                var p_m = wm;
                var p_n = n;
                var p_pn = padded_n;
                var p_k = k;
                var p_panel = plan.panel;
                var p_by_col = plan.by_columns;
                if (plan.has_low_rank) {
                    const l = low orelse return error.MissingLowRank;
                    const u = up orelse return error.MissingLowRank;
                    var p_low = l.dl.addr();
                    var p_up = u.dl.addr();
                    var p_rank = lastDim(l.dl);
                    var args = [_]?*anyopaque{
                        &p_ma,    &p_mb,     &p_out, &p_bias, &p_res, &p_sa, &p_sb,
                        &p_m,     &p_n,      &p_pn,  &p_k,    &p_low, &p_up, &p_rank,
                        &p_panel, &p_by_col,
                    };
                    try driver.launch(func, plan.launch, &args, stream);
                } else {
                    var args = [_]?*anyopaque{
                        &p_ma, &p_mb, &p_out, &p_bias, &p_res,   &p_sa,     &p_sb,
                        &p_m,  &p_n,  &p_pn,  &p_k,    &p_panel, &p_by_col,
                    };
                    try driver.launch(func, plan.launch, &args, stream);
                }
            }

            if (plan.tail_bands > 0) {
                const sq_m = m - split_row;
                const sq_func = try registry.getOpsFunction(dev_id, plan.tail_kernel_id);
                const sq_kl = types.ops_kernels[plan.tail_kernel_id].launch;
                const a_off: u64 = @as(u64, split_row) * k;
                const out_off: u64 = @as(u64, split_row) * rowStrideElems(out.dl) * 2;
                const res_off: u64 = if (residual) |r| @as(u64, split_row) * rowStrideElems(r.dl) * 2 else 0;
                const sa_off: u64 = if (plan.recipe == .fp8_rowwise)
                    @as(u64, split_row) * 4
                else if (plan.recipe == .mxfp8)
                    @as(u64, split_row / 128) * (s_a.dl.nbytes() / types.ceilDiv(m, 128))
                else
                    @as(u64, split_row / 128) * (s_a.dl.nbytes() / types.ceilDiv(m, 128));
                const sq_map_a = try tma.encode2D(tma.DATA_TYPE_UINT8, a.dl.addr() + a_off, sq_m, k, k, 128, 128, tma.SWIZZLE_128B);
                const sq_map_b = try tma.encode2D(tma.DATA_TYPE_UINT8, b.dl.addr(), padded_n, k, k, 128, 128, tma.SWIZZLE_128B);
                var p_ma = sq_map_a;
                var p_mb = sq_map_b;
                var p_out = out.dl.addr() + out_off;
                var p_bias = optAddr(bias);
                var p_res: u64 = if (residual != null) optAddr(residual) + res_off else 0;
                var p_sa = s_a.dl.addr() + sa_off;
                var p_sb = s_b.dl.addr();
                var p_m = sq_m;
                var p_n = n;
                var p_pn = padded_n;
                var p_k = k;
                var p_panel = plan.tail_panel;
                var p_by_col = plan.tail_by_columns;
                var args = [_]?*anyopaque{
                    &p_ma, &p_mb, &p_out, &p_bias, &p_res,   &p_sa,     &p_sb,
                    &p_m,  &p_n,  &p_pn,  &p_k,    &p_panel, &p_by_col,
                };
                const sq_cfg: types.LaunchConfig = .{
                    .grid = .{ plan.tail_bands * types.ceilDiv(n, 128), 1, 1 },
                    .block = .{ sq_kl.threads, 1, 1 },
                    .shared_bytes = sq_kl.shared_bytes,
                };
                try driver.launch(sq_func, sq_cfg, &args, stream);
            }
        },
        .sm120_split => {
            const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
            const map_a = try tma.encode2D(tma.DATA_TYPE_UINT8, a.dl.addr(), m, k, k, 128, 128, tma.SWIZZLE_128B);
            const map_b = try tma.encode2D(tma.DATA_TYPE_UINT8, b.dl.addr(), padded_n, k, k, 256, 128, tma.SWIZZLE_128B);
            var p_ma = map_a;
            var p_mb = map_b;
            var p_out = out.dl.addr();
            var p_bias = optAddr(bias);
            var p_res = optAddr(residual);
            var p_sa = s_a.dl.addr();
            var p_sb = s_b.dl.addr();
            var p_m = m;
            var p_n = n;
            var p_pn = padded_n;
            var p_k = k;
            var p_part = ws_addr;
            var p_sp = plan.splits;
            var p_panel = plan.panel;
            var p_by_col = plan.by_columns;
            var args = [_]?*anyopaque{
                &p_ma,     &p_mb, &p_out, &p_bias, &p_res,  &p_sa, &p_sb,
                &p_m,      &p_n,  &p_pn,  &p_k,    &p_part, &p_sp, &p_panel,
                &p_by_col,
            };
            try driver.launch(func, plan.launch, &args, stream);

            const tail_start: u32 = (plan.bands - 1) * 128;
            const tail_rows: u32 = m - tail_start;
            const out_off: u64 = @as(u64, tail_start) * rowStrideElems(out.dl) * 2;
            const res_off: u64 = if (residual) |r| @as(u64, tail_start) * rowStrideElems(r.dl) * 2 else 0;
            const sa_off: u64 = if (plan.recipe == .fp8_rowwise) @as(u64, tail_start) * 4 else 0;
            try launchDecodeReduce(
                dev_id,
                dev,
                plan.reduce_kernel_id,
                ws_addr,
                out.dl.addr() + out_off,
                optAddr(bias),
                if (residual != null) optAddr(residual) + res_off else 0,
                s_a.dl.addr() + sa_off,
                s_b.dl.addr(),
                tail_rows,
                n,
                padded_n,
                k,
                plan.ctas,
                128,
                stream,
            );
        },
    }
}

pub fn launchGemmMxfp8(p: GemmMxfp8Params, stream: bind.CUstream) !void {
    if (!p.a.dl.isCuda() or !p.b.dl.isCuda() or !p.out.dl.isCuda()) return error.ExpectedCudaTensor;
    const dev_id = p.a.dl.device.device_id;
    const dev = try device.getInfo(dev_id);

    const m: u32 = if (p.transpose_a) lastDim(p.a.dl) else prodLeadingDims(p.a.dl);
    const k: u32 = if (p.transpose_a) prodLeadingDims(p.a.dl) else lastDim(p.a.dl);
    const padded_n: u32 = if (p.transpose_a) lastDim(p.b.dl) else prodLeadingDims(p.b.dl);
    const n: u32 = lastDim(p.out.dl);
    if (m == 0 or n == 0 or k == 0) return;

    const plan = try sel.selectGemmFp8(
        dev,
        .mxfp8,
        m,
        n,
        padded_n,
        k,
        p.bias != null,
        p.residual != null,
        p.low != null and p.up != null,
        p.transpose_a,
        p.fast_accum,
    );
    const ws_addr = try requireWorkspace(p.workspace, plan.total_workspace_bytes);
    return launchGemmFp8WithPlan(
        dev_id,
        dev,
        plan,
        p.a,
        p.a_scale,
        p.b,
        p.b_scale,
        p.bias,
        p.residual,
        p.low,
        p.up,
        p.out,
        ws_addr,
        stream,
    );
}

fn launchQuantizeFp8RowwiseBf16(
    dev_id: i32,
    input_addr: u64,
    codes_addr: u64,
    scales_addr: u64,
    rows: u32,
    width: u32,
    stream: bind.CUstream,
) !void {
    const kid = types.opsKernelId("quantize_fp8_rowwise_bf16");
    const func = try registry.getOpsFunction(dev_id, kid);
    var p_in = input_addr;
    var p_codes = codes_addr;
    var p_sc = scales_addr;
    var p_rows = rows;
    var p_w = width;
    var args = [_]?*anyopaque{ &p_in, &p_codes, &p_sc, &p_rows, &p_w };
    const cfg: types.LaunchConfig = .{
        .grid = .{ types.ceilDiv(rows, 8), 1, 1 },
        .block = .{ 256, 1, 1 },
    };
    try driver.launch(func, cfg, &args, stream);
}

pub fn launchGemmGluQuantize(p: GemmGluQuantizeParams, stream: bind.CUstream) !void {
    if (!p.a.dl.isCuda() or !p.w1.dl.isCuda() or !p.h_out.dl.isCuda()) return error.ExpectedCudaTensor;
    const dev_id = p.a.dl.device.device_id;
    const dev = try device.getInfo(dev_id);
    const recipe = p.format;
    const act = p.activation;

    const m = prodLeadingDims(p.a.dl);
    const k = lastDim(p.a.dl);
    const half = prodLeadingDims(p.w1.dl) / 2;
    const hidden: u32 = @intCast(p.hidden);
    if (m == 0 or half == 0 or hidden == 0 or k == 0) return;

    const plan = try sel.selectGemmGluQuantize(dev, recipe, act, m, half, hidden, k, p.z_out != null, p.fast_accum);
    const ws_addr = try requireWorkspace(p.workspace, plan.total_workspace_bytes);
    const gate_first_u32: u32 = @intFromBool(p.gate_first);
    const limit_f32: f32 = @floatCast(p.clamp_limit);

    if (plan.fused) {
        if (dev.cc_major == 8) {
            const sp = plan.sm89_plan.?;
            const tiles = sp.tiles_m * sp.tiles_n;
            const use_sk = sp.data_parallel_tiles < tiles;
            const partials_addr: u64 = if (use_sk) ws_addr + plan.mm_ws_offset else 0;
            const counters_addr: u64 = if (use_sk) partials_addr + sp.counters_offset else 0;
            if (use_sk) {
                try driver.memsetD32Async(counters_addr, 0, tiles - sp.data_parallel_tiles, stream);
            }
            const is_block = (sp.scaling == .block128);
            const is_atom_a = (is_block and isScale4DAtom(p.a_scale));
            const sa_rc = scaleRowsCols(p.a_scale, k, is_block, is_atom_a);
            const sw_rc = scaleRowsCols(p.w1_scale, k, is_block, false);
            var e8m0: u32 = 0;
            if (p.a_scale.dl.isE8m0()) e8m0 |= 1;
            if (p.w1_scale.dl.isE8m0()) e8m0 |= 6;
            if (is_atom_a) e8m0 |= 16;
            if (p.h_scale_out.dl.isE8m0()) e8m0 |= 32;

            const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
            const codes_addr = if (plan.use_rowwise_post_quant) ws_addr + plan.h_offset else p.h_out.dl.addr();
            const half_w_bytes: u64 = @as(u64, half) * k;
            const half_sw_bytes: u64 = p.w1_scale.dl.nbytes() / 2;
            const w_first = p.w1.dl.addr();
            const w_second = w_first + half_w_bytes;
            const sw_first = p.w1_scale.dl.addr();
            const sw_second = sw_first + half_sw_bytes;
            var p_a = p.a.dl.addr();
            var p_g = if (p.gate_first) w_first else w_second;
            var p_u = if (p.gate_first) w_second else w_first;
            var p_sa = p.a_scale.dl.addr();
            var p_sg = if (p.gate_first) sw_first else sw_second;
            var p_su = if (p.gate_first) sw_second else sw_first;
            var p_zg: u64 = 0;
            var p_zu: u64 = 0;
            var p_codes = codes_addr;
            var p_sc = p.h_scale_out.dl.addr();
            var p_ws: u64 = partials_addr;
            var p_cnt: u64 = counters_addr;
            var p_as = rowStrideElems(p.a.dl);
            var p_bs = rowStrideElems(p.w1.dl);
            var p_sar = sa_rc.rows;
            var p_sab = sa_rc.blocks;
            var p_sgr = sw_rc.rows;
            var p_sgb = sw_rc.blocks;
            var p_sur = sw_rc.rows;
            var p_sub = sw_rc.blocks;
            var p_e8 = e8m0;
            var p_zs: u32 = 0;
            var p_cs = lastDim(p.h_out.dl);
            var p_ssp: u32 = if (recipe == .mxfp8) types.ceilDiv(hidden, 128) else types.ceilDiv(hidden, 512);
            var p_m = m;
            var p_f = half;
            var p_hid = hidden;
            var p_k = k;
            var p_act: u32 = @intCast(@backingInt(p.activation));
            var p_lim = limit_f32;
            var p_panel = sp.panel;
            var p_along_m = sp.along_m;
            var p_dp = sp.data_parallel_tiles;
            var args = [_]?*anyopaque{
                &p_a,     &p_g,   &p_u,   &p_sa,  &p_sg,  &p_su,  &p_zg,    &p_zu,
                &p_codes, &p_sc,  &p_ws,  &p_cnt, &p_as,  &p_bs,  &p_sar,   &p_sab,
                &p_sgr,   &p_sgb, &p_sur, &p_sub, &p_e8,  &p_zs,  &p_cs,    &p_ssp,
                &p_m,     &p_f,   &p_hid, &p_k,   &p_act, &p_lim, &p_panel, &p_along_m,
                &p_dp,
            };
            try driver.launch(func, plan.launch, &args, stream);
            if (plan.use_rowwise_post_quant) {
                try launchQuantizeFp8RowwiseBf16(dev_id, codes_addr, p.h_out.dl.addr(), p.h_scale_out.dl.addr(), m, hidden, stream);
            }
            return;
        }

        if (dev.cc_major == 9 and dev.cc_minor == 0) {
            const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
            const a_map = try tma.encode2D(tma.DATA_TYPE_UINT8, p.a.dl.addr(), m, k, k, 128, 128, tma.SWIZZLE_128B);
            const b_map = try tma.encode2D(tma.DATA_TYPE_UINT8, p.w1.dl.addr(), 2 * half, k, k, 128, 128, tma.SWIZZLE_128B);
            var p_am = a_map;
            var p_bm = b_map;
            var p_codes = p.h_out.dl.addr();
            var p_hsc = p.h_scale_out.dl.addr();
            var p_z = optMutAddr(p.z_out);
            var p_sa = p.a_scale.dl.addr();
            var p_sb = p.w1_scale.dl.addr();
            var p_m = m;
            var p_half = half;
            var p_hid = hidden;
            var p_kb = types.ceilDiv(k, 128);
            var p_scb = 4 * types.ceilDiv(k, 512);
            var p_gf = gate_first_u32;
            var p_lim = limit_f32;
            var p_panel = plan.panel;
            var p_by_col = plan.by_columns;
            var args = [_]?*anyopaque{
                &p_am,    &p_bm,     &p_codes, &p_hsc, &p_z,   &p_sa, &p_sb,
                &p_m,     &p_half,   &p_hid,   &p_kb,  &p_scb, &p_gf, &p_lim,
                &p_panel, &p_by_col,
            };
            try driver.launch(func, plan.launch, &args, stream);
            return;
        }

        if (dev.cc_major == 10) {
            const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
            const a_map = try tma.encode2D(tma.DATA_TYPE_UINT8, p.a.dl.addr(), m, k, k, 128, 128, tma.SWIZZLE_128B);
            const b_map = try tma.encode2D(tma.DATA_TYPE_UINT8, p.w1.dl.addr(), 2 * half, k, k, 128, 128, tma.SWIZZLE_128B);
            const a_scale_map = try tma.encodeScaleAtoms(p.a_scale.dl.addr(), p.a_scale.dl.nbytes() / 512);
            const b_scale_map = try tma.encodeScaleAtoms(p.w1_scale.dl.addr(), p.w1_scale.dl.nbytes() / 512);
            const z_map = if (p.z_out) |z|
                try tma.encode3D(tma.DATA_TYPE_BFLOAT16, z.dl.addr(), m, 2, hidden, @as(u64, 2) * hidden * 2, @as(u64, hidden) * 2, 32, 1, 64, tma.SWIZZLE_128B)
            else
                a_map;
            var p_am = a_map;
            var p_bm = b_map;
            var p_asm = a_scale_map;
            var p_bsm = b_scale_map;
            var p_zm = z_map;
            var p_codes = p.h_out.dl.addr();
            var p_hsc = p.h_scale_out.dl.addr();
            var p_z = optMutAddr(p.z_out);
            var p_m = m;
            var p_hid = hidden;
            var p_kb = types.ceilDiv(k, 128);
            var p_tm = types.ceilDiv(m, 256);
            var p_tn = half / 128;
            var p_bb = half / 128;
            var p_gf = gate_first_u32;
            var p_lim = limit_f32;
            var p_panel = plan.panel;
            var p_by_col = plan.by_columns;
            var args = [_]?*anyopaque{
                &p_am,    &p_bm,     &p_asm, &p_bsm, &p_zm, &p_codes, &p_hsc, &p_z,
                &p_m,     &p_hid,    &p_kb,  &p_tm,  &p_tn, &p_bb,    &p_gf,  &p_lim,
                &p_panel, &p_by_col,
            };
            try driver.launch(func, plan.launch, &args, stream);
            return;
        }

        if (dev.cc_major == 12) {
            const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
            const map_a = try tma.encode2D(tma.DATA_TYPE_UINT8, p.a.dl.addr(), m, k, k, 128, 128, tma.SWIZZLE_128B);
            const map_b = try tma.encode2D(tma.DATA_TYPE_UINT8, p.w1.dl.addr(), 2 * half, k, k, 32, 128, tma.SWIZZLE_128B);
            const codes_addr = if (plan.use_rowwise_post_quant) ws_addr + plan.h_offset else p.h_out.dl.addr();
            var p_ma = map_a;
            var p_mb = map_b;
            var p_codes = codes_addr;
            var p_hsc = p.h_scale_out.dl.addr();
            var p_z = optMutAddr(p.z_out);
            var p_sa = p.a_scale.dl.addr();
            var p_sb = p.w1_scale.dl.addr();
            var p_m = m;
            var p_half = half;
            var p_hid = hidden;
            var p_k = k;
            var p_gf = gate_first_u32;
            var p_lim = limit_f32;
            var p_panel = plan.panel;
            var p_by_col = plan.by_columns;
            var args = [_]?*anyopaque{
                &p_ma,     &p_mb,   &p_codes, &p_hsc, &p_z,  &p_sa,  &p_sb,
                &p_m,      &p_half, &p_hid,   &p_k,   &p_gf, &p_lim, &p_panel,
                &p_by_col,
            };
            try driver.launch(func, plan.launch, &args, stream);
            if (plan.use_rowwise_post_quant) {
                try launchQuantizeFp8RowwiseBf16(dev_id, codes_addr, p.h_out.dl.addr(), p.h_scale_out.dl.addr(), m, hidden, stream);
            }
            return;
        }
    }

    const z_addr = if (p.z_out) |z| z.dl.addr() else ws_addr + plan.z_offset;
    var z_shape = [_]i64{ @intCast(m), @intCast(2 * half) };
    var z_strides = [_]i64{ @intCast(2 * half), 1 };
    const z_dl = bind.DLTensor{
        .data = @ptrFromInt(z_addr),
        .device = p.a.dl.device,
        .ndim = 2,
        .dtype = .{ .code = bind.kDLBfloat, .bits = 16, .lanes = 1 },
        .shape = &z_shape,
        .strides = &z_strides,
        .byte_offset = 0,
    };
    try launchGemmFp8WithPlan(
        dev_id,
        dev,
        plan.mm_plan.?,
        p.a,
        p.a_scale,
        p.w1,
        p.w1_scale,
        null,
        null,
        null,
        null,
        .{ .dl = &z_dl },
        ws_addr + plan.mm_ws_offset,
        stream,
    );

    const gfunc = try registry.getOpsFunction(dev_id, plan.quant_kernel_id);
    if (recipe == .fp8_rowwise) {
        if (plan.use_one_pass_rowwise_glu) {
            var p_z = z_addr;
            var p_codes = p.h_out.dl.addr();
            var p_sc = p.h_scale_out.dl.addr();
            var p_pad = half;
            var p_hid = hidden;
            var p_gf = gate_first_u32;
            var p_lim = limit_f32;
            var args = [_]?*anyopaque{ &p_z, &p_codes, &p_sc, &p_pad, &p_hid, &p_gf, &p_lim };
            try driver.launch(gfunc, .{ .grid = .{ m, 1, 1 }, .block = .{ 256, 1, 1 } }, &args, stream);
        } else {
            const h_buf = ws_addr + plan.h_offset;
            var p_z = z_addr;
            var p_h = h_buf;
            var p_rows = m;
            var p_pad = half;
            var p_hid = hidden;
            var p_gf = gate_first_u32;
            var p_lim = limit_f32;
            var args = [_]?*anyopaque{ &p_z, &p_h, &p_rows, &p_pad, &p_hid, &p_gf, &p_lim };
            const gx = types.ceilDiv((m * hidden) / 16, 256);
            try driver.launch(gfunc, .{ .grid = .{ @max(1, gx), 1, 1 }, .block = .{ 256, 1, 1 } }, &args, stream);
            try launchQuantizeFp8RowwiseBf16(dev_id, h_buf, p.h_out.dl.addr(), p.h_scale_out.dl.addr(), m, hidden, stream);
        }
    } else {
        const code_width = lastDim(p.h_out.dl);
        const scale_width: u32 = if (recipe == .mxfp8)
            (code_width / 128) * 128
        else
            4 * types.ceilDiv(hidden, 512) * 128;
        var p_z = z_addr;
        var p_codes = p.h_out.dl.addr();
        var p_sc = p.h_scale_out.dl.addr();
        var p_rows = m;
        var p_pad = half;
        var p_hid = hidden;
        var p_cw = code_width;
        var p_sw = scale_width;
        var p_gf = gate_first_u32;
        var p_lim = limit_f32;
        var args = [_]?*anyopaque{
            &p_z, &p_codes, &p_sc, &p_rows, &p_pad, &p_hid, &p_cw, &p_sw, &p_gf, &p_lim,
        };
        const gx = types.ceilDiv((types.alignUp(m, 128) * scale_width) / 16, 256);
        try driver.launch(gfunc, .{ .grid = .{ @max(1, gx), 1, 1 }, .block = .{ 256, 1, 1 } }, &args, stream);
    }
}

pub fn launchGemmMxfp8QkRmsNormRope(p: GemmMxfp8QkRmsNormRopeParams, stream: bind.CUstream) !void {
    if (!p.a.dl.isCuda() or !p.b.dl.isCuda() or !p.q_out.dl.isCuda() or !p.kv_out.dl.isCuda()) return error.ExpectedCudaTensor;
    const dev_id = p.a.dl.device.device_id;
    const dev = try device.getInfo(dev_id);

    const m = prodLeadingDims(p.a.dl);
    const k = lastDim(p.a.dl);
    const attn_dim = lastDim(p.q_out.dl);
    const head_dim: u32 = @intCast(p.head_dim);
    if (m == 0 or attn_dim == 0 or k == 0) return;

    const rope_width: u32 = if (p.rope.dl.ndim >= 4)
        @intCast(p.rope.dl.dim(@intCast(p.rope.dl.ndim - 3)) * p.rope.dl.dim(@intCast(p.rope.dl.ndim - 2)) * 2)
    else
        head_dim;
    const scales_bf16: u32 = @intFromBool(p.qk_scales.dl.isBf16());
    const eps_f32: f32 = @floatCast(p.eps);

    const plan = try sel.selectGemmMxfp8QkRmsNormRope(dev, m, attn_dim, k, head_dim, p.z_out != null, p.fast_accum);
    const ws_addr = try requireWorkspace(p.workspace, plan.total_workspace_bytes);

    if (plan.fused) {
        if (dev.cc_major == 8) {
            const sp = plan.sm89_plan.?;
            const tiles = sp.tiles_m * sp.tiles_n;
            const use_sk = sp.data_parallel_tiles < tiles;
            const partials_addr: u64 = if (use_sk) ws_addr else 0;
            const counters_addr: u64 = if (use_sk) ws_addr + sp.counters_offset else 0;
            if (use_sk) {
                try driver.memsetD32Async(counters_addr, 0, tiles - sp.data_parallel_tiles, stream);
            }
            const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
            var p_a = p.a.dl.addr();
            var p_b = p.b.dl.addr();
            var p_sa = p.a_scale.dl.addr();
            var p_sb = p.b_scale.dl.addr();
            var p_q = p.q_out.dl.addr();
            var p_kv = p.kv_out.dl.addr();
            var p_z = optMutAddr(p.z_out);
            var p_qks = p.qk_scales.dl.addr();
            var p_rope = p.rope.dl.addr();
            var p_ws = partials_addr;
            var p_cnt = counters_addr;
            var p_as = rowStrideElems(p.a.dl);
            var p_bs = rowStrideElems(p.b.dl);
            var p_sbf16 = scales_bf16;
            var p_m = m;
            var p_ad = attn_dim;
            var p_k = k;
            var p_rw = rope_width;
            var p_eps = eps_f32;
            var p_panel = sp.panel;
            var p_along_m = sp.along_m;
            var p_dp = sp.data_parallel_tiles;
            var args = [_]?*anyopaque{
                &p_a,   &p_b,    &p_sa, &p_sb,  &p_q,   &p_kv,    &p_z,
                &p_qks, &p_rope, &p_ws, &p_cnt, &p_as,  &p_bs,    &p_sbf16,
                &p_m,   &p_ad,   &p_k,  &p_rw,  &p_eps, &p_panel, &p_along_m,
                &p_dp,
            };
            try driver.launch(func, plan.launch, &args, stream);
            return;
        }
        if (dev.cc_major == 10) {
            const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
            const a_map = try tma.encode2D(tma.DATA_TYPE_UINT8, p.a.dl.addr(), m, k, k, 128, 128, tma.SWIZZLE_128B);
            const b_map = try tma.encode2D(tma.DATA_TYPE_UINT8, p.b.dl.addr(), 3 * attn_dim, k, k, 128, 128, tma.SWIZZLE_128B);
            const a_scale_map = try tma.encodeScaleAtoms(p.a_scale.dl.addr(), p.a_scale.dl.nbytes() / 512);
            const b_scale_map = try tma.encodeScaleAtoms(p.b_scale.dl.addr(), p.b_scale.dl.nbytes() / 512);
            var p_am = a_map;
            var p_bm = b_map;
            var p_asm = a_scale_map;
            var p_bsm = b_scale_map;
            var p_q = p.q_out.dl.addr();
            var p_kv = p.kv_out.dl.addr();
            var p_z = optMutAddr(p.z_out);
            var p_qks = p.qk_scales.dl.addr();
            var p_rope = p.rope.dl.addr();
            var p_sbf16 = scales_bf16;
            var p_m = m;
            var p_ad = attn_dim;
            var p_kb = types.ceilDiv(k, 128);
            var p_tm = types.ceilDiv(m, 256);
            var p_tn = types.ceilDiv(3 * attn_dim, 256);
            var p_rw = rope_width;
            var p_eps = eps_f32;
            var p_panel = plan.panel;
            var p_by_col = plan.by_columns;
            var args = [_]?*anyopaque{
                &p_am,   &p_bm,    &p_asm,    &p_bsm, &p_q,  &p_kv, &p_z,  &p_qks,
                &p_rope, &p_sbf16, &p_m,      &p_ad,  &p_kb, &p_tm, &p_tn, &p_rw,
                &p_eps,  &p_panel, &p_by_col,
            };
            try driver.launch(func, plan.launch, &args, stream);
            return;
        }
        const func = try registry.getOpsFunction(dev_id, plan.kernel_id);
        const map_a = try tma.encode2D(tma.DATA_TYPE_UINT8, p.a.dl.addr(), m, k, k, 128, 128, tma.SWIZZLE_128B);
        const map_b = try tma.encode2D(tma.DATA_TYPE_UINT8, p.b.dl.addr(), 3 * attn_dim, k, k, 256, 128, tma.SWIZZLE_128B);
        var p_ma = map_a;
        var p_mb = map_b;
        var p_q = p.q_out.dl.addr();
        var p_kv = p.kv_out.dl.addr();
        var p_z = optMutAddr(p.z_out);
        var p_sa = p.a_scale.dl.addr();
        var p_sb = p.b_scale.dl.addr();
        var p_qks = p.qk_scales.dl.addr();
        var p_rope = p.rope.dl.addr();
        var p_sbf16 = scales_bf16;
        var p_m = m;
        var p_ad = attn_dim;
        var p_k = k;
        var p_rw = rope_width;
        var p_eps = eps_f32;
        var p_panel = plan.panel;
        var p_by_col = plan.by_columns;
        var args = [_]?*anyopaque{
            &p_ma,     &p_mb,    &p_q, &p_kv, &p_z, &p_sa, &p_sb,  &p_qks,
            &p_rope,   &p_sbf16, &p_m, &p_ad, &p_k, &p_rw, &p_eps, &p_panel,
            &p_by_col,
        };
        try driver.launch(func, plan.launch, &args, stream);
        return;
    }

    const z_addr = if (p.z_out) |z| z.dl.addr() else ws_addr + plan.z_offset;
    var z_shape = [_]i64{ @intCast(m), @intCast(3 * attn_dim) };
    var z_strides = [_]i64{ @intCast(3 * attn_dim), 1 };
    const z_dl = bind.DLTensor{
        .data = @ptrFromInt(z_addr),
        .device = p.a.dl.device,
        .ndim = 2,
        .dtype = .{ .code = bind.kDLBfloat, .bits = 16, .lanes = 1 },
        .shape = &z_shape,
        .strides = &z_strides,
        .byte_offset = 0,
    };
    try launchGemmFp8WithPlan(
        dev_id,
        dev,
        plan.mm_plan.?,
        p.a,
        p.a_scale,
        p.b,
        p.b_scale,
        null,
        null,
        null,
        null,
        .{ .dl = &z_dl },
        ws_addr + plan.mm_ws_offset,
        stream,
    );

    const pfunc = try registry.getOpsFunction(dev_id, plan.prep_kernel_id);
    var p_z = z_addr;
    var p_q = p.q_out.dl.addr();
    var p_kv = p.kv_out.dl.addr();
    var p_qks = p.qk_scales.dl.addr();
    var p_sbf16 = scales_bf16;
    var p_rope = p.rope.dl.addr();
    var p_rows = m;
    var p_ad = attn_dim;
    var p_rw = rope_width;
    var p_eps = eps_f32;
    var args = [_]?*anyopaque{
        &p_z, &p_q, &p_kv, &p_qks, &p_sbf16, &p_rope, &p_rows, &p_ad, &p_rw, &p_eps,
    };
    const gx = types.ceilDiv((m * 3 * attn_dim) / 8, 256);
    try driver.launch(pfunc, .{ .grid = .{ @max(1, gx), 1, 1 }, .block = .{ 256, 1, 1 } }, &args, stream);
}
