const std = @import("std");
const host = @import("host");
const configs = @import("configs");
const dt = host.device_table;
const selection = @import("root.zig").selection;
const gemmFp8PlanIsSplitK = @import("root.zig").gemmFp8PlanIsSplitK;
const validateRuntimeScale = @import("root.zig").validateRuntimeScale;
const requiredBScaleAlign = @import("root.zig").requiredBScaleAlign;
const sm120TailScaleAOffset = @import("root.zig").sm120TailScaleAOffset;
const offset = @import("root.zig").offset;
const optMutAddr = @import("root.zig").optMutAddr;
const requireWorkspaceSlice = @import("root.zig").requireWorkspaceSlice;
const prodLeadingDims = @import("root.zig").prodLeadingDims;
const lastDim = @import("root.zig").lastDim;
const checkedFlattenedRowStride = @import("root.zig").checkedFlattenedRowStride;
const isScale4DAtom = @import("root.zig").isScale4DAtom;
const checkedScaleRowsCols = @import("root.zig").checkedScaleRowsCols;
const Sm89Workspace = @import("root.zig").Sm89Workspace;
const fp8Map = @import("root.zig").fp8Map;
const scaleMap = @import("root.zig").scaleMap;
const launchProduct = @import("root.zig").launchProduct;
const project = @import("root.zig").project;
const workspaceBytes = @import("root.zig").workspaceBytes;

pub const GemmGluQuantizeParams = struct {
    a: host.Tensor,
    w1: host.Tensor,
    a_scale: host.Tensor,
    w1_scale: host.Tensor,
    format: selection.Fp8Format,
    activation: selection.GluActivation,
    gate_first: bool,
    clamp_limit: f64,
    hidden: host.Dim,
    fast_accum: bool,
    h_out: host.MutTensor,
    h_scale_out: host.MutTensor,
    z_out: ?host.MutTensor,
    workspace: ?host.MutTensor,
};

pub const gemm_glu_quantize = GluProjection(false);
pub const gemm_glu_quantize_views = GluProjection(true);

fn GluProjection(comptime views: bool) type {
    return struct {
        pub const Params = if (views) struct {
            a: host.Tensor,
            w1: host.Tensor,
            w_up: host.Tensor,
            a_scale: host.Tensor,
            w1_scale: host.Tensor,
            up_scale: host.Tensor,
            format: selection.Fp8Format,
            activation: selection.GluActivation,
            gate_first: bool,
            clamp_limit: f64,
            hidden: host.Dim,
            fast_accum: bool,
            h_out: host.MutTensor,
            h_scale_out: host.MutTensor,
            z_out: ?host.MutTensor,
            workspace: ?host.MutTensor,
        } else GemmGluQuantizeParams;
        pub const layout_branches = .{
            .z_out = host.LayoutBranch.presence,
        };

        const Request = struct {
            format: selection.Fp8Format,
            act: selection.GluActivation,
            m: u32,
            half: u32,
            hidden: u32,
            k: u32,
            has_z: bool,
            fast: bool,
            views_flag: bool,
            budget: u64,
        };
        fn select(dev: dt.DeviceInfo, req: Request) !selection.ProjectionPlan {
            return selection.selectGemmGluQuantizeEx(dev, req.format, req.act, req.m, req.half, req.hidden, req.k, req.has_z, req.fast, req.views_flag, req.budget);
        }
        pub const Workspace = struct {
            pub fn exactBytes(dev: host.DeviceInfo, w: anytype) !u64 {
                if (w.m == 0 or w.half == 0 or w.hidden == 0 or w.k == 0) return 0;

                return workspaceBytes(select(dev, .{
                    .format = w.format,
                    .act = w.activation,
                    .m = try dt.toU32(w.m),
                    .half = try dt.toU32(w.half),
                    .hidden = try dt.toU32(w.hidden),
                    .k = try dt.toU32(w.k),
                    .has_z = w.has_z,
                    .fast = w.fast_accum,
                    .views_flag = views,
                    .budget = std.math.maxInt(u64),
                }));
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
                const mm_bytes = @import("root.zig").gemmFp8WorkspaceBoundBytes(eval, w.m, if (views) w.half else two_half);
                return eval.add(eval.add(z_bytes, h_bytes), mm_bytes);
            }
        };

        pub fn layouts(
            eval: anytype,
            args: host.LayoutArgs(@TypeOf(eval.*), Params),
        ) !host.LayoutResults(@TypeOf(eval.*), Params) {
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
            if (args.format == .fp8_block128_e8m0 or args.format == .fp8_block128_f32) {
                try eval.requireDivisible(k, 128, error.InvalidShape);
            }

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

        pub fn workCounts(p: Params) !host.WorkCounts {
            if (p.a.dl.ndim != 2 or p.w1.dl.ndim != 2) return error.InvalidRank;
            const m = try host.layout.checkedLeadingAxisProductDL(p.a.dl);
            const k = try host.layout.checkedLastAxisDL(p.a.dl);
            const half = (try host.layout.checkedLeadingAxisProductDL(p.w1.dl)) / (if (views) @as(u64, 1) else 2);
            const cm = host.layout.checkedMulU64;
            const ca = host.layout.checkedAddU64;
            const base_read = try ca(
                try ca(try p.a.dl.checkedNbytes(), try p.w1.dl.checkedNbytes()),
                try ca(try p.a_scale.dl.checkedNbytes(), try p.w1_scale.dl.checkedNbytes()),
            );
            const read_bytes = if (views)
                try ca(base_read, try ca(try p.w_up.dl.checkedNbytes(), try p.up_scale.dl.checkedNbytes()))
            else
                base_read;
            const write_bytes = try ca(
                try ca(try p.h_out.dl.checkedNbytes(), try p.h_scale_out.dl.checkedNbytes()),
                try host.layout.checkedOptionalMutBytesDL(p.z_out),
            );
            return .{
                .flop_count = try cm(try cm(try cm(4, m), half), k),
                .read_bytes = read_bytes,
                .write_bytes = write_bytes,
                .compute_unit = if (p.format == .mxfp8) .mxfp8_tensor_core else .fp8_tensor_core,
            };
        }

        pub fn isSplitK(dev: host.DeviceInfo, p: Params, max_workspace_bytes: u64) bool {
            const m = prodLeadingDims(p.a.dl);
            const k = lastDim(p.a.dl);
            const half = prodLeadingDims(p.w1.dl) / (if (views) @as(u32, 1) else 2);
            if (m == 0 or half == 0 or k == 0 or @backingInt(p.hidden) <= 0) return false;
            const hidden: u32 = @intCast(@backingInt(p.hidden));
            const choice = select(dev, .{
                .format = p.format,
                .act = p.activation,
                .m = m,
                .half = half,
                .hidden = hidden,
                .k = k,
                .has_z = p.z_out != null,
                .fast = p.fast_accum,
                .views_flag = views,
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
            half: u32,
            hidden: u32,
        };
        pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
            if (!p.a.dl.isCuda() or !p.w1.dl.isCuda() or !p.h_out.dl.isCuda() or !p.h_scale_out.dl.isCuda()) return error.ExpectedCudaTensor;
            const dev_id = p.a.dl.device.device_id;
            if (p.w1.dl.device.device_id != dev_id or p.h_out.dl.device.device_id != dev_id or p.h_scale_out.dl.device.device_id != dev_id) {
                return error.DeviceMismatch;
            }
            if (p.a.dl.ndim != 2 or p.w1.dl.ndim != 2 or p.h_out.dl.ndim != 2) return error.InvalidRank;
            if (views and p.w_up.dl.ndim != 2) return error.InvalidRank;
            if (p.activation == .geglu_tanh and !(std.math.isPositiveInf(p.clamp_limit) or std.math.isNan(p.clamp_limit))) {
                return error.GegluForbidsClamp;
            }
            const dev = env.dev;
            const m = try dt.toU32(try host.layout.checkedLeadingAxisProductDL(p.a.dl));
            const k = try dt.toU32(try host.layout.checkedLastAxisDL(p.a.dl));
            const w1_rows = try p.w1.dl.checkedDim(0);
            if (!views and w1_rows % 2 != 0) return error.InvalidShape;
            const half = try dt.toU32(w1_rows / (if (views) @as(u64, 1) else 2));
            try validateGluScale(dev_id, p.a_scale, p.format, try p.a.dl.checkedDim(0), k, true);
            try validateGluScale(dev_id, p.w1_scale, p.format, w1_rows, k, false);
            if (views) {
                if (p.z_out != null or !p.gate_first) return error.UnsupportedOptions;
                if (!p.w_up.dl.isCuda()) return error.ExpectedCudaTensor;
                if (p.w_up.dl.device.device_id != dev_id) return error.DeviceMismatch;
                inline for (.{ p.a, p.w1, p.w_up }) |t| {
                    if ((try t.dl.checkedNumel()) != 0) {
                        const d0 = try t.dl.checkedDim(0);
                        const s0 = try t.dl.checkedStride(0);
                        const s1 = try t.dl.checkedStride(1);
                        if (s1 != 1 or (d0 > 1 and s0 < k) or (d0 > 1 and s0 % 16 != 0) or (try t.dl.checkedAddr()) % 16 != 0) return error.InvalidStride;
                        _ = try dt.toU32(s0);
                    }
                }
                if (w1_rows > 1 and (try p.w1.dl.checkedStride(0)) != (try p.w_up.dl.checkedStride(0))) return error.InvalidStride;
                if ((try p.w1_scale.dl.checkedNumel()) != (try p.up_scale.dl.checkedNumel())) return error.InvalidScaleShape;
                try validateGluScale(dev_id, p.up_scale, p.format, try p.w_up.dl.checkedDim(0), k, false);
            }
            if (@backingInt(p.hidden) <= 0) return error.InvalidHidden;
            const hidden = try dt.toU32(@intCast(@backingInt(p.hidden)));
            if (m == 0 or half == 0 or k == 0) return null;
            if (k % 16 != 0) return error.InvalidShape;
            if (p.a.dl.data == null or p.w1.dl.data == null or p.h_out.dl.data == null or p.h_scale_out.dl.data == null) return error.NullPointer;
            const a_stride = try checkedFlattenedRowStride(p.a.dl);
            const b_stride = try checkedFlattenedRowStride(p.w1.dl);
            if (a_stride % 16 != 0) return error.InvalidStride;
            if (b_stride % 16 != 0) return error.InvalidStride;
            if (!dt.isAligned(try p.a.dl.checkedAddr(), 16) or !dt.isAligned(try p.w1.dl.checkedAddr(), 16)) return error.AlignmentRequired;
            if (views) {
                if (p.w_up.dl.data == null) return error.NullPointer;
                if (!dt.isAligned(try p.w_up.dl.checkedAddr(), 16)) return error.AlignmentRequired;
                if ((try checkedFlattenedRowStride(p.w_up.dl)) % 16 != 0) return error.InvalidStride;
            }
            if (p.format == .fp8_rowwise and !p.h_scale_out.dl.isContiguous()) return error.ExpectedContiguous;

            const ws_slice = env.workspace;
            const choice = try select(dev, .{
                .format = p.format,
                .act = p.activation,
                .m = m,
                .half = half,
                .hidden = hidden,
                .k = k,
                .has_z = p.z_out != null,
                .fast = p.fast_accum,
                .views_flag = views,
                .budget = ws_slice.bytes,
            });
            const w1_rows_u32 = try dt.toU32(w1_rows);
            const up_scale_opt: ?host.Tensor = if (views) p.up_scale else null;
            if (choice.sm89_plan) |sp| {
                if (sp.scaling == .mxfp8) {
                    try @import("root.zig").validatePackedScaleLayout(.mxfp8, false, p.a_scale.dl, p.w1_scale.dl, up_scale_opt, m, w1_rows_u32, k);
                }
                const block = sp.scaling.isBlock128();
                const atom = block and isScale4DAtom(p.a_scale);
                if (atom) {
                    try @import("root.zig").validateSwizzledAtomPitch(p.a_scale.dl, dt.ceilDiv(m, 128), dt.ceilDiv(k, 512));
                }
                _ = try checkedScaleRowsCols(p.a_scale, k, block, atom);
                _ = try checkedScaleRowsCols(p.w1_scale, k, block, false);
                if (views) _ = try checkedScaleRowsCols(p.up_scale, k, block, false);
                if (!views and b_stride != k) return error.InvalidStride;
            } else if (choice.mm_plan != null and choice.mm_plan.?.sm89_plan != null) {
                const sp = choice.mm_plan.?.sm89_plan.?;
                if (sp.scaling == .mxfp8) {
                    try @import("root.zig").validatePackedScaleLayout(.mxfp8, false, p.a_scale.dl, p.w1_scale.dl, up_scale_opt, m, w1_rows_u32, k);
                }
                const block = sp.scaling.isBlock128();
                const atom = block and isScale4DAtom(p.a_scale);
                if (atom) {
                    try @import("root.zig").validateSwizzledAtomPitch(p.a_scale.dl, dt.ceilDiv(m, 128), dt.ceilDiv(k, 512));
                }
                _ = try checkedScaleRowsCols(p.a_scale, k, block, atom);
                _ = try checkedScaleRowsCols(p.w1_scale, k, block, false);
                if (views) _ = try checkedScaleRowsCols(p.up_scale, k, block, false);
            } else {
                // Non-SM89 fused/composed paths take packed scales with fixed K pitch and no stride parameters.
                try @import("root.zig").validatePackedScaleLayout(p.format, false, p.a_scale.dl, p.w1_scale.dl, up_scale_opt, m, w1_rows_u32, k);
            }
            if (choice.mm_plan) |mm| {
                const b_align = requiredBScaleAlign(mm);
                if (!dt.isAligned(try p.w1_scale.dl.checkedAddr(), b_align)) return error.AlignmentRequired;
                if (views and !dt.isAligned(try p.up_scale.dl.checkedAddr(), b_align)) return error.AlignmentRequired;
            }
            const ka = configs.kernel_abi;
            if (choice.kernel == .sm120_glu and p.format == .mxfp8) {
                const s_align = ka.pointerAlign(configs.gemm.Sm120Glu(.mxfp8), "scale_b");
                if (!dt.isAligned(try p.a_scale.dl.checkedAddr(), s_align) or
                    !dt.isAligned(try p.w1_scale.dl.checkedAddr(), s_align) or
                    (views and !dt.isAligned(try p.up_scale.dl.checkedAddr(), s_align)))
                {
                    return error.AlignmentRequired;
                }
            }
            const h_out_align: u64 = if (choice.h_bytes != 0)
                ka.pointerAlign(configs.quantize.QuantizeRow, "codes")
            else switch (choice.kernel) {
                .composed => ka.pointerAlign(configs.activations.GluRowQuant, "codes"),
                .sm89_glu => if (p.format == .fp8_rowwise)
                    ka.pointerAlign(configs.gemm.Sm89Glu(.rowwise), "codes")
                else
                    ka.pointerAlign(configs.gemm.Sm89Glu(.mxfp8), "codes"),
                .sm90_glu => ka.pointerAlign(configs.gemm.Sm90Glu(f32, false), "codes"),
                .sm100_glu => ka.pointerAlign(configs.gemm.Sm100Glu, "codes"),
                .sm120_glu => if (p.format == .fp8_rowwise)
                    ka.pointerAlign(configs.gemm.Sm120Glu(.fp8_rowwise), "codes")
                else
                    ka.pointerAlign(configs.gemm.Sm120Glu(.mxfp8), "codes"),
                .sm89_qkv, .sm100_qkv, .sm120_qkv => unreachable,
            };
            if (!dt.isAligned(try p.h_out.dl.checkedAddr(), h_out_align)) return error.AlignmentRequired;
            const h_scale_align: u64 = switch (choice.kernel) {
                .composed => switch (p.format) {
                    .mxfp8, .fp8_block128_e8m0 => ka.pointerAlign(configs.activations.GluBlock(u8), "scales"),
                    .fp8_block128_f32 => ka.pointerAlign(configs.activations.GluBlock(f32), "scales"),
                    .fp8_rowwise => ka.pointerAlign(configs.activations.GluRowQuant, "scales"),
                },
                .sm100_glu => ka.pointerAlign(configs.gemm.Sm100Glu, "h_scales"),
                else => if (p.format == .fp8_rowwise or p.format == .fp8_block128_f32) @alignOf(f32) else 1,
            };
            if (!dt.isAligned(try p.h_scale_out.dl.checkedAddr(), h_scale_align)) return error.AlignmentRequired;
            if (p.z_out) |zo| {
                if (!zo.dl.isCuda()) return error.ExpectedCudaTensor;
                if (zo.dl.device.device_id != dev_id) return error.DeviceMismatch;
                if (zo.dl.data == null) return error.NullPointer;
                const z_align: u64 = switch (choice.kernel) {
                    .sm89_glu => ka.pointerAlign(configs.gemm.Sm89Glu(.mxfp8), "z_gate"),
                    .sm90_glu => ka.pointerAlign(configs.gemm.Sm90Glu(f32, false), "z"),
                    .sm100_glu => ka.pointerAlign(configs.gemm.Sm100Glu, "z"),
                    .sm120_glu => ka.pointerAlign(configs.gemm.Sm120Glu(.mxfp8), "z"),
                    .composed => 16,
                    .sm89_qkv, .sm100_qkv, .sm120_qkv => unreachable,
                };
                if (!dt.isAligned(try zo.dl.checkedAddr(), z_align)) return error.AlignmentRequired;
            }
            const ws = try requireWorkspaceSlice(ws_slice, choice.total_workspace_bytes);
            return .{
                .choice = choice,
                .ws = ws,
                .m = m,
                .k = k,
                .half = half,
                .hidden = hidden,
            };
        }
        pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
            const choice = exec.choice;
            const ws = exec.ws;
            const m = exec.m;
            const k = exec.k;
            const half = exec.half;
            const hidden = exec.hidden;
            const dev = ctx.device();
            if (!choice.fused) {
                if (views) {
                    var half_shape = [_]i64{ m, half };
                    const z_half_bytes: u64 = @as(u64, m) * half * 2;
                    const z_gate: host.DLTensor = .{
                        .data = @ptrFromInt(ws),
                        .device = p.a.dl.device,
                        .ndim = 2,
                        .dtype = .{ .code = host.layout.kDLBfloat, .bits = 16, .lanes = 1 },
                        .shape = &half_shape,
                        .strides = null,
                        .byte_offset = 0,
                    };
                    const z_up: host.DLTensor = .{
                        .data = @ptrFromInt(ws + z_half_bytes),
                        .device = p.a.dl.device,
                        .ndim = 2,
                        .dtype = .{ .code = host.layout.kDLBfloat, .bits = 16, .lanes = 1 },
                        .shape = &half_shape,
                        .strides = null,
                        .byte_offset = 0,
                    };
                    const scratch = ws + choice.scratchOffset();
                    try launchProduct(choice.mm_plan.?, .{
                        .a = p.a,
                        .b = p.w1,
                        .a_scale = p.a_scale,
                        .b_scale = p.w1_scale,
                        .out = .{ .dl = &z_gate },
                    }, scratch, ctx);
                    try launchProduct(choice.mm_plan.?, .{
                        .a = p.a,
                        .b = p.w_up,
                        .a_scale = p.a_scale,
                        .b_scale = p.up_scale,
                        .out = .{ .dl = &z_up },
                    }, scratch, ctx);

                    var h_size = [_]i64{@intCast(choice.h_bytes)};
                    const h: host.DLTensor = .{
                        .data = @ptrFromInt(ws + choice.z_bytes),
                        .device = p.a.dl.device,
                        .ndim = 1,
                        .dtype = .{ .code = host.layout.kDLUInt, .bits = 8, .lanes = 1 },
                        .shape = &h_size,
                        .strides = null,
                        .byte_offset = 0,
                    };
                    return @import("activations").glu_quantize.launchSplitComposed(.{
                        .z_gate = .{ .dl = &z_gate },
                        .z_up = .{ .dl = &z_up },
                        .format = p.format,
                        .activation = p.activation,
                        .clamp_limit = p.clamp_limit,
                        .hidden = p.hidden,
                        .h_out = p.h_out,
                        .h_scale_out = p.h_scale_out,
                        .workspace = if (choice.h_bytes > 0) .{ .dl = &h } else null,
                    }, ctx);
                }

                var shape = [_]i64{ m, 2 * half };
                const z = try project(choice, p, p.w1, p.w1_scale, &shape, ws, ctx);
                var h_size = [_]i64{@intCast(choice.h_bytes)};
                const h: host.DLTensor = .{
                    .data = @ptrFromInt(ws + choice.z_bytes),
                    .device = z.device,
                    .ndim = 1,
                    .dtype = .{ .code = host.layout.kDLUInt, .bits = 8, .lanes = 1 },
                    .shape = &h_size,
                    .strides = null,
                    .byte_offset = 0,
                };
                return @import("activations").glu_quantize.launchComposed(.{
                    .z = .{ .dl = &z },
                    .format = p.format,
                    .activation = p.activation,
                    .gate_first = p.gate_first,
                    .clamp_limit = p.clamp_limit,
                    .hidden = p.hidden,
                    .h_out = p.h_out,
                    .h_scale_out = p.h_scale_out,
                    .workspace = if (choice.h_bytes > 0) .{ .dl = &h } else null,
                }, ctx);
            }

            const codes = if (choice.h_bytes != 0) ws + choice.z_bytes else p.h_out.dl.addr();
            const scales = p.h_scale_out.dl.addr();
            const z = optMutAddr(p.z_out);
            const gate: u32 = @intFromBool(p.gate_first);
            const limit: f32 = @floatCast(p.clamp_limit);
            const a = p.a.dl.addr();
            const b = p.w1.dl.addr();
            const a_stride = try checkedFlattenedRowStride(p.a.dl);
            const b_stride = try checkedFlattenedRowStride(p.w1.dl);
            const sa = p.a_scale.dl.addr();
            const sb = p.w1_scale.dl.addr();
            switch (choice.kernel) {
                .sm89_glu => |kern| {
                    const sp = choice.sm89_plan.?;
                    const scratch = try Sm89Workspace.prepare(sp, ws + choice.scratchOffset(), ctx);
                    const block = sp.scaling.isBlock128();
                    const atom = block and isScale4DAtom(p.a_scale);
                    const x = try checkedScaleRowsCols(p.a_scale, k, block, atom);
                    const w = try checkedScaleRowsCols(p.w1_scale, k, block, false);
                    const wu_scale = if (views) try checkedScaleRowsCols(p.up_scale, k, block, false) else w;

                    const b2 = if (views) p.w_up.dl.addr() else b + @as(u64, half) * b_stride;
                    const sb2 = if (views) p.up_scale.dl.addr() else if (p.w1_scale.dl.numel() == 1) sb else sb + p.w1_scale.dl.nbytes() / 2;
                    const spans = if (p.format == .mxfp8) hidden / 128 else dt.ceilDiv(hidden, 512);
                    try ctx.launch(kern, choice.launch, .{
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
                        .a_stride = a_stride,
                        .b_stride = b_stride,
                        .sa_rows = x.rows,
                        .sa_blocks = x.blocks,
                        .sg_rows = w.rows,
                        .sg_blocks = w.blocks,
                        .su_rows = wu_scale.rows,
                        .su_blocks = wu_scale.blocks,
                        .a_scale_swizzled = @intFromBool(atom),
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
                    const a_map = try fp8Map(ctx, a, m, k, a_stride, 128);
                    const b_map = try fp8Map(ctx, b, 2 * half, k, b_stride, gen.resources().glu_b_map_rows);
                    try ctx.launch(kern, choice.launch, .{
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
                        .k_blocks = dt.ceilDiv(k, 128),
                        .scale_blocks = 4 * dt.ceilDiv(k, 512),
                        .gate_first = gate,
                        .limit = limit,
                        .panel = choice.panel,
                        .by_columns = choice.by_columns,
                    });
                },
                .sm100_glu => |kern| {
                    const gen = dev.smGen() orelse return error.UnsupportedOnArch;
                    const a_map = try fp8Map(ctx, a, m, k, a_stride, 128);
                    const b_map = try fp8Map(ctx, b, 2 * half, k, b_stride, gen.resources().glu_b_map_rows);
                    const stride = @as(u64, half) * 2;
                    const z_map = if (z != 0)
                        try ctx.encodeTma3D(host.tma.DATA_TYPE_BFLOAT16, z, m, 2, half, 2 * stride, stride, 32, 1, 64, host.tma.SWIZZLE_128B)
                    else
                        a_map;
                    try ctx.launch(kern, choice.launch, .{
                        .a_map = a_map,
                        .b_map = b_map,
                        .a_scale_map = try scaleMap(ctx, p.a_scale),
                        .b_scale_map = try scaleMap(ctx, p.w1_scale),
                        .z_map = z_map,
                        .codes = codes,
                        .h_scales = scales,
                        .z = z,
                        .rows = m,
                        .hidden = hidden,
                        .k_blocks = dt.ceilDiv(k, 128),
                        .tiles_m = dt.ceilDiv(m, 256),
                        .tiles_n = half / 128,
                        .b_blocks = half / 128,
                        .gate_first = gate,
                        .limit = limit,
                        .panel = choice.panel,
                        .by_columns = choice.by_columns,
                    });
                },
                .sm120_glu => |kern| {
                    const kl = dt.metadata(kern).launch;
                    const b_rows = kl.tile_n / 2;
                    const bands = dt.ceilDiv(m, 128);
                    const split_row = (bands - choice.tail_bands) * 128;
                    const main_m = @min(m, split_row);
                    const a_map = try fp8Map(ctx, a, main_m, k, a_stride, 128);
                    const b_hi = if (views) p.w_up.dl.addr() else b + @as(u64, half) * b_stride;
                    const b_hi_stride = if (views) try checkedFlattenedRowStride(p.w_up.dl) else b_stride;
                    const sb_hi = if (views)
                        p.up_scale.dl.addr()
                    else switch (p.format) {
                        .mxfp8 => sb + @as(u64, half / 128) * dt.ceilDiv(k, 128) * 512,
                        .fp8_block128_e8m0 => sb + @as(u64, half / 128) * (4 * dt.ceilDiv(k, 512)),
                        .fp8_block128_f32 => sb + @as(u64, half / 128) * (4 * dt.ceilDiv(k, 512)) * 4,
                        .fp8_rowwise => sb + @as(u64, half) * 4,
                    };
                    const b_map = try fp8Map(ctx, b, half, k, b_stride, b_rows);
                    const b_hi_map = try fp8Map(ctx, b_hi, half, k, b_hi_stride, b_rows);
                    try ctx.launch(kern, choice.launch, .{
                        .a_map = a_map,
                        .b_map = b_map,
                        .b_hi_map = b_hi_map,
                        .codes = codes,
                        .h_scales = scales,
                        .z = z,
                        .scale_a = sa,
                        .scale_b = sb,
                        .scale_b_hi = sb_hi,
                        .m = main_m,
                        .half = half,
                        .hidden = hidden,
                        .k = k,
                        .gate_first = gate,
                        .limit = limit,
                        .panel = choice.panel,
                        .by_columns = choice.by_columns,
                    });
                    if (choice.tail_kernel) |tail_proj| {
                        const tail_kern = tail_proj.sm120_glu;
                        const tail_kl = dt.metadata(tail_kern).launch;
                        const tail_b_rows = tail_kl.tile_n / 2;
                        const rows = m - split_row;
                        const sa_offset = sm120TailScaleAOffset(p.format, p.a_scale.dl, split_row);
                        const codes_offset: u64 = if (p.format == .fp8_rowwise)
                            @as(u64, split_row) * hidden * 2
                        else
                            @as(u64, split_row) * half;
                        const h_scales_offset: u64 = if (p.format == .fp8_rowwise)
                            0
                        else
                            @as(u64, split_row / 128) * (half / 128) * 512;
                        const z_bytes = @as(u64, split_row) * (2 * half) * 2;
                        const tail_a_map = try fp8Map(ctx, a + @as(u64, split_row) * a_stride, rows, k, a_stride, 128);
                        const tail_b_map = try fp8Map(ctx, b, half, k, b_stride, tail_b_rows);
                        const tail_b_hi_map = try fp8Map(ctx, b_hi, half, k, b_hi_stride, tail_b_rows);
                        try ctx.launch(tail_kern, choice.tail_launch, .{
                            .a_map = tail_a_map,
                            .b_map = tail_b_map,
                            .b_hi_map = tail_b_hi_map,
                            .codes = codes + codes_offset,
                            .h_scales = scales + h_scales_offset,
                            .z = offset(z, z_bytes),
                            .scale_a = sa + sa_offset,
                            .scale_b = sb,
                            .scale_b_hi = sb_hi,
                            .m = rows,
                            .half = half,
                            .hidden = hidden,
                            .k = k,
                            .gate_first = gate,
                            .limit = limit,
                            .panel = choice.tail_panel,
                            .by_columns = choice.tail_by_columns,
                        });
                    }
                },
                .composed, .sm89_qkv, .sm100_qkv, .sm120_qkv => unreachable,
            }
            if (choice.h_bytes != 0)
                try @import("quantize").launchQuantizeFp8RowwiseBf16(codes, p.h_out.dl.addr(), scales, m, hidden, ctx);
        }
    };
}

fn validateGluScale(dev_id: i32, s: host.Tensor, format: selection.Fp8Format, rows: u64, k: u64, input: bool) !void {
    const dl = s.dl;
    if (!dl.isCuda()) return error.ExpectedCudaTensor;
    if (dl.device.device_id != dev_id) return error.DeviceMismatch;
    if (format == .mxfp8 or format == .fp8_block128_e8m0) {
        if (!dl.isE8m0()) return error.InvalidScaleDtype;
    } else if (!dl.isF32()) {
        return error.InvalidScaleDtype;
    }
    if (rows == 0 or k == 0) return;
    try validateRuntimeScale(dev_id, dl);
    if (format == .fp8_rowwise) {
        if (!dl.isContiguous()) return error.InvalidStride;
        if (dl.numel() == 1) return;
        if ((dl.ndim != 1 and dl.ndim != 2) or dl.dim(0) != rows or dl.numel() != rows) return error.InvalidScaleShape;
    } else if (format == .mxfp8) {
        if (!dl.isContiguous()) return error.InvalidStride;
        const cols = dt.ceilDiv(k, 128);
        if (!isScale4DAtom(s) or dl.dim(0) != dt.ceilDiv(rows, 128) or dl.dim(1) != cols) return error.InvalidScaleShape;
    } else if (input) {
        if (k % 128 != 0) return error.InvalidShape;
        if (isScale4DAtom(s)) {
            if (!dl.isContiguous()) return error.InvalidStride;
            if (dl.dim(0) != dt.ceilDiv(rows, 128) or dl.dim(1) != dt.ceilDiv(k, 512)) return error.InvalidScaleShape;
        } else if (dl.ndim != 2 or dl.dim(0) != rows or dl.dim(1) != dt.ceilDiv(k, 128)) {
            return error.InvalidScaleShape;
        }
    } else {
        if (k % 128 != 0) return error.InvalidShape;
        if (!dl.isContiguous()) return error.InvalidStride;
        const k_swz = 4 * dt.ceilDiv(k, 512);
        const k_lin = dt.ceilDiv(k, 128);
        if (dl.ndim != 2 or dl.dim(0) != dt.ceilDiv(rows, 128) or (dl.dim(1) != k_swz and dl.dim(1) != k_lin)) {
            return error.InvalidScaleShape;
        }
    }
}
