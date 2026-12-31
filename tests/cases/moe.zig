const std = @import("std");
const host = @import("host");
const moe = host.ops.moe;
const kc = @import("../kernel_case.zig");
const ib = @import("../input_builder.zig");
const tol = @import("tolerance");
const fixed = kc.Axis.fixed;
const exact: kc.OutputTolerance = .{ .default = .bitwise };
const bf: kc.OutputTolerance = .{ .default = tol.tol_gemm_bf16.default };
const mx: kc.OutputTolerance = .{ .default = tol.tol_gemm_fp8.default };
const inf = std.math.inf(f64);

fn projection(comptime id: []const u8, comptime p: u32, comptime n: u32, comptime k: u32, comptime offsets: []const u32, comptime dynamic: bool) kc.KernelCase(moe.grouped_gemm_bf16.Params) {
    return .{
        .id = "grouped_gemm_bf16_" ++ id,
        .benchmark = dynamic,
        .dynamic_group = if (dynamic) "grouped_gemm_bf16_3x256x128" else null,
        .inputs = .{
            .a = ib.gaussian(.{ if (dynamic) kc.Axis.dynamic("p", p, .{ .min = 128, .max = 1024, .multiple_of = 128 }) else fixed(p), fixed(k) }, .bf16, 0.125),
            .b = ib.gaussian(.{ fixed(offsets.len - 1), fixed(n), fixed(k) }, .bf16, 0.125),
            .offsets = ib.expertOffsets(offsets),
        },
        .outputs = .{ .out = .{ .compare_rows = offsets[offsets.len - 1] } },
        .tolerances = .{ .out = bf },
    };
}

pub const grouped_gemm_bf16_cases: []const kc.KernelCase(moe.grouped_gemm_bf16.Params) = &.{
    projection("empty_middle_3x384x256x128", 384, 256, 128, &.{ 0, 128, 128, 384 }, true),
    projection("aligned_3x512x256x128", 512, 256, 128, &.{ 0, 128, 256, 512 }, true),
    projection("ragged_5x456x136x72", 456, 136, 72, &.{ 0, 1, 130, 130, 257, 388 }, false),
    projection("single_3x256x128x128", 256, 128, 128, &.{ 0, 0, 127, 127 }, false),
    projection("empty_3x129x128x128", 129, 128, 128, &.{ 0, 0, 0, 0 }, false),
    routedProjection("grouped_gemm_bf16", 31),
    routedProjection("grouped_gemm_bf16", 2052),
};

fn halfView(comptime t: kc.TensorInput, comptime id: []const u8, comptime index: u64, comptime planes: u64) kc.TensorInput {
    const e = t.axes[0].extent;
    const h = t.axes[1].extent;
    const d = t.axes[2].extent;
    if (t.axes.len == 3) return ib.view(t, .{ .id = id, .shape = &.{ e, h * planes, d }, .offset = h * d * index, .strides = &.{ h * d * planes, d, 1 } });
    return ib.view(t, .{
        .id = id,
        .shape = &.{ e, h * planes, d, 32, 16 },
        .offset = h * d * index * 512,
        .strides = &.{ h * d * planes * 512, d * 512, 512, 16, 1 },
    });
}
fn gated(comptime tag: []const u8, comptime planes: u64, comptime reverse: bool, comptime gelu: bool) kc.KernelCase(moe.grouped_gemm_bf16_gated.Params) {
    const w = ib.gaussian(.{ fixed(3), fixed(136), fixed(128) }, .bf16, 0.25);
    const dyn = planes == 1;
    const p = if (std.mem.endsWith(u8, tag, "512")) 512 else 391;
    return .{
        .id = "grouped_gemm_bf16_gated_" ++ tag,
        .benchmark = true,
        .dynamic_group = if (dyn) "grouped_gemm_bf16_gated_silu" else null,
        .inputs = .{
            .a = ib.gaussian(.{ if (dyn) kc.Axis.dynamic("rows", p, .{ .min = 385, .max = 1024 }) else fixed(p), fixed(128) }, .bf16, 0.25),
            .w_gate = if (planes == 1) w else halfView(w, "w", if (reverse) planes - 1 else 0, planes),
            .w_up = if (planes == 1) w else halfView(w, "w", if (reverse) 0 else planes - 1, planes),
            .offsets = ib.expertOffsets(&.{ 0, 127, 129, 385 }),
            .activation = if (gelu) .gelu_tanh else .silu,
            .clamp_limit = if (gelu) inf else 0.5,
        },
        .outputs = .{ .out = .{ .compare_rows = 385 } },
        .tolerances = .{ .out = bf },
    };
}
pub const grouped_gemm_bf16_gated_cases: []const kc.KernelCase(moe.grouped_gemm_bf16_gated.Params) = &.{
    gated("silu_independent", 1, false, false),      gated("silu_independent_512", 1, false, false),    gated("silu_up_first", 2, true, false), gated("gelu_tanh_gate_first", 2, false, true), gated("gelu_tanh_gap", 3, true, true),
    routedProjection("grouped_gemm_bf16_gated", 31), routedProjection("grouped_gemm_bf16_gated", 2052),
};

const routes = [_]kc.Routing{
    .{ .tokens = 0, .experts = 3, .top_k = 2 },
    .{ .tokens = 1, .experts = 8, .top_k = 4 },
    .{ .tokens = 2, .experts = 3, .top_k = 2, .pattern = .tagged, .weights = .powers },
    .{ .tokens = 127, .experts = 8, .top_k = 4 },
    .{ .tokens = 128, .experts = 8, .top_k = 4 },
    .{ .tokens = 157, .experts = 8, .top_k = 4 },
    .{ .tokens = 129, .experts = 8, .top_k = 4 },
    .{ .tokens = 31, .experts = 32, .top_k = 8, .pattern = .concentrated },
    .{ .tokens = 31, .experts = 32, .top_k = 8 },
    .{ .tokens = 2052, .experts = 32, .top_k = 8 },
    .{ .tokens = 4612, .experts = 32, .top_k = 8 },
    .{ .tokens = 8196, .experts = 32, .top_k = 8 },
};
fn routingCases(comptime op: []const u8) []const kc.KernelCase(@field(moe, op).Params) {
    @setEvalBranchQuota(20_000_000);
    const combine = std.mem.eql(u8, op, "combine_tokens_bf16");
    const quant = std.mem.eql(u8, op, "dispatch_tokens_mxfp8");
    var cases: [routes.len]kc.KernelCase(@field(moe, op).Params) = undefined;
    for (routes, 0..) |r, i| {
        const d = fixed(if (r.experts == 32) 2560 else 256);
        const dynamic = r.tokens == 157 or r.tokens == 129;
        const t = if (dynamic) kc.Axis.dynamic("tokens", r.tokens, .{ .min = 129, .max = 256 }) else fixed(r.tokens);
        const order = ib.routing(r, .padded_order, t);
        const offsets = ib.routing(r, .padded_offsets, t);
        const q = ib.mxfp8Block32("x", .{ t, d }, 0.25);
        const u = r.fill(.padded_offsets, &.{});
        cases[i] = .{
            .id = std.fmt.comptimePrint("{s}_{s}_k{d}_{d}x{d}", .{ op, @tagName(r.pattern), r.top_k, r.tokens, d.extent }),
            .benchmark = r.experts == 32,
            .dynamic_group = if (dynamic) op ++ "_k4_d256" else null,
            .min_sm_arch = if (quant) 89 else 80,
            .inputs = if (combine) .{
                .y = ib.gaussian(.{ order.axes[0], d }, .bf16, 0.25),
                .gather_index = ib.routing(r, .gather_index, t),
                .padded_to_src = ib.routing(r, .padded_to_src, t),
                .combine_sorted = ib.routing(r, .combine_sorted, t),
                .top_k = r.top_k,
            } else if (quant) .{ .x = q.data, .x_scale = q.scale, .padded_order = order, .padded_offsets = offsets, .top_k = r.top_k } else .{ .x = ib.gaussian(.{ t, d }, .bf16, 0.25), .padded_order = order, .padded_offsets = offsets, .top_k = r.top_k },
            .outputs = if (combine) .{} else if (quant) .{ .out = .{ .compare_rows = u }, .scales_out = .{ .compare_rows = u / 128 } } else .{ .out = .{ .compare_rows = u } },
            .tolerances = if (quant) .{ .out = exact, .scales_out = .{ .default = .bitwise, .require_finite = false } } else .{ .out = exact },
        };
    }
    const final = cases;
    return &final;
}
pub const dispatch_tokens_bf16_cases = routingCases("dispatch_tokens_bf16");
pub const dispatch_tokens_mxfp8_cases = routingCases("dispatch_tokens_mxfp8");
pub const combine_tokens_bf16_cases = routingCases("combine_tokens_bf16");

fn mxCase(comptime glu: bool, comptime tag: []const u8, comptime p: u32, comptime n: u32, comptime planes: u32, comptime reverse: bool, comptime gelu: bool) kc.KernelCase(if (glu) moe.grouped_gemm_mxfp8_glu_quantize.Params else moe.grouped_gemm_mxfp8.Params) {
    const prefix = if (glu) "grouped_gemm_mxfp8_glu_quantize_" else "grouped_gemm_mxfp8_";
    const dynamic = planes == 1 and n == 256;
    const rows = if (dynamic) kc.Axis.dynamic("p", p, .{ .min = 256, .max = 1024 }) else fixed(p);
    const a = ib.mxfp8Block32("a", .{ rows, fixed(128) }, 0.125);
    const shape = .{ fixed(3), fixed(256), fixed(128) };
    const gate = ib.mxfp8Block32("gate", shape, 0.125);
    const up = ib.mxfp8Block32(if (planes == 1) "up" else "gate", shape, 0.125);
    const g = if (reverse) planes - 1 else 0;
    const u = if (reverse) 0 else planes - 1;
    const used = if (p < 256) 0 else if (p >= 512) 512 else 256;
    const offsets = ib.expertOffsets(&.{ 0, if (used == 0) 0 else 128, if (used == 0) 0 else 128, used });
    return .{
        .id = prefix ++ tag,
        .dynamic_group = if (dynamic) prefix ++ "d128" else null,
        .min_sm_arch = 89,
        .benchmark = true,
        .inputs = if (glu) .{
            .a = a.data,
            .w_gate = if (planes == 1) gate.data else halfView(gate.data, "gate", g, planes),
            .w_up = if (planes == 1) up.data else halfView(up.data, "gate", u, planes),
            .a_scale = a.scale,
            .gate_scale = if (planes == 1) gate.scale else halfView(gate.scale, "gate_scale", g, planes),
            .up_scale = if (planes == 1) up.scale else halfView(up.scale, "gate_scale", u, planes),
            .offsets = offsets,
            .activation = if (gelu) .geglu_tanh else .swiglu,
            .clamp_limit = if (gelu) inf else 0.25,
            .hidden = n,
        } else .{ .a = a.data, .b = gate.data, .a_scale = a.scale, .b_scale = gate.scale, .offsets = offsets },
        .outputs = if (glu) .{ .out = .{ .compare_rows = used }, .scales_out = .{ .compare_rows = used / 128 } } else .{ .out = .{ .last_extent = n, .compare_rows = used } },
        .tolerances = if (glu) .{
            .out = .{ .default = tol.tol_glu_codes.default },
            .scales_out = .{ .default = tol.tol_glu_scale_e8m0.default, .require_finite = false },
        } else .{ .out = mx },
    };
}
pub const grouped_gemm_mxfp8_cases: []const kc.KernelCase(moe.grouped_gemm_mxfp8.Params) = &.{
    mxCase(false, "aligned_384x256", 384, 256, 1, false, false), mxCase(false, "aligned_512x256", 512, 256, 1, false, false), mxCase(false, "tail_391x137", 391, 137, 1, false, false), mxCase(false, "empty_128x136", 128, 136, 1, false, false),
    routedProjection("grouped_gemm_mxfp8", 31),                  routedProjection("grouped_gemm_mxfp8", 2052),                routedProjection("grouped_gemm_mxfp8", 4612),             routedProjection("grouped_gemm_mxfp8", 8196),
};
pub const grouped_gemm_mxfp8_glu_quantize_cases: []const kc.KernelCase(moe.grouped_gemm_mxfp8_glu_quantize.Params) = &.{
    mxCase(true, "silu_384x256", 384, 256, 1, false, false),                mxCase(true, "silu_512x256", 512, 256, 1, false, false),
    mxCase(true, "silu_up_first_391x137", 391, 137, 2, true, false),        mxCase(true, "silu_padded_half_384x128", 384, 128, 1, false, false),
    mxCase(true, "gelu_tanh_gate_first_384x256", 384, 256, 2, false, true), mxCase(true, "gelu_tanh_gap_384x256", 384, 256, 3, true, true),
    routedProjection("grouped_gemm_mxfp8_glu_quantize", 31),                routedProjection("grouped_gemm_mxfp8_glu_quantize", 2052),
    routedProjection("grouped_gemm_mxfp8_glu_quantize", 4612),              routedProjection("grouped_gemm_mxfp8_glu_quantize", 8196),
};

fn routedProjection(comptime op: []const u8, comptime t: u32) kc.KernelCase(@field(moe, op).Params) {
    const quant = std.mem.indexOf(u8, op, "mxfp8") != null;
    const glu = std.mem.endsWith(u8, op, "gated") or std.mem.endsWith(u8, op, "quantize");
    const p = 8 * t + 32 * 128;
    const stride = std.mem.alignForward(u32, (8 * t + 31) / 32, 128);
    if (std.mem.alignForward(u32, (8 * t) / 32, 128) != stride) {
        @compileError("routedProjection requires balanced expert counts to round to one uniform stride");
    }
    const used = stride * 32;
    const n = if (glu) 1280 else 2560;
    const k = if (glu) 2560 else 1280;
    var off: [33]u32 = undefined;
    for (&off, 0..) |*o, i| o.* = i * stride;
    const boundaries = off;
    const offsets = ib.expertOffsets(&boundaries);
    const x_shape = .{ fixed(p), fixed(k) };
    const w_shape = .{ fixed(32), fixed(n), fixed(k) };
    const a = ib.mxfp8Block32("a", x_shape, 0.125);
    const w = ib.mxfp8Block32("w", w_shape, 0.03125);
    const up = ib.mxfp8Block32("up", w_shape, 0.03125);
    return .{
        .id = std.fmt.comptimePrint("{s}_k8_t{d}_32x{d}x{d}x{d}", .{ op, t, p, n, k }),
        .benchmark = true,
        .min_sm_arch = if (quant) 89 else 80,
        .inputs = if (quant and glu) .{
            .a = a.data,
            .a_scale = a.scale,
            .w_gate = w.data,
            .gate_scale = w.scale,
            .w_up = up.data,
            .up_scale = up.scale,
            .offsets = offsets,
            .activation = .swiglu,
            .clamp_limit = 16,
            .hidden = n,
        } else if (quant) .{
            .a = a.data,
            .a_scale = a.scale,
            .b = w.data,
            .b_scale = w.scale,
            .offsets = offsets,
        } else if (glu) .{
            .a = ib.gaussian(x_shape, .bf16, 0.125),
            .w_gate = ib.gaussian(w_shape, .bf16, 0.03125),
            .w_up = ib.gaussian(w_shape, .bf16, 0.03125),
            .offsets = offsets,
            .activation = .silu,
            .clamp_limit = 16,
        } else .{
            .a = ib.gaussian(x_shape, .bf16, 0.125),
            .b = ib.gaussian(w_shape, .bf16, 0.03125),
            .offsets = offsets,
        },
        .outputs = if (quant and glu) .{
            .out = .{ .compare_rows = used },
            .scales_out = .{ .compare_rows = used / 128 },
        } else .{ .out = .{ .last_extent = if (quant) n else null, .compare_rows = used } },
        .tolerances = if (quant and glu) .{
            .out = .{ .default = tol.tol_glu_codes.default },
            .scales_out = .{ .default = tol.tol_glu_scale_e8m0.default, .require_finite = false },
        } else .{ .out = if (quant) mx else bf },
    };
}

fn cyclic(comptime axes: anytype, comptime n: u32) kc.TensorInput {
    return .{ .axes = &axes, .element_type = .i32, .init = .{ .cyclic_i32 = n } };
}

const SelectCase = struct {
    t: u32,
    e: u32,
    k: u32,
    mode: moe.ScoreMode = .sigmoid_renorm,
    groups: u32 = 1,
    value: ?f32 = null,
    mean: f32 = 0,
    rows: u32 = 0,
    scale: f64 = 1.0,
    dynamic_group: ?[]const u8 = null,
};

pub const select_experts_cases = blk: {
    @setEvalBranchQuota(100000);
    const specs = [_]SelectCase{
        .{ .t = 31, .e = 32, .k = 8, .rows = 2, .dynamic_group = "select_experts_sigmoid_renorm_k8" },
        .{ .t = 2052, .e = 32, .k = 8, .rows = 2, .dynamic_group = "select_experts_sigmoid_renorm_k8" },
        .{ .t = 1, .e = 384, .k = 6, .mode = .sqrtsoftplus_renorm, .scale = 1.5 },
        .{ .t = 4096, .e = 384, .k = 6, .mode = .sqrtsoftplus_renorm, .scale = 1.5 },
        .{ .t = 1, .e = 512, .k = 8, .groups = 8, .scale = 2.5 },
        .{ .t = 4096, .e = 512, .k = 8, .groups = 8, .scale = 2.5 },
        .{ .t = 1, .e = 512, .k = 10 },
        .{ .t = 4096, .e = 512, .k = 10 },
        .{ .t = 1, .e = 896, .k = 16 },
        .{ .t = 4096, .e = 896, .k = 16 },
        .{ .t = 32, .e = 384, .k = 8, .groups = 8, .dynamic_group = "select_experts_group_e384" },
        .{ .t = 96, .e = 384, .k = 8, .groups = 8, .dynamic_group = "select_experts_group_e384" },
        .{ .t = 3, .e = 384, .k = 6, .groups = 8, .value = 0 },
        .{ .t = 17, .e = 384, .k = 6, .groups = 8, .rows = 3 },
        .{ .t = 4, .e = 32, .k = 8, .value = -100 },
        .{ .t = 5, .e = 128, .k = 4, .value = 50, .mode = .sqrtsoftplus_renorm },
        .{ .t = 130, .e = 2, .k = 2, .mean = -15, .mode = .sqrtsoftplus_renorm },
        .{ .t = 13, .e = 71, .k = 2, .mode = .softmax, .rows = 3 },
        .{ .t = 0, .e = 32, .k = 2, .mode = .softmax },
        .{ .t = 7, .e = 1024, .k = 32, .mode = .softmax_renorm },
        .{ .t = 9, .e = 1, .k = 1, .mode = .softmax_renorm },
    };
    var list: [specs.len]kc.KernelCase(moe.select_experts.Params) = undefined;
    for (specs, 0..) |s, i| {
        const dynamic = s.dynamic_group != null;
        const t = if (dynamic) kc.Axis.dynamic("tokens", s.t, .{ .min = 2, .max = 4096 }) else fixed(s.t);
        const e = fixed(s.e);
        list[i] = .{
            .id = std.fmt.comptimePrint("select_experts_{s}{s}_k{d}_{d}x{d}", .{ @tagName(s.mode), if (s.groups > 1) "_group_top2_sum" else "", s.k, s.t, s.e }),
            .benchmark = i < 10,
            .dynamic_group = s.dynamic_group,
            .inputs = .{
                .logits = if (s.value) |v| ib.constantF32(.{ t, e }, v) else ib.gaussianMeanStd(.{ t, e }, .f32, s.mean, 1),
                .bias = if (s.value != null) null else if (s.rows != 0) ib.gaussian(.{ fixed(s.rows), e }, .f32, 0.03) else ib.gaussian(.{e}, .f32, 0.03),
                .bias_rows = if (s.rows != 0) cyclic(.{t}, s.rows) else null,
                .expert_scale = if (s.rows != 0) ib.positiveScale(.{e}, .f32) else null,
                .top_k = s.k,
                .score_mode = s.mode,
                .n_group = s.groups,
                .topk_group = if (s.groups > 1) 4 else 1,
                .route_scale = s.scale,
                .eps = 1e-20,
            },
            .outputs = .{},
            .tolerances = .{ .expert_ids = exact, .combine_weights = .{ .default = .{ .atol_rtol = .{ .atol = 1e-5, .rtol = 1e-5 } } } },
        };
    }
    const final = list;
    break :blk @as([]const kc.KernelCase(moe.select_experts.Params), &final);
};

const SortCase = struct {
    t: u32,
    e: u32,
    k: u32,
    rows: u32 = 0,
    start: i64 = -1,
    ragged: bool = false,
    skew: bool = false,
    dynamic_group: ?[]const u8 = null,
};
pub const sort_routing_cases = blk: {
    @setEvalBranchQuota(100000);
    const specs = [_]SortCase{
        .{ .t = 31, .e = 32, .k = 8, .rows = 2, .dynamic_group = "sort_routing_align128_k8" },
        .{ .t = 2052, .e = 32, .k = 8, .rows = 2, .dynamic_group = "sort_routing_align128_k8" },
        .{ .t = 1, .e = 384, .k = 6 },
        .{ .t = 4096, .e = 384, .k = 6 },
        .{ .t = 1, .e = 512, .k = 8 },
        .{ .t = 4096, .e = 512, .k = 8 },
        .{ .t = 1, .e = 512, .k = 10 },
        .{ .t = 4096, .e = 512, .k = 10 },
        .{ .t = 1, .e = 896, .k = 16 },
        .{ .t = 4096, .e = 896, .k = 16 },
        .{ .t = 0, .e = 32, .k = 2, .rows = 3 },
        .{ .t = 128, .e = 128, .k = 4, .skew = true },
        .{ .t = 129, .e = 128, .k = 4, .skew = true },
        .{ .t = 64, .e = 128, .k = 4, .skew = true, .rows = 4 },
        .{ .t = 257, .e = 128, .k = 4, .skew = true, .rows = 4 },
        .{ .t = 31, .e = 64, .k = 4, .ragged = true, .dynamic_group = "sort_routing_unaligned_k4" },
        .{ .t = 257, .e = 64, .k = 4, .ragged = true, .dynamic_group = "sort_routing_unaligned_k4" },
        .{ .t = 128, .e = 256, .k = 4, .start = 5, .ragged = true, .rows = 4 },
        .{ .t = 129, .e = 256, .k = 4, .start = 5, .ragged = true, .rows = 4 },
        .{ .t = 16, .e = 1024, .k = 32, .rows = 8 },
        .{ .t = 29, .e = 1024, .k = 32, .rows = 8 },
        .{ .t = 16, .e = 64, .k = 40 },
        .{ .t = 73, .e = 37, .k = 7, .start = 3, .rows = 3 },
    };
    var list: [specs.len]kc.KernelCase(moe.sort_routing.Params) = undefined;
    for (specs, 0..) |s, i| {
        const dynamic = s.dynamic_group != null;
        const t = if (dynamic) kc.Axis.dynamic("tokens", s.t, .{ .min = 2, .max = 4096 }) else fixed(s.t);
        const shape = .{ t, fixed(s.k) };
        list[i] = .{
            .id = std.fmt.comptimePrint("sort_routing_{s}{s}_k{d}_{d}x{d}", .{ if (s.ragged) "unaligned" else "align128", if (s.skew and s.rows != 0) "_skew_rows" else "", s.k, s.t, s.e }),
            .benchmark = i < 10,
            .dynamic_group = s.dynamic_group,
            .inputs = .{
                .expert_ids = if (s.skew) ib.constantI32(shape, 7) else cyclic(shape, s.e),
                .combine_weights = ib.gaussian(shape, .f32, 0.5),
                .bias_rows = if (s.rows != 0) cyclic(.{t}, s.rows) else null,
                .num_experts = s.e,
                .pad_align = if (s.ragged) .unaligned else .align128,
                .expert_start = s.start,
                .num_bias_rows = s.rows,
            },
            .outputs = .{ .row_counts = .{ .presence = if (s.rows != 0) .requested else .omitted } },
            .tolerances = .{ .padded_order = exact, .padded_offsets = exact, .gather_index = exact, .padded_to_src = exact, .combine_sorted = exact, .counts = exact, .row_counts = if (s.rows != 0) exact else null },
        };
    }
    const final = list;
    break :blk @as([]const kc.KernelCase(moe.sort_routing.Params), &final);
};
