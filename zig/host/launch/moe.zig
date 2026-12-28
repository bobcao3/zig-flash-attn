const std = @import("std");
const ops = @import("configs").ops;
const bind = @import("../abi/bind.zig");
const sel = @import("../select/moe.zig");
const types = @import("../select/types.zig");
const device = @import("../cuda/device.zig");
const registry = @import("../cuda/registry.zig");
const T = bind.Tensor;
const Y = bind.MutTensor;

fn checkVector(ev: anytype, x: anytype, v: anytype, comptime floats: bool) !void {
    try ev.requireSameCudaDevice(x, v);
    try ev.requireRank(v, 1);
    try ev.requireElement(v, if (floats) .f32 else .i32, error.InvalidDtype);
    try ev.requireExtentLe(ev.axis(v, 0), ev.constant(std.math.maxInt(i32)), error.ShapeOverflow);
}

fn checkScale(ev: anytype, x: anytype, s: anytype, comptime batched: bool) !void {
    const i = if (batched) 1 else 0;
    try ev.requireSameCudaDevice(x, s);
    try ev.requireElementIn(s, &.{ .u8, .e8m0 });
    try ev.requireRank(s, 4 + i);
    if (batched) try ev.requireExtentEq(ev.axis(x, 0), ev.axis(s, 0));
    try ev.requireExtentEq(ev.axis(s, i), ev.ceilDiv(ev.axis(x, i), ev.constant(128)));
    try ev.requireExtentEq(ev.axis(s, i + 1), ev.divExact(ev.lastAxis(x), ev.constant(128)));
    try ev.requireExtentEq(ev.axis(s, i + 2), ev.constant(32));
    try ev.requireExtentEq(ev.axis(s, i + 3), ev.constant(16));
}

fn contiguous(t: anytype, alignment: u64) !void {
    if (!t.dl.isContiguous()) return error.ExpectedContiguous;
    if (t.dl.numel() == 0) return;
    if (t.dl.addr() == 0) return error.NullPointer;
    if (t.dl.addr() % alignment != 0) return error.AlignmentRequired;
}

fn matrixRowStride(t: anytype, align_elems: u64, require_aligned_stride: bool) !u32 {
    const dl = t.dl;
    const rows = dl.dim(0);
    const cols = dl.dim(1);
    if (rows == 0 or cols == 0) return @intCast(@min(cols, std.math.maxInt(u32)));
    if (dl.addr() == 0) return error.NullPointer;
    if (dl.addr() % 16 != 0) return error.AlignmentRequired;
    const row_stride: u64 = if (dl.strides) |st| blk: {
        if (cols > 1 and st[1] != 1) return error.ExpectedContiguous;
        if (st[0] < 0) return error.InvalidStride;
        if (rows > 1 and st[0] < @as(i64, @intCast(cols))) return error.InvalidStride;
        break :blk if (rows == 1) cols else @intCast(st[0]);
    } else cols;
    if (require_aligned_stride and (row_stride % align_elems) != 0) return error.AlignmentRequired;
    if (row_stride > std.math.maxInt(u32)) return error.InvalidShape;
    const elem_bytes: u64 = if (dl.isBf16()) 2 else 1;
    const span = std.math.mul(u64, row_stride, rows) catch return error.ShapeOverflow;
    if (span > (std.math.maxInt(u64) - dl.addr()) / elem_bytes) return error.ShapeOverflow;
    return @intCast(row_stride);
}

fn view(t: T, comptime scale: bool, alignment: u64) !void {
    const dl = t.dl;
    if (dl.numel() == 0) return;
    if (dl.addr() == 0) return error.NullPointer;
    if (dl.addr() % 16 != 0) return error.AlignmentRequired;
    var span: u64 = 1;
    var i: usize = @intCast(dl.ndim);
    while (i > 0) {
        i -= 1;
        const dim = dl.dim(i);
        if (dl.strides) |strides| {
            if (strides[i] < 0) return error.InvalidStride;
        }
        const st = dl.stride(i);
        if (st > std.math.maxInt(i64)) return error.InvalidStride;
        if (dim > 1) {
            if (st < span) return error.InvalidStride;
            if (i == 0 or (!scale and i == 1)) {
                if (st % alignment != 0 or (i == 1 and st > std.math.maxInt(u32))) return error.InvalidStride;
            } else if (st != span) return error.InvalidStride;
            span = std.math.mul(u64, st, dim) catch return error.ShapeOverflow;
        }
    }
    const elem_bytes: u64 = if (dl.isBf16()) 2 else 1;
    if (span > (std.math.maxInt(u64) - dl.addr()) / elem_bytes) return error.ShapeOverflow;
}

fn weightRowStride(t: T) u32 {
    const dl = t.dl;
    if (dl.dim(1) <= 1) return @intCast(dl.dim(2));
    return @intCast(dl.stride(1));
}

fn weightExpertStride(t: T) u64 {
    const dl = t.dl;
    if (dl.dim(0) <= 1) return dl.dim(1) * weightRowStride(t);
    return dl.stride(0);
}

fn scaleExpertStride(t: T) u64 {
    const dl = t.dl;
    if (dl.dim(0) <= 1) return dl.dim(1) * dl.dim(2) * 512;
    return dl.stride(0);
}

fn counts(p: anytype, flops: u64, unit: bind.ComputeUnit) bind.WorkCounts {
    var c: bind.WorkCounts = .{ .flop_count = flops, .read_bytes = 0, .write_bytes = 0, .compute_unit = unit };
    const info = @typeInfo(@TypeOf(p)).@"struct";
    inline for (info.field_names, info.field_types) |name, Ty| {
        if (Ty == T) c.read_bytes += @field(p, name).dl.nbytes();
        if (Ty == Y) c.write_bytes += @field(p, name).dl.nbytes();
        if (Ty == ?T) {
            if (@field(p, name)) |v| c.read_bytes += v.dl.nbytes();
        }
        if (Ty == ?Y and !std.mem.eql(u8, name, "workspace")) {
            if (@field(p, name)) |v| c.write_bytes += v.dl.nbytes();
        }
    }
    return c;
}

fn launchPlan(dev: bind.DeviceInfo, plan: anytype, stream: bind.CUstream, args: @TypeOf(plan.kernel).Abi) !void {
    try registry.launchWithSmem(dev.device_id, plan.kernel, plan.launch, stream, args);
}

pub const dispatch_tokens_bf16 = Dispatch(false);
pub const dispatch_tokens_mxfp8 = Dispatch(true);

fn Dispatch(comptime mx: bool) type {
    return struct {
        pub const Params = if (mx) struct { x: T, x_scale: T, padded_order: T, padded_offsets: T, top_k: i64, out: Y, scales_out: Y } else struct { x: T, padded_order: T, padded_offsets: T, top_k: i64, out: Y };
        pub const extent_scalar_fields: []const []const u8 = &.{"top_k"};
        pub fn outputLayouts(ev: anytype, a: bind.OpOutputLayoutArgs(@TypeOf(ev.*), @This())) !bind.OutputLayouts(@TypeOf(ev.*), Params) {
            try ev.requireCuda(a.x);
            try ev.requireRank(a.x, 2);
            try ev.requireElement(a.x, if (mx) .fp8_e4m3 else .bf16, error.InvalidDtype);
            try checkVector(ev, a.x, a.padded_order, false);
            try checkVector(ev, a.x, a.padded_offsets, false);
            try ev.requireExtentLe(ev.constant(2), ev.axis(a.padded_offsets, 0), error.InvalidOffsets);
            try ev.requirePositive(a.top_k, error.InvalidTopK);
            _ = try ev.requireU32(a.top_k);
            const d = ev.lastAxis(a.x);
            const p = ev.axis(a.padded_order, 0);
            _ = try ev.requireU32(d);
            try ev.requireDivisible(d, if (mx) 128 else 8, error.InvalidWidth);
            const dev = ev.deviceOf(a.x);
            const out = ev.buffer(&.{ p, d }, ev.elementOf(a.x), dev, .row_major_strided);
            if (mx) {
                try checkScale(ev, a.x, a.x_scale, false);
                return .{ .out = out, .scales_out = ev.mxfp8Scales2D(p, d, dev) };
            }
            return .{ .out = out };
        }
        pub fn workCounts(p: Params) bind.WorkCounts {
            return counts(p, 0, .none);
        }
        pub fn launch(p: Params, stream: bind.CUstream) !void {
            if (!p.x.dl.isCuda()) return error.ExpectedCudaTensor;
            const dev = try device.getInfo(p.x.dl.device.device_id);
            try bind.validateOutputBuffers(@This(), dev, p);
            try contiguous(p.padded_order, 4);
            try contiguous(p.padded_offsets, 4);
            const align_elems: u64 = if (mx) 16 else 8;
            const x_stride = try matrixRowStride(p.x, align_elems, true);
            const out_stride = try matrixRowStride(p.out, align_elems, true);
            if (mx) {
                try contiguous(p.x_scale, 4);
                try contiguous(p.scales_out, 16);
            }
            const rows = p.out.dl.dim(0);
            const d = p.x.dl.dim(1);
            const e = p.padded_offsets.dl.dim(0) - 1;
            const plan = try sel.select(dev, if (mx) .dispatch_tokens_mxfp8 else .dispatch_tokens_bf16, .swiglu, rows, d, e);
            if (rows == 0 or d == 0 or p.x.dl.dim(0) == 0) return;
            if (mx) {
                try launchPlan(dev, plan, stream, ops.abi.DispatchTokensMxfp8{
                    .x = p.x.dl.addr(),
                    .x_scale = p.x_scale.dl.addr(),
                    .padded_order = p.padded_order.dl.addr(),
                    .padded_offsets = p.padded_offsets.dl.addr(),
                    .out = p.out.dl.addr(),
                    .out_scale = p.scales_out.dl.addr(),
                    .x_stride = x_stride,
                    .out_stride = out_stride,
                    .num_experts = @intCast(e),
                    .capacity = @intCast(rows),
                    .cols = @intCast(d),
                    .top_k = @intCast(p.top_k),
                });
            } else {
                try launchPlan(dev, plan, stream, ops.abi.DispatchTokensBf16{
                    .x = p.x.dl.addr(),
                    .padded_order = p.padded_order.dl.addr(),
                    .padded_offsets = p.padded_offsets.dl.addr(),
                    .out = p.out.dl.addr(),
                    .x_stride = x_stride,
                    .out_stride = out_stride,
                    .num_experts = @intCast(e),
                    .capacity = @intCast(rows),
                    .cols = @intCast(d),
                    .top_k = @intCast(p.top_k),
                });
            }
        }
    };
}

pub const combine_tokens_bf16 = struct {
    pub const Params = struct { y: T, gather_index: T, padded_to_src: T, combine_sorted: T, top_k: i64, out: Y };
    pub const extent_scalar_fields: []const []const u8 = &.{"top_k"};
    pub fn outputLayouts(ev: anytype, a: bind.OpOutputLayoutArgs(@TypeOf(ev.*), @This())) !bind.OutputLayouts(@TypeOf(ev.*), Params) {
        try ev.requireCuda(a.y);
        try ev.requireRank(a.y, 2);
        try ev.requireElement(a.y, .bf16, error.InvalidDtype);
        try checkVector(ev, a.y, a.gather_index, false);
        try checkVector(ev, a.y, a.padded_to_src, false);
        try checkVector(ev, a.y, a.combine_sorted, true);
        try ev.requireExtentEq(ev.axis(a.padded_to_src, 0), ev.axis(a.y, 0));
        const m = ev.axis(a.gather_index, 0);
        try ev.requireExtentEq(ev.axis(a.combine_sorted, 0), m);
        try ev.requirePositive(a.top_k, error.InvalidTopK);
        _ = try ev.requireU32(a.top_k);
        const tokens = try ev.requireDivisibleBy(m, a.top_k, error.InvalidTopK);
        const d = ev.lastAxis(a.y);
        try ev.requireDivisible(d, 8, error.InvalidWidth);
        _ = try ev.requireU32(d);
        return .{ .out = ev.buffer(&.{ tokens, d }, ev.elementLit(.bf16), ev.deviceOf(a.y), .row_major_strided) };
    }
    pub fn workCounts(p: Params) bind.WorkCounts {
        return counts(p, p.gather_index.dl.numel() * p.y.dl.dim(1) * 2, .none);
    }
    pub fn launch(p: Params, stream: bind.CUstream) !void {
        if (!p.y.dl.isCuda()) return error.ExpectedCudaTensor;
        const dev = try device.getInfo(p.y.dl.device.device_id);
        try bind.validateOutputBuffers(@This(), dev, p);
        const y_stride = try matrixRowStride(p.y, 8, true);
        const out_stride = try matrixRowStride(p.out, 8, true);
        try contiguous(p.gather_index, 4);
        try contiguous(p.combine_sorted, 4);
        try contiguous(p.padded_to_src, 4);
        const tokens = p.out.dl.dim(0);
        const d = p.y.dl.dim(1);
        const plan = try sel.select(dev, .combine_tokens_bf16, .swiglu, tokens, d, 0);
        if (tokens == 0 or d == 0) return;
        try launchPlan(dev, plan, stream, ops.abi.CombineTokensBf16{
            .y = p.y.dl.addr(),
            .gather_index = p.gather_index.dl.addr(),
            .padded_to_src = p.padded_to_src.dl.addr(),
            .combine_sorted = p.combine_sorted.dl.addr(),
            .out = p.out.dl.addr(),
            .y_stride = y_stride,
            .out_stride = out_stride,
            .tokens = @intCast(tokens),
            .cols = @intCast(d),
            .top_k = @intCast(p.top_k),
        });
    }
};

pub const grouped_gemm_bf16 = Grouped(false, false);
pub const grouped_gemm_bf16_gated = Grouped(false, true);
pub const grouped_gemm_mxfp8 = Grouped(true, false);
pub const grouped_gemm_mxfp8_glu_quantize = Grouped(true, true);

fn Grouped(comptime mx: bool, comptime gated: bool) type {
    const kind: ops.moe.Kind = if (mx) (if (gated) .grouped_gemm_mxfp8_glu_quantize else .grouped_gemm_mxfp8) else (if (gated) .grouped_gemm_bf16_gated else .grouped_gemm_bf16);
    const align_elems: u64 = if (mx) 16 else 8;
    return struct {
        pub const Params = switch (kind) {
            .grouped_gemm_bf16 => struct { a: T, b: T, offsets: T, out: Y },
            .grouped_gemm_bf16_gated => struct { a: T, w_gate: T, w_up: T, offsets: T, activation: sel.Activation, clamp_limit: f64, out: Y },
            .grouped_gemm_mxfp8 => struct { a: T, b: T, a_scale: T, b_scale: T, offsets: T, out: Y },
            .grouped_gemm_mxfp8_glu_quantize => struct { a: T, w_gate: T, w_up: T, a_scale: T, gate_scale: T, up_scale: T, offsets: T, activation: sel.GluActivation, clamp_limit: f64, hidden: i64, out: Y, scales_out: Y },
            else => unreachable,
        };
        pub const layout_branches = if (mx and !gated) .{ .out = bind.LayoutBranch.last_extent_override } else .{};
        pub const extent_scalar_fields: []const []const u8 = if (mx and gated) &.{"hidden"} else &.{};
        pub fn outputLayouts(ev: anytype, a: bind.OpOutputLayoutArgs(@TypeOf(ev.*), @This())) !bind.OutputLayouts(@TypeOf(ev.*), Params) {
            const w = if (gated) a.w_gate else a.b;
            const dtype = if (mx) .fp8_e4m3 else .bf16;
            try ev.requireCuda(a.a);
            try ev.requireRank(a.a, 2);
            try ev.requireElement(a.a, dtype, error.InvalidDtype);
            try checkVector(ev, a.a, a.offsets, false);
            const k = ev.lastAxis(a.a);
            const m = ev.axis(a.a, 0);
            try ev.requirePositive(k, error.InvalidWidth);
            try ev.requireDivisible(k, if (mx) 128 else 8, error.InvalidWidth);
            _ = try ev.requireU32(k);
            _ = try ev.requireU32(m);
            try ev.requireRank(w, 3);
            const e = ev.axis(w, 0);
            const width = ev.axis(w, 1);
            try ev.requirePositive(e, error.InvalidOffsets);
            try ev.requireExtentEq(ev.add(e, ev.constant(1)), ev.axis(a.offsets, 0));
            try ev.requireDivisible(width, if (mx) 128 else 8, error.InvalidWidth);
            _ = try ev.requireU32(width);
            inline for (0..if (gated) 2 else 1) |i| {
                const b = if (i == 0) w else a.w_up;
                try ev.requireSameCudaDevice(a.a, b);
                try ev.requireRank(b, 3);
                try ev.requireElement(b, dtype, error.InvalidDtype);
                try ev.requireExtentEq(ev.axis(b, 0), e);
                try ev.requireExtentEq(ev.axis(b, 1), width);
                try ev.requireExtentEq(ev.lastAxis(b), k);
            }
            if (mx) {
                try checkScale(ev, a.a, a.a_scale, false);
                try checkScale(ev, w, if (gated) a.gate_scale else a.b_scale, true);
                if (gated) try checkScale(ev, a.w_up, a.up_scale, true);
            }
            const dev = ev.deviceOf(a.a);
            const n = if (mx and !gated) ev.callerLastExtentOr(a.out, width) else width;
            try ev.requireExtentLe(n, width, error.InvalidWidth);
            if (mx and gated) {
                try ev.requirePositive(a.hidden, error.InvalidWidth);
                try ev.requireExtentLe(a.hidden, width, error.InvalidWidth);
                const cw = ev.alignUp(a.hidden, 128);
                return .{
                    .out = ev.buffer(&.{ m, cw }, ev.elementLit(.fp8_e4m3), dev, .contiguous),
                    .scales_out = ev.mxfp8Scales2D(m, cw, dev),
                };
            }
            return .{ .out = ev.buffer(&.{ m, n }, ev.elementLit(.bf16), dev, .row_major_strided) };
        }
        pub fn workCounts(p: Params) bind.WorkCounts {
            return counts(p, p.out.dl.numel() * p.a.dl.dim(1) * (if (gated) @as(u64, 4) else 2), if (mx) .mxfp8_tensor_core else .bf16_tensor_core);
        }
        pub fn launch(p: Params, stream: bind.CUstream) !void {
            if (!p.a.dl.isCuda()) return error.ExpectedCudaTensor;
            const dev = try device.getInfo(p.a.dl.device.device_id);
            try bind.validateOutputBuffers(@This(), dev, p);
            const gate = if (gated) p.w_gate else p.b;
            const up = if (gated) p.w_up else gate;
            try contiguous(p.offsets, 4);
            const a_stride = try matrixRowStride(p.a, align_elems, true);
            const out_stride = if (mx and gated) blk: {
                try contiguous(p.out, 16);
                break :blk @as(u32, @intCast(p.out.dl.dim(1)));
            } else try matrixRowStride(p.out, 8, !mx);
            try view(gate, false, align_elems);
            try view(up, false, align_elems);
            const b_stride = weightRowStride(gate);
            if (b_stride != weightRowStride(up)) return error.InvalidStride;
            const act: ops.GluActivation = if (gated and @backingInt(p.activation) == 1) .geglu_tanh else .swiglu;
            const limit = if (gated) p.clamp_limit else std.math.inf(f64);
            if (gated) try sel.validateClamp(act == .geglu_tanh, limit);
            if (mx) {
                try contiguous(p.a_scale, 16);
                try view(if (gated) p.gate_scale else p.b_scale, true, 16);
                if (gated) {
                    try view(p.up_scale, true, 16);
                    try contiguous(p.scales_out, 16);
                }
            }
            const e = gate.dl.dim(0);
            const m = p.a.dl.dim(0);
            const n = p.out.dl.dim(1);
            const k = p.a.dl.dim(1);
            const plan = try sel.select(dev, kind, act, m, n, e);
            if (m == 0 or n == 0) return;
            if (mx) {
                const sg = if (gated) p.gate_scale else p.b_scale;
                const su = if (gated) p.up_scale else sg;
                try launchPlan(dev, plan, stream, ops.abi.GroupedMx{
                    .a = p.a.dl.addr(),
                    .gate = gate.dl.addr(),
                    .up = up.dl.addr(),
                    .offsets = p.offsets.dl.addr(),
                    .out = p.out.dl.addr(),
                    .sa = p.a_scale.dl.addr(),
                    .sg = sg.dl.addr(),
                    .su = su.dl.addr(),
                    .scales = if (gated) p.scales_out.dl.addr() else 0,
                    .gate_stride = weightExpertStride(gate),
                    .up_stride = weightExpertStride(up),
                    .sg_stride = scaleExpertStride(sg),
                    .su_stride = scaleExpertStride(su),
                    .a_stride = a_stride,
                    .b_stride = b_stride,
                    .out_stride = out_stride,
                    .experts = @intCast(e),
                    .m = @intCast(m),
                    .n = @intCast(n),
                    .k = @intCast(k),
                    .hidden = if (gated) @intCast(p.hidden) else 0,
                    .limit = @floatCast(limit),
                });
            } else try launchPlan(dev, plan, stream, ops.abi.GroupedBf16{
                .a = p.a.dl.addr(),
                .gate = gate.dl.addr(),
                .up = up.dl.addr(),
                .offsets = p.offsets.dl.addr(),
                .out = p.out.dl.addr(),
                .gate_stride = weightExpertStride(gate),
                .up_stride = weightExpertStride(up),
                .a_stride = a_stride,
                .b_stride = b_stride,
                .out_stride = out_stride,
                .experts = @intCast(e),
                .n = @intCast(n),
                .k = @intCast(k),
                .limit = @floatCast(limit),
            });
        }
    };
}

const router = ops.router;
const driver = @import("../cuda/driver.zig");
pub const ScoreMode = router.ScoreMode;
pub const PadAlign = router.PadAlign;

fn checkRouterBuffers(p: anytype) !void {
    const info = @typeInfo(@TypeOf(p)).@"struct";
    inline for (info.field_names, info.field_types) |name, Ty| {
        if (Ty == T or Ty == Y) try contiguous(@field(p, name), 4);
        if (Ty == ?T or Ty == ?Y) {
            if (@field(p, name)) |v| try contiguous(v, 4);
        }
    }
}

pub const select_experts = struct {
    pub const Params = struct {
        logits: T,
        bias: ?T,
        bias_rows: ?T,
        expert_scale: ?T,
        top_k: i64,
        score_mode: ScoreMode,
        n_group: i64,
        topk_group: i64,
        route_scale: f64,
        eps: f64,
        expert_ids: Y,
        combine_weights: Y,
    };
    pub const extent_scalar_fields: []const []const u8 = &.{"top_k"};

    pub fn outputLayouts(ev: anytype, a: bind.OpOutputLayoutArgs(@TypeOf(ev.*), @This())) !bind.OutputLayouts(@TypeOf(ev.*), Params) {
        try ev.requireCuda(a.logits);
        try ev.requireRank(a.logits, 2);
        try ev.requireElement(a.logits, .f32, error.InvalidDtype);
        const t = ev.axis(a.logits, 0);
        const e = ev.axis(a.logits, 1);
        try ev.requireExtentLe(t, ev.constant(std.math.maxInt(i32)), error.ShapeOverflow);
        try ev.requirePositive(e, error.InvalidExperts);
        try ev.requireExtentLe(e, ev.constant(router.max_experts), error.InvalidExperts);
        try ev.requirePositive(a.top_k, error.InvalidTopK);
        try ev.requireExtentLe(a.top_k, ev.min(e, ev.constant(32)), error.InvalidTopK);
        if (comptime !@TypeOf(ev.*).is_symbolic) {
            if (a.n_group < 1 or a.n_group > 32 or a.topk_group < 1 or a.topk_group > a.n_group) return error.InvalidGroups;
            const width = try ev.requireDivisibleBy(e, @intCast(a.n_group), error.InvalidGroups);
            if (a.n_group > 1) {
                if (a.score_mode != .sigmoid_renorm) return error.InvalidScoreMode;
                if (width < 2 or a.top_k > width * @as(u64, @intCast(a.topk_group))) return error.InvalidGroups;
            }
            if (a.bias) |b| {
                try ev.requireSameCudaDevice(a.logits, b);
                try ev.requireElement(b, .f32, error.InvalidDtype);
                if (ev.rankEquals(b, 2)) {
                    try ev.requirePositive(ev.axis(b, 0), error.InvalidBiasRows);
                    _ = try ev.requireU32(ev.axis(b, 0));
                    if (a.bias_rows == null) try ev.requireExtentEq(ev.axis(b, 0), 1);
                } else {
                    try ev.requireRank(b, 1);
                    if (a.bias_rows != null) return error.InvalidBiasRows;
                }
                try ev.requireExtentEq(ev.lastAxis(b), e);
            }
            if (a.bias_rows) |r| {
                if (a.bias == null) return error.InvalidBiasRows;
                try checkVector(ev, a.logits, r, false);
                try ev.requireExtentEq(ev.axis(r, 0), t);
            }
            if (a.expert_scale) |s| {
                try checkVector(ev, a.logits, s, true);
                try ev.requireExtentEq(ev.axis(s, 0), e);
            }
        }
        const dev = ev.deviceOf(a.logits);
        return .{
            .expert_ids = ev.buffer(&.{ t, a.top_k }, ev.elementLit(.i32), dev, .contiguous),
            .combine_weights = ev.buffer(&.{ t, a.top_k }, ev.elementLit(.f32), dev, .contiguous),
        };
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        return counts(p, 0, .none);
    }

    pub fn launch(p: Params, stream: bind.CUstream) !void {
        if (!p.logits.dl.isCuda()) return error.ExpectedCudaTensor;
        const route_scale_f32: f32 = @floatCast(p.route_scale);
        const eps_f32: f32 = @floatCast(p.eps);
        if (!std.math.isFinite(p.route_scale) or !std.math.isFinite(route_scale_f32) or route_scale_f32 <= 0) return error.InvalidRouteScale;
        if (!std.math.isFinite(p.eps) or !std.math.isFinite(eps_f32) or eps_f32 < 0) return error.InvalidEpsilon;
        const dev = try device.getInfo(p.logits.dl.device.device_id);
        try bind.validateOutputBuffers(@This(), dev, p);
        try checkRouterBuffers(p);
        const t = p.logits.dl.dim(0);
        const e = p.logits.dl.dim(1);
        if (t == 0) return;
        const plan = try sel.selectExperts(dev, t, e, p.score_mode, p.n_group > 1);
        try launchPlan(dev, plan, stream, .{
            .logits = p.logits.dl.addr(),
            .bias = if (p.bias) |b| b.dl.addr() else 0,
            .bias_rows = if (p.bias_rows) |r| r.dl.addr() else 0,
            .expert_scale = if (p.expert_scale) |s| s.dl.addr() else 0,
            .expert_ids = p.expert_ids.dl.addr(),
            .combine_weights = p.combine_weights.dl.addr(),
            .tokens = @intCast(t),
            .experts = @intCast(e),
            .k = @intCast(p.top_k),
            .groups = @intCast(p.n_group),
            .keep = @intCast(p.topk_group),
            .rows = if (p.bias_rows != null) @intCast(p.bias.?.dl.dim(0)) else 1,
            .route_scale = route_scale_f32,
            .eps = eps_f32,
        });
    }
};

pub const sort_routing = struct {
    pub const Params = struct {
        expert_ids: T,
        combine_weights: T,
        bias_rows: ?T,
        num_experts: i64,
        pad_align: PadAlign,
        expert_start: i64,
        num_bias_rows: i64,
        padded_order: Y,
        padded_offsets: Y,
        gather_index: Y,
        padded_to_src: Y,
        combine_sorted: Y,
        counts: Y,
        row_counts: ?Y,
        workspace: ?Y,
    };
    pub const extent_scalar_fields: []const []const u8 = &.{ "num_experts", "num_bias_rows" };
    pub const layout_branches = .{ .pad_align = bind.LayoutBranch.enum_values, .bias_rows = bind.LayoutBranch.presence };
    pub const allocate_workspace = true;

    pub fn outputLayouts(ev: anytype, a: bind.OpOutputLayoutArgs(@TypeOf(ev.*), @This())) !bind.OutputLayouts(@TypeOf(ev.*), Params) {
        try ev.requireCuda(a.expert_ids);
        try ev.requireSameCudaDevice(a.expert_ids, a.combine_weights);
        try ev.requireRank(a.expert_ids, 2);
        try ev.requireRank(a.combine_weights, 2);
        try ev.requireElement(a.expert_ids, .i32, error.InvalidDtype);
        try ev.requireElement(a.combine_weights, .f32, error.InvalidDtype);
        const t = ev.axis(a.expert_ids, 0);
        const k = ev.axis(a.expert_ids, 1);
        const e = a.num_experts;
        const r = a.num_bias_rows;
        try ev.requireExtentEq(t, ev.axis(a.combine_weights, 0));
        try ev.requireExtentEq(k, ev.axis(a.combine_weights, 1));
        try ev.requireExtentLe(t, ev.constant(std.math.maxInt(i32)), error.ShapeOverflow);
        try ev.requirePositive(k, error.InvalidTopK);
        try ev.requireExtentLe(k, ev.constant(std.math.maxInt(i32)), error.InvalidTopK);
        try ev.requirePositive(e, error.InvalidExperts);
        try ev.requireExtentLe(e, ev.constant(router.max_experts), error.InvalidExperts);
        if (a.expert_start < -1 or a.expert_start > std.math.maxInt(i32)) return error.InvalidExpertStart;
        if (a.bias_rows) |b| {
            try checkVector(ev, a.expert_ids, b, false);
            try ev.requireExtentEq(t, ev.axis(b, 0));
            try ev.requirePositive(r, error.InvalidBiasRows);
            try ev.requireExtentLe(r, ev.constant(8), error.InvalidBiasRows);
        } else try ev.requireExtentEq(r, ev.constant(0));
        const m = ev.mul(t, k);
        const aligned = ev.add(m, ev.mul(ev.constant(128), e));
        try ev.requireExtentLe(aligned, ev.constant(std.math.maxInt(i32)), error.ShapeOverflow);
        const capacity = if (a.pad_align == .unaligned) m else aligned;
        const dev = ev.deviceOf(a.expert_ids);
        const int = ev.elementLit(.i32);
        const map = ev.buffer(&.{capacity}, int, dev, .contiguous);
        const blocks = ev.ceilDiv(m, ev.constant(router.tile));
        const words = ev.add(ev.mul(ev.add(ev.constant(2), r), ev.mul(e, blocks)), ev.add(e, ev.constant(1)));
        // Export a single positive symbolic bound across the CTA transition.
        // A zero-sized symbolic tensor would specialize export to one side.
        const bytes = ev.mul(words, ev.constant(4));
        const scratch = if (comptime @TypeOf(ev.*).is_symbolic) bytes else if (m <= router.small_limit) 0 else bytes;
        return .{
            .padded_order = map,
            .padded_offsets = ev.buffer(&.{ev.add(e, ev.constant(1))}, int, dev, .contiguous),
            .gather_index = ev.buffer(&.{m}, int, dev, .contiguous),
            .padded_to_src = map,
            .combine_sorted = ev.buffer(&.{m}, ev.elementLit(.f32), dev, .contiguous),
            .counts = ev.buffer(&.{e}, int, dev, .contiguous),
            .row_counts = if (a.bias_rows != null) ev.buffer(&.{ r, e }, int, dev, .contiguous) else null,
            .workspace = ev.exactWorkspace(scratch, dev),
        };
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        return counts(p, 0, .none);
    }

    pub fn launch(p: Params, stream: bind.CUstream) !void {
        if (!p.expert_ids.dl.isCuda()) return error.ExpectedCudaTensor;
        const dev = try device.getInfo(p.expert_ids.dl.device.device_id);
        try bind.validateOutputBuffers(@This(), dev, p);
        try checkRouterBuffers(p);
        const m = p.expert_ids.dl.numel();
        if (m == 0) {
            inline for (.{ p.counts, p.padded_offsets }) |v| try driver.memsetD32Async(v.dl.addr(), 0, v.dl.numel(), stream);
            if (p.row_counts) |v| try driver.memsetD32Async(v.dl.addr(), 0, v.dl.numel(), stream);
            inline for (.{ p.padded_order, p.padded_to_src }) |v| {
                if (v.dl.numel() > 0) try driver.memsetD32Async(v.dl.addr(), 0xffffffff, v.dl.numel(), stream);
            }
            return;
        }
        const e: u64 = @intCast(p.num_experts);
        const alignment: u32 = @intCast(@backingInt(p.pad_align));
        const capacity = p.padded_order.dl.numel();
        const plan = try sel.sortRouting(dev, m, e, capacity, alignment);
        const args: ops.abi.SortRouting = .{
            .expert_ids = p.expert_ids.dl.addr(),
            .combine_weights = p.combine_weights.dl.addr(),
            .bias_rows = if (p.bias_rows) |b| b.dl.addr() else 0,
            .padded_order = p.padded_order.dl.addr(),
            .padded_offsets = p.padded_offsets.dl.addr(),
            .gather_index = p.gather_index.dl.addr(),
            .padded_to_src = p.padded_to_src.dl.addr(),
            .combine_sorted = p.combine_sorted.dl.addr(),
            .counts = p.counts.dl.addr(),
            .row_counts = if (p.row_counts) |r| r.dl.addr() else 0,
            .workspace = if (p.workspace) |w| w.dl.addr() else 0,
            .pairs = @intCast(m),
            .experts = @intCast(e),
            .k = @intCast(p.expert_ids.dl.dim(1)),
            .rows = @intCast(p.num_bias_rows),
            .alignment = alignment,
            .start = if (p.expert_start >= 0) @intCast(p.expert_start) else 0,
            .capacity = @intCast(capacity),
            .tiles = @intCast(types.ceilDiv(m, router.tile)),
        };
        for (plan.steps[0..plan.len]) |step| try launchPlan(dev, step, stream, args);
    }
};
