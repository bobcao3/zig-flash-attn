const std = @import("std");
const host = @import("host");
const types = host.device_table;
const bind = host.layout;
const configs = @import("configs");
const ops = configs.device_module;
const kernel_abi = configs.kernel_abi;
pub const selection = struct {
    pub const Activation = enum(i64) { silu, gelu_tanh };
    pub const GluActivation = ops.GluActivation;
    pub fn Plan(comptime kind: configs.moe.moe.Kind) type {
        const Args = (configs.moe.moe.Spec{ .kind = kind }).KernelAbi();
        return struct {
            kernel: types.Slots(Args),
            launch: types.LaunchConfig,
        };
    }

    pub fn validateClamp(gelu: bool, limit: f64) !void {
        if (!(limit > 0) or (gelu and !std.math.isPositiveInf(limit))) return error.InvalidClamp;
    }

    pub fn select(dev: types.DeviceInfo, comptime kind: configs.moe.moe.Kind, act: ops.GluActivation, rows: u64, columns: u64, experts: u64) !Plan(kind) {
        const gen = dev.smGen() orelse return error.UnsupportedArch;
        inline for (configs.moe.moe.specs) |spec| {
            if (comptime spec.kind == kind) {
                if (spec.activation == act) {
                    if (dev.sm_arch < spec.arch()) return error.UnsupportedArch;
                    const l = comptime spec.launch();
                    if (l.shared_bytes > dev.max_shared_mem_optin) return error.InsufficientSharedMemory;
                    if (rows > std.math.maxInt(i32) or columns > std.math.maxInt(i32) or experts > std.math.maxInt(i32)) return error.ShapeOverflow;
                    const grid: [3]u32 = switch (kind) {
                        .dispatch_tokens_bf16 => .{ @intCast(rows), 1, 1 },
                        .combine_tokens_bf16 => blk: {
                            const chunks = columns / 8;
                            const gy = types.ceilDiv(chunks, configs.moe.moe.combine_bf16_threads);
                            if (gy > std.math.maxInt(u16)) return error.GridDimOverflow;
                            break :blk .{ @intCast(rows), @intCast(gy), 1 };
                        },
                        .dispatch_tokens_mxfp8 => blk: {
                            const scale_ctas = types.ceilDiv(rows, 128);
                            const total = rows + scale_ctas;
                            if (total > std.math.maxInt(i32)) return error.GridDimOverflow;
                            break :blk .{ @intCast(total), 1, 1 };
                        },
                        .grouped_gemm_bf16, .grouped_gemm_bf16_gated, .grouped_gemm_mxfp8, .grouped_gemm_mxfp8_glu_quantize => blk: {
                            const tiles = if (spec.arch() == 80) rows / 128 + experts else types.ceilDiv(rows, 128);
                            const gx = tiles * types.ceilDiv(columns, l.tile_n);
                            if (gx > std.math.maxInt(i32)) return error.GridDimOverflow;
                            break :blk .{ @intCast(gx), 1, 1 };
                        },
                    };
                    return .{
                        .kernel = types.slot(spec.Key()),
                        .launch = .{
                            .grid = grid,
                            .block = .{ l.threads, 1, 1 },
                            .shared_bytes = l.shared_bytes,
                            .pdl = gen.resources().has_pdl,
                        },
                    };
                }
            }
        }
        return error.UnsupportedActivation;
    }

    fn RouterPlan(comptime Abi: type) type {
        return struct {
            kernel: types.Slots(Abi),
            launch: types.LaunchConfig,
        };
    }
    fn routerPlan(dev: types.DeviceInfo, kernel: anytype, blocks: u64) !RouterPlan(ops.KernelAbiOf(@TypeOf(kernel))) {
        const gen = dev.smGen() orelse return error.UnsupportedArch;
        if (blocks > std.math.maxInt(i32)) return error.GridDimOverflow;
        return .{
            .kernel = kernel,
            .launch = .{
                .grid = .{ @intCast(blocks), 1, 1 },
                .block = .{ types.metadata(kernel).launch.threads, 1, 1 },
                .pdl = gen.resources().has_pdl,
            },
        };
    }

    pub fn selectExperts(dev: types.DeviceInfo, tokens: u64, experts: u64, mode: router.ScoreMode, grouped: bool) !RouterPlan(configs.moe.SelectExperts) {
        inline for (router.policies) |policy| {
            if (mode == policy.mode and grouped == policy.grouped) {
                const blocks = if (!grouped and experts <= 32) types.ceilDiv(tokens, router.select_threads / 32) else tokens;
                return routerPlan(dev, types.slot(policy.Key()), blocks);
            }
        }
        return error.InvalidScoreMode;
    }

    pub const SortPlan = struct {
        steps: [3]RouterPlan(configs.moe.SortRouting) = undefined,
        len: usize = 0,
    };

    pub fn sortRouting(dev: types.DeviceInfo, pairs: u64, experts: u64, capacity: u64, alignment: u64) !SortPlan {
        var result: SortPlan = .{};
        inline for (router.stages) |stage| {
            if ((pairs <= router.small_limit) == (stage == .small_cta)) {
                const blocks = switch (stage) {
                    .small_cta => 1 + types.ceilDiv(capacity -| (pairs * alignment), router.tile * 4),
                    .count_tiles, .scatter_stable => types.ceilDiv(pairs, router.tile),
                    .scan => types.ceilDiv(experts, router.tile / 32),
                };
                result.steps[result.len] = try routerPlan(dev, types.slot(stage.Key()), blocks);
                result.len += 1;
            }
        }
        return result;
    }
};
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
    var c = host.byteCounts(p);
    c.flop_count = flops;
    c.compute_unit = unit;
    return c;
}

pub const dispatch_tokens_bf16 = Dispatch(false);
pub const dispatch_tokens_mxfp8 = Dispatch(true);

fn Dispatch(comptime mx: bool) type {
    return struct {
        pub const Params = if (mx) struct { x: T, x_scale: T, padded_order: T, padded_offsets: T, top_k: host.Dim, out: Y, scales_out: Y } else struct { x: T, padded_order: T, padded_offsets: T, top_k: host.Dim, out: Y };
        pub fn layouts(ev: anytype, a: bind.OpOutputLayoutArgs(@TypeOf(ev.*), @This())) !bind.OutputLayouts(@TypeOf(ev.*), Params) {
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
        pub const Exec = host.Launch(if (mx) configs.moe.DispatchTokensMxfp8 else configs.moe.DispatchTokensBf16);
        pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
            if (!p.x.dl.isCuda()) return error.ExpectedCudaTensor;
            const dev = env.dev;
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
            const choice = try selection.select(dev, if (mx) .dispatch_tokens_mxfp8 else .dispatch_tokens_bf16, .swiglu, rows, d, e);
            if (rows == 0 or d == 0 or p.x.dl.dim(0) == 0) return null;
            if (mx) {
                return .{ .slot = choice.kernel, .config = choice.launch, .args = .{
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
                    .top_k = @intCast(@backingInt(p.top_k)),
                } };
            } else {
                return .{ .slot = choice.kernel, .config = choice.launch, .args = .{
                    .x = p.x.dl.addr(),
                    .padded_order = p.padded_order.dl.addr(),
                    .padded_offsets = p.padded_offsets.dl.addr(),
                    .out = p.out.dl.addr(),
                    .x_stride = x_stride,
                    .out_stride = out_stride,
                    .num_experts = @intCast(e),
                    .capacity = @intCast(rows),
                    .cols = @intCast(d),
                    .top_k = @intCast(@backingInt(p.top_k)),
                } };
            }
        }
        pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
            try exec.submit(ctx);
        }
    };
}

pub const combine_tokens_bf16 = struct {
    pub const Params = struct { y: T, gather_index: T, padded_to_src: T, combine_sorted: T, top_k: host.Dim, out: Y };
    pub fn layouts(ev: anytype, a: bind.OpOutputLayoutArgs(@TypeOf(ev.*), @This())) !bind.OutputLayouts(@TypeOf(ev.*), Params) {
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
    pub const Exec = host.Launch(configs.moe.CombineTokensBf16);
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        if (!p.y.dl.isCuda()) return error.ExpectedCudaTensor;
        const dev = env.dev;
        const y_stride = try matrixRowStride(p.y, 8, true);
        const out_stride = try matrixRowStride(p.out, 8, true);
        try contiguous(p.gather_index, 4);
        try contiguous(p.combine_sorted, 4);
        try contiguous(p.padded_to_src, 4);
        const tokens = p.out.dl.dim(0);
        const d = p.y.dl.dim(1);
        const choice = try selection.select(dev, .combine_tokens_bf16, .swiglu, tokens, d, 0);
        if (tokens == 0 or d == 0) return null;
        return .{ .slot = choice.kernel, .config = choice.launch, .args = .{
            .y = p.y.dl.addr(),
            .gather_index = p.gather_index.dl.addr(),
            .padded_to_src = p.padded_to_src.dl.addr(),
            .combine_sorted = p.combine_sorted.dl.addr(),
            .out = p.out.dl.addr(),
            .y_stride = y_stride,
            .out_stride = out_stride,
            .tokens = @intCast(tokens),
            .cols = @intCast(d),
            .top_k = @intCast(@backingInt(p.top_k)),
        } };
    }
    pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
        try exec.submit(ctx);
    }
};

pub const grouped_gemm_bf16 = Grouped(false, false);
pub const grouped_gemm_bf16_gated = Grouped(false, true);
pub const grouped_gemm_mxfp8 = Grouped(true, false);
pub const grouped_gemm_mxfp8_glu_quantize = Grouped(true, true);

fn Grouped(comptime mx: bool, comptime gated: bool) type {
    const kind: configs.moe.moe.Kind = if (mx) (if (gated) .grouped_gemm_mxfp8_glu_quantize else .grouped_gemm_mxfp8) else (if (gated) .grouped_gemm_bf16_gated else .grouped_gemm_bf16);
    const align_elems: u64 = if (mx) 16 else 8;
    return struct {
        pub const Params = switch (kind) {
            .grouped_gemm_bf16 => struct { a: T, b: T, offsets: T, out: Y },
            .grouped_gemm_bf16_gated => struct { a: T, w_gate: T, w_up: T, offsets: T, activation: selection.Activation, clamp_limit: f64, out: Y },
            .grouped_gemm_mxfp8 => struct { a: T, b: T, a_scale: T, b_scale: T, offsets: T, out: Y },
            .grouped_gemm_mxfp8_glu_quantize => struct { a: T, w_gate: T, w_up: T, a_scale: T, gate_scale: T, up_scale: T, offsets: T, activation: selection.GluActivation, clamp_limit: f64, hidden: host.Dim, out: Y, scales_out: Y },
            else => unreachable,
        };
        pub const layout_branches = if (mx and !gated) .{ .out = bind.LayoutBranch.last_extent_override } else .{};
        pub fn layouts(ev: anytype, a: bind.OpOutputLayoutArgs(@TypeOf(ev.*), @This())) !bind.OutputLayouts(@TypeOf(ev.*), Params) {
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
        pub const Exec = host.Launch(if (mx) configs.moe.GroupedMxfp8 else configs.moe.GroupedBf16);
        pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
            if (!p.a.dl.isCuda()) return error.ExpectedCudaTensor;
            const dev = env.dev;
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
            if (gated) try selection.validateClamp(act == .geglu_tanh, limit);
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
            const choice = try selection.select(dev, kind, act, m, n, e);
            if (m == 0 or n == 0) return null;
            if (mx) {
                const sg = if (gated) p.gate_scale else p.b_scale;
                const su = if (gated) p.up_scale else sg;
                return .{ .slot = choice.kernel, .config = choice.launch, .args = .{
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
                    .hidden = if (gated) @intCast(@backingInt(p.hidden)) else 0,
                    .limit = @floatCast(limit),
                } };
            } else return .{ .slot = choice.kernel, .config = choice.launch, .args = .{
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
            } };
        }
        pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
            try exec.submit(ctx);
        }
    };
}

const router = configs.moe.router;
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
        top_k: host.Dim,
        score_mode: ScoreMode,
        n_group: i64,
        topk_group: i64,
        route_scale: f64,
        eps: f64,
        expert_ids: Y,
        combine_weights: Y,
    };

    pub fn layouts(ev: anytype, a: bind.OpOutputLayoutArgs(@TypeOf(ev.*), @This())) !bind.OutputLayouts(@TypeOf(ev.*), Params) {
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

    pub const Exec = host.Launch(configs.moe.SelectExperts);
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        if (!p.logits.dl.isCuda()) return error.ExpectedCudaTensor;
        const route_scale_f32: f32 = @floatCast(p.route_scale);
        const eps_f32: f32 = @floatCast(p.eps);
        if (!std.math.isFinite(p.route_scale) or !std.math.isFinite(route_scale_f32) or route_scale_f32 <= 0) return error.InvalidRouteScale;
        if (!std.math.isFinite(p.eps) or !std.math.isFinite(eps_f32) or eps_f32 < 0) return error.InvalidEpsilon;
        const dev = env.dev;
        try checkRouterBuffers(p);
        const t = p.logits.dl.dim(0);
        const e = p.logits.dl.dim(1);
        if (t == 0) return null;
        const choice = try selection.selectExperts(dev, t, e, p.score_mode, p.n_group > 1);
        return .{ .slot = choice.kernel, .config = choice.launch, .args = .{
            .logits = p.logits.dl.addr(),
            .bias = if (p.bias) |b| b.dl.addr() else 0,
            .bias_rows = if (p.bias_rows) |r| r.dl.addr() else 0,
            .expert_scale = if (p.expert_scale) |s| s.dl.addr() else 0,
            .expert_ids = p.expert_ids.dl.addr(),
            .combine_weights = p.combine_weights.dl.addr(),
            .tokens = @intCast(t),
            .experts = @intCast(e),
            .k = @intCast(@backingInt(p.top_k)),
            .groups = @intCast(p.n_group),
            .keep = @intCast(p.topk_group),
            .rows = if (p.bias_rows != null) @intCast(p.bias.?.dl.dim(0)) else 1,
            .route_scale = route_scale_f32,
            .eps = eps_f32,
        } };
    }
    pub fn run(ctx: host.Context, _: Params, exec: Exec) !void {
        try exec.submit(ctx);
    }
};

pub const sort_routing = struct {
    pub const Params = struct {
        expert_ids: T,
        combine_weights: T,
        bias_rows: ?T,
        num_experts: host.Dim,
        pad_align: PadAlign,
        expert_start: i64,
        num_bias_rows: host.Dim,
        padded_order: Y,
        padded_offsets: Y,
        gather_index: Y,
        padded_to_src: Y,
        combine_sorted: Y,
        counts: Y,
        row_counts: ?Y,
        workspace: ?Y,
    };
    pub const layout_branches = .{ .bias_rows = bind.LayoutBranch.presence };
    pub const allocate_workspace = true;
    const Request = struct { pairs: u64, experts: u64, rows: u64, capacity: u64, alignment: u64 };
    const Selected = struct { steps: selection.SortPlan, bytes: u64 };
    fn select(dev: types.DeviceInfo, req: Request) !Selected {
        const eval: bind.HostLayoutEvaluator = .{ .device = dev };
        return .{ .steps = try selection.sortRouting(dev, req.pairs, req.experts, req.capacity, req.alignment), .bytes = if (req.pairs <= router.small_limit) 0 else Workspace.boundBytes(&eval, req) };
    }
    pub const Workspace = struct {
        pub fn exactBytes(dev: types.DeviceInfo, w: anytype) !u64 {
            return (try select(dev, .{ .pairs = w.pairs, .experts = w.experts, .rows = w.rows, .capacity = w.capacity, .alignment = @intCast(w.alignment) })).bytes;
        }
        pub fn boundBytes(ev: anytype, w: anytype) @TypeOf(ev.*).Extent {
            // A single positive symbolic bound avoids specializing at the small routing threshold.
            const blocks = ev.ceilDiv(w.pairs, ev.constant(router.tile));
            const words = ev.add(ev.mul(ev.add(ev.constant(2), w.rows), ev.mul(w.experts, blocks)), ev.add(w.experts, ev.constant(1)));
            return ev.mul(words, ev.constant(4));
        }
    };

    pub fn layouts(ev: anytype, a: bind.OpOutputLayoutArgs(@TypeOf(ev.*), @This())) !bind.OutputLayouts(@TypeOf(ev.*), Params) {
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
        return .{
            .padded_order = map,
            .padded_offsets = ev.buffer(&.{ev.add(e, ev.constant(1))}, int, dev, .contiguous),
            .gather_index = ev.buffer(&.{m}, int, dev, .contiguous),
            .padded_to_src = map,
            .combine_sorted = ev.buffer(&.{m}, ev.elementLit(.f32), dev, .contiguous),
            .counts = ev.buffer(&.{e}, int, dev, .contiguous),
            .row_counts = if (a.bias_rows != null) ev.buffer(&.{ r, e }, int, dev, .contiguous) else null,
            .workspace = try ev.deviceWorkspace(Workspace, .{ .pairs = m, .experts = e, .rows = r, .capacity = capacity, .alignment = @backingInt(a.pad_align) }, dev),
        };
    }

    pub const Exec = union(enum) { clear, sort: struct { steps: selection.SortPlan, args: kernel_abi.HostArgs(configs.moe.SortRouting) } };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        if (!p.expert_ids.dl.isCuda()) return error.ExpectedCudaTensor;
        const dev = env.dev;
        try checkRouterBuffers(p);
        const m = p.expert_ids.dl.numel();
        if (m == 0) return .clear;
        const e: u64 = @intCast(@backingInt(p.num_experts));
        const alignment: u32 = @intCast(@backingInt(p.pad_align));
        const capacity = p.padded_order.dl.numel();
        const selected = try select(dev, .{ .pairs = m, .experts = e, .rows = @intCast(@backingInt(p.num_bias_rows)), .capacity = capacity, .alignment = alignment });
        var ws_addr: u64 = 0;
        if (selected.bytes > 0) {
            const ws = p.workspace orelse return error.MissingOutput;
            if (!ws.dl.isCuda()) return error.ExpectedCudaTensor;
            if (ws.dl.device.device_id != dev.device_id) return error.DeviceMismatch;
            if (!ws.dl.isContiguous()) return error.ExpectedContiguous;
            if (ws.dl.nbytes() < selected.bytes or ws.dl.addr() == 0) return error.WorkspaceTooSmall;
            if ((ws.dl.addr() % 4) != 0) return error.AlignmentRequired;
            ws_addr = ws.dl.addr();
        }
        const choice = selected.steps;
        const args: kernel_abi.HostArgs(configs.moe.SortRouting) = .{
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
            .workspace = ws_addr,
            .pairs = @intCast(m),
            .experts = @intCast(e),
            .k = @intCast(p.expert_ids.dl.dim(1)),
            .rows = @intCast(@backingInt(p.num_bias_rows)),
            .alignment = alignment,
            .start = if (p.expert_start >= 0) @intCast(p.expert_start) else 0,
            .capacity = @intCast(capacity),
            .tiles = @intCast(types.ceilDiv(m, router.tile)),
        };
        return .{ .sort = .{ .steps = choice, .args = args } };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        if (exec == .clear) {
            inline for (.{ p.counts, p.padded_offsets }) |v| try ctx.memsetD32(v.dl.addr(), 0, v.dl.numel());
            if (p.row_counts) |v| try ctx.memsetD32(v.dl.addr(), 0, v.dl.numel());
            inline for (.{ p.padded_order, p.padded_to_src }) |v| {
                if (v.dl.numel() > 0) try ctx.memsetD32(v.dl.addr(), 0xffffffff, v.dl.numel());
            }
            return;
        }
        const steps = exec.sort.steps;
        for (steps.steps[0..steps.len]) |step| try ctx.launch(step.kernel, step.launch, exec.sort.args);
    }
};

const test_arches = host.test_arches;
const DeviceInfo = host.DeviceInfo;
const HostEval = bind.HostLayoutEvaluator;

test "expert contracts and dynamic comparison extents" {
    const moe = @This();
    const sel = selection;
    const dev = DeviceInfo.synthetic(89, 128);
    const tensor = HostEval.TensorDescriptor.init;
    const Op = moe.combine_tokens_bf16;
    var args: bind.OpOutputLayoutArgs(HostEval, Op) = .{
        .y = tensor(&.{ 384, 128 }, .bf16),
        .gather_index = tensor(&.{6}, .i32),
        .padded_to_src = tensor(&.{384}, .i32),
        .combine_sorted = tensor(&.{6}, .f32),
        .top_k = 2,
    };
    const layouts = try host.resolveHostOutputLayouts(Op, dev, args);
    try std.testing.expectEqualSlices(u64, &.{ 3, 128 }, layouts.out.dims());
    for ([_]u64{ 0, 4 }) |k| {
        args.top_k = k;
        try std.testing.expectError(error.InvalidTopK, host.resolveHostOutputLayouts(Op, dev, args));
    }
    try std.testing.expectError(error.InvalidClamp, sel.validateClamp(true, 1.0));
    try std.testing.expectError(error.InvalidClamp, sel.validateClamp(false, std.math.nan(f64)));
    try std.testing.expectError(error.UnsupportedArch, sel.select(.synthetic(80, 128), .grouped_gemm_mxfp8, .swiglu, 128, 128, 1));
    try std.testing.expectError(error.UnsupportedArch, sel.select(.synthetic(80, 128), .dispatch_tokens_mxfp8, .swiglu, 0, 0, 1));
    _ = try sel.select(dev, .dispatch_tokens_mxfp8, .swiglu, 128, 0, 1);
    const empty_d_layouts = try host.resolveHostOutputLayouts(moe.dispatch_tokens_mxfp8, dev, .{
        .x = tensor(&.{ 4, 0 }, .fp8_e4m3),
        .x_scale = tensor(&.{ 1, 0, 32, 16 }, .e8m0),
        .padded_order = tensor(&.{128}, .i32),
        .padded_offsets = tensor(&.{2}, .i32),
        .top_k = 2,
    });
    try std.testing.expectEqual(@as(u64, 0), try empty_d_layouts.out.nbytes());
    const pad_half = try host.resolveHostOutputLayouts(moe.grouped_gemm_mxfp8_glu_quantize, dev, .{
        .a = tensor(&.{ 256, 128 }, .fp8_e4m3),
        .w_gate = tensor(&.{ 2, 256, 128 }, .fp8_e4m3),
        .w_up = tensor(&.{ 2, 256, 128 }, .fp8_e4m3),
        .a_scale = tensor(&.{ 2, 1, 32, 16 }, .e8m0),
        .gate_scale = tensor(&.{ 2, 2, 1, 32, 16 }, .e8m0),
        .up_scale = tensor(&.{ 2, 2, 1, 32, 16 }, .e8m0),
        .offsets = tensor(&.{3}, .i32),
        .activation = .swiglu,
        .clamp_limit = 16.0,
        .hidden = 128,
    });
    try std.testing.expectEqualSlices(u64, &.{ 256, 128 }, pad_half.out.dims());
    try std.testing.expectError(error.ShapeOverflow, sel.select(dev, .grouped_gemm_bf16, .swiglu, 1 << 32, 128, 3));
    try std.testing.expectError(error.ShapeMismatch, host.resolveHostOutputLayouts(moe.dispatch_tokens_mxfp8, dev, .{
        .x = tensor(&.{ 31, 128 }, .fp8_e4m3),
        .x_scale = tensor(&.{ 1, 2, 32, 16 }, .e8m0),
        .padded_order = tensor(&.{4344}, .i32),
        .padded_offsets = tensor(&.{33}, .i32),
        .top_k = 8,
    }));
}

test "router dynamic expert bounds, workspace and PDL" {
    @setEvalBranchQuota(100_000);
    const moe = @This();
    const sel = selection;
    const tensor = HostEval.TensorDescriptor.init;
    const S = moe.select_experts;
    const R = moe.sort_routing;
    const dev = DeviceInfo.synthetic(89, 128);
    var args: bind.OpOutputLayoutArgs(HostEval, S) = .{
        .logits = tensor(&.{ 5, 384 }, .f32),
        .bias = tensor(&.{ 2, 384 }, .f32),
        .bias_rows = tensor(&.{5}, .i32),
        .expert_scale = tensor(&.{384}, .f32),
        .score_mode = .sigmoid_renorm,
        .top_k = 6,
        .n_group = 8,
        .topk_group = 4,
        .route_scale = 1,
        .eps = 1e-20,
    };
    const outputs = try host.resolveHostOutputLayouts(S, dev, args);
    try std.testing.expectEqualSlices(u64, &.{ 5, 6 }, outputs.expert_ids.dims());
    args.top_k = 33;
    try std.testing.expectError(error.InvalidTopK, host.resolveHostOutputLayouts(S, dev, args));
    args.top_k = 6;
    args.n_group = 7;
    try std.testing.expectError(error.InvalidGroups, host.resolveHostOutputLayouts(S, dev, args));
    args.n_group = 8;
    args.score_mode = .softmax;
    try std.testing.expectError(error.InvalidScoreMode, host.resolveHostOutputLayouts(S, dev, args));
    args.logits = tensor(&.{ 5, 1025 }, .f32);
    try std.testing.expectError(error.InvalidExperts, host.resolveHostOutputLayouts(S, dev, args));
    const wide_sort = try host.resolveHostOutputLayouts(R, dev, .{
        .expert_ids = tensor(&.{ 16, 40 }, .i32),
        .combine_weights = tensor(&.{ 16, 40 }, .f32),
        .num_experts = 64,
        .pad_align = .align128,
        .expert_start = -1,
        .num_bias_rows = 0,
    });
    try std.testing.expectEqual(@as(u64, 16 * 40 + 128 * 64), try wide_sort.padded_order.numel());
    try std.testing.expectError(error.InvalidExpertStart, host.resolveHostOutputLayouts(R, dev, .{
        .expert_ids = tensor(&.{ 4, 4 }, .i32),
        .combine_weights = tensor(&.{ 4, 4 }, .f32),
        .num_experts = 8,
        .pad_align = .align128,
        .expert_start = @as(i64, std.math.maxInt(i32)) + 1,
        .num_bias_rows = 0,
    }));
    for (test_arches) |sm| {
        const device = DeviceInfo.synthetic(sm, 128);
        inline for (configs.moe.router.policies) |policy| {
            const plan = try sel.selectExperts(device, 31, 32, policy.mode, policy.grouped);
            try std.testing.expectEqualStrings(policy.Key().symbol, types.metadata(plan.kernel).name);
            try std.testing.expectEqual(sm >= 90, plan.launch.pdl);
            try std.testing.expectEqual(@as(u32, if (policy.grouped) 31 else 8), plan.launch.grid[0]);
        }
        for ([_]u64{ 0, 1, 64, 65, 2052, 4096 }) |t| {
            for ([_]u64{ 1, 32, 384, 512, 896, 1024 }) |e| {
                for ([_]u64{ 0, 2, 8 }) |r| {
                    const m = t * 8;
                    const a: bind.OpOutputLayoutArgs(HostEval, R) = .{
                        .expert_ids = tensor(&.{ t, 8 }, .i32),
                        .combine_weights = tensor(&.{ t, 8 }, .f32),
                        .num_experts = e,
                        .pad_align = .align128,
                        .expert_start = -1,
                        .num_bias_rows = r,
                        .bias_rows = if (r != 0) tensor(&.{t}, .i32) else null,
                    };
                    const maps = try host.resolveHostOutputLayouts(R, device, a);
                    try std.testing.expectEqual(m + 128 * e, try maps.padded_order.numel());
                    try std.testing.expectEqual(m, try maps.gather_index.numel());
                    try std.testing.expectEqual(r != 0, maps.row_counts != null);
                    try std.testing.expectEqual(m > 512, maps.workspace != null);
                    if (maps.workspace) |w| try std.testing.expectEqual(((2 + r) * e * ((m + 255) / 256) + e + 1) * 4, try w.nbytes());
                    const plan = try sel.sortRouting(device, m, e, m + 128 * e, 128);
                    try std.testing.expectEqual(@as(usize, if (m <= 512) 1 else 3), plan.len);
                    for (plan.steps[0..plan.len]) |step| try std.testing.expectEqual(sm >= 90, step.launch.pdl);
                }
            }
        }
    }
}

test "sort_routing.plan requires explicit workspace on large inputs even with non-empty PlanEnv workspace" {
    var ids_shape = [_]i64{ 128, 8 }; // m = 1024 > small_limit (512)
    var map_shape = [_]i64{1024 + 128 * 8};
    var off_shape = [_]i64{9};
    var g_shape = [_]i64{1024};
    var cnt_shape = [_]i64{8};
    const mk = struct {
        fn dl(addr: u64, et: bind.ElementType, sh: []i64) bind.DLTensor {
            return .{
                .data = @ptrFromInt(addr),
                .device = .{ .device_type = bind.kDLCUDA, .device_id = 0 },
                .ndim = @intCast(sh.len),
                .dtype = et.toDL(),
                .shape = sh.ptr,
                .strides = null,
                .byte_offset = 0,
            };
        }
    }.dl;
    const ids_dl = mk(0x10000, .i32, &ids_shape);
    const w_dl = mk(0x20000, .f32, &ids_shape);
    const map_dl = mk(0x30000, .i32, &map_shape);
    const off_dl = mk(0x40000, .i32, &off_shape);
    const g_dl = mk(0x50000, .i32, &g_shape);
    const p2s_dl = mk(0x60000, .i32, &map_shape);
    const cs_dl = mk(0x70000, .f32, &g_shape);
    const cnt_dl = mk(0x80000, .i32, &cnt_shape);
    try std.testing.expectError(error.MissingOutput, sort_routing.plan(
        .{ .dev = DeviceInfo.synthetic(89, 128), .workspace = .{ .ptr = 0x90000, .bytes = 32 * 1024 * 1024 } },
        .{
            .expert_ids = .{ .dl = &ids_dl },
            .combine_weights = .{ .dl = &w_dl },
            .bias_rows = null,
            .num_experts = @fromBackingInt(8),
            .pad_align = .align128,
            .expert_start = -1,
            .num_bias_rows = @fromBackingInt(0),
            .padded_order = .{ .dl = &map_dl },
            .padded_offsets = .{ .dl = &off_dl },
            .gather_index = .{ .dl = &g_dl },
            .padded_to_src = .{ .dl = &p2s_dl },
            .combine_sorted = .{ .dl = &cs_dl },
            .counts = .{ .dl = &cnt_dl },
            .row_counts = null,
            .workspace = null,
        },
    ));
}
