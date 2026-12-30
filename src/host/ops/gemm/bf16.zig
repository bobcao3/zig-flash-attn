const dt = host.device_table;
const std = @import("std");
const host = @import("host");
const configs = @import("configs");
const selection = @import("root.zig").selection;
const optAddr = @import("root.zig").optAddr;
const requireWorkspaceSlice = @import("root.zig").requireWorkspaceSlice;
const validateOptionalBiasResidual = @import("root.zig").validateOptionalBiasResidual;
const prodLeadingDims = @import("root.zig").prodLeadingDims;
const lastDim = @import("root.zig").lastDim;
const rowStrideElems = @import("root.zig").rowStrideElems;
const offset = @import("root.zig").offset;
const residualStride = @import("root.zig").residualStride;

fn hasPackedLeadingDims(dl: *const host.DLTensor) bool {
    if (dl.ndim <= 2) return true;
    const ndim: usize = @intCast(dl.ndim);
    var expected = dl.stride(ndim - 2);
    var i: usize = ndim - 2;
    while (i > 0) {
        i -= 1;
        expected = std.math.mul(u64, expected, dl.dim(i + 1)) catch return false;
        if (dl.dim(i) > 1 and dl.stride(i) != expected) return false;
    }
    return true;
}

pub const GemmBf16Params = struct {
    a: host.Tensor,
    b: host.Tensor,
    b_up: ?host.Tensor,
    bias: ?host.Tensor,
    bias_up: ?host.Tensor,
    residual: ?host.Tensor,
    activation: selection.Activation,
    out: host.MutTensor,
    workspace: ?host.MutTensor,
};

pub const gemm_bf16 = struct {
    pub const Params = GemmBf16Params;
    pub const layout_branches = .{
        .b_up = host.LayoutBranch.presence,
        .out = host.LayoutBranch{ .element_types = &.{ .bf16, .f32 } },
    };

    const Request = struct {
        kind: selection.GemmKind,
        activation: selection.Activation,
        m: u32,
        n: u32,
        k: u32,
        budget: u64,
    };
    fn select(dev: dt.DeviceInfo, req: Request) selection.GemmSm80Plan {
        return selection.selectGemmSm80(dev, req.kind, req.activation, req.m, req.n, req.k, req.budget);
    }
    pub const Workspace = struct {
        pub fn exactBytes(dev: host.DeviceInfo, w: anytype) !u64 {
            if (w.m == 0 or w.n == 0 or w.k == 0) return 0;
            if (w.m > std.math.maxInt(u32) or w.n > std.math.maxInt(u32) or w.k > std.math.maxInt(u32)) {
                return error.InvalidShape;
            }
            const kind: selection.GemmKind = if (w.gated)
                .gated
            else if (w.out_et == .f32)
                .store_f32
            else
                .store_bf16;
            return select(dev, .{
                .kind = kind,
                .activation = .none,
                .m = @intCast(w.m),
                .n = @intCast(w.n),
                .k = @intCast(w.k),
                .budget = std.math.maxInt(u64),
            }).total_workspace_bytes;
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

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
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

    pub fn workCounts(p: Params) host.WorkCounts {
        const m = host.layout.leadingAxisProductDL(p.a.dl);
        const k = host.layout.lastAxisDL(p.a.dl);
        const n = host.layout.lastAxisDL(p.out.dl);
        const factor: u64 = if (p.b_up != null) 4 else 2;
        const read_bytes = p.a.dl.nbytes() + p.b.dl.nbytes() +
            host.layout.optionalBytesDL(p.b_up) +
            host.layout.optionalBytesDL(p.bias) +
            host.layout.optionalBytesDL(p.bias_up) +
            host.layout.optionalBytesDL(p.residual);
        return .{
            .flop_count = factor * m * n * k,
            .read_bytes = read_bytes,
            .write_bytes = p.out.dl.nbytes(),
            .compute_unit = .bf16_tensor_core,
        };
    }

    pub fn isSplitK(dev: host.DeviceInfo, p: Params, max_workspace_bytes: u64) bool {
        const m = prodLeadingDims(p.a.dl);
        const k = lastDim(p.a.dl);
        const n = lastDim(p.out.dl);
        if (m == 0 or n == 0 or k == 0) return false;
        const kind: selection.GemmKind = if (p.b_up != null)
            .gated
        else if (p.out.dl.isF32())
            .store_f32
        else
            .store_bf16;
        const choice = select(dev, .{
            .kind = kind,
            .activation = p.activation,
            .m = m,
            .n = n,
            .k = k,
            .budget = max_workspace_bytes,
        });
        return choice.splits > 1 or choice.dp_tiles < choice.tiles_m * choice.tiles_n;
    }

    pub const Exec = struct {
        choice: selection.GemmSm80Plan,
        ws: u64,
        m: u32,
        n: u32,
        k: u32,
        tiles: u32,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        if (!p.a.dl.isCuda() or !p.b.dl.isCuda() or !p.out.dl.isCuda()) return error.ExpectedCudaTensor;
        if (p.a.dl.ndim < 2 or p.b.dl.ndim != 2 or p.out.dl.ndim < 2) return error.InvalidRank;
        const dev_id = p.a.dl.device.device_id;
        if (p.b.dl.device.device_id != dev_id or p.out.dl.device.device_id != dev_id) return error.DeviceMismatch;
        if (p.b_up) |bu| {
            if (!bu.dl.isCuda()) return error.ExpectedCudaTensor;
            if (bu.dl.ndim != 2) return error.InvalidRank;
            if (bu.dl.device.device_id != dev_id) return error.DeviceMismatch;
        }
        const dev = env.dev;
        const m_u64 = blk: {
            var rows: u64 = 1;
            const lead: usize = @intCast(p.a.dl.ndim - 1);
            for (0..lead) |i| rows = std.math.mul(u64, rows, p.a.dl.dim(i)) catch return error.InvalidShape;
            break :blk rows;
        };
        const k_u64: u64 = p.a.dl.dim(@intCast(p.a.dl.ndim - 1));
        const n_u64: u64 = p.out.dl.dim(@intCast(p.out.dl.ndim - 1));
        if (m_u64 == 0 or n_u64 == 0 or k_u64 == 0) return null;
        const m = try dt.toU32(m_u64);
        const k = try dt.toU32(k_u64);
        const n = try dt.toU32(n_u64);

        const kind: selection.GemmKind = if (p.b_up != null) .gated else if (p.out.dl.isF32()) .store_f32 else .store_bf16;
        if (p.a.dl.data == null or p.b.dl.data == null) return error.NullPointer;
        if (!dt.isAligned(p.a.dl.addr(), 16) or !dt.isAligned(p.b.dl.addr(), 16)) return error.AlignmentRequired;
        if (p.a.dl.stride(@intCast(p.a.dl.ndim - 1)) != 1 or p.b.dl.stride(1) != 1) return error.InvalidStride;
        if (m > 1) {
            if (!hasPackedLeadingDims(p.a.dl)) return error.InvalidStride;
            if (rowStrideElems(p.a.dl) < k or rowStrideElems(p.a.dl) % 8 != 0) return error.InvalidStride;
        }
        if (n > 1 and (rowStrideElems(p.b.dl) < k or rowStrideElems(p.b.dl) % 8 != 0)) return error.InvalidStride;
        if (p.b_up) |bu| {
            if (bu.dl.data == null) return error.NullPointer;
            if (!dt.isAligned(bu.dl.addr(), 16)) return error.AlignmentRequired;
            if (bu.dl.stride(1) != 1) return error.InvalidStride;
            if (n > 1 and (rowStrideElems(bu.dl) < k or rowStrideElems(bu.dl) % 8 != 0)) return error.InvalidStride;
            if (n > 1 and rowStrideElems(bu.dl) != rowStrideElems(p.b.dl)) return error.InvalidStride;
        }
        if (p.out.dl.data == null) return error.NullPointer;
        if (!dt.isAligned(p.out.dl.addr(), 16)) return error.AlignmentRequired;
        if (p.out.dl.stride(@intCast(p.out.dl.ndim - 1)) != 1) return error.InvalidStride;
        const out_stride_align: u32 = if (kind == .store_f32) 4 else 8;
        if (m > 1) {
            if (!hasPackedLeadingDims(p.out.dl)) return error.InvalidStride;
            if (rowStrideElems(p.out.dl) < n or rowStrideElems(p.out.dl) % out_stride_align != 0) return error.InvalidStride;
        }
        const bias_align: u64 = switch (kind) {
            .store_bf16 => configs.kernel_abi.pointerAlign(configs.gemm.Sm80Bf16, "bias"),
            .store_f32 => configs.kernel_abi.pointerAlign(configs.gemm.Sm80F32, "bias"),
            .gated => configs.kernel_abi.pointerAlign(configs.gemm.Sm80Gated, "bias"),
        };
        try validateOptionalBiasResidual(dev_id, p.bias, p.bias_up, p.residual, m, n, false, bias_align);
        if (p.residual) |r| {
            if (m > 1) {
                if (r.dl.ndim >= 2 and !hasPackedLeadingDims(r.dl)) return error.InvalidStride;
                if (rowStrideElems(r.dl) < n or rowStrideElems(r.dl) % 8 != 0) return error.InvalidStride;
            }
        }

        const ws_slice = env.workspace;
        const choice = select(dev, .{
            .kind = kind,
            .activation = p.activation,
            .m = m,
            .n = n,
            .k = k,
            .budget = ws_slice.bytes,
        });
        const tiles = choice.tiles_m * choice.tiles_n;
        const ws = try requireWorkspaceSlice(ws_slice, choice.total_workspace_bytes);
        return .{
            .choice = choice,
            .ws = ws,
            .m = m,
            .n = n,
            .k = k,
            .tiles = tiles,
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const choice = exec.choice;
        const ws = exec.ws;
        const m = exec.m;
        const n = exec.n;
        const k = exec.k;
        const tiles = exec.tiles;
        const counters = offset(ws, choice.counters_offset);
        if (ws != 0) {
            try ctx.memsetD32(counters, 0, if (choice.splits > 1) tiles else tiles - choice.dp_tiles);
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
        switch (choice.kernel) {
            .bf16 => |kern| {
                const width = n - choice.tail_n;
                try ctx.launch(kern, choice.launch, .{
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
                    .panel = choice.panel,
                    .by_columns = choice.by_columns,
                    .splits = choice.splits,
                    .dp_tiles = choice.dp_tiles,
                });
                const tail_kern = choice.tail_kernel orelse return;
                const bytes = @as(u64, width) * 2;
                try ctx.launch(tail_kern, choice.tail_launch, .{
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
                    .n = choice.tail_n,
                    .k = k,
                    .panel = choice.tail_panel,
                    .by_columns = choice.tail_by_columns,
                    .splits = 1,
                    .dp_tiles = choice.tail_tiles_m * choice.tail_tiles_n,
                });
            },
            .f32 => |kern| try ctx.launch(kern, choice.launch, .{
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
                .panel = choice.panel,
                .by_columns = choice.by_columns,
                .splits = choice.splits,
                .dp_tiles = choice.dp_tiles,
            }),
            .gated => |kern| try ctx.launch(kern, choice.launch, .{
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
                .panel = choice.panel,
                .by_columns = choice.by_columns,
                .splits = choice.splits,
                .dp_tiles = choice.dp_tiles,
            }),
        }
    }
};
