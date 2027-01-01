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
const checkedFlattenedRowStride = @import("root.zig").checkedFlattenedRowStride;
const checkedProdLeadingDims = @import("root.zig").checkedProdLeadingDims;
const checkedLastDim = @import("root.zig").checkedLastDim;
const offset = @import("root.zig").offset;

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
    fn select(dev: dt.DeviceInfo, req: Request) !selection.GemmSm80Plan {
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
            return (try select(dev, .{
                .kind = kind,
                .activation = .none,
                .m = @intCast(w.m),
                .n = @intCast(w.n),
                .k = @intCast(w.k),
                .budget = std.math.maxInt(u64),
            })).total_workspace_bytes;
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

    pub fn workCounts(p: Params) !host.WorkCounts {
        if (p.a.dl.ndim < 2 or p.b.dl.ndim != 2 or p.out.dl.ndim < 2) return error.InvalidRank;
        const m = try host.layout.checkedLeadingAxisProductDL(p.a.dl);
        const k = try host.layout.checkedLastAxisDL(p.a.dl);
        const n = try host.layout.checkedLastAxisDL(p.out.dl);
        const factor: u64 = if (p.b_up != null) 4 else 2;
        const cm = host.layout.checkedMulU64;
        const ca = host.layout.checkedAddU64;
        const read_bytes = try ca(
            try ca(try ca(try p.a.dl.checkedNbytes(), try p.b.dl.checkedNbytes()), try host.layout.checkedOptionalBytesDL(p.b_up)),
            try ca(try ca(try host.layout.checkedOptionalBytesDL(p.bias), try host.layout.checkedOptionalBytesDL(p.bias_up)), try host.layout.checkedOptionalBytesDL(p.residual)),
        );
        return .{
            .flop_count = try cm(try cm(try cm(factor, m), n), k),
            .read_bytes = read_bytes,
            .write_bytes = try p.out.dl.checkedNbytes(),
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
        }) catch return false;
        return choice.splits > 1 or choice.dp_tiles < choice.tiles_m * choice.tiles_n;
    }

    pub const Exec = struct {
        choice: selection.GemmSm80Plan,
        ws: u64,
        m: u32,
        n: u32,
        k: u32,
        tiles: u32,
        a_stride: u32,
        b_stride: u32,
        out_stride: u32,
        res_stride: u32,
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
        if (p.b_up == null and p.bias_up != null) return error.UnsupportedOptions;
        if (p.out.dl.isF32()) {
            if (p.b_up != null) return error.InvalidDtype;
            if (p.activation != .none or p.residual != null) return error.UnsupportedOptions;
        }
        const dev = env.dev;
        const m = try checkedProdLeadingDims(p.a.dl);
        const k = try checkedLastDim(p.a.dl);
        const n = try checkedLastDim(p.out.dl);
        if (m == 0 or n == 0 or k == 0) return null;

        const kind: selection.GemmKind = if (p.b_up != null) .gated else if (p.out.dl.isF32()) .store_f32 else .store_bf16;
        const out_stride_align: u32 = if (kind == .store_f32) 4 else 8;
        if (k % 8 != 0 or n % out_stride_align != 0) return error.InvalidShape;
        if (p.a.dl.data == null or p.b.dl.data == null or p.out.dl.data == null) return error.NullPointer;
        if (!dt.isAligned(try p.a.dl.checkedAddr(), 16) or !dt.isAligned(try p.b.dl.checkedAddr(), 16) or !dt.isAligned(try p.out.dl.checkedAddr(), 16)) {
            return error.AlignmentRequired;
        }
        const a_stride = try checkedFlattenedRowStride(p.a.dl);
        const b_stride = try checkedFlattenedRowStride(p.b.dl);
        const out_stride = try checkedFlattenedRowStride(p.out.dl);
        if (a_stride % 8 != 0) return error.InvalidStride;
        if (b_stride % 8 != 0) return error.InvalidStride;
        if (p.b_up) |bu| {
            if (bu.dl.data == null) return error.NullPointer;
            if (!dt.isAligned(try bu.dl.checkedAddr(), 16)) return error.AlignmentRequired;
            const bu_stride = try checkedFlattenedRowStride(bu.dl);
            if (bu_stride % 8 != 0 or bu_stride != b_stride) return error.InvalidStride;
        }
        if (out_stride % out_stride_align != 0) return error.InvalidStride;
        const bias_align: u64 = switch (kind) {
            .store_bf16 => configs.kernel_abi.pointerAlign(configs.gemm.Sm80Bf16, "bias"),
            .store_f32 => configs.kernel_abi.pointerAlign(configs.gemm.Sm80F32, "bias"),
            .gated => configs.kernel_abi.pointerAlign(configs.gemm.Sm80Gated, "bias"),
        };
        try validateOptionalBiasResidual(dev_id, p.bias, p.bias_up, p.residual, m, n, false, bias_align);
        const res_stride: u32 = if (p.residual) |r| blk: {
            const rs = try checkedFlattenedRowStride(r.dl);
            if (rs < n or (m > 1 and rs % 8 != 0)) return error.InvalidStride;
            break :blk rs;
        } else 0;

        const ws_slice = env.workspace;
        const choice = try select(dev, .{
            .kind = kind,
            .activation = p.activation,
            .m = m,
            .n = n,
            .k = k,
            .budget = ws_slice.bytes,
        });
        const tiles = try dt.toGridDim(@as(u64, choice.tiles_m) * choice.tiles_n);
        const ws = try requireWorkspaceSlice(ws_slice, choice.total_workspace_bytes);
        return .{
            .choice = choice,
            .ws = ws,
            .m = m,
            .n = n,
            .k = k,
            .tiles = tiles,
            .a_stride = a_stride,
            .b_stride = b_stride,
            .out_stride = out_stride,
            .res_stride = res_stride,
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const choice = exec.choice;
        const ws = exec.ws;
        const m = exec.m;
        const n = exec.n;
        const k = exec.k;
        const tiles = exec.tiles;
        const count = if (choice.splits > 1) tiles else tiles - choice.dp_tiles;
        const counters = try ctx.counters(.memset, count, offset(ws, choice.counters_offset));

        const a = p.a.dl.addr();
        const b = p.b.dl.addr();
        const out = p.out.dl.addr();
        const bias = optAddr(p.bias);
        const res = optAddr(p.residual);
        const a_stride = exec.a_stride;
        const b_stride = exec.b_stride;
        const out_stride = exec.out_stride;
        const res_stride = exec.res_stride;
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
