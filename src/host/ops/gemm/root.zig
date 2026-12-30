const std = @import("std");
const host = @import("host");
const dt = host.device_table;
const configs = @import("configs");
const ops = configs.device_module;
const kernel_abi = configs.kernel_abi;
pub const selection = @import("selection.zig");

pub const GemmBf16Params = @import("bf16.zig").GemmBf16Params;

pub const GemmFp8Params = @import("fp8.zig").GemmFp8Params;

pub const GemmMxfp8Params = @import("mxfp8.zig").GemmMxfp8Params;

pub const GemmGluQuantizeParams = @import("glu.zig").GemmGluQuantizeParams;

pub const GemmMxfp8QkRmsNormRopeParams = @import("qkv.zig").GemmMxfp8QkRmsNormRopeParams;

pub fn gemmFp8PlanIsSplitK(choice: selection.GemmFp8Plan) bool {
    return switch (choice.path) {
        .sm89_tiled => if (choice.sm89_plan) |sp| sp.data_parallel_tiles < sp.tiles_m * sp.tiles_n else false,
        .sm90_decode, .sm100_decode, .sm120_decode => choice.reduce_kernel != null,
        .sm90_split, .sm120_split => choice.splits > 1,
        .sm90_tiled, .sm100_tiled, .sm120_tiled => false,
    };
}

pub const ScaleDescriptor = host.HostLayoutEvaluator.TensorDescriptor;

pub fn inferScaling(scale_a: ScaleDescriptor, scale_b: ScaleDescriptor, padded_n: u32, k: u32) !selection.GemmFp8Scaling {
    if (scale_a.numel() == 1 and scale_b.numel() == 1) return .tensorwise;
    const any_e8m0 = scale_a.element_type.isE8m0Compatible() or scale_b.element_type.isE8m0Compatible();
    const block128_scaling: selection.GemmFp8Scaling = if (any_e8m0) .block128_e8m0 else .block128_f32;
    if (scale_a.is4DScaleAtom()) {
        if (scale_a.element_type.isE8m0Compatible()) {
            const blocks_per_row: u64 = scale_a.shape[1] * 4;
            if (blocks_per_row == dt.ceilDiv(k, 32)) return .mxfp8;
        }
        return block128_scaling;
    }
    if (k >= 128) {
        const k_blocks = dt.ceilDiv(k, 128);
        if (scale_a.ndim == 2 and scale_a.shape[1] == k_blocks) {
            if (k_blocks > 1) return block128_scaling;
            const n_blocks = dt.ceilDiv(padded_n, 128);
            const b_is_block = scale_b.ndim == 2 and scale_b.shape[0] == n_blocks and scale_b.shape[1] == 1;
            const b_is_rowwise = scale_b.shape[0] == padded_n and
                (scale_b.ndim == 1 or (scale_b.ndim == 2 and scale_b.shape[1] == 1));
            if (b_is_block and !b_is_rowwise) return block128_scaling;
            if (b_is_rowwise and !b_is_block) return .rowwise;
            if (b_is_block and b_is_rowwise) {
                return if (any_e8m0) .block128_e8m0 else .rowwise;
            }
            return error.InvalidScaleShape;
        }
    }
    return .rowwise;
}

pub fn validateScaleShapes(
    scaling: selection.GemmFp8Scaling,
    sa: ScaleDescriptor,
    sb: ScaleDescriptor,
    up_scale: ?ScaleDescriptor,
    m: u32,
    padded_n: u32,
    k: u32,
    transpose_a: bool,
) !void {
    switch (scaling) {
        .tensorwise => {
            if (sa.numel() != 1 or sb.numel() != 1) return error.InvalidScaleShape;
            if (up_scale) |us| if (us.numel() != 1) return error.InvalidScaleShape;
        },
        .rowwise => {
            if (sa.numel() < m or (sa.ndim != 1 and sa.shape[sa.ndim - 1] != 1)) return error.InvalidScaleShape;
            if (sb.numel() < padded_n or (sb.ndim != 1 and sb.shape[sb.ndim - 1] != 1)) return error.InvalidScaleShape;
            if (up_scale) |us| {
                if (us.numel() < padded_n or (us.ndim != 1 and us.shape[us.ndim - 1] != 1)) return error.InvalidScaleShape;
            }
        },
        .block128_f32, .block128_e8m0 => {
            const k_blocks = dt.ceilDiv(k, 128);
            const n_blocks = dt.ceilDiv(padded_n, 128);
            const m_atoms = dt.ceilDiv(m, 128);
            const k_atoms = dt.ceilDiv(k, 512);
            if (sa.is4DScaleAtom()) {
                if (sa.shape[0] < m_atoms or sa.shape[1] < k_atoms) return error.InvalidScaleShape;
            } else {
                if (sa.ndim != 2 or sa.shape[0] < m or sa.shape[1] < k_blocks) return error.InvalidScaleShape;
            }
            if (sb.ndim != 2 or sb.shape[0] < n_blocks or sb.shape[1] < k_blocks) return error.InvalidScaleShape;
            if (up_scale) |us| {
                if (us.ndim != 2 or us.shape[0] < n_blocks or us.shape[1] < k_blocks) return error.InvalidScaleShape;
            }
        },
        .mxfp8 => {
            const m_atoms = dt.ceilDiv(m, 128);
            const n_atoms = dt.ceilDiv(padded_n, 128);
            const k_atoms = dt.ceilDiv(k, 128);
            if (transpose_a) {
                if (!sa.is4DScaleAtom() or sa.shape[0] < k_atoms or sa.shape[1] < m_atoms) return error.InvalidScaleShape;
                if (!sb.is4DScaleAtom() or sb.shape[0] < k_atoms or sb.shape[1] < n_atoms) return error.InvalidScaleShape;
            } else {
                if (!sa.is4DScaleAtom() or sa.shape[0] < m_atoms or sa.shape[1] < k_atoms) return error.InvalidScaleShape;
                if (!sb.is4DScaleAtom() or sb.shape[0] < n_atoms or sb.shape[1] < k_atoms) return error.InvalidScaleShape;
            }
            if (up_scale) |us| {
                if (!us.is4DScaleAtom() or us.shape[0] < n_atoms or us.shape[1] < k_atoms) return error.InvalidScaleShape;
            }
        },
    }
}

pub fn validateRuntimeScale(dev_id: i32, dl: *const host.DLTensor) !void {
    if (!dl.isCuda()) return error.ExpectedCudaTensor;
    if (dl.device.device_id != dev_id) return error.DeviceMismatch;
    if (dl.data == null) return error.NullPointer;
    const is_atom = dl.ndim == 4 and dl.dim(2) == 32 and dl.dim(3) == 16;
    if (dl.isF32()) {
        const align_bytes: u64 = if (is_atom) 16 else 4;
        if (!dt.isAligned(dl.addr(), align_bytes)) return error.AlignmentRequired;
    } else if (dl.isE8m0()) {
        if (is_atom and !dt.isAligned(dl.addr(), kernel_abi.pointerAlign(configs.gemm.Sm90Store(u8, true), "s_a"))) return error.AlignmentRequired;
    }
}

pub fn requiredBiasAlign(choice: selection.GemmFp8Plan) u64 {
    if (choice.sm89_plan) |sp| {
        if (sp.low_rank_kernel != null) return kernel_abi.pointerAlign(configs.gemm.Sm89LowRank, "bias");
        return switch (sp.kernel) {
            .gated => kernel_abi.pointerAlign(configs.gemm.Sm89Gated(.rowwise), "bias_gate"),
            .store => if (sp.scaling == .mxfp8)
                kernel_abi.pointerAlign(configs.gemm.Sm89Store(.mxfp8), "bias")
            else
                kernel_abi.pointerAlign(configs.gemm.Sm89Store(.rowwise), "bias"),
            .glu, .qkv => 4,
        };
    }
    return switch (choice.kernel) {
        .sm89_store, .sm89_gated, .sm89_low_rank => 4,
        .sm90_decode => if (choice.reduce_kernel != null)
            kernel_abi.pointerAlign(configs.gemm.Reduce, "bias")
        else
            kernel_abi.pointerAlign(configs.gemm.Sm90Decode(f32, false), "bias"),
        .sm90_store, .sm90_split => kernel_abi.pointerAlign(configs.gemm.Sm90Store(f32, false), "bias"),
        .sm100_decode => if (choice.reduce_kernel != null)
            kernel_abi.pointerAlign(configs.gemm.Reduce, "bias")
        else
            kernel_abi.pointerAlign(configs.gemm.Sm100Decode, "bias"),
        .sm100_store => kernel_abi.pointerAlign(configs.gemm.Sm100Store, "bias"),
        .sm100_low_rank => kernel_abi.pointerAlign(configs.gemm.Sm100LowRank, "bias"),
        .sm120_decode => if (choice.reduce_kernel != null)
            kernel_abi.pointerAlign(configs.gemm.Reduce, "bias")
        else
            kernel_abi.pointerAlign(configs.gemm.Sm120Decode(.mxfp8), "bias"),
        .sm120_store, .sm120_split, .sm120_low_rank => kernel_abi.pointerAlign(configs.gemm.Sm120Store(.mxfp8), "bias"),
    };
}

pub fn requiredBScaleAlign(choice: selection.GemmFp8Plan) u64 {
    return switch (choice.recipe) {
        .fp8_rowwise => if (choice.sm89_plan != null)
            4
        else if (choice.reduce_kernel != null)
            kernel_abi.pointerAlign(configs.gemm.Reduce, "scale_w")
        else switch (choice.kernel) {
            .sm100_store => kernel_abi.pointerAlign(configs.gemm.Sm100Store, "column_scales"),
            else => 4,
        },
        .fp8_block128_f32 => 4,
        .fp8_block128_e8m0 => if (choice.sm89_plan != null)
            1
        else switch (choice.kernel) {
            .sm100_store => kernel_abi.pointerAlign(configs.gemm.Sm100Store, "weight_scales"),
            .sm100_decode => kernel_abi.pointerAlign(configs.gemm.Sm100Decode, "weight_words"),
            else => 1,
        },
        .mxfp8 => 16,
    };
}

pub fn validateOptionalBiasResidual(
    dev_id: i32,
    bias: ?host.Tensor,
    bias_up: ?host.Tensor,
    residual: ?host.Tensor,
    m: u32,
    n: u32,
    allow_f32_residual: bool,
    bias_align: u64,
) !void {
    inline for (.{ bias, bias_up }) |opt_b| {
        if (opt_b) |b| {
            if (!b.dl.isCuda()) return error.ExpectedCudaTensor;
            if (b.dl.device.device_id != dev_id) return error.DeviceMismatch;
            if (b.dl.data == null) return error.NullPointer;
            if (!b.dl.isBf16()) return error.InvalidDtype;
            if (!b.dl.isContiguous()) return error.ExpectedContiguous;
            if (b.dl.numel() < n) return error.ShapeMismatch;
            if (!dt.isAligned(b.dl.addr(), bias_align)) return error.AlignmentRequired;
        }
    }
    if (residual) |r| {
        if (!r.dl.isCuda()) return error.ExpectedCudaTensor;
        if (r.dl.device.device_id != dev_id) return error.DeviceMismatch;
        if (r.dl.data == null) return error.NullPointer;
        if (!r.dl.isBf16() and !(allow_f32_residual and r.dl.isF32())) return error.InvalidDtype;
        if (prodLeadingDims(r.dl) != m or lastDim(r.dl) < n) return error.ShapeMismatch;
        if (r.dl.ndim > 0 and r.dl.stride(@intCast(r.dl.ndim - 1)) != 1) return error.InvalidStride;
        if (!dt.isAligned(r.dl.addr(), 16)) return error.AlignmentRequired;
    }
}

pub fn optAddr(t: ?host.Tensor) u64 {
    return if (t) |x| x.dl.addr() else 0;
}

pub fn optMutAddr(t: ?host.MutTensor) u64 {
    return if (t) |x| x.dl.addr() else 0;
}

pub fn requireWorkspaceSlice(ws: host.WorkspaceSlice, required: u64) !u64 {
    if (required == 0) return 0;
    if (ws.bytes < required or ws.ptr == 0) {
        return if (ws.bytes == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
    }
    return ws.ptr;
}

pub fn prodLeadingDims(dl: *const host.DLTensor) u32 {
    if (dl.ndim < 2) return 1;
    var rows: u64 = 1;
    const lead: usize = @intCast(dl.ndim - 1);
    for (0..lead) |i| rows *= dl.dim(i);
    return @intCast(rows);
}

pub fn lastDim(dl: *const host.DLTensor) u32 {
    if (dl.ndim == 0) return 0;
    return @intCast(dl.dim(@intCast(dl.ndim - 1)));
}

pub fn rowStrideElems(dl: *const host.DLTensor) u32 {
    if (dl.ndim < 2) return 0;
    return @intCast(dl.stride(@intCast(dl.ndim - 2)));
}

pub fn isScale4DAtom(t: host.Tensor) bool {
    return t.dl.ndim == 4 and t.dl.dim(2) == 32 and t.dl.dim(3) == 16;
}

pub fn scaleRowsCols(t: host.Tensor, k: u32, is_block: bool, is_atom_a: bool) struct { rows: u32, blocks: u32 } {
    if (t.dl.numel() == 1) return .{ .rows = 0, .blocks = 0 };
    if (is_atom_a) return .{ .rows = 16, .blocks = dt.ceilDiv(k, 512) };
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

pub fn offset(addr: u64, bytes: u64) u64 {
    return if (addr == 0) 0 else addr + bytes;
}

pub fn residualStride(residual: ?host.Tensor) u32 {
    return if (residual) |r| rowStrideElems(r.dl) else 0;
}

pub const Sm89Workspace = struct {
    partials: u64 = 0,
    counters: u64 = 0,

    pub fn prepare(choice: selection.GemmFp8Sm89Plan, addr: u64, ctx: host.Context) !Sm89Workspace {
        const count = choice.tiles_m * choice.tiles_n - choice.data_parallel_tiles;
        if (count == 0) return .{};
        const counters = addr + choice.counters_offset;
        try ctx.memsetD32(counters, 0, count);
        return .{ .partials = addr, .counters = counters };
    }
};

pub const Product = struct {
    a: host.Tensor,
    b: host.Tensor,
    a_scale: host.Tensor,
    b_scale: host.Tensor,
    out: host.MutTensor,
    bias: ?host.Tensor = null,
    residual: ?host.Tensor = null,
    low: ?host.Tensor = null,
    up: ?host.Tensor = null,
};

pub fn launchSm89(choice: selection.GemmFp8Sm89Plan, p: Product, epilogue: ?GemmFp8Params, ws_ptr: u64, ctx: host.Context) !void {
    const m = prodLeadingDims(p.a.dl);
    const k = lastDim(p.a.dl);
    const n = lastDim(p.out.dl);
    const ws = try Sm89Workspace.prepare(choice, ws_ptr, ctx);
    const expect_e8m0 = choice.scaling == .block128_e8m0 or choice.scaling == .mxfp8;
    if (expect_e8m0) {
        if (!p.a_scale.dl.isE8m0() or !p.b_scale.dl.isE8m0()) return error.InvalidScaleDtype;
    } else if (!p.a_scale.dl.isF32() or !p.b_scale.dl.isF32()) {
        return error.InvalidScaleDtype;
    }
    const block = choice.scaling.isBlock128();
    const atom = block and isScale4DAtom(p.a_scale);
    const sa = scaleRowsCols(p.a_scale, k, block, atom);
    const sb = scaleRowsCols(p.b_scale, k, block, false);
    const a_scale_swizzled: u32 = @intFromBool(atom);
    const residual_f32: u32 = @intFromBool(choice.scaling == .mxfp8 and p.residual != null and p.residual.?.dl.isF32());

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
        return ctx.launch(choice.low_rank_kernel.?, choice.launch, .{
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
            .residual_f32 = residual_f32,
            .out_stride = out_stride,
            .res_stride = res_stride,
            .m = m,
            .n = n,
            .k = k,
            .rank = lastDim(p.low.?.dl),
            .panel = choice.panel,
            .along_m = choice.along_m,
            .dp_tiles = choice.data_parallel_tiles,
        });
    }
    switch (choice.kernel) {
        .gated => |kern| {
            const e = epilogue.?;
            const up_scale = e.up_scale orelse return error.MissingScaleUp;
            if (expect_e8m0) {
                if (!up_scale.dl.isE8m0()) return error.InvalidScaleDtype;
            } else if (!up_scale.dl.isF32()) {
                return error.InvalidScaleDtype;
            }
            const su = scaleRowsCols(up_scale, k, block, false);
            return ctx.launch(kern, choice.launch, .{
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
                .a_scale_swizzled = a_scale_swizzled,
                .out_stride = out_stride,
                .res_stride = res_stride,
                .m = m,
                .n = n,
                .k = k,
                .panel = choice.panel,
                .along_m = choice.along_m,
                .dp_tiles = choice.data_parallel_tiles,
            });
        },
        .store => |kern| {
            const width = n - choice.tail_n;
            try ctx.launch(kern, choice.launch, .{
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
                .a_scale_swizzled = a_scale_swizzled,
                .residual_f32 = residual_f32,
                .out_stride = out_stride,
                .res_stride = res_stride,
                .m = m,
                .n = width,
                .k = k,
                .panel = choice.panel,
                .along_m = choice.along_m,
                .dp_tiles = choice.data_parallel_tiles,
            });
            const tail_kern = choice.tail_kernel orelse return;
            const scale_row: u64 = if (block) width / 128 else width;
            const scale_offset = scale_row * sb.rows * p.b_scale.dl.elemBytes();
            const bytes = @as(u64, width) * 2;
            try ctx.launch(tail_kern, choice.tail_launch, .{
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
                .a_scale_swizzled = a_scale_swizzled,
                .residual_f32 = residual_f32,
                .out_stride = out_stride,
                .res_stride = res_stride,
                .m = m,
                .n = choice.tail_n,
                .k = k,
                .panel = choice.tail_panel,
                .along_m = choice.tail_along_m,
                .dp_tiles = choice.tail_tiles_m * choice.tail_tiles_n,
            });
        },
        .glu, .qkv => unreachable,
    }
}

pub fn fp8Map(ctx: host.Context, addr: u64, rows: u32, cols: u32, tile_rows: u32) !kernel_abi.TensorMap {
    return ctx.encodeTma2D(host.tma.DATA_TYPE_UINT8, addr, rows, cols, cols, tile_rows, 128, host.tma.SWIZZLE_128B);
}

pub fn scaleMap(ctx: host.Context, scale: host.Tensor) !kernel_abi.TensorMap {
    return ctx.encodeTmaScaleAtoms(scale.dl.addr(), scale.dl.nbytes() / 512);
}

pub fn gemmFp8WorkspaceBoundBytes(
    eval: anytype,
    m: @TypeOf(eval.*).Extent,
    padded_n: @TypeOf(eval.*).Extent,
) @TypeOf(eval.*).Extent {
    const sm_count = eval.deviceSmCount();
    const sm_term = eval.add(
        eval.add(
            eval.mul(eval.constant(2 * 128 * 256 * @sizeOf(f32)), sm_count),
            eval.mul(
                eval.mul(eval.ceilDiv(m, eval.constant(32)), eval.ceilDiv(padded_n, eval.constant(32))),
                eval.constant(4),
            ),
        ),
        eval.constant(4096),
    );
    const sm120_term = eval.add(
        eval.mul(eval.ceilDiv(padded_n, eval.constant(128)), eval.constant(1048576)),
        eval.constant(4096),
    );
    return eval.max(sm_term, sm120_term);
}

pub fn launchProduct(choice: selection.GemmFp8Plan, p: Product, ws: u64, ctx: host.Context) !void {
    if (choice.sm89_plan) |sp| return launchSm89(sp, p, null, ws, ctx);

    const m = if (choice.transpose_a) lastDim(p.a.dl) else prodLeadingDims(p.a.dl);
    const k = if (choice.transpose_a) prodLeadingDims(p.a.dl) else lastDim(p.a.dl);
    const padded_n = if (choice.transpose_a) lastDim(p.b.dl) else prodLeadingDims(p.b.dl);
    const n = lastDim(p.out.dl);
    const k_blocks = dt.ceilDiv(k, 128);
    const scale_blocks = 4 * dt.ceilDiv(k, 512);
    const out_stride = rowStrideElems(p.out.dl);
    const res_stride = residualStride(p.residual);
    try selection.validateStrides(choice, n, out_stride, res_stride);
    const a = p.a.dl.addr();
    const b = p.b.dl.addr();
    const sa = p.a_scale.dl.addr();
    const sb = p.b_scale.dl.addr();
    const out = p.out.dl.addr();
    const bias = optAddr(p.bias);
    const res = optAddr(p.residual);
    switch (choice.kernel) {
        .sm89_store, .sm89_gated, .sm89_low_rank => unreachable,
        .sm90_decode => |kern| {
            const w_map = try fp8Map(ctx, b, padded_n, k, 128);
            const x_map = try fp8Map(ctx, a, m, k, choice.token_tile);
            try ctx.launch(kern, choice.launch, .{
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
            const w_map = try fp8Map(ctx, b, padded_n, k, 128);
            const x_map = try fp8Map(ctx, a, m, k, choice.token_tile);
            const x_scale = if (choice.recipe == .fp8_rowwise) x_map else try scaleMap(ctx, p.a_scale);
            const w_scale = if (choice.recipe == .mxfp8) try scaleMap(ctx, p.b_scale) else x_scale;
            const blocks = if (choice.recipe == .fp8_block128_e8m0) scale_blocks / 4 else k_blocks;
            try ctx.launch(kern, choice.launch, .{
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
            const w_map = try fp8Map(ctx, b, padded_n, k, 128);
            const x_map = try fp8Map(ctx, a, m, k, choice.token_tile);
            try ctx.launch(kern, choice.launch, .{
                .w_map = w_map,
                .x_map = x_map,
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
                .ctas = choice.ctas,
            });
        },
        .sm90_store => |kern| {
            const a_map = try fp8Map(ctx, a, m, k, choice.tile_m);
            const b_map = try fp8Map(ctx, b, padded_n, k, choice.tile_n / 2);
            const tiles_n = dt.ceilDiv(padded_n, choice.tile_n);
            return ctx.launch(kern, choice.launch, .{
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
                .panel = choice.panel,
                .by_columns = choice.by_columns,
            });
        },
        .sm90_split => |kern| {
            const a_map = try fp8Map(ctx, a, m, k, choice.tile_m);
            const b_map = try fp8Map(ctx, b, padded_n, k, choice.tile_n / 2);
            const tiles_n = dt.ceilDiv(padded_n, choice.tile_n);
            const counters = ws + choice.counters_offset;
            const pairs_m = dt.ceilDiv(m, 2 * choice.tile_m);
            const groups = (pairs_m * tiles_n - choice.whole) * 2 * (choice.tile_m / 64);
            try ctx.memsetD32(counters, 0, groups);
            return ctx.launch(kern, choice.launch, .{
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
                .whole = choice.whole,
                .splits = choice.splits,
                .panel = choice.panel,
                .by_columns = choice.by_columns,
            });
        },
        .sm100_low_rank => |kern| {
            const a_map = try fp8Map(ctx, a, m, k, 128);
            const b_map = try fp8Map(ctx, b, padded_n, k, 128);
            const a_scale = try scaleMap(ctx, p.a_scale);
            const b_scale = try scaleMap(ctx, p.b_scale);
            const y_map = try ctx.encodeTma2D(host.tma.DATA_TYPE_BFLOAT16, out, m, n, @as(u64, out_stride) * 2, 32, 64, host.tma.SWIZZLE_128B);
            const tm = dt.ceilDiv(m, 256);
            const tn = dt.ceilDiv(n, 256);
            const rank = lastDim(p.low.?.dl);
            const rank_step = configs.gemm.gemm_fp8_sm100.rank_step;
            if (rank == 0 or rank % rank_step != 0 or rank != lastDim(p.up.?.dl)) return error.InvalidShape;
            const stride = @as(u64, rank) * 2;
            const low = try ctx.encodeTma2D(host.tma.DATA_TYPE_BFLOAT16, optAddr(p.low), m, rank, stride, 128, 64, host.tma.SWIZZLE_128B);
            const up = try ctx.encodeTma2D(host.tma.DATA_TYPE_BFLOAT16, optAddr(p.up), n, rank, stride, 128, 64, host.tma.SWIZZLE_128B);
            return ctx.launch(kern, choice.launch, .{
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
                .panel = choice.panel,
                .by_columns = choice.by_columns,
            });
        },
        .sm100_store => |kern| {
            const a_map = if (choice.transpose_a) try fp8Map(ctx, a, k, m, 128) else try fp8Map(ctx, a, m, k, 128);
            const b_map = if (choice.transpose_a) try fp8Map(ctx, b, k, n, 128) else try fp8Map(ctx, b, padded_n, k, 128);
            const a_scale = if (choice.recipe == .fp8_rowwise) a_map else try scaleMap(ctx, p.a_scale);
            const b_scale = if (choice.recipe == .mxfp8) try scaleMap(ctx, p.b_scale) else a_scale;
            const y_map = try ctx.encodeTma2D(host.tma.DATA_TYPE_BFLOAT16, out, m, n, @as(u64, out_stride) * 2, 32, 64, host.tma.SWIZZLE_128B);
            const tm = dt.ceilDiv(m, 256);
            const tn = dt.ceilDiv(n, 256);
            const blocks = if (choice.recipe == .fp8_block128_e8m0) scale_blocks / 4 else if (choice.transpose_a) dt.ceilDiv(m, 128) else k_blocks;
            return ctx.launch(kern, choice.launch, .{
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
                .b_blocks = dt.ceilDiv(padded_n, 128),
                .residual_stride = res_stride,
                .panel = choice.panel,
                .by_columns = choice.by_columns,
            });
        },
        .sm120_split => |kern| {
            const a_map = try fp8Map(ctx, a, m, k, 128);
            const b_map = try fp8Map(ctx, b, padded_n, k, 256);
            try ctx.launch(kern, choice.launch, .{
                .a_map = a_map,
                .b_map = b_map,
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
                .splits = choice.splits,
                .panel = choice.panel,
                .by_columns = choice.by_columns,
            });
        },
        .sm120_low_rank => |kern| {
            const a_map = try fp8Map(ctx, a, m, k, 128);
            const b_map = try fp8Map(ctx, b, padded_n, k, 256);
            return ctx.launch(kern, choice.launch, .{
                .a_map = a_map,
                .b_map = b_map,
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
                .panel = choice.panel,
                .by_columns = choice.by_columns,
            });
        },
        .sm120_store => |kern| {
            const a_map = try fp8Map(ctx, a, m, k, 128);
            const b_map = try fp8Map(ctx, b, padded_n, k, 256);
            const split_row = (choice.bands - choice.tail_bands) * 128;
            try ctx.launch(kern, choice.launch, .{
                .a_map = a_map,
                .b_map = b_map,
                .out = out,
                .bias = bias,
                .residual = res,
                .scale_a = sa,
                .scale_b = sb,
                .m = @min(m, split_row),
                .n = n,
                .padded_n = padded_n,
                .k = k,
                .panel = choice.panel,
                .by_columns = choice.by_columns,
            });
            if (choice.tail_kernel) |tail_kern| {
                const rows = m - split_row;
                const bytes = @as(u64, split_row) * n * 2;
                const sa_offset = if (choice.recipe == .fp8_rowwise)
                    @as(u64, split_row) * 4
                else
                    @as(u64, split_row / 128) * (p.a_scale.dl.nbytes() / choice.bands);
                const kl = dt.metadata(tail_kern).launch;
                const cfg: dt.LaunchConfig = .{
                    .grid = .{ choice.tail_bands * dt.ceilDiv(n, 128), 1, 1 },
                    .block = .{ kl.threads, 1, 1 },
                    .shared_bytes = kl.shared_bytes,
                    .pdl = choice.launch.pdl,
                };
                const tail_a = try fp8Map(ctx, a + @as(u64, split_row) * k, rows, k, 128);
                const tail_b = try fp8Map(ctx, b, padded_n, k, 128);
                try ctx.launch(tail_kern, cfg, .{
                    .a_map = tail_a,
                    .b_map = tail_b,
                    .out = out + bytes,
                    .bias = bias,
                    .residual = offset(res, bytes),
                    .scale_a = sa + sa_offset,
                    .scale_b = sb,
                    .m = rows,
                    .n = n,
                    .padded_n = padded_n,
                    .k = k,
                    .panel = choice.tail_panel,
                    .by_columns = choice.tail_by_columns,
                });
            }
        },
    }

    if (choice.reduce_kernel) |reduce_kern| {
        const start: u64 = if (choice.path == .sm120_split) (choice.bands - 1) * 128 else 0;
        const rows = m - @as(u32, @intCast(start));
        const bytes = start * n * 2;
        const row_scales = if (choice.recipe == .fp8_rowwise) sa + start * 4 else sa;
        try ctx.launch(reduce_kern, .{
            .grid = .{ padded_n / 128, dt.ceilDiv(rows, 4), 1 },
            .block = .{ 128, 1, 1 },
            .pdl = choice.launch.pdl,
        }, .{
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
            .ctas = choice.ctas,
            .token_tile = choice.token_tile,
        });
    }
}

/// Both composed operations materialize their full-width BF16 projection
/// in the caller's saved output or in a prefix of the workspace.
pub fn project(choice: selection.ProjectionPlan, p: anytype, b: host.Tensor, b_scale: host.Tensor, shape: *[2]i64, ws: u64, ctx: host.Context) !host.DLTensor {
    const z: host.DLTensor = .{
        .data = @ptrFromInt(if (p.z_out) |saved| saved.dl.addr() else ws),
        .device = p.a.dl.device,
        .ndim = 2,
        .dtype = .{ .code = host.layout.kDLBfloat, .bits = 16, .lanes = 1 },
        .shape = shape,
        .strides = null,
        .byte_offset = 0,
    };
    try launchProduct(choice.mm_plan.?, .{
        .a = p.a,
        .b = b,
        .a_scale = p.a_scale,
        .b_scale = b_scale,
        .out = .{ .dl = &z },
    }, ws + choice.scratchOffset(), ctx);
    return z;
}

/// Layouts can be queried for architectures without a native MXFP8 entry.
/// Surface invalid dimensions and schedules before any output is allocated.
pub fn workspaceBytes(result: anytype) !u64 {
    const choice = result catch |err| switch (err) {
        error.UnsupportedOnArch => return 0,
        else => return err,
    };
    return choice.total_workspace_bytes;
}

pub const gemm_bf16 = @import("bf16.zig").gemm_bf16;
pub const gemm_fp8 = @import("fp8.zig").gemm_fp8;
pub const gemm_mxfp8 = @import("mxfp8.zig").gemm_mxfp8;
pub const gemm_glu_quantize = @import("glu.zig").gemm_glu_quantize;
pub const gemm_glu_quantize_views = @import("glu.zig").gemm_glu_quantize_views;
pub const gemm_mxfp8_qk_rms_norm_rope = @import("qkv.zig").gemm_mxfp8_qk_rms_norm_rope;

const test_arches = host.test_arches;
const test_sm_counts = host.test_sm_counts;
const unlimited_ws = std.math.maxInt(u64);
const DeviceInfo = host.DeviceInfo;
const HostEval = host.HostLayoutEvaluator;

test "multi-arch workspace exact <= bound for gemm_bf16" {
    const Op = @This().gemm_bf16;
    const ms = [_]u64{ 1, 8, 32, 64, 256, 1024, 4196, 8392 };
    const ns = [_]u64{ 256, 1024, 6144, 12288 };
    const ks = [_]u64{ 256, 2048, 6144 };
    for (test_arches) |arch| {
        for (test_sm_counts) |sms| {
            const dev = DeviceInfo.synthetic(arch, sms);
            const eval: HostEval = .{ .device = dev };
            for (ms) |m| for (ns) |n| for (ks) |k| {
                for ([_]bool{ false, true }) |gated| {
                    for ([_]host.ElementType{ .bf16, .f32 }) |out_et| {
                        if (gated and out_et == .f32) continue;
                        const layouts = try host.resolveHostOutputLayouts(Op, dev, .{
                            .a = HostEval.TensorDescriptor.init(&.{ m, k }, .bf16),
                            .b = HostEval.TensorDescriptor.init(&.{ n, k }, .bf16),
                            .b_up = if (gated) HostEval.TensorDescriptor.init(&.{ n, k }, .bf16) else null,
                            .activation = if (gated) .silu else .none,
                            .out = HostEval.CallerOutput.withElementType(out_et),
                        });
                        const exact = if (layouts.workspace) |w| try w.nbytes() else 0;
                        const bound = Op.Workspace.boundBytes(&eval, .{
                            .gated = gated,
                            .m = m,
                            .n = n,
                            .k = k,
                        });
                        try std.testing.expect(exact <= bound);
                    }
                }
            };
        }
    }
}

test "multi-arch workspace exact <= bound for gemm_fp8 and gemm_mxfp8" {
    const Fp8Op = @This().gemm_fp8;
    const MxOp = @This().gemm_mxfp8;
    const ms = [_]u64{ 1, 4, 16, 65, 128, 256, 1024, 4136, 8232 };
    const ns = [_]u64{ 256, 1024, 4096, 12288 };
    const ks = [_]u64{ 512, 4096 };
    for (test_arches) |arch| {
        for (test_sm_counts) |sms| {
            const dev = DeviceInfo.synthetic(arch, sms);
            const eval: HostEval = .{ .device = dev };
            for (ms) |m| for (ns) |padded_n| for (ks) |k| {
                const bound = gemmFp8WorkspaceBoundBytes(&eval, m, padded_n);
                // Rowwise & swizzled block128 FP8 (default and fast_accum)
                for ([_]bool{ false, true }) |fast| {
                    const rw = try host.resolveHostOutputLayouts(Fp8Op, dev, .{
                        .a = HostEval.TensorDescriptor.init(&.{ m, k }, .fp8_e4m3),
                        .b = HostEval.TensorDescriptor.init(&.{ padded_n, k }, .fp8_e4m3),
                        .a_scale = HostEval.TensorDescriptor.init(&.{ m, 1 }, .f32),
                        .b_scale = HostEval.TensorDescriptor.init(&.{ padded_n, 1 }, .f32),
                        .activation = .none,
                        .fast_accum = fast,
                    });
                    try std.testing.expect((if (rw.workspace) |w| try w.nbytes() else 0) <= bound);

                    const b128 = try host.resolveHostOutputLayouts(Fp8Op, dev, .{
                        .a = HostEval.TensorDescriptor.init(&.{ m, k }, .fp8_e4m3),
                        .b = HostEval.TensorDescriptor.init(&.{ padded_n, k }, .fp8_e4m3),
                        .a_scale = HostEval.TensorDescriptor.init(&.{ (m + 127) / 128, (k + 511) / 512, 32, 16 }, .e8m0),
                        .b_scale = HostEval.TensorDescriptor.init(&.{ padded_n / 128, 4 * ((k + 511) / 512) }, .e8m0),
                        .activation = .none,
                        .fast_accum = fast,
                    });
                    try std.testing.expect((if (b128.workspace) |w| try w.nbytes() else 0) <= bound);

                    // MXFP8 AB^T
                    const mx = try host.resolveHostOutputLayouts(MxOp, dev, .{
                        .a = HostEval.TensorDescriptor.init(&.{ m, k }, .fp8_e4m3),
                        .b = HostEval.TensorDescriptor.init(&.{ padded_n, k }, .fp8_e4m3),
                        .a_scale = HostEval.TensorDescriptor.init(&.{ (m + 127) / 128, k / 128, 32, 16 }, .e8m0),
                        .b_scale = HostEval.TensorDescriptor.init(&.{ padded_n / 128, k / 128, 32, 16 }, .e8m0),
                        .transpose_a = false,
                        .fast_accum = fast,
                    });
                    try std.testing.expect((if (mx.workspace) |w| try w.nbytes() else 0) <= bound);
                    if (arch < 89) try std.testing.expect(rw.workspace == null and b128.workspace == null);
                    if (arch == 90 or arch < 89) try std.testing.expect(mx.workspace == null);
                }
            };
        }
    }
}

test "multi-arch workspace exact <= bound for glu_quantize, gemm_glu_quantize, gemm_mxfp8_qk_rms_norm_rope" {
    const GluOp = @import("activations").glu_quantize;
    const GemmGluOp = @This().gemm_glu_quantize;
    const GemmGluViewsOp = @This().gemm_glu_quantize_views;
    const QkvOp = @This().gemm_mxfp8_qk_rms_norm_rope;
    const ms = [_]u64{ 16, 128, 1124, 4196 };

    for (test_arches) |arch| {
        if (arch < 89) continue;
        for (test_sm_counts) |sms| {
            const dev = DeviceInfo.synthetic(arch, sms);
            const eval: HostEval = .{ .device = dev };
            for (ms) |m| {
                // glu_quantize
                for (std.enums.values(@import("activations").selection.Fp8Format)) |fmt| {
                    for (std.enums.values(@import("activations").selection.GluActivation)) |act| {
                        const l = try host.resolveHostOutputLayouts(GluOp, dev, .{
                            .z = HostEval.TensorDescriptor.init(&.{ m, 2048 }, .bf16),
                            .format = fmt,
                            .activation = act,
                            .gate_first = true,
                            .clamp_limit = std.math.inf(f64),
                            .hidden = 1024,
                        });
                        const exact = if (l.workspace) |w| try w.nbytes() else 0;
                        const bound = GluOp.Workspace.boundBytes(&eval, .{
                            .format = fmt,
                            .activation = act,
                            .rows = m,
                            .hidden = 1024,
                        });
                        try std.testing.expect(exact <= bound);
                    }
                }
                // gemm_glu_quantize
                for (std.enums.values(selection.Fp8Format)) |rec| {
                    for ([_]bool{ false, true }) |has_z| {
                        for ([_]bool{ false, true }) |fast| {
                            const l = try host.resolveHostOutputLayouts(GemmGluOp, dev, .{
                                .a = HostEval.TensorDescriptor.init(&.{ m, 1024 }, .fp8_e4m3),
                                .w1 = HostEval.TensorDescriptor.init(&.{ 2048, 1024 }, .fp8_e4m3),
                                .a_scale = HostEval.TensorDescriptor.init(&.{ (m + 127) / 128, 8, 32, 16 }, .e8m0),
                                .w1_scale = HostEval.TensorDescriptor.init(&.{ 16, 8, 32, 16 }, .e8m0),
                                .format = rec,
                                .activation = .swiglu,
                                .gate_first = true,
                                .clamp_limit = std.math.inf(f64),
                                .hidden = 1024,
                                .fast_accum = fast,
                                .z_out = if (has_z) .requested else .default,
                            });
                            const exact = if (l.workspace) |w| try w.nbytes() else 0;
                            const bound = GemmGluOp.Workspace.boundBytes(&eval, .{
                                .format = rec,
                                .activation = selection.GluActivation.swiglu,
                                .m = m,
                                .half = 1024,
                                .hidden = 1024,
                                .k = 1024,
                                .has_z = has_z,
                                .fast_accum = fast,
                            });
                            try std.testing.expect(exact <= bound);
                            if (!has_z) {
                                const vl = try host.resolveHostOutputLayouts(GemmGluViewsOp, dev, .{
                                    .a = HostEval.TensorDescriptor.init(&.{ m, 1024 }, .fp8_e4m3),
                                    .w1 = HostEval.TensorDescriptor.init(&.{ 1024, 1024 }, .fp8_e4m3),
                                    .w_up = HostEval.TensorDescriptor.init(&.{ 1024, 1024 }, .fp8_e4m3),
                                    .a_scale = HostEval.TensorDescriptor.init(&.{ (m + 127) / 128, 8, 32, 16 }, .e8m0),
                                    .w1_scale = HostEval.TensorDescriptor.init(&.{ 8, 8, 32, 16 }, .e8m0),
                                    .up_scale = HostEval.TensorDescriptor.init(&.{ 8, 8, 32, 16 }, .e8m0),
                                    .format = rec,
                                    .activation = .swiglu,
                                    .gate_first = true,
                                    .clamp_limit = std.math.inf(f64),
                                    .hidden = 1024,
                                    .fast_accum = fast,
                                    .z_out = .default,
                                });
                                const v_exact = if (vl.workspace) |w| try w.nbytes() else 0;
                                const v_bound = GemmGluViewsOp.Workspace.boundBytes(&eval, .{
                                    .format = rec,
                                    .activation = selection.GluActivation.swiglu,
                                    .m = m,
                                    .half = 1024,
                                    .hidden = 1024,
                                    .k = 1024,
                                    .has_z = false,
                                    .fast_accum = fast,
                                });
                                try std.testing.expect(v_exact <= v_bound);
                            }
                        }
                    }
                }
                // gemm_mxfp8_qk_rms_norm_rope
                for ([_]bool{ false, true }) |has_z| {
                    for ([_]bool{ false, true }) |fast| {
                        const l = try host.resolveHostOutputLayouts(QkvOp, dev, .{
                            .a = HostEval.TensorDescriptor.init(&.{ m, 1024 }, .fp8_e4m3),
                            .b = HostEval.TensorDescriptor.init(&.{ 3072, 1024 }, .fp8_e4m3),
                            .a_scale = HostEval.TensorDescriptor.init(&.{ (m + 127) / 128, 8, 32, 16 }, .e8m0),
                            .b_scale = HostEval.TensorDescriptor.init(&.{ 24, 8, 32, 16 }, .e8m0),
                            .qk_scales = HostEval.TensorDescriptor.init(&.{8}, .f32),
                            .rope = HostEval.TensorDescriptor.init(&.{ m, 128 }, .f32),
                            .eps = 1e-6,
                            .head_dim = 128,
                            .fast_accum = fast,
                            .z_out = if (has_z) .requested else .default,
                        });
                        const exact = if (l.workspace) |w| try w.nbytes() else 0;
                        const bound = QkvOp.Workspace.boundBytes(&eval, .{
                            .m = m,
                            .attn_dim = 1024,
                            .k = 1024,
                            .head_dim = 128,
                            .has_z = has_z,
                            .fast_accum = fast,
                        });
                        try std.testing.expect(exact <= bound);
                    }
                }
            }
        }
    }
}

test "SM80/SM89 GEMM selectors return valid bounded raster parameters across all shapes and kinds" {
    const sel = selection;
    const sm80_arches = [_]u32{ 80, 86, 89 };
    const sm_counts = [_]u32{ 48, 108, 142 };
    const ms = [_]u32{ 1, 4, 8, 13, 16, 32, 33, 65, 128, 1024, 1124, 4096, 4136, 4196, 8192, 8232, 8392 };

    // 1. selectGemmSm80 (store_bf16, store_f32, gated, including split-tail)
    for (sm80_arches) |arch| {
        for (sm_counts) |sms| {
            const dev = DeviceInfo.synthetic(arch, sms);
            for (ms) |m| {
                for ([_]u32{ 256, 512, 6144, 8192 }) |n| {
                    for ([_]u32{ 512, 6144 }) |k| {
                        for (std.enums.values(sel.GemmKind)) |kind| {
                            const p = sel.selectGemmSm80(dev, kind, .none, m, n, k, unlimited_ws);
                            try std.testing.expect(p.panel >= 1);
                            try std.testing.expect(p.by_columns <= 1);
                            const major = if (p.by_columns == 1) p.tiles_n else p.tiles_m;
                            try std.testing.expect(p.panel <= @max(@as(u32, 1), major));
                            if (p.tail_n > 0) {
                                try std.testing.expect(p.tail_panel >= 1);
                                try std.testing.expect(p.tail_by_columns <= 1);
                                const t_major = if (p.tail_by_columns == 1) p.tail_tiles_n else p.tail_tiles_m;
                                try std.testing.expect(p.tail_panel <= @max(@as(u32, 1), t_major));
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. selectGemmFp8Sm89 (rowwise, block128, mxfp8; store, gated, glu; std & fast_accum)
    for (sm_counts) |sms| {
        const dev = DeviceInfo.synthetic(89, sms);
        for (ms) |m| {
            for ([_]u32{ 256, 4096, 8192, 12288 }) |n| {
                for ([_]u32{ 512, 4096, 6144 }) |k| {
                    for ([_]sel.GemmFp8Scaling{ .rowwise, .block128_f32, .block128_e8m0, .mxfp8 }) |scaling| {
                        for ([_]sel.GemmFp8Kind{ .store, .gated }) |kind| {
                            if (scaling == .mxfp8 and kind == .gated) continue;
                            for ([_]bool{ false, true }) |fast| {
                                const p = try sel.selectGemmFp8Sm89(dev, scaling, kind, .none, fast, true, m, n, k, unlimited_ws);
                                try std.testing.expect(p.panel >= 1);
                                try std.testing.expect(p.along_m <= 1);
                                const major = if (p.along_m == 1) p.tiles_n else p.tiles_m;
                                try std.testing.expect(p.panel <= @max(@as(u32, 1), major));
                                if (p.tail_n > 0) {
                                    try std.testing.expect(p.tail_panel >= 1);
                                    try std.testing.expect(p.tail_along_m <= 1);
                                    const t_major = if (p.tail_along_m == 1) p.tail_tiles_n else p.tail_tiles_m;
                                    try std.testing.expect(p.tail_panel <= @max(@as(u32, 1), t_major));
                                }
                            }
                        }
                    }
                    for (std.enums.values(sel.Fp8Format)) |recipe| {
                        for (std.enums.values(sel.GluActivation)) |glu_act| {
                            for ([_]bool{ false, true }) |fast| {
                                const p = try sel.selectGemmFp8GluSm89(dev, recipe, glu_act, fast, true, m, n, k, unlimited_ws);
                                try std.testing.expect(p.panel >= 1);
                                try std.testing.expect(p.along_m <= 1);
                                const major = if (p.along_m == 1) p.tiles_n else p.tiles_m;
                                try std.testing.expect(p.panel <= @max(@as(u32, 1), major));
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. selectGemmMxfp8QkRmsNormRope (SM89 fused & unfused, std & fast_accum)
    for (sm_counts) |sms| {
        const dev = DeviceInfo.synthetic(89, sms);
        for (ms) |m| {
            for ([_]u32{ 1024, 4096 }) |attn_dim| {
                for ([_]u32{ 512, 4096 }) |k| {
                    for ([_]u32{ 64, 128 }) |head_dim| {
                        for ([_]bool{ false, true }) |fast| {
                            const qp = try sel.selectGemmMxfp8QkRmsNormRope(dev, m, attn_dim, k, head_dim, false, fast, unlimited_ws);
                            const sp = if (qp.sm89_plan) |s| s else qp.mm_plan.?.sm89_plan.?;
                            try std.testing.expect(sp.panel >= 1);
                            try std.testing.expect(sp.along_m <= 1);
                            const major = if (sp.along_m == 1) sp.tiles_n else sp.tiles_m;
                            try std.testing.expect(sp.panel <= @max(@as(u32, 1), major));
                        }
                    }
                }
            }
        }
    }
}

test "sm120 gemm rasterPosition bijection, serpentine order, PDL, and split-K coverage" {
    const alloc = std.testing.allocator;
    const raster = configs.tile_order;
    const max_tiles = 33 * 48;
    const seen = try alloc.alloc(bool, max_tiles);
    defer alloc.free(seen);

    const tile_ms = [_]u32{ 1, 2, 3, 4, 5, 7, 8, 13, 16, 17, 32, 33 };
    const tile_ns = [_]u32{ 1, 2, 3, 4, 5, 7, 8, 15, 16, 24, 31, 32, 47, 48 };
    const panels = [_]u32{ 0, 1, 2, 3, 4, 5, 7, 8, 12, 16 };

    for (tile_ms) |tm| {
        for (tile_ns) |tn| {
            const total = tm * tn;
            for (panels) |panel| {
                for ([_]bool{ false, true }) |by_col| {
                    @memset(seen[0..total], false);
                    for (0..total) |cta_usize| {
                        const cta: u32 = @intCast(cta_usize);
                        const pos = raster.serpentineTile(cta, tm, tn, panel, by_col);
                        try std.testing.expect(pos.m < tm);
                        try std.testing.expect(pos.n < tn);
                        const idx = pos.m * tn + pos.n;
                        try std.testing.expect(!seen[idx]);
                        seen[idx] = true;
                    }
                    for (seen[0..total]) |visited| try std.testing.expect(visited);

                    // Serpentine direction check on first two panels when both exist.
                    const eff_p = @max(@as(u32, 1), @min(panel, if (by_col) tn else tm));
                    if (!by_col and eff_p < tm and tn >= 2) {
                        const p0_start = raster.serpentineTile(0, tm, tn, panel, false);
                        const p1_start = raster.serpentineTile(eff_p * tn, tm, tn, panel, false);
                        try std.testing.expectEqual(@as(u32, 0), p0_start.n);
                        try std.testing.expectEqual(tn - 1, p1_start.n);
                    }
                    if (by_col and eff_p < tn and tm >= 2) {
                        const p0_start = raster.serpentineTile(0, tm, tn, panel, true);
                        const p1_start = raster.serpentineTile(eff_p * tm, tm, tn, panel, true);
                        try std.testing.expectEqual(@as(u32, 0), p0_start.m);
                        try std.testing.expectEqual(tm - 1, p1_start.m);
                    }
                }
            }
        }
    }

    // Split-K mapping bijection: DP bands [0..whole_bands) x [0..tiles_n) + tail {split_band} x [0..tiles_n) x [0..splits)
    const whole_bands_list = [_]u32{ 0, 1, 2, 3, 5, 11, 17 };
    const split_tns = [_]u32{ 1, 2, 3, 7, 16, 32 };
    const splits_list = [_]u32{ 2, 3, 4, 8 };
    const split_panels = [_]u32{ 0, 1, 2, 4, 8, 16 };
    const tail_seen = try alloc.alloc(bool, 32 * 8);
    defer alloc.free(tail_seen);

    for (whole_bands_list) |wb| {
        for (split_tns) |tn| {
            const dp_ctas = wb * tn;
            for (splits_list) |sp| {
                const tail_ctas = sp * tn;
                const total_ctas = dp_ctas + tail_ctas;
                for (split_panels) |panel| {
                    for ([_]bool{ false, true }) |by_col| {
                        @memset(seen[0..dp_ctas], false);
                        @memset(tail_seen[0..tail_ctas], false);
                        for (0..total_ctas) |cta_usize| {
                            const cta: u32 = @intCast(cta_usize);
                            if (cta < dp_ctas) {
                                const pos = raster.serpentineTile(cta, wb, tn, panel, by_col);
                                try std.testing.expect(pos.m < wb);
                                try std.testing.expect(pos.n < tn);
                                const idx = pos.m * tn + pos.n;
                                try std.testing.expect(!seen[idx]);
                                seen[idx] = true;
                            } else {
                                const tail_idx = cta - dp_ctas;
                                const col_tile = tail_idx % tn;
                                const split = tail_idx / tn;
                                try std.testing.expect(col_tile < tn);
                                try std.testing.expect(split < sp);
                                const idx = col_tile * sp + split;
                                try std.testing.expect(!tail_seen[idx]);
                                tail_seen[idx] = true;
                            }
                        }
                        for (seen[0..dp_ctas]) |visited| try std.testing.expect(visited);
                        for (tail_seen[0..tail_ctas]) |visited| try std.testing.expect(visited);
                    }
                }
            }
        }
    }

    // Verify SM120 selector populates valid L2-aware raster params and 1D grids across all entry points.
    const sel_gemm = selection;
    var dev_l2_96 = DeviceInfo.synthetic(120, 170);
    dev_l2_96.l2_cache_bytes = 96 * 1024 * 1024;
    var dev_l2_0 = dev_l2_96;
    dev_l2_0.l2_cache_bytes = 0;

    for ([_]DeviceInfo{ dev_l2_96, dev_l2_0 }) |dev| {
        // Wide tiled (no tail), low-rank, tail-band split, and split-K
        const p_tiled = try sel_gemm.selectGemmFp8(dev, .mxfp8, 2048, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
        try std.testing.expect(p_tiled.panel >= 1);
        try std.testing.expect(p_tiled.by_columns <= 1);
        try std.testing.expect(p_tiled.tail_panel >= 1);
        try std.testing.expect(p_tiled.tail_by_columns <= 1);
        try std.testing.expectEqual(@as(u32, 1), p_tiled.launch.grid[1]);
        try std.testing.expectEqual(@as(u32, 1), p_tiled.launch.grid[2]);

        const p_lr = try sel_gemm.selectGemmFp8(dev, .mxfp8, 4096, 4096, 4096, 4096, false, false, true, false, false, unlimited_ws);
        try std.testing.expectEqual(sel_gemm.ArchPath.sm120_tiled, p_lr.path);
        try std.testing.expect(p_lr.panel >= 1);
        try std.testing.expect(p_lr.by_columns <= 1);
        try std.testing.expectEqual(@as(u32, 32 * 16), p_lr.launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 1), p_lr.launch.grid[1]);

        const p_glu = try sel_gemm.selectGemmGluQuantize(dev, .mxfp8, .swiglu, 4096, 4096, 4096, 4096, false, false, unlimited_ws);
        try std.testing.expect(p_glu.fused);
        try std.testing.expect(p_glu.panel >= 1);
        try std.testing.expect(p_glu.by_columns <= 1);
        try std.testing.expectEqual(@as(u32, 32 * 32), p_glu.launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 1), p_glu.launch.grid[1]);

        const p_qkv = try sel_gemm.selectGemmMxfp8QkRmsNormRope(dev, 4096, 2048, 4096, 128, false, false, unlimited_ws);
        try std.testing.expect(p_qkv.fused);
        try std.testing.expect(p_qkv.panel >= 1);
        try std.testing.expect(p_qkv.by_columns <= 1);
        try std.testing.expectEqual(@as(u32, 32 * 24), p_qkv.launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 1), p_qkv.launch.grid[1]);

        if (dev.l2_cache_bytes == 0) {
            try std.testing.expectEqual(@as(u32, 1), p_lr.panel);
            try std.testing.expectEqual(@as(u32, 1), p_glu.panel);
            try std.testing.expectEqual(@as(u32, 1), p_qkv.panel);
        } else {
            try std.testing.expect(p_lr.panel > 1);
            try std.testing.expect(p_glu.panel > 1);
            try std.testing.expect(p_qkv.panel > 1);
        }
    }

    // Verify SM120 split-K and tail_bands paths specifically.
    const p_split = try sel_gemm.selectGemmFp8(dev_l2_96, .mxfp8, 128 * 11, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
    if (p_split.path == .sm120_split) {
        try std.testing.expect(p_split.splits >= 2);
        try std.testing.expect(p_split.panel >= 1);
        try std.testing.expectEqual((p_split.bands - 1 + p_split.splits) * 16, p_split.launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 1), p_split.launch.grid[1]);
    }
    const p_block128_tail = try sel_gemm.selectGemmFp8(dev_l2_96, .fp8_block128_e8m0, 128 * 11, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(sel_gemm.ArchPath.sm120_tiled, p_block128_tail.path);
    try std.testing.expect(p_block128_tail.panel >= 1);
    try std.testing.expect(p_block128_tail.tail_panel >= 1);
    try std.testing.expectEqual((p_block128_tail.bands - p_block128_tail.tail_bands) * 16, p_block128_tail.launch.grid[0]);
    try std.testing.expectEqual(@as(u32, 1), p_block128_tail.launch.grid[1]);

    // Verify SM120 decode enables PDL.
    const p_dec = try sel_gemm.selectGemmFp8(dev_l2_96, .mxfp8, 16, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(sel_gemm.ArchPath.sm120_decode, p_dec.path);
    try std.testing.expect(p_dec.launch.pdl);

    // Verify SM100 fused gemm_mxfp8_qk_rms_norm_rope selects 2-CTA cluster with 0 workspace (including odd head counts).
    var dev_sm100 = DeviceInfo.synthetic(100, 148);
    dev_sm100.l2_cache_bytes = 96 * 1024 * 1024;
    for ([_]u32{ 384, 2048 }) |attn_dim| {
        const p_qkv_100 = try sel_gemm.selectGemmMxfp8QkRmsNormRope(dev_sm100, 4096, attn_dim, 4096, 128, false, false, unlimited_ws);
        try std.testing.expect(p_qkv_100.fused);
        try std.testing.expectEqual(@as(u64, 0), p_qkv_100.total_workspace_bytes);
        try std.testing.expectEqual(@as(u32, 2), p_qkv_100.launch.cluster[0]);
        try std.testing.expect(p_qkv_100.panel >= 1);
        try std.testing.expect(p_qkv_100.by_columns <= 1);
    }
}

test "gemm_fp8_sm90 cluster-pair and gemm_fp8_sm100 serpentine rasterization bijections and L2 host plans" {
    const alloc = std.testing.allocator;
    const sm90_cfg = configs.gemm.gemm_fp8_sm90;
    const sm100_cfg = configs.gemm.gemm_fp8_sm100;

    // Cover odd, prime, non-divisible, single-row, single-col, and wide/tall grids.
    const dims = [_]u32{ 1, 2, 3, 5, 7, 8, 11, 13, 17, 25 };
    const panels = [_]u32{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 32 };

    for (dims) |dm| {
        for (dims) |dn| {
            const total = dm * dn;
            const seen_sm90 = try alloc.alloc(bool, total * 2);
            defer alloc.free(seen_sm90);
            const seen_sm100 = try alloc.alloc(bool, total);
            defer alloc.free(seen_sm100);

            for (panels) |panel| {
                for ([_]bool{ false, true }) |by_columns| {
                    @memset(seen_sm90, false);
                    @memset(seen_sm100, false);

                    for (0..total) |idx_usize| {
                        const idx: u32 = @intCast(idx_usize);

                        // SM90 2-CTA cluster lockstep: rank 0 and rank 1 must share pair_row and n.
                        const t0 = sm90_cfg.rasterTile(idx, dm, dn, panel, by_columns, 0);
                        const t1 = sm90_cfg.rasterTile(idx, dm, dn, panel, by_columns, 1);
                        try std.testing.expectEqual(t0.n, t1.n);
                        try std.testing.expectEqual(@as(u32, 0), t0.m & 1);
                        try std.testing.expectEqual(t0.m + 1, t1.m);
                        try std.testing.expect(t0.m / 2 < dm);
                        try std.testing.expect(t0.n < dn);
                        const flat0 = t0.m * dn + t0.n;
                        const flat1 = t1.m * dn + t1.n;
                        try std.testing.expect(!seen_sm90[flat0]);
                        try std.testing.expect(!seen_sm90[flat1]);
                        seen_sm90[flat0] = true;
                        seen_sm90[flat1] = true;

                        // SM100 2-CTA cluster tile bijection.
                        const s = sm100_cfg.rasterTile(idx, dm, dn, panel, by_columns);
                        try std.testing.expect(s.m < dm);
                        try std.testing.expect(s.n < dn);
                        try std.testing.expectEqual(t0.m / 2, s.m);
                        try std.testing.expectEqual(t0.n, s.n);
                        const flat_s = s.m * dn + s.n;
                        try std.testing.expect(!seen_sm100[flat_s]);
                        seen_sm100[flat_s] = true;
                    }

                    for (seen_sm90) |visited| try std.testing.expect(visited);
                    for (seen_sm100) |visited| try std.testing.expect(visited);
                }
            }
        }
    }

    // Verify serpentine reversal at panel boundary (panel 0 sweeps forward, panel 1 reverses).
    {
        // by_columns = false, dm = 5, dn = 4, panel = 2 -> panel 0 covers rows 0..1, panel 1 covers rows 2..3.
        const end_p0 = sm100_cfg.rasterTile(2 * 4 - 1, 5, 4, 2, false);
        const start_p1 = sm100_cfg.rasterTile(2 * 4, 5, 4, 2, false);
        try std.testing.expectEqual(@as(u32, 3), end_p0.n);
        try std.testing.expectEqual(@as(u32, 3), start_p1.n);
        try std.testing.expectEqual(@as(u32, 1), end_p0.m);
        try std.testing.expectEqual(@as(u32, 2), start_p1.m);

        // by_columns = true, dm = 5, dn = 4, panel = 2 -> panel 0 covers cols 0..1, panel 1 covers cols 2..3.
        const end_c0 = sm100_cfg.rasterTile(2 * 5 - 1, 5, 4, 2, true);
        const start_c1 = sm100_cfg.rasterTile(2 * 5, 5, 4, 2, true);
        try std.testing.expectEqual(@as(u32, 4), end_c0.m);
        try std.testing.expectEqual(@as(u32, 4), start_c1.m);
        try std.testing.expectEqual(@as(u32, 1), end_c0.n);
        try std.testing.expectEqual(@as(u32, 2), start_c1.n);
    }

    // Verify SM90 and SM100 host selection computes valid L2-aware panel and by_columns plans.
    const sel = selection;
    const sm90_dev = DeviceInfo.synthetic(90, 132);
    const sm100_dev = DeviceInfo.synthetic(100, 148);

    // Tall-A vs Wide-B flips by_columns when B < A vs A < B.
    const sm90_wide_b = try sel.selectGemmFp8(sm90_dev, .fp8_block128_e8m0, 1024, 16384, 16384, 4096, false, false, false, false, false, unlimited_ws);
    const sm90_tall_a = try sel.selectGemmFp8(sm90_dev, .fp8_block128_e8m0, 16384, 1024, 1024, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expect(sm90_wide_b.panel >= 1);
    try std.testing.expect(sm90_tall_a.panel >= 1);
    try std.testing.expectEqual(@as(u32, 0), sm90_wide_b.by_columns);
    try std.testing.expectEqual(@as(u32, 1), sm90_tall_a.by_columns);

    const sm90_glu = try sel.selectGemmGluQuantize(sm90_dev, .fp8_block128_e8m0, .swiglu, 4096, 4096, 4096, 4096, false, false, unlimited_ws);
    try std.testing.expect(sm90_glu.fused);
    try std.testing.expect(sm90_glu.panel >= 1);
    try std.testing.expect(sm90_glu.by_columns <= 1);

    const sm100_wide_b = try sel.selectGemmFp8(sm100_dev, .mxfp8, 1024, 16384, 16384, 4096, false, false, false, false, false, unlimited_ws);
    const sm100_tall_a = try sel.selectGemmFp8(sm100_dev, .mxfp8, 16384, 1024, 1024, 4096, false, false, false, false, false, unlimited_ws);
    const sm100_tn = try sel.selectGemmFp8(sm100_dev, .mxfp8, 16384, 1024, 1024, 4096, false, false, false, true, false, unlimited_ws);
    const sm100_lr = try sel.selectGemmFp8(sm100_dev, .mxfp8, 4096, 4096, 4096, 4096, false, false, true, false, false, unlimited_ws);
    try std.testing.expect(sm100_wide_b.panel >= 1);
    try std.testing.expect(sm100_tall_a.panel >= 1);
    try std.testing.expectEqual(@as(u32, 0), sm100_wide_b.by_columns);
    try std.testing.expectEqual(@as(u32, 1), sm100_tall_a.by_columns);
    try std.testing.expectEqual(sm100_tall_a.panel, sm100_tn.panel);
    try std.testing.expectEqual(sm100_tall_a.by_columns, sm100_tn.by_columns);
    try std.testing.expect(sm100_lr.panel >= 1);

    const sm100_glu = try sel.selectGemmGluQuantize(sm100_dev, .mxfp8, .swiglu, 4096, 4096, 4096, 4096, false, false, unlimited_ws);
    try std.testing.expect(sm100_glu.fused);
    try std.testing.expect(sm100_glu.panel >= 1);
    try std.testing.expect(sm100_glu.by_columns <= 1);

    // SM100 plain fp8_block128_f32 falls back to the SM89 tiled kernel compiled for sm_100.
    const sm100_block128_f32 = try sel.selectGemmFp8(sm100_dev, .fp8_block128_f32, 1024, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(sel.ArchPath.sm89_tiled, sm100_block128_f32.path);
    try std.testing.expect(sm100_block128_f32.sm89_plan != null);
}

test "GLU only fuses complete halves and preserves the padded projection in fallback" {
    const gemm = selection;
    for ([_]u32{ 89, 90, 100, 120 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 96);
        const recipe: gemm.Fp8Format = if (arch == 90) .fp8_block128_e8m0 else .mxfp8;
        for ([_]bool{ false, true }) |saved| {
            const p = try gemm.selectGemmGluQuantize(dev, recipe, .swiglu, 128, 512, 400, 1024, saved, false, unlimited_ws);
            try std.testing.expect(!p.fused);
            try std.testing.expect(p.mm_plan != null);
            try std.testing.expectEqual(@as(u64, if (saved) 0 else 128 * 1024 * 2), p.z_bytes);
        }
        try std.testing.expectError(error.InvalidHiddenAlignment, gemm.selectGemmGluQuantize(dev, recipe, .swiglu, 128, 512, 511, 1024, false, false, unlimited_ws));
        try std.testing.expectError(error.HiddenExceedsPadded, gemm.selectGemmGluQuantize(dev, recipe, .swiglu, 128, 512, 528, 1024, false, false, unlimited_ws));
    }
}

test "decode split tiles preserve residual and bias and require compact output" {
    const gemm = selection;
    try std.testing.expect(gemm.ReduceEpilogue.residual.addsBias(16));
    try std.testing.expect(!gemm.ReduceEpilogue.residual.addsBias(0));
    for ([_]u32{ 90, 100, 120 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 96);
        try std.testing.expectError(error.UnsupportedShape, gemm.selectGemmFp8(dev, .fp8_rowwise, 4, 127, 128, 4096, false, false, false, false, false, unlimited_ws));
        const p = try gemm.selectGemmFp8(dev, .fp8_rowwise, 4, 120, 128, 4096, true, arch != 90, false, false, false, unlimited_ws);
        try std.testing.expectEqual(gemm.decodeReduceKernel(.fp8_rowwise, if (arch == 90) .bias else .residual), p.reduce_kernel.?);
        try std.testing.expectError(error.InvalidStride, gemm.validateStrides(p, 120, 128, 0));
        try std.testing.expectError(error.InvalidStride, gemm.validateStrides(p, 120, 120, 128));
    }
}

test "Blackwell decode assigns whole tiles without allocating partials when possible" {
    const gemm = selection;
    for ([_]u32{ 100, 120 }) |arch| {
        const p = try gemm.selectGemmFp8(DeviceInfo.synthetic(arch, 104), .mxfp8, 16, 12288, 12288, 4096, false, false, false, false, false, unlimited_ws);
        try std.testing.expectEqual(96, p.ctas);
        try std.testing.expect(p.reduce_kernel == null);
        try std.testing.expectEqual(0, p.total_workspace_bytes);
    }
    for (1..17) |tiles| for (1..9) |blocks| for (1..tiles * blocks + 1) |ctas| {
        var split = false;
        for (1..ctas) |c| {
            const boundary = c * tiles * blocks / ctas;
            if (boundary % blocks != 0) split = true;
        }
        try std.testing.expectEqual(split, gemm.hasSharedTiles(@intCast(tiles), @intCast(blocks), @intCast(ctas)));
    };
}

test "SM80 few-row gated CTA covers eight output columns" {
    const gemm = selection;
    for ([_]u32{ 1, 8, 16, 32 }) |m| {
        const plan = gemm.selectGemmSm80(DeviceInfo.synthetic(80, 108), .gated, .silu, m, 264, 512, unlimited_ws);
        try std.testing.expectEqual(33, plan.launch.grid[0]);
        try std.testing.expectEqual(33, plan.tiles_n);
    }
}

test "SM89 Stream-K uses logical N for native and SM100 fallback tiling" {
    const gemm = selection;
    for ([_]u32{ 89, 100 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 84);
        const p = try gemm.selectGemmFp8(dev, .fp8_block128_f32, 128, 960, 4096, 4096, false, false, false, false, false, unlimited_ws);
        const expected = try gemm.selectGemmFp8Sm89(dev, .block128_f32, .store, .none, false, arch == 89, 128, 960, 4096, unlimited_ws);
        try std.testing.expectEqual(expected.tiles_n, p.sm89_plan.?.tiles_n);
        try std.testing.expectEqual(expected.data_parallel_tiles, p.sm89_plan.?.data_parallel_tiles);
        try std.testing.expectEqual(expected.total_workspace_bytes, p.total_workspace_bytes);
    }
}

test "SM100 low rank handles three-step tails and rejects misaligned residual rows" {
    const gemm = selection;
    const cfg = configs.gemm.gemm_fp8_sm100;
    for ([_]u32{ 16, 32, 48, 64, 112, 176 }) |rank| {
        const steps = rank / cfg.rank_step;
        var consumed: u32 = 0;
        while (consumed < steps) consumed += cfg.rankBlockSteps(steps, consumed);
        try std.testing.expectEqual(rank, consumed * cfg.rank_step);
        try std.testing.expectEqual(((rank - 1) % 64) / 16 + 1, cfg.rankBlockSteps(steps, (rank - 1) / 64 * 4));
    }
    const p = try gemm.selectGemmFp8(DeviceInfo.synthetic(100, 132), .fp8_rowwise, 512, 256, 256, 512, false, true, false, false, false, unlimited_ws);
    try gemm.validateStrides(p, 256, 256, 264);
    try std.testing.expectError(error.InvalidStride, gemm.validateStrides(p, 256, 256, 260));
}

test "FP8 architecture and entry guards reject unsupported ABIs" {
    const gemm = selection;
    for ([_]u32{ 80, 86 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 108);
        try std.testing.expectError(error.UnsupportedOnArch, gemm.selectGemmFp8(dev, .mxfp8, 8, 128, 128, 512, false, false, false, false, false, unlimited_ws));
        try std.testing.expectError(error.UnsupportedOnArch, gemm.selectGemmFp8Sm89(dev, .rowwise, .store, .none, false, true, 8, 128, 512, unlimited_ws));
        try std.testing.expectError(error.UnsupportedOnArch, gemm.selectGemmGluQuantize(dev, .mxfp8, .swiglu, 8, 128, 128, 512, false, false, unlimited_ws));
        try std.testing.expectError(error.UnsupportedOnArch, gemm.selectGemmMxfp8QkRmsNormRope(dev, 8, 256, 512, 128, false, false, unlimited_ws));
    }
    try std.testing.expectError(error.UnsupportedScaling, gemm.selectGemmFp8Sm89(DeviceInfo.synthetic(89, 128), .mxfp8, .gated, .silu, false, true, 8, 128, 512, unlimited_ws));
    const scale = HostEval.TensorDescriptor.init(&.{ 1, 4, 32, 16 }, .e8m0);
    const b = HostEval.TensorDescriptor.init(&.{ 128, 512 }, .fp8_e4m3);
    try std.testing.expectError(error.UnsupportedScaling, host.resolveHostOutputLayouts(@This().gemm_fp8, DeviceInfo.synthetic(89, 128), .{
        .a = HostEval.TensorDescriptor.init(&.{ 8, 512 }, .fp8_e4m3),
        .b = b,
        .b_up = b,
        .a_scale = scale,
        .b_scale = scale,
        .up_scale = scale,
        .activation = .silu,
        .fast_accum = false,
    }));
}

test "specialized GEMM epilogue dispatch selects distinct kernels for every activation, GLU, and scale format" {
    const gemm = selection;
    const acts = [_]gemm.Activation{ .none, .silu, .gelu_tanh, .gelu };
    const dev80 = DeviceInfo.synthetic(80, 108);
    const dev89 = DeviceInfo.synthetic(89, 142);

    // 1. SM80 BF16 store_bf16 & gated: few-rows (m=4, m=16) and tiled (m=1024, plus N-tail)
    for ([_]gemm.GemmKind{ .store_bf16, .gated }) |kind| {
        for ([_]u32{ 4, 16, 1024 }) |m| {
            var ids: [acts.len]u16 = undefined;
            for (acts, 0..) |act, i| {
                const p = gemm.selectGemmSm80(dev80, kind, act, m, 4096, 4096, unlimited_ws);
                ids[i] = p.kernel.id();
                const kname = p.kernel.name();
                if (act != .none) {
                    try std.testing.expect(std.mem.indexOf(u8, kname, @tagName(act)) != null);
                }
            }
            for (0..acts.len) |i| {
                for (i + 1..acts.len) |j| {
                    try std.testing.expect(ids[i] != ids[j]);
                }
            }
        }
    }

    // 2. SM89 FP8/MXFP8 store (m=4 decode, m=8 decode, m=16 decode, m=1024 tiled) and gated (m=1024)
    const dev89_consumer = DeviceInfo.syntheticWithRate(89, 142, false);
    for ([_]gemm.GemmFp8Scaling{ .rowwise, .block128_f32, .block128_e8m0, .mxfp8 }) |scaling| {
        for ([_]u32{ 4, 8, 16, 1024 }) |m| {
            var ids: [acts.len]u16 = undefined;
            for (acts, 0..) |act, i| {
                const p = try gemm.selectGemmFp8Sm89(dev89, scaling, .store, act, false, true, m, 4096, 4096, unlimited_ws);
                ids[i] = p.kernel.id();
                const kname = p.kernel.name();
                if (act != .none) {
                    try std.testing.expect(std.mem.indexOf(u8, kname, @tagName(act)) != null);
                }
            }
            for (0..acts.len) |i| {
                for (i + 1..acts.len) |j| {
                    try std.testing.expect(ids[i] != ids[j]);
                }
            }
        }
        if (scaling != .mxfp8) {
            var gated_ids: [acts.len]u16 = undefined;
            for (acts, 0..) |act, i| {
                const p = try gemm.selectGemmFp8Sm89(dev89, scaling, .gated, act, true, true, 1024, 4096, 4096, unlimited_ws);
                gated_ids[i] = p.kernel.id();
                const kname = p.kernel.name();
                if (scaling == .rowwise) {
                    try std.testing.expect(std.mem.endsWith(u8, kname, "_fast_accum"));
                    try std.testing.expect(!std.mem.endsWith(u8, kname, "_f16_fast_accum"));
                } else {
                    try std.testing.expect(!std.mem.endsWith(u8, kname, "_fast_accum"));
                }
                if (act != .none) {
                    try std.testing.expect(std.mem.indexOf(u8, kname, @tagName(act)) != null);
                }

                const p_cons = try gemm.selectGemmFp8Sm89(dev89_consumer, scaling, .gated, act, true, true, 1024, 4096, 4096, unlimited_ws);
                const kname_cons = p_cons.kernel.name();
                try std.testing.expect(std.mem.endsWith(u8, kname_cons, "_f16_fast_accum"));
            }
            for (0..acts.len) |i| {
                for (i + 1..acts.len) |j| {
                    try std.testing.expect(gated_ids[i] != gated_ids[j]);
                }
            }
        }
    }

    // 3. SM89 fused GLU quantize: all 4 recipes x 2 GLU activations x consumer accum modes are
    //    distinct, plus distinct full-rate rowwise `.fast_f32` kernels, following canonical
    //    dataflow order (`_glu_silu_quantize` / `_glu_gelu_tanh_quantize`).
    var glu_ids: [18]u16 = undefined;
    var idx: usize = 0;
    for (std.enums.values(gemm.Fp8Format)) |recipe| {
        for (std.enums.values(gemm.GluActivation)) |glu_act| {
            const expected_glu = if (glu_act == .swiglu) "_glu_silu_quantize_" else "_glu_gelu_tanh_quantize_";
            for ([_]bool{ false, true }) |fast| {
                const p = try gemm.selectGemmGluQuantize(dev89_consumer, recipe, glu_act, 1024, 4096, 4096, 4096, false, fast, unlimited_ws);
                try std.testing.expect(p.fused);
                const kname = p.kernel.name();
                try std.testing.expect(std.mem.indexOf(u8, kname, expected_glu) != null);
                try std.testing.expectEqual(fast, std.mem.endsWith(u8, kname, "_f16_fast_accum"));
                if (recipe == .fp8_block128_e8m0) {
                    try std.testing.expect(std.mem.indexOf(u8, kname, "_e8m0_") != null);
                } else if (recipe == .fp8_block128_f32) {
                    try std.testing.expect(std.mem.indexOf(u8, kname, "_f32_") != null);
                }
                glu_ids[idx] = p.kernel.id();
                idx += 1;
            }
            if (recipe == .fp8_rowwise) {
                const p_f32 = try gemm.selectGemmGluQuantize(dev89, recipe, glu_act, 1024, 4096, 4096, 4096, false, true, unlimited_ws);
                try std.testing.expect(p_f32.fused);
                const kname_f32 = p_f32.kernel.name();
                try std.testing.expect(std.mem.indexOf(u8, kname_f32, expected_glu) != null);
                try std.testing.expect(std.mem.endsWith(u8, kname_f32, "_fast_accum"));
                try std.testing.expect(!std.mem.endsWith(u8, kname_f32, "_f16_fast_accum"));
                glu_ids[idx] = p_f32.kernel.id();
                idx += 1;
            }
        }
    }
    for (0..idx) |i| {
        for (i + 1..idx) |j| {
            try std.testing.expect(glu_ids[i] != glu_ids[j]);
        }
    }
}

test "SM89 FP8/MXFP8 accumulation dispatch by fp8_f32_full_rate across store, gated, GLU, and QKV" {
    const gemm = selection;
    const full_rate = DeviceInfo.syntheticWithRate(89, 142, true);
    const consumer = DeviceInfo.syntheticWithRate(89, 142, false);

    // 1. Full-rate sm_89 (`fp8_f32_full_rate = true`):
    //    - `fast_accum = false`: always `.promoted` (no `_fast_accum` suffix).
    //    - `fast_accum = true` + `rowwise`/`tensorwise`: `.fast_f32` (`_fast_accum`, not `_f16_fast_accum`).
    //    - `fast_accum = true` + `block128`/`mxfp8`: stays `.promoted` (never regresses to `_f16_fast_accum`).
    for ([_]gemm.GemmFp8Scaling{ .tensorwise, .rowwise, .block128_f32, .block128_e8m0, .mxfp8 }) |scaling| {
        const p_prom = try gemm.selectGemmFp8Sm89(full_rate, scaling, .store, .none, false, true, 4096, 4096, 4096, unlimited_ws);
        const name_prom = p_prom.kernel.name();
        try std.testing.expect(!std.mem.endsWith(u8, name_prom, "_fast_accum"));
        try std.testing.expect(!p_prom.fast_accum);

        const p_fast = try gemm.selectGemmFp8Sm89(full_rate, scaling, .store, .none, true, true, 4096, 4096, 4096, unlimited_ws);
        const name_fast = p_fast.kernel.name();
        if (scaling == .rowwise or scaling == .tensorwise) {
            try std.testing.expect(std.mem.endsWith(u8, name_fast, "_fast_accum"));
            try std.testing.expect(!std.mem.endsWith(u8, name_fast, "_f16_fast_accum"));
            try std.testing.expect(p_fast.fast_accum);
        } else {
            try std.testing.expect(!std.mem.endsWith(u8, name_fast, "_fast_accum"));
            try std.testing.expect(!std.mem.endsWith(u8, name_fast, "_f16_fast_accum"));
            try std.testing.expect(!p_fast.fast_accum);
        }
    }

    // Gated on full-rate sm_89
    const rw_gated_fast = try gemm.selectGemmFp8Sm89(full_rate, .rowwise, .gated, .silu, true, true, 4096, 4096, 4096, unlimited_ws);
    try std.testing.expect(std.mem.endsWith(u8, rw_gated_fast.kernel.name(), "_fast_accum"));
    try std.testing.expect(!std.mem.endsWith(u8, rw_gated_fast.kernel.name(), "_f16_fast_accum"));

    const b128_gated_fast = try gemm.selectGemmFp8Sm89(full_rate, .block128_f32, .gated, .silu, true, true, 4096, 4096, 4096, unlimited_ws);
    try std.testing.expect(!std.mem.endsWith(u8, b128_gated_fast.kernel.name(), "_fast_accum"));

    // GLU on full-rate sm_89
    for (std.enums.values(gemm.Fp8Format)) |recipe| {
        const g_prom = try gemm.selectGemmGluQuantize(full_rate, recipe, .swiglu, 4096, 4096, 4096, 4096, false, false, unlimited_ws);
        try std.testing.expect(g_prom.fused);
        try std.testing.expect(!std.mem.endsWith(u8, g_prom.kernel.name(), "_fast_accum"));

        const g_fast = try gemm.selectGemmGluQuantize(full_rate, recipe, .swiglu, 4096, 4096, 4096, 4096, false, true, unlimited_ws);
        try std.testing.expect(g_fast.fused);
        const gname = g_fast.kernel.name();
        if (recipe == .fp8_rowwise) {
            try std.testing.expect(std.mem.endsWith(u8, gname, "_fast_accum"));
            try std.testing.expect(!std.mem.endsWith(u8, gname, "_f16_fast_accum"));
        } else {
            try std.testing.expect(!std.mem.endsWith(u8, gname, "_fast_accum"));
            try std.testing.expect(!std.mem.endsWith(u8, gname, "_f16_fast_accum"));
        }
    }

    // QKV on full-rate sm_89 (`mxfp8`): stays `.promoted` even when `fast_accum = true`
    const qkv_full_prom = try gemm.selectGemmMxfp8QkRmsNormRope(full_rate, 4096, 2048, 4096, 128, false, false, unlimited_ws);
    const qkv_full_fast = try gemm.selectGemmMxfp8QkRmsNormRope(full_rate, 4096, 2048, 4096, 128, false, true, unlimited_ws);
    try std.testing.expect(qkv_full_prom.fused and qkv_full_fast.fused);
    try std.testing.expectEqual(qkv_full_prom.kernel, qkv_full_fast.kernel);
    try std.testing.expect(!std.mem.endsWith(u8, qkv_full_fast.kernel.name(), "_fast_accum"));

    // 2. Consumer sm_89 (`fp8_f32_full_rate = false`):
    //    - `fast_accum = false`: `.promoted`
    //    - `fast_accum = true`: `.fast_f16` (`_f16_fast_accum`) across rowwise, tensorwise, block128, mxfp8, GLU, and QKV
    for ([_]gemm.GemmFp8Scaling{ .tensorwise, .rowwise, .block128_f32, .block128_e8m0, .mxfp8 }) |scaling| {
        const p_prom = try gemm.selectGemmFp8Sm89(consumer, scaling, .store, .none, false, true, 4096, 4096, 4096, unlimited_ws);
        try std.testing.expect(!std.mem.endsWith(u8, p_prom.kernel.name(), "_fast_accum"));

        const p_f16 = try gemm.selectGemmFp8Sm89(consumer, scaling, .store, .none, true, true, 4096, 4096, 4096, unlimited_ws);
        try std.testing.expect(std.mem.endsWith(u8, p_f16.kernel.name(), "_f16_fast_accum"));
        try std.testing.expect(p_f16.fast_accum);
    }

    for (std.enums.values(gemm.Fp8Format)) |recipe| {
        const g_f16 = try gemm.selectGemmGluQuantize(consumer, recipe, .swiglu, 4096, 4096, 4096, 4096, false, true, unlimited_ws);
        try std.testing.expect(g_f16.fused);
        try std.testing.expect(std.mem.endsWith(u8, g_f16.kernel.name(), "_f16_fast_accum"));
    }

    const qkv_cons_prom = try gemm.selectGemmMxfp8QkRmsNormRope(consumer, 4096, 2048, 4096, 128, false, false, unlimited_ws);
    const qkv_cons_f16 = try gemm.selectGemmMxfp8QkRmsNormRope(consumer, 4096, 2048, 4096, 128, false, true, unlimited_ws);
    try std.testing.expect(qkv_cons_prom.fused and qkv_cons_f16.fused);
    try std.testing.expect(!std.mem.endsWith(u8, qkv_cons_prom.kernel.name(), "_fast_accum"));
    try std.testing.expect(std.mem.endsWith(u8, qkv_cons_f16.kernel.name(), "_f16_fast_accum"));
}

test "SM89 analytical K-tile cost model and strict workspace budget across K=64, 128, 256 shapes" {
    const gemm = selection;
    const dev89 = DeviceInfo.syntheticWithRate(89, 142, true);
    const dev89_cons = DeviceInfo.syntheticWithRate(89, 142, false);
    const ws_32m: u64 = 32 << 20;

    // 1. Short-K shapes pick `128x256x64` (`tile_k == 64`) to eliminate K-padding waste.
    const p_k64 = try gemm.selectGemmFp8Sm89(dev89, .rowwise, .store, .none, false, true, 16384, 4096, 64, ws_32m);
    try std.testing.expectEqual(@as(u32, 128), p_k64.tile_m);
    try std.testing.expectEqual(@as(u32, 256), p_k64.tile_n);
    try std.testing.expectEqual(@as(u32, 64), p_k64.tile_k);

    const p_k192 = try gemm.selectGemmFp8Sm89(dev89, .rowwise, .store, .none, false, true, 4096, 4096, 192, ws_32m);
    try std.testing.expectEqual(@as(u32, 128), p_k192.tile_m);
    try std.testing.expectEqual(@as(u32, 256), p_k192.tile_n);
    try std.testing.expectEqual(@as(u32, 64), p_k192.tile_k);

    // 2. Large compute-bound K=4096 picks `128x256x128` (`tile_k == 128`) over `128x256x64`.
    const p_large = try gemm.selectGemmFp8Sm89(dev89, .rowwise, .store, .none, false, true, 16384, 12288, 4096, ws_32m);
    try std.testing.expectEqual(@as(u32, 128), p_large.tile_m);
    try std.testing.expectEqual(@as(u32, 256), p_large.tile_n);
    try std.testing.expectEqual(@as(u32, 128), p_large.tile_k);

    // 3. Skinny-M long-K (`64 x 4096 x 4096`) picks `64x128x256` (`tile_k == 256`).
    const p_skinny = try gemm.selectGemmFp8Sm89(dev89, .rowwise, .store, .none, false, true, 64, 4096, 4096, ws_32m);
    try std.testing.expectEqual(@as(u32, 64), p_skinny.tile_m);
    try std.testing.expectEqual(@as(u32, 128), p_skinny.tile_n);
    try std.testing.expectEqual(@as(u32, 256), p_skinny.tile_k);

    // 4. Small-MN short-K (`64 x 128 x 256`) with 32 MiB workspace picks `tile_k == 64` Stream-K.
    const p_small_sk = try gemm.selectGemmFp8Sm89(dev89, .rowwise, .store, .none, false, true, 64, 128, 256, ws_32m);
    try std.testing.expectEqual(@as(u32, 64), p_small_sk.tile_k);
    try std.testing.expectEqual(@as(u32, 0), p_small_sk.data_parallel_tiles);
    try std.testing.expect(p_small_sk.total_workspace_bytes > 0 and p_small_sk.total_workspace_bytes <= ws_32m);

    // 5. Rowwise `gemm_glu_quantize` selects `tile_k == 64` at K=64/192 and `tile_k == 128` at K=4096.
    for ([_]DeviceInfo{ dev89, dev89_cons }) |dev| {
        for ([_]bool{ false, true }) |fast| {
            const g_k64 = try gemm.selectGemmGluQuantize(dev, .fp8_rowwise, .swiglu, 4096, 4096, 4096, 64, false, fast, unlimited_ws);
            try std.testing.expect(g_k64.fused);
            try std.testing.expectEqual(@as(u32, 64), g_k64.sm89_plan.?.tile_k);
            try std.testing.expect(std.mem.indexOf(u8, g_k64.kernel.name(), "_128x256x64") != null);

            const g_k192 = try gemm.selectGemmGluQuantize(dev, .fp8_rowwise, .geglu_tanh, 4096, 4096, 4096, 192, false, fast, unlimited_ws);
            try std.testing.expect(g_k192.fused);
            try std.testing.expectEqual(@as(u32, 64), g_k192.sm89_plan.?.tile_k);

            const g_k4096 = try gemm.selectGemmGluQuantize(dev, .fp8_rowwise, .swiglu, 4096, 4096, 4096, 4096, false, fast, unlimited_ws);
            try std.testing.expect(g_k4096.fused);
            try std.testing.expectEqual(@as(u32, 128), g_k4096.sm89_plan.?.tile_k);
            try std.testing.expect(std.mem.indexOf(u8, g_k4096.kernel.name(), "_128x256x128") != null);
        }
    }

    // 6. Strict workspace budget enforcement at 0 B and 32 MiB across all K-tile shapes and device rates.
    const k_shapes = [_][3]u32{
        .{ 16384, 4096, 64 },
        .{ 4096, 4096, 192 },
        .{ 16384, 12288, 4096 },
        .{ 64, 4096, 4096 },
        .{ 64, 128, 256 },
        .{ 128, 64, 64 },
        .{ 32, 64, 256 },
    };
    for ([_]DeviceInfo{ dev89, dev89_cons }) |dev| {
        for (k_shapes) |s| {
            for ([_]bool{ false, true }) |fast| {
                const p0 = try gemm.selectGemmFp8Sm89(dev, .rowwise, .store, .none, fast, true, s[0], s[1], s[2], 0);
                try std.testing.expectEqual(@as(u64, 0), p0.total_workspace_bytes);
                try std.testing.expectEqual(p0.tiles_m * p0.tiles_n, p0.data_parallel_tiles);

                const p32 = try gemm.selectGemmFp8Sm89(dev, .rowwise, .store, .none, fast, true, s[0], s[1], s[2], ws_32m);
                try std.testing.expect(p32.total_workspace_bytes <= ws_32m);
            }
        }
    }
}

test "K=128 scale disambiguation, rowwise E8M0 rejection, and two-view GLU fallback" {
    const Op = @This().gemm_fp8;
    const gemm = selection;
    const launch_gemm = @This();
    const dev89 = DeviceInfo.synthetic(89, 128);
    const tensor = HostEval.TensorDescriptor.init;

    try std.testing.expectEqual(
        gemm.GemmFp8Scaling.rowwise,
        try launch_gemm.inferScaling(tensor(&.{ 16, 1 }, .f32), tensor(&.{ 256, 1 }, .f32), 256, 128),
    );
    try std.testing.expectEqual(
        gemm.GemmFp8Scaling.block128_f32,
        try launch_gemm.inferScaling(tensor(&.{ 16, 1 }, .f32), tensor(&.{ 2, 1 }, .f32), 256, 128),
    );
    try std.testing.expectEqual(
        gemm.GemmFp8Scaling.block128_e8m0,
        try launch_gemm.inferScaling(tensor(&.{ 16, 1 }, .e8m0), tensor(&.{ 1, 1 }, .e8m0), 1, 128),
    );
    try std.testing.expectError(
        error.InvalidScaleShape,
        launch_gemm.inferScaling(tensor(&.{ 16, 1 }, .f32), tensor(&.{ 2, 2 }, .f32), 256, 128),
    );

    var args: host.LayoutArgs(HostEval, Op.Params) = .{
        .a = tensor(&.{ 16, 128 }, .fp8_e4m3),
        .b = tensor(&.{ 256, 128 }, .fp8_e4m3),
        .a_scale = tensor(&.{ 16, 1 }, .f32),
        .b_scale = tensor(&.{ 256, 1 }, .f32),
        .activation = .none,
        .fast_accum = false,
    };
    _ = try host.resolveHostOutputLayouts(Op, dev89, args);
    args.a_scale = tensor(&.{ 16, 1 }, .e8m0);
    try std.testing.expectError(error.InvalidScaleDtype, host.resolveHostOutputLayouts(Op, dev89, args));
    args.b_scale = tensor(&.{ 2, 1 }, .e8m0);
    _ = try host.resolveHostOutputLayouts(Op, dev89, args);
    args.a_scale = tensor(&.{ 1, 1, 32, 16 }, .f32);
    args.b_scale = tensor(&.{ 2, 1 }, .e8m0);
    try std.testing.expectError(error.InvalidScaleDtype, host.resolveHostOutputLayouts(Op, DeviceInfo.synthetic(90, 132), args));
    try std.testing.expectError(error.InvalidScaleDtype, host.resolveHostOutputLayouts(Op, dev89, args));
    args.a_scale = tensor(&.{ 1, 1, 32, 16 }, .e8m0);
    args.b_scale = tensor(&.{ 2, 1 }, .f32);
    try std.testing.expectError(error.InvalidScaleDtype, host.resolveHostOutputLayouts(Op, DeviceInfo.synthetic(90, 132), args));
    args.a_scale = tensor(&.{1}, .e8m0);
    args.b_scale = tensor(&.{1}, .e8m0);
    try std.testing.expectError(error.InvalidScaleDtype, host.resolveHostOutputLayouts(Op, dev89, args));

    const p89 = try gemm.selectGemmGluQuantizeEx(dev89, .mxfp8, .swiglu, 256, 512, 512, 512, false, false, true, unlimited_ws);
    try std.testing.expect(p89.fused and p89.sm89_plan != null);
    const p89_tail = try gemm.selectGemmGluQuantizeEx(dev89, .mxfp8, .swiglu, 256, 512, 384, 512, false, false, true, unlimited_ws);
    try std.testing.expect(!p89_tail.fused and p89_tail.z_bytes == 256 * 1024 * 2);
    for ([_]u32{ 90, 100, 120 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 132);
        const rec: gemm.Fp8Format = if (arch == 90) .fp8_block128_e8m0 else .mxfp8;
        const p_tv = try gemm.selectGemmGluQuantizeEx(dev, rec, .swiglu, 256, 512, 512, 512, false, false, true, unlimited_ws);
        try std.testing.expect(!p_tv.fused);
        try std.testing.expectEqual(@as(u64, 256 * 1024 * 2), p_tv.z_bytes);
        try std.testing.expectError(error.UnsupportedOptions, gemm.selectGemmGluQuantizeEx(dev, rec, .swiglu, 256, 512, 512, 512, true, false, true, 0));
    }
}
