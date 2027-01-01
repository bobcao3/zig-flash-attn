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
            if (sa.ndim == 0 or sa.numel() < m or (sa.ndim != 1 and sa.shape[sa.ndim - 1] != 1)) return error.InvalidScaleShape;
            if (sb.ndim == 0 or sb.numel() < padded_n or (sb.ndim != 1 and sb.shape[sb.ndim - 1] != 1)) return error.InvalidScaleShape;
            if (up_scale) |us| {
                if (us.ndim == 0 or us.numel() < padded_n or (us.ndim != 1 and us.shape[us.ndim - 1] != 1)) return error.InvalidScaleShape;
            }
        },
        .block128_f32, .block128_e8m0 => {
            if (k % 128 != 0) return error.InvalidShape;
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
    const addr = try dl.checkedAddr();
    const span = try dl.checkedSpanBytes();
    _ = std.math.add(u64, addr, span) catch return error.AddressOverflow;
    const is_atom = dl.ndim == 4 and (try dl.checkedDim(2)) == 32 and (try dl.checkedDim(3)) == 16;
    if (is_atom and !dl.isContiguous()) return error.ExpectedContiguous;
    if (dl.isF32()) {
        const align_bytes: u64 = if (is_atom) 16 else 4;
        if (!dt.isAligned(addr, align_bytes)) return error.AlignmentRequired;
    } else if (dl.isE8m0()) {
        if (is_atom and !dt.isAligned(addr, kernel_abi.pointerAlign(configs.gemm.Sm90Store(u8, true), "s_a"))) return error.AlignmentRequired;
    }
    if (dl.ndim == 2) {
        _ = std.math.cast(u32, try dl.checkedStride(0)) orelse return error.InvalidStride;
        _ = std.math.cast(u32, try dl.checkedStride(1)) orelse return error.InvalidStride;
    } else if ((try dl.checkedNumel()) > 1 and !dl.isContiguous()) {
        return error.ExpectedContiguous;
    }
}

/// Validates the 4D scale-atom layout `[>= rows_atoms, cols_atoms, 32, 16]` where the
/// device computes atom addresses with fixed inner pitch `cols_atoms`.
pub fn validateSwizzledAtomPitch(dl: *const host.DLTensor, rows_atoms: u64, cols_atoms: u64) !void {
    if (!dl.isContiguous()) return error.ExpectedContiguous;
    if (dl.ndim != 4 or (try dl.checkedDim(2)) != 32 or (try dl.checkedDim(3)) != 16) {
        return error.InvalidScaleShape;
    }
    const d0 = try dl.checkedDim(0);
    const d1 = try dl.checkedDim(1);
    if (d0 < rows_atoms or (if (rows_atoms > 1) d1 != cols_atoms else d1 < cols_atoms)) {
        return error.InvalidScaleShape;
    }
}

/// Byte offset into `a_scale` for the SM120 tail launch starting at `split_row`.
/// Uses the physical 4D atom-row stride rather than dividing total bytes by logical bands,
/// so overallocated leading atom rows (`d0 > ceilDiv(m, 128)`) address the exact tail band.
pub fn sm120TailScaleAOffset(recipe: selection.Fp8Format, a_scale: *const host.DLTensor, split_row: u32) u64 {
    std.debug.assert(split_row % 128 == 0);
    if (recipe == .fp8_rowwise) {
        std.debug.assert(a_scale.elemBytes() == 4);
        std.debug.assert(split_row < a_scale.numel());
        return @as(u64, split_row) * 4;
    }
    std.debug.assert(a_scale.isContiguous());
    std.debug.assert(a_scale.ndim == 4);
    std.debug.assert(a_scale.dim(2) == 32);
    std.debug.assert(a_scale.dim(3) == 16);
    const split_bands: u64 = split_row / 128;
    std.debug.assert(split_bands < a_scale.dim(0));
    return split_bands * a_scale.dim(1) * 32 * 16 * a_scale.elemBytes();
}

/// Validates packed scale contiguity and kernel-required padded K pitch for kernels
/// whose ABI carries no explicit scale stride parameters (SM90, SM100, SM120, and
/// SM89 MXFP8 / low-rank paths).
pub fn validatePackedScaleLayout(
    recipe: selection.Fp8Format,
    transpose_a: bool,
    a_scale: *const host.DLTensor,
    b_scale: *const host.DLTensor,
    up_scale: ?host.Tensor,
    m: u32,
    padded_n: u32,
    k: u32,
) !void {
    if (!a_scale.isContiguous() or !b_scale.isContiguous()) return error.ExpectedContiguous;
    if (up_scale) |us| if (!us.dl.isContiguous()) return error.ExpectedContiguous;
    switch (recipe) {
        .fp8_rowwise => {
            if ((try a_scale.checkedNumel()) < m or (try b_scale.checkedNumel()) < padded_n) {
                return error.InvalidScaleShape;
            }
            if (up_scale) |us| {
                if ((try us.dl.checkedNumel()) < padded_n) return error.InvalidScaleShape;
            }
        },
        .fp8_block128_f32, .fp8_block128_e8m0 => {
            const m_atoms: u64 = dt.ceilDiv(m, 128);
            const k_atoms: u64 = dt.ceilDiv(k, 512);
            const n_blocks: u64 = dt.ceilDiv(padded_n, 128);
            const k_pitch: u64 = 4 * k_atoms;
            try validateSwizzledAtomPitch(a_scale, m_atoms, k_atoms);
            if (b_scale.ndim != 2 or (try b_scale.checkedDim(0)) < n_blocks or (try b_scale.checkedDim(1)) != k_pitch) {
                return error.InvalidScaleShape;
            }
            if (up_scale) |us| {
                if (us.dl.ndim != 2 or (try us.dl.checkedDim(0)) < n_blocks or (try us.dl.checkedDim(1)) != k_pitch) {
                    return error.InvalidScaleShape;
                }
            }
        },
        .mxfp8 => {
            const m_atoms: u64 = dt.ceilDiv(m, 128);
            const n_atoms: u64 = dt.ceilDiv(padded_n, 128);
            const k_atoms: u64 = dt.ceilDiv(k, 128);
            const exp_a0: u64 = if (transpose_a) k_atoms else m_atoms;
            const exp_a1: u64 = if (transpose_a) m_atoms else k_atoms;
            const exp_b0: u64 = if (transpose_a) k_atoms else n_atoms;
            const exp_b1: u64 = if (transpose_a) n_atoms else k_atoms;
            try validateSwizzledAtomPitch(a_scale, exp_a0, exp_a1);
            try validateSwizzledAtomPitch(b_scale, exp_b0, exp_b1);
            if (up_scale) |us| try validateSwizzledAtomPitch(us.dl, exp_b0, exp_b1);
        },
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
        .sm120_split => @max(
            kernel_abi.pointerAlign(configs.gemm.Sm120Split(.mxfp8), "bias"),
            kernel_abi.pointerAlign(configs.gemm.Reduce, "bias"),
        ),
        .sm120_store, .sm120_low_rank => kernel_abi.pointerAlign(configs.gemm.Sm120Store(.mxfp8), "bias"),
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
            if ((try b.dl.checkedNumel()) < n) return error.ShapeMismatch;
            if (!dt.isAligned(try b.dl.checkedAddr(), bias_align)) return error.AlignmentRequired;
        }
    }
    if (residual) |r| {
        if (!r.dl.isCuda()) return error.ExpectedCudaTensor;
        if (r.dl.device.device_id != dev_id) return error.DeviceMismatch;
        if (r.dl.data == null) return error.NullPointer;
        if (!r.dl.isBf16() and !(allow_f32_residual and r.dl.isF32())) return error.InvalidDtype;
        if ((try checkedProdLeadingDims(r.dl)) != m or (try checkedLastDim(r.dl)) < n) return error.ShapeMismatch;
        _ = try checkedFlattenedRowStride(r.dl);
        const r_addr = try r.dl.checkedAddr();
        const r_span = try r.dl.checkedSpanBytes();
        _ = std.math.add(u64, r_addr, r_span) catch return error.AddressOverflow;
        if (!dt.isAligned(r_addr, 16)) return error.AlignmentRequired;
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

pub fn checkedProdLeadingDims(dl: *const host.DLTensor) !u32 {
    if (dl.ndim < 0) return error.InvalidRank;
    if (dl.ndim < 2) return 1;
    if (dl.shape == null) return error.InvalidShape;
    var rows: u64 = 1;
    const lead: usize = @intCast(dl.ndim - 1);
    for (0..lead) |i| {
        const d = dl.shape.?[i];
        if (d < 0) return error.InvalidShape;
        rows = std.math.mul(u64, rows, @intCast(d)) catch return error.ShapeOverflow;
    }
    return dt.toU32(rows);
}

pub fn checkedLastDim(dl: *const host.DLTensor) !u32 {
    if (dl.ndim < 0) return error.InvalidRank;
    if (dl.ndim == 0) return 0;
    if (dl.shape == null) return error.InvalidShape;
    const d = dl.shape.?[@intCast(dl.ndim - 1)];
    if (d < 0) return error.InvalidShape;
    return dt.toU32(@intCast(d));
}

/// Validates that `dl` (rank >= 2) collapses its leading dimensions `0..ndim-1`
/// into a flat 2D row-major matrix `[M, cols]` with unit innermost stride
/// (when `cols > 1`) and a uniform row stride `>= cols`, returning that stride.
pub fn checkedFlattenedRowStride(dl: *const host.DLTensor) !u32 {
    if (dl.ndim < 2 or dl.ndim > @as(i32, @intCast(host.layout.max_ndim))) return error.InvalidRank;
    const nd: usize = @intCast(dl.ndim);
    const cols = try checkedLastDim(dl);
    if (cols > 1 and (try dl.checkedStride(nd - 1)) != 1) return error.InvalidStride;
    var row_stride: ?u64 = null;
    var running_span: u64 = cols;
    var i: usize = nd - 1;
    while (i > 0) {
        i -= 1;
        const d = try dl.checkedDim(i);
        const st = try dl.checkedStride(i);
        if (d == 0) {
            var j: usize = i;
            while (j > 0) {
                j -= 1;
                _ = try dl.checkedDim(j);
                _ = try dl.checkedStride(j);
            }
            return cols;
        }
        if (d == 1) continue;
        if (row_stride == null) {
            if (st < cols) return error.InvalidStride;
            row_stride = st;
            running_span = std.math.mul(u64, st, d) catch return error.InvalidStride;
        } else {
            if (st != running_span) return error.ExpectedContiguous;
            running_span = std.math.mul(u64, st, d) catch return error.InvalidStride;
        }
    }
    return std.math.cast(u32, row_stride orelse cols) orelse return error.InvalidStride;
}

pub fn checkedRowStrideElems(dl: *const host.DLTensor) !u32 {
    return checkedFlattenedRowStride(dl);
}

pub fn requireLastAxisUnitStride(dl: *const host.DLTensor) !void {
    if (dl.ndim < 1 or dl.ndim > @as(i32, @intCast(host.layout.max_ndim))) return error.InvalidRank;
    const nd: usize = @intCast(dl.ndim);
    if ((try dl.checkedDim(nd - 1)) > 1 and (try dl.checkedStride(nd - 1)) != 1) return error.InvalidStride;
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
    return checkedFlattenedRowStride(dl) catch unreachable;
}

pub fn isScale4DAtom(t: host.Tensor) bool {
    return t.dl.ndim == 4 and t.dl.dim(2) == 32 and t.dl.dim(3) == 16;
}

pub const ScaleStrides = struct { rows: u32, blocks: u32 };

pub fn checkedScaleRowsCols(t: host.Tensor, k: u32, is_block: bool, is_atom_a: bool) !ScaleStrides {
    if ((try t.dl.checkedNumel()) == 1) return .{ .rows = 0, .blocks = 0 };
    if (is_atom_a) return .{ .rows = 16, .blocks = dt.ceilDiv(k, 512) };
    if (t.dl.ndim == 4 and (try t.dl.checkedDim(2)) == 32 and (try t.dl.checkedDim(3)) == 16) {
        const d0 = try dt.toU32(try t.dl.checkedDim(0));
        const d1_4 = try dt.toU32(try host.layout.checkedMulU64(try t.dl.checkedDim(1), 4));
        return .{ .rows = d0, .blocks = d1_4 };
    }
    if (t.dl.ndim == 2) {
        const s0 = std.math.cast(u32, try t.dl.checkedStride(0)) orelse return error.InvalidStride;
        if (is_block) {
            const s1 = std.math.cast(u32, try t.dl.checkedStride(1)) orelse return error.InvalidStride;
            return .{ .rows = s0, .blocks = s1 };
        }
        return .{ .rows = s0, .blocks = 0 };
    }
    return .{ .rows = 1, .blocks = 0 };
}

pub fn scaleRowsCols(t: host.Tensor, k: u32, is_block: bool, is_atom_a: bool) ScaleStrides {
    return checkedScaleRowsCols(t, k, is_block, is_atom_a) catch unreachable;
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
        const planned_addr = addr + choice.counters_offset;
        const counters = if (choice.scaling == .mxfp8)
            try ctx.counters(.reuse_sm89_mxfp8, count, planned_addr)
        else
            try ctx.counters(.memset, count, planned_addr);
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
    const sa = try checkedScaleRowsCols(p.a_scale, k, block, atom);
    const sb = try checkedScaleRowsCols(p.b_scale, k, block, false);
    const a_scale_swizzled: u32 = @intFromBool(atom);
    const residual_f32: u32 = @intFromBool(choice.scaling == .mxfp8 and p.residual != null and p.residual.?.dl.isF32());

    const a = p.a.dl.addr();
    const b = p.b.dl.addr();
    const scale_a = p.a_scale.dl.addr();
    const scale_b = p.b_scale.dl.addr();
    const out = p.out.dl.addr();
    const bias = optAddr(p.bias);
    const res = optAddr(p.residual);
    const a_stride = try checkedFlattenedRowStride(p.a.dl);
    const b_stride = try checkedFlattenedRowStride(p.b.dl);
    const out_stride = try checkedFlattenedRowStride(p.out.dl);
    const res_stride = if (p.residual) |r| try checkedFlattenedRowStride(r.dl) else 0;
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
            const su = try checkedScaleRowsCols(up_scale, k, block, false);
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

pub fn fp8Map(ctx: host.Context, addr: u64, rows: u32, cols: u32, row_stride: u32, tile_rows: u32) !kernel_abi.TensorMap {
    const stride_bytes: u64 = if (rows <= 1)
        dt.alignUp(@max(@as(u64, row_stride), cols), 16)
    else
        row_stride;
    std.debug.assert(stride_bytes % 16 == 0);
    return ctx.encodeTma2D(host.tma.DATA_TYPE_UINT8, addr, rows, cols, stride_bytes, tile_rows, 128, host.tma.SWIZZLE_128B);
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
    const a_stride = try checkedFlattenedRowStride(p.a.dl);
    const b_stride = try checkedFlattenedRowStride(p.b.dl);
    const out_stride = try checkedFlattenedRowStride(p.out.dl);
    const res_stride = if (p.residual) |r| try checkedFlattenedRowStride(r.dl) else 0;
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
            const w_map = try fp8Map(ctx, b, padded_n, k, b_stride, 128);
            const x_map = try fp8Map(ctx, a, m, k, a_stride, choice.token_tile);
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
            const w_map = try fp8Map(ctx, b, padded_n, k, b_stride, 128);
            const x_map = try fp8Map(ctx, a, m, k, a_stride, choice.token_tile);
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
            const w_map = try fp8Map(ctx, b, padded_n, k, b_stride, 128);
            const x_map = try fp8Map(ctx, a, m, k, a_stride, choice.token_tile);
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
            const a_map = try fp8Map(ctx, a, m, k, a_stride, choice.tile_m);
            const b_map = try fp8Map(ctx, b, padded_n, k, b_stride, choice.tile_n / 2);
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
            const a_map = try fp8Map(ctx, a, m, k, a_stride, choice.tile_m);
            const b_map = try fp8Map(ctx, b, padded_n, k, b_stride, choice.tile_n / 2);
            const tiles_n = dt.ceilDiv(padded_n, choice.tile_n);
            const pairs_m = dt.ceilDiv(m, 2 * choice.tile_m);
            const groups = (pairs_m * tiles_n - choice.whole) * 2 * (choice.tile_m / 64);
            const counters = try ctx.counters(.memset, groups, ws + choice.counters_offset);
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
            const a_map = try fp8Map(ctx, a, m, k, a_stride, 128);
            const b_map = try fp8Map(ctx, b, padded_n, k, b_stride, 128);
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
            const a_map = if (choice.transpose_a) try fp8Map(ctx, a, k, m, a_stride, 128) else try fp8Map(ctx, a, m, k, a_stride, 128);
            const b_map = if (choice.transpose_a) try fp8Map(ctx, b, k, n, b_stride, 128) else try fp8Map(ctx, b, padded_n, k, b_stride, 128);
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
            const a_map = try fp8Map(ctx, a, m, k, a_stride, 128);
            const b_map = try fp8Map(ctx, b, padded_n, k, b_stride, 256);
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
            const a_map = try fp8Map(ctx, a, m, k, a_stride, 128);
            const b_map = try fp8Map(ctx, b, padded_n, k, b_stride, 256);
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
            const a_map = try fp8Map(ctx, a, m, k, a_stride, 128);
            const b_map = try fp8Map(ctx, b, padded_n, k, b_stride, 256);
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
                const sa_offset = sm120TailScaleAOffset(choice.recipe, p.a_scale.dl, split_row);
                const kl = dt.metadata(tail_kern).launch;
                const cfg: dt.LaunchConfig = .{
                    .grid = .{ choice.tail_bands * dt.ceilDiv(n, 128), 1, 1 },
                    .block = .{ kl.threads, 1, 1 },
                    .shared_bytes = kl.shared_bytes,
                    .pdl = choice.launch.pdl,
                };
                const tail_a = try fp8Map(ctx, a + @as(u64, split_row) * a_stride, rows, k, a_stride, 128);
                const tail_b = try fp8Map(ctx, b, padded_n, k, b_stride, 128);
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

test "gemm_fp8_sm90 cluster-pair and gemm_fp8_sm100 serpentine rasterization bijections and SM100 fallbacks" {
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
        const end_p0 = sm100_cfg.rasterTile(2 * 4 - 1, 5, 4, 2, false);
        const start_p1 = sm100_cfg.rasterTile(2 * 4, 5, 4, 2, false);
        try std.testing.expectEqual(@as(u32, 3), end_p0.n);
        try std.testing.expectEqual(@as(u32, 3), start_p1.n);
        try std.testing.expectEqual(@as(u32, 1), end_p0.m);
        try std.testing.expectEqual(@as(u32, 2), start_p1.m);

        const end_c0 = sm100_cfg.rasterTile(2 * 5 - 1, 5, 4, 2, true);
        const start_c1 = sm100_cfg.rasterTile(2 * 5, 5, 4, 2, true);
        try std.testing.expectEqual(@as(u32, 4), end_c0.m);
        try std.testing.expectEqual(@as(u32, 4), start_c1.m);
        try std.testing.expectEqual(@as(u32, 1), end_c0.n);
        try std.testing.expectEqual(@as(u32, 2), start_c1.n);
    }

    const sel = selection;
    const sm100_dev = DeviceInfo.synthetic(100, 148);

    // SM100 plain fp8_block128_f32 falls back to the SM89 tiled kernel compiled for sm_100.
    const sm100_block128_f32 = try sel.selectGemmFp8(sm100_dev, .fp8_block128_f32, 1024, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(sel.ArchPath.sm89_tiled, sm100_block128_f32.path);
    try std.testing.expect(sm100_block128_f32.sm89_plan != null);

    // SM100 fused gemm_mxfp8_qk_rms_norm_rope selects 2-CTA cluster with 0 workspace (including odd head counts).
    for ([_]u32{ 384, 2048 }) |attn_dim| {
        const p_qkv_100 = try sel.selectGemmMxfp8QkRmsNormRope(sm100_dev, 4096, attn_dim, 4096, 128, false, false, unlimited_ws);
        try std.testing.expect(p_qkv_100.fused);
        try std.testing.expectEqual(@as(u64, 0), p_qkv_100.total_workspace_bytes);
        try std.testing.expectEqual(@as(u32, 2), p_qkv_100.launch.cluster[0]);
    }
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

test "Blackwell decode tile-sharing predicate matches exact integer boundary partitions" {
    const gemm = selection;
    for (1..17) |tiles| for (1..9) |blocks| for (1..tiles * blocks + 1) |ctas| {
        var split = false;
        for (1..ctas) |c| {
            const boundary = c * tiles * blocks / ctas;
            if (boundary % blocks != 0) split = true;
        }
        try std.testing.expectEqual(split, gemm.hasSharedTiles(@intCast(tiles), @intCast(blocks), @intCast(ctas)));
    };
}

test "SM80 gated and SM89 Stream-K plans cover logical N against kernel metadata" {
    const gemm = selection;
    const dev80 = DeviceInfo.synthetic(80, 108);
    // A gated CTA computes both gate and up halves, so each CTA covers `kernel_meta.tile_n / 2` logical output columns.
    for ([_]u32{ 8, 128 }) |m| {
        for ([_]u32{ 16, 128, 264, 513 }) |logical_n| {
            const gated_plan = try gemm.selectGemmSm80(dev80, .gated, .none, m, logical_n, 1024, unlimited_ws);
            const kernel_cols = dt.metadata(gated_plan.kernel.gated).launch.tile_n / 2;
            const col_tiles: u64 = if (gated_plan.is_few_rows) gated_plan.launch.grid[0] else gated_plan.tiles_n;
            try std.testing.expect(col_tiles * kernel_cols >= logical_n);
            try std.testing.expect(col_tiles * kernel_cols < logical_n + kernel_cols);
        }
    }

    for ([_]u32{ 89, 100 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 84);
        for ([_]u32{ 1024, 2048, 4096 }) |padded_n| {
            const p = (try gemm.selectGemmFp8(dev, .fp8_block128_f32, 128, 960, padded_n, 4096, false, false, false, false, false, unlimited_ws)).sm89_plan.?;
            const kernel_tile_n = dt.metadata(p.kernel.store).launch.tile_n;
            const covered = @as(u64, p.tiles_n) * kernel_tile_n + p.tail_n;
            try std.testing.expect(covered >= 960);
            try std.testing.expect(covered < 960 + kernel_tile_n);
        }
    }
}

test "SM100 low rank covers full rank across tail steps and rejects misaligned residual rows" {
    const gemm = selection;
    const cfg = configs.gemm.gemm_fp8_sm100;
    for ([_]u32{ 16, 32, 48, 64, 112, 176 }) |rank| {
        const steps = rank / cfg.rank_step;
        var consumed: u32 = 0;
        while (consumed < steps) {
            const step = cfg.rankBlockSteps(steps, consumed);
            try std.testing.expect(step >= 1);
            consumed += step;
        }
        try std.testing.expectEqual(rank, consumed * cfg.rank_step);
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

test "GEMM epilogue and SM89 accumulation dispatch preserves distinct typed kernels and precision modes" {
    const gemm = selection;
    const acts = [_]gemm.Activation{ .none, .silu, .gelu_tanh, .gelu };
    const dev80 = DeviceInfo.synthetic(80, 108);
    const full_rate = DeviceInfo.syntheticWithRate(89, 142, true);
    const consumer = DeviceInfo.syntheticWithRate(89, 142, false);

    // 1. Distinct typed kernel slots per activation on SM80 and SM89 store/gated paths.
    for ([_]gemm.GemmKind{ .store_bf16, .gated }) |kind| {
        for ([_]u32{ 4, 16, 1024 }) |m| {
            var ids: [acts.len]u16 = undefined;
            for (acts, 0..) |act, i| ids[i] = (try gemm.selectGemmSm80(dev80, kind, act, m, 4096, 4096, unlimited_ws)).kernel.id();
            for (0..acts.len) |i| for (i + 1..acts.len) |j| try std.testing.expect(ids[i] != ids[j]);
        }
    }
    for ([_]gemm.GemmFp8Scaling{ .rowwise, .block128_f32, .block128_e8m0, .mxfp8 }) |scaling| {
        for ([_]u32{ 4, 8, 16, 1024 }) |m| {
            var ids: [acts.len]u16 = undefined;
            for (acts, 0..) |act, i| ids[i] = (try gemm.selectGemmFp8Sm89(full_rate, scaling, .store, act, false, true, m, 4096, 4096, unlimited_ws)).kernel.id();
            for (0..acts.len) |i| for (i + 1..acts.len) |j| try std.testing.expect(ids[i] != ids[j]);
        }
        if (scaling != .mxfp8) {
            var gated_ids: [acts.len]u16 = undefined;
            for (acts, 0..) |act, i| gated_ids[i] = (try gemm.selectGemmFp8Sm89(full_rate, scaling, .gated, act, true, true, 1024, 4096, 4096, unlimited_ws)).kernel.id();
            for (0..acts.len) |i| for (i + 1..acts.len) |j| try std.testing.expect(gated_ids[i] != gated_ids[j]);
        }
    }

    // 2. Typed accumulation precision contract:
    //    - full-rate SM89 uses .fast_f32 for rowwise/tensorwise and keeps block128/mxfp8 on .promoted;
    //    - consumer SM89 uses .fast_f16 across all scaling formats when fast_accum is requested.
    for ([_]gemm.GemmFp8Scaling{ .tensorwise, .rowwise, .block128_f32, .block128_e8m0, .mxfp8 }) |scaling| {
        const expected_full: configs.gemm.gemm_fp8_sm89.Accumulation = switch (scaling) {
            .tensorwise, .rowwise => .fast_f32,
            .block128_f32, .block128_e8m0, .mxfp8 => .promoted,
        };
        try std.testing.expectEqual(configs.gemm.gemm_fp8_sm89.Accumulation.promoted, gemm.resolveSm89Accumulation(full_rate, scaling, false));
        try std.testing.expectEqual(expected_full, gemm.resolveSm89Accumulation(full_rate, scaling, true));
        try std.testing.expectEqual(configs.gemm.gemm_fp8_sm89.Accumulation.promoted, gemm.resolveSm89Accumulation(consumer, scaling, false));
        try std.testing.expectEqual(configs.gemm.gemm_fp8_sm89.Accumulation.fast_f16, gemm.resolveSm89Accumulation(consumer, scaling, true));

        const p_prom = try gemm.selectGemmFp8Sm89(full_rate, scaling, .store, .none, false, true, 4096, 4096, 4096, unlimited_ws);
        const p_full_fast = try gemm.selectGemmFp8Sm89(full_rate, scaling, .store, .none, true, true, 4096, 4096, 4096, unlimited_ws);
        const p_cons_fast = try gemm.selectGemmFp8Sm89(consumer, scaling, .store, .none, true, true, 4096, 4096, 4096, unlimited_ws);
        try std.testing.expect(!p_prom.fast_accum);
        try std.testing.expect(p_cons_fast.fast_accum);
        try std.testing.expect(p_cons_fast.kernel.id() != p_prom.kernel.id());
        if (expected_full == .fast_f32) {
            try std.testing.expect(p_full_fast.fast_accum);
            try std.testing.expect(p_full_fast.kernel.id() != p_prom.kernel.id());
            try std.testing.expect(p_full_fast.kernel.id() != p_cons_fast.kernel.id());
        } else {
            try std.testing.expect(!p_full_fast.fast_accum);
            try std.testing.expectEqual(p_prom.kernel.id(), p_full_fast.kernel.id());
        }

        if (scaling == .rowwise or scaling == .block128_f32) {
            const g_prom = try gemm.selectGemmFp8Sm89(full_rate, scaling, .gated, .silu, false, true, 4096, 4096, 4096, unlimited_ws);
            const g_full_fast = try gemm.selectGemmFp8Sm89(full_rate, scaling, .gated, .silu, true, true, 4096, 4096, 4096, unlimited_ws);
            const g_cons_fast = try gemm.selectGemmFp8Sm89(consumer, scaling, .gated, .silu, true, true, 4096, 4096, 4096, unlimited_ws);
            try std.testing.expect(!g_prom.fast_accum);
            try std.testing.expect(g_cons_fast.fast_accum);
            try std.testing.expect(g_cons_fast.kernel.id() != g_prom.kernel.id());
            if (scaling == .rowwise) {
                try std.testing.expect(g_full_fast.fast_accum);
                try std.testing.expect(g_full_fast.kernel.id() != g_prom.kernel.id());
                try std.testing.expect(g_full_fast.kernel.id() != g_cons_fast.kernel.id());
            } else {
                try std.testing.expect(!g_full_fast.fast_accum);
                try std.testing.expectEqual(g_prom.kernel.id(), g_full_fast.kernel.id());
            }
        }
    }

    // 3. Fused SM89 GLU and QKV distinctness across recipes, activations, and precision modes.
    var glu_ids: [18]u16 = undefined;
    var idx: usize = 0;
    for (std.enums.values(gemm.Fp8Format)) |recipe| {
        for (std.enums.values(gemm.GluActivation)) |glu_act| {
            const p_prom = try gemm.selectGemmGluQuantize(full_rate, recipe, glu_act, 1024, 4096, 4096, 4096, false, false, unlimited_ws);
            const p_full_fast = try gemm.selectGemmGluQuantize(full_rate, recipe, glu_act, 1024, 4096, 4096, 4096, false, true, unlimited_ws);
            const p_cons_fast = try gemm.selectGemmGluQuantize(consumer, recipe, glu_act, 1024, 4096, 4096, 4096, false, true, unlimited_ws);
            try std.testing.expect(p_prom.fused and p_full_fast.fused and p_cons_fast.fused);
            glu_ids[idx] = p_prom.kernel.id();
            idx += 1;
            glu_ids[idx] = p_cons_fast.kernel.id();
            idx += 1;
            if (recipe == .fp8_rowwise) {
                glu_ids[idx] = p_full_fast.kernel.id();
                idx += 1;
            } else {
                try std.testing.expectEqual(p_prom.kernel.id(), p_full_fast.kernel.id());
            }
        }
    }
    for (0..idx) |i| for (i + 1..idx) |j| try std.testing.expect(glu_ids[i] != glu_ids[j]);

    const qkv_full_prom = try gemm.selectGemmMxfp8QkRmsNormRope(full_rate, 4096, 2048, 4096, 128, false, false, unlimited_ws);
    const qkv_full_fast = try gemm.selectGemmMxfp8QkRmsNormRope(full_rate, 4096, 2048, 4096, 128, false, true, unlimited_ws);
    const qkv_cons_fast = try gemm.selectGemmMxfp8QkRmsNormRope(consumer, 4096, 2048, 4096, 128, false, true, unlimited_ws);
    try std.testing.expect(qkv_full_prom.fused and qkv_full_fast.fused and qkv_cons_fast.fused);
    try std.testing.expectEqual(qkv_full_prom.kernel.id(), qkv_full_fast.kernel.id());
    try std.testing.expect(qkv_cons_fast.kernel.id() != qkv_full_prom.kernel.id());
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
    for ([_]u32{ 90, 100 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 132);
        const rec: gemm.Fp8Format = if (arch == 90) .fp8_block128_e8m0 else .mxfp8;
        const p_tv = try gemm.selectGemmGluQuantizeEx(dev, rec, .swiglu, 256, 512, 512, 512, false, false, true, unlimited_ws);
        try std.testing.expect(!p_tv.fused);
        try std.testing.expectEqual(@as(u64, 256 * 1024 * 2), p_tv.z_bytes);
        try std.testing.expectError(error.UnsupportedOptions, gemm.selectGemmGluQuantizeEx(dev, rec, .swiglu, 256, 512, 512, 512, true, false, true, 0));
    }
    const dev120 = DeviceInfo.synthetic(120, 188);
    for ([_]gemm.Fp8Format{ .mxfp8, .fp8_block128_e8m0, .fp8_block128_f32, .fp8_rowwise }) |rec| {
        const budget: u64 = if (rec == .fp8_rowwise) 256 * 512 * 2 else 0;
        const p_tv = try gemm.selectGemmGluQuantizeEx(dev120, rec, .swiglu, 256, 512, 512, 512, false, false, true, budget);
        try std.testing.expect(p_tv.fused and p_tv.kernel == .sm120_glu);
        try std.testing.expectEqual(budget, p_tv.total_workspace_bytes);
        try std.testing.expectError(error.UnsupportedOptions, gemm.selectGemmGluQuantizeEx(dev120, rec, .swiglu, 256, 512, 512, 512, true, false, true, 0));
    }
}

test "SM120 fused QKV and GLU wave-tail dispatch selects square_proj tail bands and odd-head QKV" {
    const gemm = selection;
    const dev120 = DeviceInfo.synthetic(120, 188);

    for ([_]bool{ false, true }) |has_z| {
        const qkv1024 = try gemm.selectGemmMxfp8QkRmsNormRope(dev120, 1024, 4096, 4096, 128, has_z, false, 0);
        try std.testing.expect(qkv1024.fused and qkv1024.kernel == .sm120_qkv);
        try std.testing.expectEqual(@as(u64, 0), qkv1024.total_workspace_bytes);
        try std.testing.expectEqual(@as(u32, 1), qkv1024.tail_bands);
        try std.testing.expect(qkv1024.tail_kernel != null and qkv1024.tail_kernel.? == .sm120_qkv);
        try std.testing.expectEqual(@as(u32, 256), qkv1024.kernel.launchMeta().tile_n);
        try std.testing.expectEqual(@as(u32, 128), qkv1024.tail_kernel.?.launchMeta().tile_n);
        try std.testing.expectEqual(@as(u32, 336), qkv1024.launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 96), qkv1024.tail_launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 384), qkv1024.launch.block[0]);
        try std.testing.expectEqual(@as(u32, 288), qkv1024.tail_launch.block[0]);
        try std.testing.expect(qkv1024.launch.pdl and qkv1024.tail_launch.pdl);
    }

    const qkv4096 = try gemm.selectGemmMxfp8QkRmsNormRope(dev120, 4096, 4096, 4096, 128, false, false, 0);
    try std.testing.expect(qkv4096.fused and qkv4096.kernel == .sm120_qkv);
    try std.testing.expectEqual(@as(u32, 1), qkv4096.tail_bands);
    try std.testing.expectEqual(@as(u32, 1488), qkv4096.launch.grid[0]);
    try std.testing.expectEqual(@as(u32, 96), qkv4096.tail_launch.grid[0]);

    const qkv128 = try gemm.selectGemmMxfp8QkRmsNormRope(dev120, 128, 4096, 4096, 128, false, false, 0);
    try std.testing.expect(qkv128.fused and qkv128.kernel == .sm120_qkv);
    try std.testing.expectEqual(@as(u32, 0), qkv128.tail_bands);
    try std.testing.expectEqual(@as(u32, 128), qkv128.kernel.launchMeta().tile_n);
    try std.testing.expectEqual(@as(u32, 96), qkv128.launch.grid[0]);

    const qkv_odd = try gemm.selectGemmMxfp8QkRmsNormRope(dev120, 1024, 384, 4096, 128, true, false, 0);
    try std.testing.expect(qkv_odd.fused and qkv_odd.kernel == .sm120_qkv);
    try std.testing.expectEqual(@as(u64, 0), qkv_odd.total_workspace_bytes);
    try std.testing.expectEqual(@as(u32, 0), qkv_odd.tail_bands);
    try std.testing.expect(qkv_odd.tail_kernel == null);
    try std.testing.expectEqual(@as(u32, 128), qkv_odd.kernel.launchMeta().tile_n);
    try std.testing.expectEqual(@as(u32, 8 * 9), qkv_odd.launch.grid[0]);
    try std.testing.expectEqual(@as(u32, 288), qkv_odd.launch.block[0]);

    for ([_]gemm.GluActivation{ .swiglu, .geglu_tanh }) |act| {
        for ([_]bool{ false, true }) |two_view| {
            const has_z_cases: []const bool = if (two_view) &.{false} else &.{ false, true };
            for (has_z_cases) |has_z| {
                const glu1124 = try gemm.selectGemmGluQuantizeEx(dev120, .mxfp8, act, 1124, 8192, 8192, 6144, has_z, false, two_view, 0);
                try std.testing.expect(glu1124.fused and glu1124.kernel == .sm120_glu);
                try std.testing.expectEqual(@as(u64, 0), glu1124.total_workspace_bytes);
                try std.testing.expectEqual(@as(u32, 1), glu1124.tail_bands);
                try std.testing.expect(glu1124.tail_kernel != null and glu1124.tail_kernel.? == .sm120_glu);
                try std.testing.expectEqual(@as(u32, 256), glu1124.kernel.launchMeta().tile_n);
                try std.testing.expectEqual(@as(u32, 128), glu1124.tail_kernel.?.launchMeta().tile_n);
                try std.testing.expectEqual(@as(u32, 512), glu1124.launch.grid[0]);
                try std.testing.expectEqual(@as(u32, 128), glu1124.tail_launch.grid[0]);
                try std.testing.expectEqual(@as(u32, 384), glu1124.launch.block[0]);
                try std.testing.expectEqual(@as(u32, 288), glu1124.tail_launch.block[0]);
            }
        }
    }

    var dev120_128m = dev120;
    dev120_128m.l2_cache_bytes = 128 * 1024 * 1024;
    for ([_]DeviceInfo{ dev120, dev120_128m }) |d| {
        const q1024 = try gemm.selectGemmMxfp8QkRmsNormRope(d, 1024, 4096, 4096, 128, false, false, 0);
        try std.testing.expectEqual(@as(u32, 1), q1024.tail_bands);
        const q4096 = try gemm.selectGemmMxfp8QkRmsNormRope(d, 4096, 4096, 4096, 128, false, false, 0);
        try std.testing.expectEqual(@as(u32, 1), q4096.tail_bands);
        const g1124 = try gemm.selectGemmGluQuantize(d, .mxfp8, .swiglu, 1124, 8192, 8192, 6144, false, false, 0);
        try std.testing.expectEqual(@as(u32, 1), g1124.tail_bands);
        const g4196 = try gemm.selectGemmGluQuantize(d, .mxfp8, .swiglu, 4196, 8192, 8192, 6144, false, false, 0);
        try std.testing.expect(g4196.fused and g4196.kernel == .sm120_glu);
        try std.testing.expectEqual(@as(u32, 0), g4196.tail_bands);
        try std.testing.expect(g4196.tail_kernel == null);
        try std.testing.expectEqual(@as(u32, 33 * 64), g4196.launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 384), g4196.launch.block[0]);
    }

    const rw1124 = try gemm.selectGemmGluQuantize(dev120, .fp8_rowwise, .swiglu, 1124, 8192, 8192, 6144, false, false, unlimited_ws);
    try std.testing.expect(rw1124.fused and rw1124.tail_bands == 1 and rw1124.tail_kernel != null);
    try std.testing.expectEqual(@as(u64, 1124 * 8192 * 2), rw1124.total_workspace_bytes);

    for ([_]gemm.Fp8Format{ .fp8_block128_e8m0, .fp8_block128_f32 }) |b128| {
        const p = try gemm.selectGemmGluQuantize(dev120, b128, .swiglu, 1124, 8192, 8192, 6144, false, false, 0);
        try std.testing.expect(p.fused and p.tail_bands == 0 and p.tail_kernel == null);
        try std.testing.expectEqual(@as(u32, 256), p.kernel.launchMeta().tile_n);
        try std.testing.expectEqual(@as(u32, 9 * 64), p.launch.grid[0]);
    }

    const env120: host.PlanEnv = .{ .dev = dev120, .workspace = .{ .ptr = 0, .bytes = 0 } };
    const tl = host.layout;
    const mk = struct {
        fn dl(addr: usize, dtype: tl.DLDataType, shape: []i64) host.DLTensor {
            return .{
                .data = @ptrFromInt(addr),
                .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 },
                .ndim = @intCast(shape.len),
                .dtype = dtype,
                .shape = shape.ptr,
                .strides = null,
                .byte_offset = 0,
            };
        }
    }.dl;
    const fp8_dt: tl.DLDataType = .{ .code = tl.kDLFloat8_e4m3fn, .bits = 8, .lanes = 1 };
    const e8m0_dt: tl.DLDataType = .{ .code = tl.kDLUInt, .bits = 8, .lanes = 1 };
    const bf16_dt: tl.DLDataType = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 };
    const f32_dt: tl.DLDataType = .{ .code = tl.kDLFloat, .bits = 32, .lanes = 1 };
    for ([_]u32{ 64, 128 }) |rope_w| {
        var a_sh = [_]i64{ 1024, 4096 };
        var b_sh = [_]i64{ 12288, 4096 };
        var sa_sh = [_]i64{ 8, 32, 32, 16 };
        var sb_sh = [_]i64{ 96, 32, 32, 16 };
        var qks_sh = [_]i64{32};
        var rope_sh = [_]i64{ 1024, rope_w };
        var q_sh = [_]i64{ 1024, 4096 };
        var kv_sh = [_]i64{ 1024, 8192 };
        var z_sh = [_]i64{ 1024, 12288 };
        const a_dl = mk(0x100000, fp8_dt, &a_sh);
        const b_dl = mk(0x2000000, fp8_dt, &b_sh);
        const sa_dl = mk(0x8000000, e8m0_dt, &sa_sh);
        const sb_dl = mk(0x9000000, e8m0_dt, &sb_sh);
        const qks_dl = mk(0xa000000, bf16_dt, &qks_sh);
        const rope_dl = mk(0xb000000, f32_dt, &rope_sh);
        const q_dl = mk(0xc000000, bf16_dt, &q_sh);
        const kv_dl = mk(0xd000000, bf16_dt, &kv_sh);
        const z_dl = mk(0xf000000, bf16_dt, &z_sh);
        const exec = (try gemm_mxfp8_qk_rms_norm_rope.plan(env120, .{
            .a = .{ .dl = &a_dl },
            .b = .{ .dl = &b_dl },
            .a_scale = .{ .dl = &sa_dl },
            .b_scale = .{ .dl = &sb_dl },
            .qk_scales = .{ .dl = &qks_dl },
            .rope = .{ .dl = &rope_dl },
            .eps = 1e-6,
            .head_dim = 128,
            .fast_accum = false,
            .q_out = .{ .dl = &q_dl },
            .kv_out = .{ .dl = &kv_dl },
            .z_out = .{ .dl = &z_dl },
            .workspace = null,
        })).?;
        try std.testing.expectEqual(rope_w, exec.width);
        try std.testing.expectEqual(@as(u32, 1), exec.choice.tail_bands);
        try std.testing.expectEqual(@as(u64, 7 * 32 * 512), sm120TailScaleAOffset(.mxfp8, &sa_dl, 7 * 128));
    }
}

test "gemm_bf16.plan enforces alignment without m==1 bypass and rejects unsupported f32/bias_up options" {
    const dev80 = DeviceInfo.synthetic(80, 108);
    const env80: host.PlanEnv = .{ .dev = dev80, .workspace = .{ .ptr = 0x1000000, .bytes = 64 * 1024 * 1024 } };
    const tl = host.layout;
    const bf16_dt: tl.DLDataType = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 };
    const f32_dt: tl.DLDataType = .{ .code = tl.kDLFloat, .bits = 32, .lanes = 1 };
    const mk = struct {
        fn dl(addr: usize, dtype: tl.DLDataType, shape: []i64, strides: ?[]i64) host.DLTensor {
            return .{
                .data = @ptrFromInt(addr),
                .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 },
                .ndim = @intCast(shape.len),
                .dtype = dtype,
                .shape = shape.ptr,
                .strides = if (strides) |s| s.ptr else null,
                .byte_offset = 0,
            };
        }
    }.dl;

    // m == 1 contiguous [1, 16] x [8, 16] BF16 succeeds; [1, 4] BF16 and k == 12 reject instead of writing OOB.
    var a_1x16_sh = [_]i64{ 1, 16 };
    var a_1x12_sh = [_]i64{ 1, 12 };
    var b_8x16_sh = [_]i64{ 8, 16 };
    var b_8x12_sh = [_]i64{ 8, 12 };
    var b_4x16_sh = [_]i64{ 4, 16 };
    var b_2x16_sh = [_]i64{ 2, 16 };
    var out_1x8_sh = [_]i64{ 1, 8 };
    var out_1x4_sh = [_]i64{ 1, 4 };
    var out_1x2_sh = [_]i64{ 1, 2 };
    const a_1x16 = mk(0x10000, bf16_dt, &a_1x16_sh, null);
    const a_1x12 = mk(0x10000, bf16_dt, &a_1x12_sh, null);
    const b_8x16 = mk(0x20000, bf16_dt, &b_8x16_sh, null);
    const b_8x12 = mk(0x20000, bf16_dt, &b_8x12_sh, null);
    const b_4x16 = mk(0x20000, bf16_dt, &b_4x16_sh, null);
    const b_2x16 = mk(0x20000, bf16_dt, &b_2x16_sh, null);
    const out_1x8_bf = mk(0x30000, bf16_dt, &out_1x8_sh, null);
    const out_1x4_bf = mk(0x30000, bf16_dt, &out_1x4_sh, null);
    const out_1x4_f32 = mk(0x30000, f32_dt, &out_1x4_sh, null);
    const out_1x2_f32 = mk(0x30000, f32_dt, &out_1x2_sh, null);

    try std.testing.expect((try gemm_bf16.plan(env80, .{
        .a = .{ .dl = &a_1x16 },
        .b = .{ .dl = &b_8x16 },
        .b_up = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .out = .{ .dl = &out_1x8_bf },
        .workspace = null,
    })) != null);
    try std.testing.expectError(error.InvalidShape, gemm_bf16.plan(env80, .{
        .a = .{ .dl = &a_1x16 },
        .b = .{ .dl = &b_4x16 },
        .b_up = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .out = .{ .dl = &out_1x4_bf },
        .workspace = null,
    }));
    try std.testing.expectError(error.InvalidShape, gemm_bf16.plan(env80, .{
        .a = .{ .dl = &a_1x12 },
        .b = .{ .dl = &b_8x12 },
        .b_up = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .out = .{ .dl = &out_1x8_bf },
        .workspace = null,
    }));
    try std.testing.expect((try gemm_bf16.plan(env80, .{
        .a = .{ .dl = &a_1x16 },
        .b = .{ .dl = &b_4x16 },
        .b_up = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .out = .{ .dl = &out_1x4_f32 },
        .workspace = null,
    })) != null);
    try std.testing.expectError(error.InvalidShape, gemm_bf16.plan(env80, .{
        .a = .{ .dl = &a_1x16 },
        .b = .{ .dl = &b_2x16 },
        .b_up = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .out = .{ .dl = &out_1x2_f32 },
        .workspace = null,
    }));

    // GEMM-09: f32 output rejects non-none activation and residual; orphan bias_up without b_up rejects.
    var bias_sh = [_]i64{8};
    const bias_dl = mk(0x40000, bf16_dt, &bias_sh, null);
    const out_1x8_f32 = mk(0x30000, f32_dt, &out_1x8_sh, null);
    try std.testing.expect((try gemm_bf16.plan(env80, .{
        .a = .{ .dl = &a_1x16 },
        .b = .{ .dl = &b_8x16 },
        .b_up = null,
        .bias = .{ .dl = &bias_dl },
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .out = .{ .dl = &out_1x8_f32 },
        .workspace = null,
    })) != null);
    try std.testing.expectError(error.UnsupportedOptions, gemm_bf16.plan(env80, .{
        .a = .{ .dl = &a_1x16 },
        .b = .{ .dl = &b_8x16 },
        .b_up = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .silu,
        .out = .{ .dl = &out_1x8_f32 },
        .workspace = null,
    }));
    try std.testing.expectError(error.UnsupportedOptions, gemm_bf16.plan(env80, .{
        .a = .{ .dl = &a_1x16 },
        .b = .{ .dl = &b_8x16 },
        .b_up = null,
        .bias = null,
        .bias_up = null,
        .residual = .{ .dl = &out_1x8_bf },
        .activation = .none,
        .out = .{ .dl = &out_1x8_f32 },
        .workspace = null,
    }));
    try std.testing.expectError(error.UnsupportedOptions, gemm_bf16.plan(env80, .{
        .a = .{ .dl = &a_1x16 },
        .b = .{ .dl = &b_8x16 },
        .b_up = null,
        .bias = null,
        .bias_up = .{ .dl = &bias_dl },
        .residual = null,
        .activation = .none,
        .out = .{ .dl = &out_1x8_bf },
        .workspace = null,
    }));
    try std.testing.expectError(error.UnsupportedOptions, selection.selectGemmSm80(dev80, .store_f32, .gelu_tanh, 128, 256, 256, unlimited_ws));
}

test "FP8, MXFP8, and GLU validation enforces block128 k%128, 4D rowwise scales, alignments, residuals, low-rank, SM120 split bias, and geglu clamp" {
    const dev89 = DeviceInfo.synthetic(89, 142);
    const dev90 = DeviceInfo.synthetic(90, 132);
    const dev100 = DeviceInfo.synthetic(100, 148);
    const dev120 = DeviceInfo.synthetic(120, 170);
    const env89: host.PlanEnv = .{ .dev = dev89, .workspace = .{ .ptr = 0x10000000, .bytes = 256 * 1024 * 1024 } };
    const env90: host.PlanEnv = .{ .dev = dev90, .workspace = .{ .ptr = 0x10000000, .bytes = 256 * 1024 * 1024 } };
    const env100: host.PlanEnv = .{ .dev = dev100, .workspace = .{ .ptr = 0x10000000, .bytes = 256 * 1024 * 1024 } };
    const env120: host.PlanEnv = .{ .dev = dev120, .workspace = .{ .ptr = 0x10000000, .bytes = 256 * 1024 * 1024 } };
    const tl = host.layout;
    const fp8_dt: tl.DLDataType = .{ .code = tl.kDLFloat8_e4m3fn, .bits = 8, .lanes = 1 };
    const e8m0_dt: tl.DLDataType = .{ .code = tl.kDLUInt, .bits = 8, .lanes = 1 };
    const bf16_dt: tl.DLDataType = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 };
    const f32_dt: tl.DLDataType = .{ .code = tl.kDLFloat, .bits = 32, .lanes = 1 };
    const mk = struct {
        fn dl(addr: usize, dtype: tl.DLDataType, shape: []i64, strides: ?[]i64) host.DLTensor {
            return .{
                .data = @ptrFromInt(addr),
                .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 },
                .ndim = @intCast(shape.len),
                .dtype = dtype,
                .shape = shape.ptr,
                .strides = if (strides) |s| s.ptr else null,
                .byte_offset = 0,
            };
        }
    }.dl;

    // GEMM-02: checkedScaleRowsCols routes only 4D [*, *, 32, 16] scale atoms to the atom branch;
    // 4D rowwise [B, H, W, 1] scales get rows=1, blocks=0.
    var rw4d_sh = [_]i64{ 2, 4, 16, 1 };
    var atom4d_sh = [_]i64{ 2, 4, 32, 16 };
    const rw4d_dl = mk(0x10000, f32_dt, &rw4d_sh, null);
    const atom4d_dl = mk(0x20000, e8m0_dt, &atom4d_sh, null);
    const rw4d_st = try checkedScaleRowsCols(.{ .dl = &rw4d_dl }, 512, false, false);
    try std.testing.expectEqual(@as(u32, 1), rw4d_st.rows);
    try std.testing.expectEqual(@as(u32, 0), rw4d_st.blocks);
    const atom4d_st = try checkedScaleRowsCols(.{ .dl = &atom4d_dl }, 512, false, false);
    try std.testing.expectEqual(@as(u32, 2), atom4d_st.rows);
    try std.testing.expectEqual(@as(u32, 16), atom4d_st.blocks);

    // GEMM-01: block128 requires k % 128 == 0 on gemm_fp8, gemm_glu_quantize, and selectors; rowwise allows k = 192.
    var a_128x192_sh = [_]i64{ 128, 192 };
    var b_256x192_sh = [_]i64{ 256, 192 };
    var out_128x256_sh = [_]i64{ 128, 256 };
    var sa_b128_192_sh = [_]i64{ 1, 1, 32, 16 };
    var sb_b128_192_sh = [_]i64{ 2, 4 };
    var sa_rw_128_sh = [_]i64{ 128, 1 };
    var sb_rw_256_sh = [_]i64{ 256, 1 };
    const a_128x192 = mk(0x10000, fp8_dt, &a_128x192_sh, null);
    const b_256x192 = mk(0x20000, fp8_dt, &b_256x192_sh, null);
    const out_128x256 = mk(0x30000, bf16_dt, &out_128x256_sh, null);
    const sa_b128_e8 = mk(0x40000, e8m0_dt, &sa_b128_192_sh, null);
    const sb_b128_e8 = mk(0x50000, e8m0_dt, &sb_b128_192_sh, null);
    const sa_rw_128 = mk(0x60000, f32_dt, &sa_rw_128_sh, null);
    const sb_rw_256 = mk(0x70000, f32_dt, &sb_rw_256_sh, null);

    try std.testing.expectError(error.InvalidShape, gemm_fp8.plan(env89, .{
        .a = .{ .dl = &a_128x192 },
        .b = .{ .dl = &b_256x192 },
        .b_up = null,
        .a_scale = .{ .dl = &sa_b128_e8 },
        .b_scale = .{ .dl = &sb_b128_e8 },
        .up_scale = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .fast_accum = false,
        .out = .{ .dl = &out_128x256 },
        .workspace = null,
    }));
    try std.testing.expect((try gemm_fp8.plan(env89, .{
        .a = .{ .dl = &a_128x192 },
        .b = .{ .dl = &b_256x192 },
        .b_up = null,
        .a_scale = .{ .dl = &sa_rw_128 },
        .b_scale = .{ .dl = &sb_rw_256 },
        .up_scale = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .fast_accum = false,
        .out = .{ .dl = &out_128x256 },
        .workspace = null,
    })) != null);
    try std.testing.expectError(error.UnsupportedShape, selection.selectGemmFp8(dev89, .fp8_block128_e8m0, 128, 256, 256, 192, false, false, false, false, false, unlimited_ws));
    try std.testing.expectError(error.UnsupportedShape, selection.selectGemmFp8Sm89(dev89, .block128_f32, .store, .none, false, true, 128, 256, 192, unlimited_ws));
    try std.testing.expectError(error.UnsupportedShape, selection.selectGemmGluQuantize(dev89, .fp8_block128_e8m0, .swiglu, 128, 128, 128, 192, false, false, unlimited_ws));

    // GEMM-03 & GEMM-11: FP8/MXFP8 enforce k%16, n%8, and 16B input strides without m==1 or TN bypass.
    var a_1x64_sh = [_]i64{ 1, 64 };
    var a_1x8_sh = [_]i64{ 1, 8 };
    var b_8x64_sh = [_]i64{ 8, 64 };
    var b_4x64_sh = [_]i64{ 4, 64 };
    var b_8x8_sh = [_]i64{ 8, 8 };
    var out_1x8_sh = [_]i64{ 1, 8 };
    var out_1x4_sh = [_]i64{ 1, 4 };
    var sc_1_sh = [_]i64{ 1, 1 };
    var sc_8_sh = [_]i64{ 8, 1 };
    var sc_4_sh = [_]i64{ 4, 1 };
    const a_1x64 = mk(0x10000, fp8_dt, &a_1x64_sh, null);
    const a_1x8 = mk(0x10000, fp8_dt, &a_1x8_sh, null);
    const b_8x64 = mk(0x20000, fp8_dt, &b_8x64_sh, null);
    const b_4x64 = mk(0x20000, fp8_dt, &b_4x64_sh, null);
    const b_8x8 = mk(0x20000, fp8_dt, &b_8x8_sh, null);
    const out_1x8 = mk(0x30000, bf16_dt, &out_1x8_sh, null);
    const out_1x4 = mk(0x30000, bf16_dt, &out_1x4_sh, null);
    const sc_1 = mk(0x40000, f32_dt, &sc_1_sh, null);
    const sc_8 = mk(0x50000, f32_dt, &sc_8_sh, null);
    const sc_4 = mk(0x50000, f32_dt, &sc_4_sh, null);

    try std.testing.expect((try gemm_fp8.plan(env89, .{
        .a = .{ .dl = &a_1x64 },
        .b = .{ .dl = &b_8x64 },
        .b_up = null,
        .a_scale = .{ .dl = &sc_1 },
        .b_scale = .{ .dl = &sc_8 },
        .up_scale = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .fast_accum = false,
        .out = .{ .dl = &out_1x8 },
        .workspace = null,
    })) != null);
    try std.testing.expectError(error.InvalidShape, gemm_fp8.plan(env89, .{
        .a = .{ .dl = &a_1x64 },
        .b = .{ .dl = &b_4x64 },
        .b_up = null,
        .a_scale = .{ .dl = &sc_1 },
        .b_scale = .{ .dl = &sc_4 },
        .up_scale = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .fast_accum = false,
        .out = .{ .dl = &out_1x4 },
        .workspace = null,
    }));
    try std.testing.expectError(error.InvalidShape, gemm_fp8.plan(env89, .{
        .a = .{ .dl = &a_1x8 },
        .b = .{ .dl = &b_8x8 },
        .b_up = null,
        .a_scale = .{ .dl = &sc_1 },
        .b_scale = .{ .dl = &sc_8 },
        .up_scale = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .fast_accum = false,
        .out = .{ .dl = &out_1x8 },
        .workspace = null,
    }));

    // GEMM-04: SM89 MXFP8 FP32 residual requires residual_stride % 2 == 0 when m > 1 (both gemm_mxfp8 and gemm_fp8).
    var mx_a_sh = [_]i64{ 4, 128 };
    var mx_b_sh = [_]i64{ 128, 128 };
    var mx_out_sh = [_]i64{ 4, 128 };
    var mx_sc_sh = [_]i64{ 1, 1, 32, 16 };
    var res_odd_st = [_]i64{ 129, 1 };
    var res_even_st = [_]i64{ 130, 1 };
    const mx_a = mk(0x10000, fp8_dt, &mx_a_sh, null);
    const mx_b = mk(0x20000, fp8_dt, &mx_b_sh, null);
    const mx_out = mk(0x30000, bf16_dt, &mx_out_sh, null);
    const mx_sc = mk(0x40000, e8m0_dt, &mx_sc_sh, null);
    const res_f32_odd = mk(0x50000, f32_dt, &mx_out_sh, &res_odd_st);
    const res_f32_even = mk(0x50000, f32_dt, &mx_out_sh, &res_even_st);
    const res_bf16_even = mk(0x50000, bf16_dt, &mx_out_sh, &res_even_st);
    try std.testing.expect((try gemm_mxfp8.plan(env89, .{
        .a = .{ .dl = &mx_a },
        .b = .{ .dl = &mx_b },
        .a_scale = .{ .dl = &mx_sc },
        .b_scale = .{ .dl = &mx_sc },
        .bias = null,
        .residual = .{ .dl = &res_f32_even },
        .low = null,
        .up = null,
        .transpose_a = false,
        .fast_accum = false,
        .out = .{ .dl = &mx_out },
        .workspace = null,
    })) != null);
    try std.testing.expectError(error.InvalidStride, gemm_mxfp8.plan(env89, .{
        .a = .{ .dl = &mx_a },
        .b = .{ .dl = &mx_b },
        .a_scale = .{ .dl = &mx_sc },
        .b_scale = .{ .dl = &mx_sc },
        .bias = null,
        .residual = .{ .dl = &res_f32_odd },
        .low = null,
        .up = null,
        .transpose_a = false,
        .fast_accum = false,
        .out = .{ .dl = &mx_out },
        .workspace = null,
    }));
    try std.testing.expectError(error.InvalidStride, gemm_fp8.plan(env89, .{
        .a = .{ .dl = &mx_a },
        .b = .{ .dl = &mx_b },
        .b_up = null,
        .a_scale = .{ .dl = &mx_sc },
        .b_scale = .{ .dl = &mx_sc },
        .up_scale = null,
        .bias = null,
        .bias_up = null,
        .residual = .{ .dl = &res_f32_odd },
        .activation = .none,
        .fast_accum = false,
        .out = .{ .dl = &mx_out },
        .workspace = null,
    }));
    try std.testing.expectError(error.InvalidStride, gemm_mxfp8.plan(env89, .{
        .a = .{ .dl = &mx_a },
        .b = .{ .dl = &mx_b },
        .a_scale = .{ .dl = &mx_sc },
        .b_scale = .{ .dl = &mx_sc },
        .bias = null,
        .residual = .{ .dl = &res_bf16_even },
        .low = null,
        .up = null,
        .transpose_a = false,
        .fast_accum = false,
        .out = .{ .dl = &mx_out },
        .workspace = null,
    }));

    // GEMM-11: SM100 MXFP8 TN rejects k % 16 != 0 and unaligned a_stride < 16B in plan().
    var tn_a_ok_sh = [_]i64{ 128, 128 };
    var tn_a_bad_k_sh = [_]i64{ 1, 128 };
    var tn_a_bad_st_sh = [_]i64{ 128, 8 };
    var tn_b_bad_k_sh = [_]i64{ 1, 128 };
    var tn_out_8_sh = [_]i64{ 8, 128 };
    const tn_a_ok = mk(0x10000, fp8_dt, &tn_a_ok_sh, null);
    const tn_a_bad_k = mk(0x10000, fp8_dt, &tn_a_bad_k_sh, null);
    const tn_b_bad_k = mk(0x20000, fp8_dt, &tn_b_bad_k_sh, null);
    const tn_a_bad_st = mk(0x10000, fp8_dt, &tn_a_bad_st_sh, null);
    const tn_out_ok = mk(0x30000, bf16_dt, &tn_a_ok_sh, null);
    const tn_out_8 = mk(0x30000, bf16_dt, &tn_out_8_sh, null);
    try std.testing.expect((try gemm_mxfp8.plan(env100, .{
        .a = .{ .dl = &tn_a_ok },
        .b = .{ .dl = &tn_a_ok },
        .a_scale = .{ .dl = &mx_sc },
        .b_scale = .{ .dl = &mx_sc },
        .bias = null,
        .residual = null,
        .low = null,
        .up = null,
        .transpose_a = true,
        .fast_accum = false,
        .out = .{ .dl = &tn_out_ok },
        .workspace = null,
    })) != null);
    try std.testing.expectError(error.InvalidShape, gemm_mxfp8.plan(env100, .{
        .a = .{ .dl = &tn_a_bad_k },
        .b = .{ .dl = &tn_b_bad_k },
        .a_scale = .{ .dl = &mx_sc },
        .b_scale = .{ .dl = &mx_sc },
        .bias = null,
        .residual = null,
        .low = null,
        .up = null,
        .transpose_a = true,
        .fast_accum = false,
        .out = .{ .dl = &tn_out_ok },
        .workspace = null,
    }));
    try std.testing.expectError(error.InvalidStride, gemm_mxfp8.plan(env100, .{
        .a = .{ .dl = &tn_a_bad_st },
        .b = .{ .dl = &tn_a_ok },
        .a_scale = .{ .dl = &mx_sc },
        .b_scale = .{ .dl = &mx_sc },
        .bias = null,
        .residual = null,
        .low = null,
        .up = null,
        .transpose_a = true,
        .fast_accum = false,
        .out = .{ .dl = &tn_out_8 },
        .workspace = null,
    }));

    // GEMM-05: Low-rank rank % 16 == 0 enforced across SM89, SM100, and SM120.
    var lr_a_sh = [_]i64{ 256, 256 };
    var lr_b_sh = [_]i64{ 256, 256 };
    var lr_sc_sh = [_]i64{ 2, 2, 32, 16 };
    var lr_ok_sh = [_]i64{ 256, 16 };
    var lr_bad_sh = [_]i64{ 256, 8 };
    const lr_a = mk(0x10000, fp8_dt, &lr_a_sh, null);
    const lr_b = mk(0x20000, fp8_dt, &lr_b_sh, null);
    const lr_out = mk(0x30000, bf16_dt, &lr_a_sh, null);
    const lr_sc = mk(0x40000, e8m0_dt, &lr_sc_sh, null);
    const lr_ok = mk(0x50000, bf16_dt, &lr_ok_sh, null);
    const lr_bad = mk(0x60000, bf16_dt, &lr_bad_sh, null);
    for ([_]host.PlanEnv{ env89, env100, env120 }) |env| {
        try std.testing.expect((try gemm_mxfp8.plan(env, .{
            .a = .{ .dl = &lr_a },
            .b = .{ .dl = &lr_b },
            .a_scale = .{ .dl = &lr_sc },
            .b_scale = .{ .dl = &lr_sc },
            .bias = null,
            .residual = null,
            .low = .{ .dl = &lr_ok },
            .up = .{ .dl = &lr_ok },
            .transpose_a = false,
            .fast_accum = false,
            .out = .{ .dl = &lr_out },
            .workspace = null,
        })) != null);
        try std.testing.expectError(error.InvalidShape, gemm_mxfp8.plan(env, .{
            .a = .{ .dl = &lr_a },
            .b = .{ .dl = &lr_b },
            .a_scale = .{ .dl = &lr_sc },
            .b_scale = .{ .dl = &lr_sc },
            .bias = null,
            .residual = null,
            .low = .{ .dl = &lr_bad },
            .up = .{ .dl = &lr_bad },
            .transpose_a = false,
            .fast_accum = false,
            .out = .{ .dl = &lr_out },
            .workspace = null,
        }));
    }

    // GEMM-06: SM120 .sm120_split requires 8-byte bias alignment (from Reduce), rejecting 4-byte aligned bias.
    const split120_plan = try selection.selectGemmFp8(dev120, .mxfp8, 128 * 11, 4096, 4096, 4096, true, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(selection.ArchPath.sm120_split, split120_plan.path);
    try std.testing.expectEqual(@as(u64, 8), requiredBiasAlign(split120_plan));
    var s120_a_sh = [_]i64{ 128 * 11, 4096 };
    var s120_b_sh = [_]i64{ 4096, 4096 };
    var s120_out_sh = [_]i64{ 128 * 11, 4096 };
    var s120_sa_sh = [_]i64{ 11, 32, 32, 16 };
    var s120_sb_sh = [_]i64{ 32, 32, 32, 16 };
    var s120_bias_sh = [_]i64{4096};
    const s120_a = mk(0x100000, fp8_dt, &s120_a_sh, null);
    const s120_b = mk(0x1000000, fp8_dt, &s120_b_sh, null);
    const s120_out = mk(0x3000000, bf16_dt, &s120_out_sh, null);
    const s120_sa = mk(0x5000000, e8m0_dt, &s120_sa_sh, null);
    const s120_sb = mk(0x6000000, e8m0_dt, &s120_sb_sh, null);
    const s120_bias_4b = mk(0x7000004, bf16_dt, &s120_bias_sh, null);
    const s120_bias_8b = mk(0x7000008, bf16_dt, &s120_bias_sh, null);
    try std.testing.expectError(error.AlignmentRequired, gemm_mxfp8.plan(env120, .{
        .a = .{ .dl = &s120_a },
        .b = .{ .dl = &s120_b },
        .a_scale = .{ .dl = &s120_sa },
        .b_scale = .{ .dl = &s120_sb },
        .bias = .{ .dl = &s120_bias_4b },
        .residual = null,
        .low = null,
        .up = null,
        .transpose_a = false,
        .fast_accum = false,
        .out = .{ .dl = &s120_out },
        .workspace = null,
    }));
    try std.testing.expect((try gemm_mxfp8.plan(env120, .{
        .a = .{ .dl = &s120_a },
        .b = .{ .dl = &s120_b },
        .a_scale = .{ .dl = &s120_sa },
        .b_scale = .{ .dl = &s120_sb },
        .bias = .{ .dl = &s120_bias_8b },
        .residual = null,
        .low = null,
        .up = null,
        .transpose_a = false,
        .fast_accum = false,
        .out = .{ .dl = &s120_out },
        .workspace = null,
    })) != null);

    // GEMM-12: gemm_glu_quantize rejects finite clamp_limit for geglu_tanh on BOTH fused and composed paths.
    var glu_a_sh = [_]i64{ 256, 512 };
    var glu_w1_sh = [_]i64{ 1024, 512 };
    var glu_h_sh = [_]i64{ 256, 512 };
    var glu_sa_mx_sh = [_]i64{ 2, 4, 32, 16 };
    var glu_sw_mx_sh = [_]i64{ 8, 4, 32, 16 };
    var glu_hs_mx_sh = [_]i64{ 2, 4, 32, 16 };
    var glu_sa_b128_sh = [_]i64{ 2, 1, 32, 16 };
    var glu_sw_b128_sh = [_]i64{ 8, 4 };
    var glu_hs_b128_sh = [_]i64{ 2, 1, 32, 16 };
    const glu_a = mk(0x10000, fp8_dt, &glu_a_sh, null);
    const glu_w1 = mk(0x20000, fp8_dt, &glu_w1_sh, null);
    const glu_h = mk(0x30000, fp8_dt, &glu_h_sh, null);
    const glu_sa_mx = mk(0x40000, e8m0_dt, &glu_sa_mx_sh, null);
    const glu_sw_mx = mk(0x50000, e8m0_dt, &glu_sw_mx_sh, null);
    const glu_hs_mx = mk(0x60000, e8m0_dt, &glu_hs_mx_sh, null);
    const glu_sa_b128 = mk(0x70000, e8m0_dt, &glu_sa_b128_sh, null);
    const glu_sw_b128 = mk(0x80000, e8m0_dt, &glu_sw_b128_sh, null);
    const glu_hs_b128 = mk(0x90000, e8m0_dt, &glu_hs_b128_sh, null);

    const glu_envs = [_]struct { env: host.PlanEnv, fmt: selection.Fp8Format }{
        .{ .env = env89, .fmt = .mxfp8 },
        .{ .env = env90, .fmt = .fp8_block128_e8m0 },
        .{ .env = env100, .fmt = .mxfp8 },
        .{ .env = env120, .fmt = .mxfp8 },
    };
    for (glu_envs) |cfg| {
        const is_mx = cfg.fmt == .mxfp8;
        const base_p: GemmGluQuantizeParams = .{
            .a = .{ .dl = &glu_a },
            .w1 = .{ .dl = &glu_w1 },
            .a_scale = .{ .dl = if (is_mx) &glu_sa_mx else &glu_sa_b128 },
            .w1_scale = .{ .dl = if (is_mx) &glu_sw_mx else &glu_sw_b128 },
            .format = cfg.fmt,
            .activation = .geglu_tanh,
            .gate_first = true,
            .clamp_limit = std.math.inf(f64),
            .hidden = @fromBackingInt(512),
            .fast_accum = false,
            .h_out = .{ .dl = &glu_h },
            .h_scale_out = .{ .dl = if (is_mx) &glu_hs_mx else &glu_hs_b128 },
            .z_out = null,
            .workspace = null,
        };
        const fused_exec = (try gemm_glu_quantize.plan(cfg.env, base_p)).?;
        try std.testing.expect(fused_exec.choice.fused);
        for ([_]f64{ 7.0, 0.0, -std.math.inf(f64) }) |bad_clamp| {
            var bad_p = base_p;
            bad_p.clamp_limit = bad_clamp;
            try std.testing.expectError(error.GegluForbidsClamp, gemm_glu_quantize.plan(cfg.env, bad_p));
        }
    }
    // Composed path (hidden < half) and block128 k % 128 != 0 on gemm_glu_quantize.plan:
    try std.testing.expectError(error.GegluForbidsClamp, gemm_glu_quantize.plan(env89, .{
        .a = .{ .dl = &glu_a },
        .w1 = .{ .dl = &glu_w1 },
        .a_scale = .{ .dl = &glu_sa_mx },
        .w1_scale = .{ .dl = &glu_sw_mx },
        .format = .mxfp8,
        .activation = .geglu_tanh,
        .gate_first = true,
        .clamp_limit = 7.0,
        .hidden = @fromBackingInt(384),
        .fast_accum = false,
        .h_out = .{ .dl = &glu_h },
        .h_scale_out = .{ .dl = &glu_hs_mx },
        .z_out = null,
        .workspace = null,
    }));
    var glu_w1_192_sh = [_]i64{ 512, 192 };
    const glu_w1_192 = mk(0x20000, fp8_dt, &glu_w1_192_sh, null);
    var glu_h_128_sh = [_]i64{ 128, 256 };
    const glu_h_128 = mk(0x30000, fp8_dt, &glu_h_128_sh, null);
    var glu_sw_b128_192_sh = [_]i64{ 4, 4 };
    const glu_sw_b128_192 = mk(0x50000, e8m0_dt, &glu_sw_b128_192_sh, null);
    try std.testing.expectError(error.InvalidShape, gemm_glu_quantize.plan(env89, .{
        .a = .{ .dl = &a_128x192 },
        .w1 = .{ .dl = &glu_w1_192 },
        .a_scale = .{ .dl = &sa_b128_e8 },
        .w1_scale = .{ .dl = &glu_sw_b128_192 },
        .format = .fp8_block128_e8m0,
        .activation = .swiglu,
        .gate_first = true,
        .clamp_limit = std.math.inf(f64),
        .hidden = @fromBackingInt(256),
        .fast_accum = false,
        .h_out = .{ .dl = &glu_h_128 },
        .h_scale_out = .{ .dl = &sa_b128_e8 },
        .z_out = null,
        .workspace = null,
    }));
}

test "gemm_bf16 Stream-K lock-free 2-slot indexing is collision-free and matches allocated partials" {
    const dev80 = DeviceInfo.synthetic(80, 108);
    // Find shapes that select Stream-K and verify workspace holds 2 partial slots per CTA.
    var saw_sk = false;
    for ([_]selection.GemmKind{ .store_bf16, .store_f32, .gated }) |kind| {
        for ([_]u32{ 1124, 2048, 4196 }) |m| {
            for ([_]u32{ 1024, 3072, 6144 }) |n| {
                const p = try selection.selectGemmSm80(dev80, kind, .none, m, n, 4096, unlimited_ws);
                if (p.splits == 1 and p.dp_tiles < p.tiles_m * p.tiles_n) {
                    saw_sk = true;
                    const expected_partials: u64 = 2 * @as(u64, p.launch.grid[0]) * p.tile_m * p.tile_n * 4;
                    try std.testing.expectEqual(expected_partials, p.partials_bytes);
                    try std.testing.expect(p.counters_offset >= p.partials_bytes);
                    try std.testing.expectEqual(
                        p.counters_offset + @as(u64, p.tiles_m * p.tiles_n - p.dp_tiles) * 4,
                        p.total_workspace_bytes,
                    );
                }
            }
        }
    }
    try std.testing.expect(saw_sk);

    // Exhaustively check that the 2-slot formula `2 * w + (u_start(w) < tile_first_u)` never
    // collides across any split tiles for the entire launch.
    const alloc = std.testing.allocator;
    for ([_]u32{ 3, 7, 16, 29 }) |nctaid| {
        const used = try alloc.alloc(bool, 2 * nctaid);
        defer alloc.free(used);
        for ([_]u32{ nctaid + 1, nctaid + 3, 2 * nctaid - 1, 2 * nctaid + 5 }) |sk_tiles| {
            for ([_]u32{ 2, 3, 5, 11 }) |k_tiles| {
                @memset(used, false);
                const total_units: u64 = @as(u64, sk_tiles) * k_tiles;
                for (0..sk_tiles) |lt_usize| {
                    const lt: u32 = @intCast(lt_usize);
                    const tile_first_u: u64 = @as(u64, lt) * k_tiles;
                    const first_sk: u32 = @intCast(((tile_first_u + 1) * nctaid - 1) / total_units);
                    const last_sk: u32 = @intCast(((tile_first_u + k_tiles) * nctaid - 1) / total_units);
                    if (first_sk == last_sk) continue;
                    var w = first_sk;
                    while (w <= last_sk) : (w += 1) {
                        const w_start: u64 = (@as(u64, w) * total_units) / nctaid;
                        const slot: usize = 2 * w + @intFromBool(w_start < tile_first_u);
                        try std.testing.expect(slot < 2 * nctaid);
                        try std.testing.expect(!used[slot]);
                        used[slot] = true;
                    }
                }
            }
        }
    }
}
