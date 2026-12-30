const std = @import("std");
const host = @import("host");
const dt = host.device_table;
const configs = @import("configs");
const ops = configs.device_module;
const kernel_abi = configs.kernel_abi;
pub const selection = @import("selection.zig");

pub const AttnFwdParams = @import("fwd.zig").AttnFwdParams;

pub const AttnBwdParams = @import("bwd.zig").AttnBwdParams;

pub const PrepareInterSeqMetaParams = @import("inter_seq.zig").PrepareInterSeqMetaParams;

pub const InterSeqAttnFwdParams = @import("inter_seq.zig").InterSeqAttnFwdParams;

pub const InterSeqAttnBwdParams = @import("inter_seq.zig").InterSeqAttnBwdParams;

pub const Strides3 = struct { b: u64, r: u64, h: u64 };
pub const LseStrides = struct { b: u64, h: u64 };

pub fn requireLastAxisUnitStride(dl: *const host.DLTensor) !void {
    if (dl.ndim < 1 or dl.ndim > @as(i32, @intCast(host.layout.max_ndim))) return error.InvalidRank;
    const nd: usize = @intCast(dl.ndim);
    if ((try dl.checkedDim(nd - 1)) > 1 and (try dl.checkedStride(nd - 1)) != 1) return error.InvalidStride;
}

pub fn validateAttnDataTensor(dev_id: i32, dl: *const host.DLTensor, expected_ndim: i32, non_overlapping: bool) !void {
    if (!dl.isCuda()) return error.ExpectedCudaTensor;
    if (dl.device.device_id != dev_id) return error.DeviceMismatch;
    if (dl.ndim != expected_ndim) return error.InvalidRank;
    if (!dl.isBf16()) return error.InvalidDtype;
    const total = try dl.checkedNumel();
    const base = try dl.checkedAddr();
    if (total > 0) {
        if (dl.data == null) return error.NullPointer;
        const span = try dl.checkedSpanBytes();
        _ = std.math.add(u64, base, span) catch return error.AddressOverflow;
        if (!dt.isAligned(base, 16)) return error.AlignmentRequired;
    }
    try requireLastAxisUnitStride(dl);
    // Validate non-negative strides on all axes and 8-element (16-byte) vector stride alignment on active outer axes.
    const nd: usize = @intCast(dl.ndim);
    for (0..nd) |i| {
        const st = try dl.checkedStride(i);
        if (total > 0 and i + 1 < nd and (try dl.checkedDim(i)) > 1 and st % 8 != 0) {
            return error.InvalidStride;
        }
    }
    if (non_overlapping) try dl.requireNonOverlapping();
}

pub fn validateLseTensor(dev_id: i32, dl: *const host.DLTensor, expected_ndim: i32) !void {
    if (!dl.isCuda()) return error.ExpectedCudaTensor;
    if (dl.device.device_id != dev_id) return error.DeviceMismatch;
    if (dl.ndim != expected_ndim) return error.InvalidRank;
    if (!dl.isF32()) return error.InvalidDtype;
    const total = try dl.checkedNumel();
    const base = try dl.checkedAddr();
    if (total > 0) {
        if (dl.data == null) return error.NullPointer;
        const span = try dl.checkedSpanBytes();
        _ = std.math.add(u64, base, span) catch return error.AddressOverflow;
        if (!dt.isAligned(base, 4)) return error.AlignmentRequired;
    }
    try requireLastAxisUnitStride(dl);
    const nd: usize = @intCast(dl.ndim);
    for (0..nd) |i| _ = try dl.checkedStride(i);
}

pub fn validatePackedI32Vec(dev_id: i32, dl: *const host.DLTensor, expected_len: ?u64) !u64 {
    if (!dl.isCuda()) return error.ExpectedCudaTensor;
    if (dl.device.device_id != dev_id) return error.DeviceMismatch;
    if (dl.ndim != 1) return error.InvalidRank;
    if (!dl.isI32()) return error.InvalidDtype;
    if (!dl.isContiguous()) return error.ExpectedContiguous;
    const len = try dl.checkedDim(0);
    if (expected_len) |exp| {
        if (len != exp) return error.ShapeMismatch;
    }
    const base = try dl.checkedAddr();
    if (len > 0) {
        if (dl.data == null) return error.NullPointer;
        const bytes = try dl.checkedNbytes();
        _ = std.math.add(u64, base, bytes) catch return error.AddressOverflow;
        if (!dt.isAligned(base, 4)) return error.AlignmentRequired;
    }
    return len;
}

pub fn validatePackedI32Matrix(dev_id: i32, dl: *const host.DLTensor, expected_rows: u64, expected_cols: u64) !void {
    if (!dl.isCuda()) return error.ExpectedCudaTensor;
    if (dl.device.device_id != dev_id) return error.DeviceMismatch;
    if (dl.ndim != 2) return error.InvalidRank;
    if (!dl.isI32()) return error.InvalidDtype;
    if (!dl.isContiguous()) return error.ExpectedContiguous;
    if ((try dl.checkedDim(0)) != expected_rows or (try dl.checkedDim(1)) != expected_cols) {
        return error.ShapeMismatch;
    }
    const total = try dl.checkedNumel();
    const base = try dl.checkedAddr();
    if (total > 0) {
        if (dl.data == null) return error.NullPointer;
        const bytes = try dl.checkedNbytes();
        _ = std.math.add(u64, base, bytes) catch return error.AddressOverflow;
        if (!dt.isAligned(base, 4)) return error.AlignmentRequired;
    }
}

pub fn validateWindowSizes(dev_id: i32, dl: *const host.DLTensor, num_seq: u64) !void {
    if (!dl.isCuda()) return error.ExpectedCudaTensor;
    if (dl.device.device_id != dev_id) return error.DeviceMismatch;
    if (dl.ndim != 1 and dl.ndim != 2) return error.InvalidRank;
    if (!dl.isI32()) return error.InvalidDtype;
    if (!dl.isContiguous()) return error.ExpectedContiguous;
    const expected = try host.layout.checkedMulU64(2, num_seq);
    if ((try dl.checkedNumel()) != expected) return error.ShapeMismatch;
    if (dl.ndim == 2) {
        const d0 = try dl.checkedDim(0);
        const d1 = try dl.checkedDim(1);
        if (!((d0 == 2 and d1 == num_seq) or (d0 == num_seq and d1 == 2))) return error.ShapeMismatch;
    }
    const base = try dl.checkedAddr();
    if (expected > 0) {
        if (dl.data == null) return error.NullPointer;
        const bytes = try dl.checkedNbytes();
        _ = std.math.add(u64, base, bytes) catch return error.AddressOverflow;
        if (!dt.isAligned(base, 4)) return error.AlignmentRequired;
    }
}

/// Computes and validates the 3 TMA BF16 global byte strides `{ sh_bytes, ss_bytes, sb_bytes }`
/// for a 3D varlen (`[S, H, D]`) or 4D dense (`[B, S, H, D]`) attention tensor.
/// Active axes (`dim > 1`) must convert to 16-byte-aligned byte strides within the TMA 40-bit limit;
/// inactive singleton axes (`dim <= 1` or varlen batch) normalize to `d * 2` bytes without overflowing.
pub fn attnTmaStridesBytes(dl: *const host.DLTensor, varlen: bool) ![3]u64 {
    const expected_ndim: i32 = if (varlen) 3 else 4;
    if (dl.ndim != expected_ndim) return error.InvalidRank;
    const b: u64 = if (varlen) 1 else try dl.checkedDim(0);
    const s: u64 = if (varlen) try dl.checkedDim(0) else try dl.checkedDim(1);
    const h: u64 = if (varlen) try dl.checkedDim(1) else try dl.checkedDim(2);
    const d: u64 = if (varlen) try dl.checkedDim(2) else try dl.checkedDim(3);
    const max_stride = host.tma.max_global_stride_bytes;
    const d_bytes = std.math.mul(u64, d, 2) catch return error.InvalidStride;
    if (d_bytes == 0 or d_bytes % 16 != 0 or d_bytes > max_stride) return error.InvalidStride;

    const st_h = try dl.checkedStride(if (varlen) 1 else 2);
    const st_s = try dl.checkedStride(if (varlen) 0 else 1);
    const st_b = if (varlen) @as(u64, 0) else try dl.checkedStride(0);

    const sh_bytes: u64 = if (h > 1) blk: {
        const v = std.math.mul(u64, st_h, 2) catch return error.InvalidStride;
        if (v % 16 != 0 or v > max_stride) return error.InvalidStride;
        break :blk v;
    } else d_bytes;
    const ss_bytes: u64 = if (s > 1) blk: {
        const v = std.math.mul(u64, st_s, 2) catch return error.InvalidStride;
        if (v % 16 != 0 or v > max_stride) return error.InvalidStride;
        break :blk v;
    } else d_bytes;
    const sb_bytes: u64 = if (!varlen and b > 1) blk: {
        const v = std.math.mul(u64, st_b, 2) catch return error.InvalidStride;
        if (v % 16 != 0 or v > max_stride) return error.InvalidStride;
        break :blk v;
    } else d_bytes;

    return .{ sh_bytes, ss_bytes, sb_bytes };
}

pub fn requireTmaAligned(dl: *const host.DLTensor, varlen: bool, non_empty: bool) !void {
    if (!non_empty) return;
    if (dl.data == null) return error.NullPointer;
    const a = try dl.checkedAddr();
    if (!dt.isAligned(a, 16)) return error.AlignmentRequired;
    _ = try attnTmaStridesBytes(dl, varlen);
}

pub fn tensorStrides3(dl: *const host.DLTensor, varlen: bool) Strides3 {
    if (varlen) {
        return .{ .b = 0, .r = dl.stride(0), .h = dl.stride(1) };
    }
    return .{ .b = dl.stride(0), .r = dl.stride(1), .h = dl.stride(2) };
}

pub fn lseStrides(dl: *const host.DLTensor, varlen: bool) LseStrides {
    if (varlen) {
        return .{ .b = 0, .h = dl.stride(0) };
    }
    return .{ .b = dl.stride(0), .h = dl.stride(1) };
}

pub fn accumStrides(batch_seq: u32, accum_rows: u64, head_dim: u32, varlen: bool) Strides3 {
    return .{
        .b = if (varlen) 0 else @as(u64, batch_seq) * head_dim,
        .r = head_dim,
        .h = accum_rows * head_dim,
    };
}

pub fn encodeAttnMap(
    ctx: host.Context,
    dl: *const host.DLTensor,
    varlen: bool,
    box_cols: u32,
    box_heads: u32,
    box_rows: u32,
    swizzle_bytes: u32,
) !kernel_abi.TensorMap {
    const b: u64 = if (varlen) 1 else try dl.checkedDim(0);
    const s: u64 = if (varlen) try dl.checkedDim(0) else try dl.checkedDim(1);
    const h: u64 = if (varlen) try dl.checkedDim(1) else try dl.checkedDim(2);
    const d: u64 = if (varlen) try dl.checkedDim(2) else try dl.checkedDim(3);
    const strides_bytes = try attnTmaStridesBytes(dl, varlen);
    return ctx.encodeTmaAttn4D(
        try dl.checkedAddr(),
        b,
        s,
        h,
        d,
        strides_bytes[2] / 2,
        strides_bytes[1] / 2,
        strides_bytes[0] / 2,
        box_cols,
        box_heads,
        box_rows,
        swizzle_bytes,
    );
}

pub fn rowBlocks(rows: u32, batch: u32, blk: u32, varlen: bool, sched_meta: bool) u32 {
    if (!varlen or sched_meta) return dt.ceilDiv(rows, blk);
    return selection.varlenBlocks(rows, batch, blk);
}

pub fn launchPrepareVarlen(
    mod_idx: u16,
    comptime kind: dt.AttnKernelKind,
    table_ptr: u64,
    cu_seqlens_ptr: u64,
    cu_seqlens_other_ptr: u64,
    num_batch: u32,
    num_block: u32,
    ctx: host.Context,
) !void {
    if (num_block == 0) return;

    const cfg: dt.LaunchConfig = .{
        .grid = .{ dt.ceilDiv(num_block, 1024), 1, 1 },
        .block = .{ 1024, 1, 1 },
        .pdl = false,
    };
    try submit(ctx, mod_idx, kind, cfg, .{
        .scheduler_metadata = table_ptr,
        .cu_seqlens = cu_seqlens_ptr,
        .cu_seqlens_other = cu_seqlens_other_ptr,
        .num_batch = num_batch,
        .num_block = num_block,
    });
}

pub fn launchBwdClear(
    mod_idx: u16,
    accum_ptr: u64,
    chunks: u32,
    ctx: host.Context,
) !void {
    if (chunks == 0) return;

    try submit(ctx, mod_idx, .bwd_clear, .{
        .grid = .{ 512, 1, 1 },
        .block = .{ 256, 1, 1 },
    }, .{
        .accumulator = accum_ptr,
        .chunks = chunks,
    });
}

pub fn launchBwdPreprocess(
    mod_idx: u16,
    out_dl: *const host.DLTensor,
    dout_dl: *const host.DLTensor,
    lse_dl: *const host.DLTensor,
    lse_log2_ptr: u64,
    dpsum_ptr: u64,
    pivot_sum_ptr: u64,
    pivot_key_ptr: u64,
    dq_accum_ptr: u64,
    dq_accum_st: Strides3,
    cu_q_ptr: u64,
    seqlen_q: u32,
    num_batch: u32,
    num_head: u32,
    grid_x: u32,
    grid_z: u32,
    varlen: bool,
    dk_states_ptr: u64,
    dk_state_chunks: u32,
    pdl: bool,
    ctx: host.Context,
) !void {
    const o_st = tensorStrides3(out_dl, varlen);
    const do_st = tensorStrides3(dout_dl, varlen);
    const l_st = lseStrides(lse_dl, varlen);

    try submit(ctx, mod_idx, .bwd_preprocess, .{
        .grid = .{ grid_x, num_head, grid_z },
        .block = .{ 256, 1, 1 },
        .pdl = pdl,
    }, .{
        .o = out_dl.addr(),
        .do = dout_dl.addr(),
        .lse = lse_dl.addr(),
        .lse_log2 = lse_log2_ptr,
        .dpsum = dpsum_ptr,
        .pivot_sum = pivot_sum_ptr,
        .pivot_key = pivot_key_ptr,
        .dq_accum = dq_accum_ptr,
        .cu_seqlens_q = cu_q_ptr,
        .seqlen_q = seqlen_q,
        .o_batch_stride = o_st.b,
        .o_row_stride = o_st.r,
        .o_head_stride = o_st.h,
        .do_batch_stride = do_st.b,
        .do_row_stride = do_st.r,
        .do_head_stride = do_st.h,
        .lse_batch_stride = l_st.b,
        .lse_head_stride = l_st.h,
        .dq_accum_batch_stride = dq_accum_st.b,
        .dq_accum_row_stride = dq_accum_st.r,
        .dq_accum_head_stride = dq_accum_st.h,
        .num_batch = num_batch,
        .dk_states = dk_states_ptr,
        .dk_state_chunks = dk_state_chunks,
    });
}

pub fn launchBwdPostprocess(
    mod_idx: u16,
    dq_accum_ptr: u64,
    dq_ptr: u64,
    pivot_sum_ptr: u64,
    pivot_key_ptr: u64,
    q_ptr: u64,
    k_ptr: u64,
    dk_accum_ptr: u64,
    dk_states_ptr: u64,
    cu_q_ptr: u64,
    seqlen_q: u32,
    qhead_per_kvhead: u32,
    softmax_scale: f32,
    dqa_st: Strides3,
    dq_st: Strides3,
    q_st: Strides3,
    k_st: Strides3,
    dka_st: Strides3,
    l_st: LseStrides,
    num_batch: u32,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    pdl: bool,
    ctx: host.Context,
) !void {
    try submit(ctx, mod_idx, .bwd_postprocess, .{
        .grid = .{ grid_x, grid_y, grid_z },
        .block = .{ 256, 1, 1 },
        .pdl = pdl,
    }, .{
        .dq_accum = dq_accum_ptr,
        .dq = dq_ptr,
        .pivot_sum = pivot_sum_ptr,
        .pivot_key = pivot_key_ptr,
        .q = q_ptr,
        .k = k_ptr,
        .dk_accum = dk_accum_ptr,
        .dk_states = dk_states_ptr,
        .cu_seqlens_q = cu_q_ptr,
        .seqlen_q = seqlen_q,
        .qhead_per_kvhead = qhead_per_kvhead,
        .softmax_scale = softmax_scale,
        .dq_accum_batch_stride = dqa_st.b,
        .dq_accum_row_stride = dqa_st.r,
        .dq_accum_head_stride = dqa_st.h,
        .dq_batch_stride = dq_st.b,
        .dq_row_stride = dq_st.r,
        .dq_head_stride = dq_st.h,
        .q_batch_stride = q_st.b,
        .q_row_stride = q_st.r,
        .q_head_stride = q_st.h,
        .k_batch_stride = k_st.b,
        .k_row_stride = k_st.r,
        .k_head_stride = k_st.h,
        .dk_accum_batch_stride = dka_st.b,
        .dk_accum_row_stride = dka_st.r,
        .dk_accum_head_stride = dka_st.h,
        .lse_batch_stride = l_st.b,
        .lse_head_stride = l_st.h,
        .num_batch = num_batch,
    });
}

pub fn launchBwdFixDk(
    mod_idx: u16,
    dk_accum_ptr: u64,
    dk_states_ptr: u64,
    dk_dl: *const host.DLTensor,
    num_head_kv: u32,
    accum_rows: u32,
    batch_rows: u32,
    head_dim: u32,
    varlen: bool,
    pdl: bool,
    ctx: host.Context,
) !void {
    const rows: u32 = num_head_kv * accum_rows;
    const chunks = @as(u64, rows) * (head_dim / 8);
    const dev = ctx.device();
    const max_blocks: u64 = @max(@as(u64, 1), @as(u64, dev.sm_count) * 2);
    const blocks: u32 = @intCast(@min(dt.ceilDiv(chunks, 256), max_blocks));
    if (blocks == 0) return;

    const dk_st = tensorStrides3(dk_dl, varlen);

    try submit(ctx, mod_idx, .bwd_fix_dk, .{
        .grid = .{ blocks, 1, 1 },
        .block = .{ 256, 1, 1 },
        .pdl = pdl,
    }, .{
        .dk_accum = dk_accum_ptr,
        .dk_states = dk_states_ptr,
        .dk = dk_dl.addr(),
        .rows = rows,
        .accumulator_rows = accum_rows,
        .batch_rows = batch_rows,
        .dk_batch_stride = dk_st.b,
        .dk_row_stride = dk_st.r,
        .dk_head_stride = dk_st.h,
    });
}

pub fn launchInterSeqBlockTable(
    table_mod_idx: u16,
    cu_q_ptr: u64,
    cu_k_ptr: u64,
    cu_vis_k_ptr: u64,
    vis_bits_ptr: u64,
    ws_ptr: u64,
    capacity: u32,
    num_seq: u32,
    split_counters_ptr: u64,
    split_counter_count: u32,
    seq_records_ptr: u64,
    win_sizes_ptr: u64,
    wl: i32,
    wr: i32,
    packing: u32,
    ctx: host.Context,
) !void {
    const record_ctas: u32 = if (seq_records_ptr != 0) dt.ceilDiv(num_seq, 256) else 0;

    try submit(ctx, table_mod_idx, .inter_seq_block_table, .{
        .grid = .{ 1 + record_ctas, 1, 1 },
        .block = .{ 256, 1, 1 },
        .pdl = false,
    }, .{
        .cu_seqlens_q = cu_q_ptr,
        .cu_seqlens_k = cu_k_ptr,
        .cu_visible_k = cu_vis_k_ptr,
        .visibility_bits = vis_bits_ptr,
        .workspace = ws_ptr,
        .capacity = capacity,
        .count = num_seq,
        .split_counters = split_counters_ptr,
        .split_counter_count = split_counter_count,
        .sequence_records = seq_records_ptr,
        .window_sizes = win_sizes_ptr,
        .window_size_left = wl,
        .window_size_right = wr,
        .packing = packing,
    });
}

pub fn attnFlops(b: u64, sq: u64, sk: u64, hq: u64, d: u64, wl: i64, wr: i64, comptime mult: u64) !u64 {
    const cm = host.layout.checkedMulU64;
    const raw = try cm(try cm(try cm(try cm(try cm(mult, b), hq), sq), sk), d);
    return if (wl < 0 and wr == 0) raw / 2 else raw;
}

pub fn varlenAttnFlops(tq: u64, tk: u64, b: u64, hq: u64, d: u64, wl: i64, wr: i64, comptime mult: u64) !u64 {
    const cm = host.layout.checkedMulU64;
    const denom = @max(b, 1);
    const raw = try cm(try cm(try cm(try cm(mult, hq), tq), tk / denom), d);
    return if (wl < 0 and wr == 0) raw / 2 else raw;
}

pub fn fwdSlot(idx: u16) dt.AttnFwdSlot {
    return @fromBackingInt(dt.attn_modules[idx].slots[@backingInt(dt.AttnKernelKind.fwd)].?);
}

fn matching(comptime Role: dt.AttnKernelKind, comptime Args: type) []const type {
    comptime {
        @setEvalBranchQuota(4000000);
        var list: [configs.attn.modules.len]type = undefined;
        var count: usize = 0;
        for (configs.attn.modules) |mod| {
            next: for (mod.kernels) |k| {
                if (k.Key.kind != Role) continue;
                for (list[0..count]) |c| if (c == k.KernelAbi) continue :next;
                for (@typeInfo(k.KernelAbi).@"struct".field_names) |name| {
                    if (Role == .fwd and configs.profiling and std.mem.eql(u8, name, "profiling_buf")) continue;
                    if (!@hasField(Args, name)) continue :next;
                }
                list[count] = k.KernelAbi;
                count += 1;
            }
        }
        if (count == 0) @compileError("no matching attention kernel ABI for " ++ @tagName(Role));
        const result = list[0..count].*;
        return &result;
    }
}
pub fn submit(ctx: host.Context, idx: u16, comptime role: dt.AttnKernelKind, cfg: dt.LaunchConfig, values: anytype) !void {
    const id = dt.attn_modules[idx].slots[@backingInt(role)] orelse return error.MissingKernel;
    inline for (comptime matching(role, @TypeOf(values))) |C| {
        if (std.enums.fromInt(dt.Slots(C), id)) |slot| {
            var args: kernel_abi.HostArgs(C) = undefined;
            inline for (@typeInfo(C).@"struct".field_names) |name| {
                if (comptime role == .fwd and configs.profiling and std.mem.eql(u8, name, "profiling_buf")) {
                    @field(args, name) = if (@hasField(@TypeOf(values), "profiling_buf")) values.profiling_buf else ctx.profilingBuf();
                } else {
                    @field(args, name) = @field(values, name);
                }
            }
            return ctx.launch(slot, cfg, args);
        }
    }
    return error.InvalidKernel;
}
pub const attn_fwd = @import("fwd.zig").attn_fwd;
pub const attn_bwd = @import("bwd.zig").attn_bwd;
pub const prepare_inter_seq_meta = @import("inter_seq.zig").prepare_inter_seq_meta;
pub const inter_seq_attn_fwd = @import("inter_seq.zig").inter_seq_attn_fwd;
pub const inter_seq_attn_bwd = @import("inter_seq.zig").inter_seq_attn_bwd;

test {
    _ = @import("fwd.zig");
    _ = @import("bwd.zig");
    _ = @import("inter_seq.zig");
    _ = @import("selection.zig");
}

const test_arches = host.test_arches;
const test_sm_counts = host.test_sm_counts;
const DeviceInfo = host.DeviceInfo;
const HostEval = host.HostLayoutEvaluator;

test "multi-arch workspace exact <= bound for all attention ops" {
    const FwdOp = @This().attn_fwd;
    const BwdOp = @This().attn_bwd;
    const IsFwdOp = @This().inter_seq_attn_fwd;
    const IsBwdOp = @This().inter_seq_attn_bwd;
    const seqs = [_]u64{ 16, 128, 1024, 4096 };
    const hds = [_]u64{ 64, 128 };

    for (test_arches) |arch| {
        for (test_sm_counts) |sms| {
            const dev = DeviceInfo.synthetic(arch, sms);
            const eval: HostEval = .{ .device = dev };
            for (seqs) |sq| for (hds) |hd| {
                // Dense fwd & bwd (incl. split-KV decode sq=16, sk=4096)
                for ([_]u64{ sq, 4096 }) |sk| {
                    const f_l = try host.resolveHostOutputLayouts(FwdOp, dev, .{
                        .q = HostEval.TensorDescriptor.init(&.{ 2, sq, 16, hd }, .bf16),
                        .k = HostEval.TensorDescriptor.init(&.{ 2, sk, 4, hd }, .bf16),
                        .v = HostEval.TensorDescriptor.init(&.{ 2, sk, 4, hd }, .bf16),
                        .max_seqlen_q = sq,
                        .max_seqlen_k = sk,
                        .softmax_scale = 0.1,
                        .window_left = -1,
                        .window_right = -1,
                    });
                    const f_exact = if (f_l.workspace) |w| try w.nbytes() else 0;
                    const f_bound = FwdOp.Workspace.boundBytes(&eval, .{
                        .varlen = false,
                        .b = 2,
                        .sq = sq,
                        .sk = sk,
                        .hq = 16,
                        .hkv = 4,
                        .d = hd,
                        .max_sq = sq,
                        .max_sk = sk,
                        .wl = -1,
                        .wr = -1,
                    });
                    try std.testing.expect(f_exact <= f_bound);

                    const b_l = try host.resolveHostOutputLayouts(BwdOp, dev, .{
                        .q = HostEval.TensorDescriptor.init(&.{ 2, sq, 16, hd }, .bf16),
                        .k = HostEval.TensorDescriptor.init(&.{ 2, sk, 4, hd }, .bf16),
                        .v = HostEval.TensorDescriptor.init(&.{ 2, sk, 4, hd }, .bf16),
                        .out = HostEval.TensorDescriptor.init(&.{ 2, sq, 16, hd }, .bf16),
                        .dout = HostEval.TensorDescriptor.init(&.{ 2, sq, 16, hd }, .bf16),
                        .lse = HostEval.TensorDescriptor.init(&.{ 2, 16, sq }, .f32),
                        .max_seqlen_q = sq,
                        .max_seqlen_k = sk,
                        .softmax_scale = 0.1,
                        .window_left = -1,
                        .window_right = 0,
                    });
                    const b_exact = try b_l.workspace.nbytes();
                    const b_bound = BwdOp.Workspace.boundBytes(&eval, .{
                        .varlen = false,
                        .b = 2,
                        .sq = sq,
                        .sk = sk,
                        .hq = 16,
                        .hkv = 4,
                        .d = hd,
                        .max_sq = sq,
                        .max_sk = sk,
                        .wl = -1,
                        .wr = 0,
                    });
                    try std.testing.expect(b_exact <= b_bound);
                }

                // Varlen fwd & bwd
                const vf_l = try host.resolveHostOutputLayouts(FwdOp, dev, .{
                    .q = HostEval.TensorDescriptor.init(&.{ sq, 8, hd }, .bf16),
                    .k = HostEval.TensorDescriptor.init(&.{ sq, 4, hd }, .bf16),
                    .v = HostEval.TensorDescriptor.init(&.{ sq, 4, hd }, .bf16),
                    .cu_seqlens_q = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .cu_seqlens_k = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .max_seqlen_q = sq,
                    .max_seqlen_k = sq,
                    .softmax_scale = 0.1,
                    .window_left = -1,
                    .window_right = -1,
                });
                const vf_exact = if (vf_l.workspace) |w| try w.nbytes() else 0;
                const vf_bound = FwdOp.Workspace.boundBytes(&eval, .{
                    .varlen = true,
                    .b = 4,
                    .sq = sq,
                    .sk = sq,
                    .hq = 8,
                    .hkv = 4,
                    .d = hd,
                    .max_sq = sq,
                    .max_sk = sq,
                    .wl = -1,
                    .wr = -1,
                });
                try std.testing.expect(vf_exact <= vf_bound);

                // Inter-seq fwd & bwd
                const isf_l = try host.resolveHostOutputLayouts(IsFwdOp, dev, .{
                    .q = HostEval.TensorDescriptor.init(&.{ sq, 8, hd }, .bf16),
                    .k = HostEval.TensorDescriptor.init(&.{ sq, 2, hd }, .bf16),
                    .v = HostEval.TensorDescriptor.init(&.{ sq, 2, hd }, .bf16),
                    .cu_seqlens_q = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .cu_seqlens_k = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .visibility_bits = HostEval.TensorDescriptor.init(&.{ 4, 1 }, .i32),
                    .cu_visible_k = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .softmax_scale = 0.1,
                    .window_left = -1,
                    .window_right = -1,
                });
                const isf_exact = try isf_l.workspace.nbytes();
                const isf_bound = IsFwdOp.Workspace.boundBytes(&eval, .{
                    .num_seq = 4,
                    .tq = sq,
                    .tk = sq,
                    .hq = 8,
                    .hkv = 2,
                    .d = hd,
                });
                try std.testing.expect(isf_exact <= isf_bound);

                const isb_l = try host.resolveHostOutputLayouts(IsBwdOp, dev, .{
                    .q = HostEval.TensorDescriptor.init(&.{ sq, 8, hd }, .bf16),
                    .k = HostEval.TensorDescriptor.init(&.{ sq, 2, hd }, .bf16),
                    .v = HostEval.TensorDescriptor.init(&.{ sq, 2, hd }, .bf16),
                    .out = HostEval.TensorDescriptor.init(&.{ sq, 8, hd }, .bf16),
                    .dout = HostEval.TensorDescriptor.init(&.{ sq, 8, hd }, .bf16),
                    .lse = HostEval.TensorDescriptor.init(&.{ 8, sq }, .f32),
                    .cu_seqlens_q = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .cu_seqlens_k = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .visibility_bits_t = HostEval.TensorDescriptor.init(&.{ 4, 1 }, .i32),
                    .cu_visible_q = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .softmax_scale = 0.1,
                    .window_left = -1,
                    .window_right = -1,
                });
                const isb_exact = try isb_l.workspace.nbytes();
                const isb_bound = IsBwdOp.Workspace.boundBytes(&eval, .{
                    .num_seq = 4,
                    .tq = sq,
                    .tk = sq,
                    .hq = 8,
                    .hkv = 2,
                    .d = hd,
                });
                try std.testing.expect(isb_exact <= isb_bound);
            };
        }
    }
}

test "FlashAttention L2 swizzle: sizing contracts, underflow floor, and section bijection" {
    const Rule = configs.L2SwizzleRule;
    const alloc = std.testing.allocator;

    // 1. Dynamic L2 sentinel contracts: 0 falls back to default, explicit & unlimited preserved, positive scales monotonically.
    try std.testing.expectEqual(Rule.default_l2_bytes, Rule.effectiveL2Bytes(Rule.device_l2, 0));
    try std.testing.expectEqual(@as(u32, 32 << 20), Rule.effectiveL2Bytes(32 << 20, 96 << 20));
    try std.testing.expectEqual(Rule.unlimited, Rule.effectiveL2Bytes(Rule.unlimited, 96 << 20));
    const eff_40 = Rule.effectiveL2Bytes(Rule.device_l2, 40 << 20);
    const eff_96 = Rule.effectiveL2Bytes(Rule.device_l2, 96 << 20);
    try std.testing.expect(eff_40 > 0 and eff_40 < (40 << 20));
    try std.testing.expect(eff_96 > eff_40 and eff_96 < (96 << 20));

    // 2. swizzleFactor underflow floor (1 when one head exceeds budget) and monotonic growth with L2 budget.
    const kv_row_bytes: u32 = 4 * 128;
    try std.testing.expectEqual(@as(u32, 1), Rule.swizzleFactor(1 << 20, kv_row_bytes, 4096));
    try std.testing.expect(Rule.swizzleFactor(eff_96, kv_row_bytes, 4096) >= Rule.swizzleFactor(eff_40, kv_row_bytes, 4096));

    // 3. Section bijection across prime and non-divisible remainder grids.
    const section_cases = [_]struct { num_block: u32, num_hb: u32, l2_minor: u32 }{
        .{ .num_block = 1, .num_hb = 1, .l2_minor = 1 },
        .{ .num_block = 16, .num_hb = 16, .l2_minor = 16 },
        .{ .num_block = 32, .num_hb = 16, .l2_minor = 8 },
        .{ .num_block = 17, .num_hb = 13, .l2_minor = 4 },
        .{ .num_block = 9, .num_hb = 23, .l2_minor = 8 },
        .{ .num_block = 64, .num_hb = 12, .l2_minor = 12 },
        .{ .num_block = 5, .num_hb = 37, .l2_minor = 16 },
    };
    for (section_cases) |sc| {
        const total = sc.num_block * sc.num_hb;
        const seen = try alloc.alloc(bool, total);
        defer alloc.free(seen);
        @memset(seen, false);
        for (0..total) |ti| {
            const coord = Rule.sectionOf(@intCast(ti), sc.num_block, sc.num_hb, sc.l2_minor);
            try std.testing.expect(coord.block < sc.num_block);
            try std.testing.expect(coord.bidhb < sc.num_hb);
            const flat = coord.block * sc.num_hb + coord.bidhb;
            try std.testing.expect(!seen[flat]);
            seen[flat] = true;
            const sec_idx = @as(u32, @intCast(ti)) / (sc.l2_minor * sc.num_block);
            try std.testing.expectEqual(sec_idx, coord.bidhb / sc.l2_minor);
        }
        for (seen) |was_seen| try std.testing.expect(was_seen);
    }
}
