const std = @import("std");
const host = @import("host");
const types = host.device_table;
const bind = host.layout;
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

pub fn tensorStrides3(dl: *const bind.DLTensor, varlen: bool) Strides3 {
    if (varlen) {
        return .{ .b = 0, .r = dl.stride(0), .h = dl.stride(1) };
    }
    return .{ .b = dl.stride(0), .r = dl.stride(1), .h = dl.stride(2) };
}

pub fn lseStrides(dl: *const bind.DLTensor, varlen: bool) LseStrides {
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
    dl: *const bind.DLTensor,
    varlen: bool,
    box_cols: u32,
    box_heads: u32,
    box_rows: u32,
    swizzle_bytes: u32,
) !kernel_abi.TensorMap {
    const b: u64 = if (varlen) 1 else dl.dim(0);
    const s: u64 = if (varlen) dl.dim(0) else dl.dim(1);
    const h: u64 = if (varlen) dl.dim(1) else dl.dim(2);
    const d: u64 = if (varlen) dl.dim(2) else dl.dim(3);
    const st = tensorStrides3(dl, varlen);
    const sb: u64 = if (varlen) s * st.r else st.b;
    return ctx.encodeTmaAttn4D(
        dl.addr(),
        b,
        s,
        h,
        d,
        sb,
        st.r,
        st.h,
        box_cols,
        box_heads,
        box_rows,
        swizzle_bytes,
    );
}

pub fn rowBlocks(rows: u32, batch: u32, blk: u32, varlen: bool, sched_meta: bool) u32 {
    if (!varlen or sched_meta) return types.ceilDiv(rows, blk);
    return selection.varlenBlocks(rows, batch, blk);
}

pub fn launchPrepareVarlen(
    mod_idx: u16,
    comptime kind: types.AttnKernelKind,
    table_ptr: u64,
    cu_seqlens_ptr: u64,
    cu_seqlens_other_ptr: u64,
    num_batch: u32,
    num_block: u32,
    ctx: host.Context,
) !void {
    if (num_block == 0) return;

    const p_table = table_ptr;
    const p_cu = cu_seqlens_ptr;
    const p_other = cu_seqlens_other_ptr;
    const p_nb = num_batch;
    const p_nblk = num_block;
    const cfg: types.LaunchConfig = .{
        .grid = .{ types.ceilDiv(num_block, 1024), 1, 1 },
        .block = .{ 1024, 1, 1 },
        .pdl = false,
    };
    try submit(ctx, mod_idx, kind, cfg, .{
        .scheduler_metadata = p_table,
        .cu_seqlens = p_cu,
        .cu_seqlens_other = p_other,
        .num_batch = p_nb,
        .num_block = p_nblk,
    });
}

pub fn launchBwdClear(
    mod_idx: u16,
    accum_ptr: u64,
    chunks: u32,
    ctx: host.Context,
) !void {
    if (chunks == 0) return;

    const p_acc = accum_ptr;
    const p_chunks = chunks;
    try submit(ctx, mod_idx, .bwd_clear, .{
        .grid = .{ 512, 1, 1 },
        .block = .{ 256, 1, 1 },
    }, .{
        .accumulator = p_acc,
        .chunks = p_chunks,
    });
}

pub fn launchBwdPreprocess(
    mod_idx: u16,
    out_dl: *const bind.DLTensor,
    dout_dl: *const bind.DLTensor,
    lse_dl: *const bind.DLTensor,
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
    const p_o = out_dl.addr();
    const p_do = dout_dl.addr();
    const p_lse = lse_dl.addr();
    const p_lse2 = lse_log2_ptr;
    const p_dpsum = dpsum_ptr;
    const p_psum = pivot_sum_ptr;
    const p_pkey = pivot_key_ptr;
    const p_dqa = dq_accum_ptr;
    const p_cu_q = cu_q_ptr;
    const p_sq = seqlen_q;
    const o_st = tensorStrides3(out_dl, varlen);
    const do_st = tensorStrides3(dout_dl, varlen);
    const l_st = lseStrides(lse_dl, varlen);
    const o_b = o_st.b;
    const o_r = o_st.r;
    const o_h = o_st.h;
    const do_b = do_st.b;
    const do_r = do_st.r;
    const do_h = do_st.h;
    const l_b = l_st.b;
    const l_h = l_st.h;
    const dqa_b = dq_accum_st.b;
    const dqa_r = dq_accum_st.r;
    const dqa_h = dq_accum_st.h;
    const p_nb = num_batch;
    const p_dks = dk_states_ptr;
    const p_dksc = dk_state_chunks;

    try submit(ctx, mod_idx, .bwd_preprocess, .{
        .grid = .{ grid_x, num_head, grid_z },
        .block = .{ 256, 1, 1 },
        .pdl = pdl,
    }, .{
        .o = p_o,
        .do = p_do,
        .lse = p_lse,
        .lse_log2 = p_lse2,
        .dpsum = p_dpsum,
        .pivot_sum = p_psum,
        .pivot_key = p_pkey,
        .dq_accum = p_dqa,
        .cu_seqlens_q = p_cu_q,
        .seqlen_q = p_sq,
        .o_batch_stride = o_b,
        .o_row_stride = o_r,
        .o_head_stride = o_h,
        .do_batch_stride = do_b,
        .do_row_stride = do_r,
        .do_head_stride = do_h,
        .lse_batch_stride = l_b,
        .lse_head_stride = l_h,
        .dq_accum_batch_stride = dqa_b,
        .dq_accum_row_stride = dqa_r,
        .dq_accum_head_stride = dqa_h,
        .num_batch = p_nb,
        .dk_states = p_dks,
        .dk_state_chunks = p_dksc,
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
    const p_dqa = dq_accum_ptr;
    const p_dq = dq_ptr;
    const p_psum = pivot_sum_ptr;
    const p_pkey = pivot_key_ptr;
    const p_q = q_ptr;
    const p_k = k_ptr;
    const p_dka = dk_accum_ptr;
    const p_dks = dk_states_ptr;
    const p_cu_q = cu_q_ptr;
    const p_sq = seqlen_q;
    const p_qpk = qhead_per_kvhead;
    const p_scale = softmax_scale;
    const dqa_b = dqa_st.b;
    const dqa_r = dqa_st.r;
    const dqa_h = dqa_st.h;
    const dq_b = dq_st.b;
    const dq_r = dq_st.r;
    const dq_h = dq_st.h;
    const q_b = q_st.b;
    const q_r = q_st.r;
    const q_h = q_st.h;
    const k_b = k_st.b;
    const k_r = k_st.r;
    const k_h = k_st.h;
    const dka_b = dka_st.b;
    const dka_r = dka_st.r;
    const dka_h = dka_st.h;
    const l_b = l_st.b;
    const l_h = l_st.h;
    const p_nb = num_batch;

    try submit(ctx, mod_idx, .bwd_postprocess, .{
        .grid = .{ grid_x, grid_y, grid_z },
        .block = .{ 256, 1, 1 },
        .pdl = pdl,
    }, .{
        .dq_accum = p_dqa,
        .dq = p_dq,
        .pivot_sum = p_psum,
        .pivot_key = p_pkey,
        .q = p_q,
        .k = p_k,
        .dk_accum = p_dka,
        .dk_states = p_dks,
        .cu_seqlens_q = p_cu_q,
        .seqlen_q = p_sq,
        .qhead_per_kvhead = p_qpk,
        .softmax_scale = p_scale,
        .dq_accum_batch_stride = dqa_b,
        .dq_accum_row_stride = dqa_r,
        .dq_accum_head_stride = dqa_h,
        .dq_batch_stride = dq_b,
        .dq_row_stride = dq_r,
        .dq_head_stride = dq_h,
        .q_batch_stride = q_b,
        .q_row_stride = q_r,
        .q_head_stride = q_h,
        .k_batch_stride = k_b,
        .k_row_stride = k_r,
        .k_head_stride = k_h,
        .dk_accum_batch_stride = dka_b,
        .dk_accum_row_stride = dka_r,
        .dk_accum_head_stride = dka_h,
        .lse_batch_stride = l_b,
        .lse_head_stride = l_h,
        .num_batch = p_nb,
    });
}

pub fn launchBwdFixDk(
    mod_idx: u16,
    dk_accum_ptr: u64,
    dk_states_ptr: u64,
    dk_dl: *const bind.DLTensor,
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
    const blocks: u32 = @intCast(@min(types.ceilDiv(chunks, 256), max_blocks));
    if (blocks == 0) return;

    const dk_st = tensorStrides3(dk_dl, varlen);
    const p_dka = dk_accum_ptr;
    const p_dks = dk_states_ptr;
    const p_dk = dk_dl.addr();
    const p_rows = rows;
    const p_ar = accum_rows;
    const p_br = batch_rows;
    const dk_b = dk_st.b;
    const dk_r = dk_st.r;
    const dk_h = dk_st.h;

    try submit(ctx, mod_idx, .bwd_fix_dk, .{
        .grid = .{ blocks, 1, 1 },
        .block = .{ 256, 1, 1 },
        .pdl = pdl,
    }, .{
        .dk_accum = p_dka,
        .dk_states = p_dks,
        .dk = p_dk,
        .rows = p_rows,
        .accumulator_rows = p_ar,
        .batch_rows = p_br,
        .dk_batch_stride = dk_b,
        .dk_row_stride = dk_r,
        .dk_head_stride = dk_h,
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
    const record_ctas: u32 = if (seq_records_ptr != 0) types.ceilDiv(num_seq, 256) else 0;
    const p_cu_q = cu_q_ptr;
    const p_cu_k = cu_k_ptr;
    const p_cvk = cu_vis_k_ptr;
    const p_vis = vis_bits_ptr;
    const p_ws = ws_ptr;
    const p_cap = capacity;
    const p_ns = num_seq;
    const p_sc = split_counters_ptr;
    const p_scc = split_counter_count;
    const p_sr = seq_records_ptr;
    const p_win = win_sizes_ptr;
    const p_wl = wl;
    const p_wr = wr;
    const p_pack = packing;

    try submit(ctx, table_mod_idx, .inter_seq_block_table, .{
        .grid = .{ 1 + record_ctas, 1, 1 },
        .block = .{ 256, 1, 1 },
        .pdl = false,
    }, .{
        .cu_seqlens_q = p_cu_q,
        .cu_seqlens_k = p_cu_k,
        .cu_visible_k = p_cvk,
        .visibility_bits = p_vis,
        .workspace = p_ws,
        .capacity = p_cap,
        .count = p_ns,
        .split_counters = p_sc,
        .split_counter_count = p_scc,
        .sequence_records = p_sr,
        .window_sizes = p_win,
        .window_size_left = p_wl,
        .window_size_right = p_wr,
        .packing = p_pack,
    });
}

pub fn attnFlops(b: u64, sq: u64, sk: u64, hq: u64, d: u64, wl: i64, wr: i64, comptime mult: u64) u64 {
    const raw = mult * b * hq * sq * sk * d;
    return if (wl < 0 and wr == 0) raw / 2 else raw;
}

pub fn varlenAttnFlops(tq: u64, tk: u64, b: u64, hq: u64, d: u64, wl: i64, wr: i64, comptime mult: u64) u64 {
    const denom = @max(b, 1);
    const raw = mult * hq * tq * (tk / denom) * d;
    return if (wl < 0 and wr == 0) raw / 2 else raw;
}

pub fn fwdSlot(idx: u16) types.AttnFwdSlot {
    return @fromBackingInt(types.attn_modules[idx].slots[@backingInt(types.AttnKernelKind.fwd)].?);
}

fn matching(comptime Role: types.AttnKernelKind, comptime Args: type) []const type {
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
        if (count == 0) @compileError("no matching attention contract for " ++ @tagName(Role));
        const result = list[0..count].*;
        return &result;
    }
}
pub fn submit(ctx: host.Context, idx: u16, comptime role: types.AttnKernelKind, cfg: types.LaunchConfig, values: anytype) !void {
    const id = types.attn_modules[idx].slots[@backingInt(role)] orelse return error.MissingKernel;
    inline for (comptime matching(role, @TypeOf(values))) |C| {
        if (std.enums.fromInt(types.Slots(C), id)) |slot| {
            var args: kernel_abi.HostArgs(C) = undefined;
            inline for (@typeInfo(C).@"struct".field_names) |name| {
                if (comptime role == .fwd and configs.profiling and std.mem.eql(u8, name, "profiling_buf")) {
                    @field(args, name) = if (@hasField(@TypeOf(values), "profiling_buf")) values.profiling_buf else 0;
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

const test_arches = host.test_arches;
const test_sm_counts = host.test_sm_counts;
const DeviceInfo = host.DeviceInfo;
const HostEval = bind.HostLayoutEvaluator;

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

test "FlashAttention L2 swizzle: dynamic l2_bytes, swizzleFactor, section bijection, and multi-arch policy coverage" {
    const Rule = configs.L2SwizzleRule;
    const Mask = configs.Mask;
    const alloc = std.testing.allocator;

    // 1. Dynamic device L2 sizing (3/4 of device L2, 16 MiB fallback, explicit & unlimited preserved)
    try std.testing.expectEqual(Rule.default_l2_bytes, Rule.effectiveL2Bytes(Rule.device_l2, 0));
    try std.testing.expectEqual(@as(u32, 30 << 20), Rule.effectiveL2Bytes(Rule.device_l2, 40 << 20)); // A100 40 MiB
    try std.testing.expectEqual(@as(u32, 37_500_000), Rule.effectiveL2Bytes(Rule.device_l2, 50_000_000)); // H100 50 MB
    try std.testing.expectEqual(@as(u32, 72 << 20), Rule.effectiveL2Bytes(Rule.device_l2, 96 << 20)); // Ada 96 MiB
    try std.testing.expectEqual(@as(u32, 96 << 20), Rule.effectiveL2Bytes(Rule.device_l2, 128 << 20)); // Blackwell 128 MiB
    try std.testing.expectEqual(@as(u32, 32 << 20), Rule.effectiveL2Bytes(32 << 20, 96 << 20));
    try std.testing.expectEqual(Rule.unlimited, Rule.effectiveL2Bytes(Rule.unlimited, 96 << 20));

    // 2. swizzleFactor scaling across GPU L2 sizes, head dims, and GQA pack scaling
    // hd=128 fwd: row_bytes=512, seq=4096 -> 2 MiB per KV head
    const kv_row_bytes: u32 = 4 * 128;
    try std.testing.expectEqual(@as(u32, 8), Rule.swizzleFactor(Rule.effectiveL2Bytes(Rule.device_l2, 0), kv_row_bytes, 4096));
    try std.testing.expectEqual(@as(u32, 8), Rule.swizzleFactor(Rule.effectiveL2Bytes(Rule.device_l2, 40 << 20), kv_row_bytes, 4096));
    try std.testing.expectEqual(@as(u32, 32), Rule.swizzleFactor(Rule.effectiveL2Bytes(Rule.device_l2, 96 << 20), kv_row_bytes, 4096));
    try std.testing.expectEqual(@as(u32, 32), Rule.swizzleFactor(Rule.effectiveL2Bytes(Rule.device_l2, 128 << 20), kv_row_bytes, 4096));
    // Underflow when 1 head exceeds L2 budget -> returns 1
    try std.testing.expectEqual(@as(u32, 1), Rule.swizzleFactor(1 << 20, kv_row_bytes, 4096));
    // GQA bwd (qpk=4): row_bytes = 8 * 128 * 4 = 4096, seq=4096 -> 16 MiB per KV head
    const gqa_bwd_row_bytes: u32 = 8 * 128 * 4;
    try std.testing.expectEqual(@as(u32, 1), Rule.swizzleFactor(Rule.effectiveL2Bytes(Rule.device_l2, 0), gqa_bwd_row_bytes, 4096));
    try std.testing.expectEqual(@as(u32, 4), Rule.swizzleFactor(Rule.effectiveL2Bytes(Rule.device_l2, 96 << 20), gqa_bwd_row_bytes, 4096));

    // 3. Section bijection across dense, causal, local, varlen, GQA (including non-divisible remainder sections)
    const section_cases = [_]struct { num_block: u32, num_hb: u32, l2_minor: u32 }{
        .{ .num_block = 1, .num_hb = 1, .l2_minor = 1 },
        .{ .num_block = 16, .num_hb = 16, .l2_minor = 16 },
        .{ .num_block = 32, .num_hb = 16, .l2_minor = 8 },
        .{ .num_block = 17, .num_hb = 13, .l2_minor = 4 }, // prime blocks & heads, remainder section of 1
        .{ .num_block = 9, .num_hb = 23, .l2_minor = 8 }, // remainder section of 7
        .{ .num_block = 64, .num_hb = 12, .l2_minor = 12 }, // clamped to num_hb
        .{ .num_block = 5, .num_hb = 37, .l2_minor = 16 }, // 2 full sections + remainder of 5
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
            // Verify L2 section locality: tile falls inside its expected head section
            const sec_idx = @as(u32, @intCast(ti)) / (sc.l2_minor * sc.num_block);
            try std.testing.expectEqual(sec_idx, coord.bidhb / sc.l2_minor);
        }
        for (seen) |was_seen| try std.testing.expect(was_seen);
    }

    // 4. Multi-arch policy audit: every arch (sm80, sm90, sm100, sm120) fwd & bwd covers all 5 masks
    // and obeys `!rule.varlen or rule.block_order == null`.
    const attn_sources = [_]configs.Source{
        .flash_fwd_sm80,  .flash_bwd_sm80,
        .flash_fwd_sm90,  .flash_bwd_sm90,
        .flash_fwd_sm100, .flash_bwd_sm100,
        .flash_fwd_sm120, .flash_bwd_sm120,
    };
    inline for (attn_sources) |src| {
        inline for (comptime src.headDims()) |hd| {
            const variants = comptime configs.variants(src, hd);
            inline for (variants) |v| {
                // Every rule with varlen=true must have block_order == null.
                for (v.tiling.l2_swizzle) |rule| {
                    try std.testing.expect(!rule.varlen or rule.block_order == null);
                }
                // Check non-split_kv, non-batch_major-varlen, non-inter_seq-fwd variants have full mask coverage
                const skip = v.specialization.split_kv or
                    (v.specialization.inter_sequence and (src == .flash_fwd_sm80)) or
                    (v.tiling.batch_major and v.specialization.inputs == .varlen);
                if (!skip) {
                    try std.testing.expect(v.tiling.l2_swizzle.len > 0);
                    inline for (std.enums.values(Mask)) |m| {
                        var covered = false;
                        for (v.tiling.l2_swizzle) |rule| {
                            if (rule.masks.contains(m)) {
                                if (v.specialization.inputs != .varlen or rule.varlen) {
                                    covered = true;
                                }
                            }
                        }
                        try std.testing.expect(covered);
                    }
                }
            }
        }
    }
}
