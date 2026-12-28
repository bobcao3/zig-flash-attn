//! FlashAttention CUDA kernel launchers (forward, backward, inter-sequence metadata/fwd/bwd).

const std = @import("std");
const bind = @import("../abi/bind.zig");
const driver = @import("../cuda/driver.zig");
const device = @import("../cuda/device.zig");
const registry = @import("../cuda/registry.zig");
const tma = @import("../cuda/tma.zig");
const workspace = @import("../cuda/workspace.zig");
const types = @import("../select/types.zig");
const sel = @import("../select/attn.zig");

const ceilDiv = types.ceilDiv;

pub const AttnFwdParams = struct {
    q: bind.Tensor,
    k: bind.Tensor,
    v: bind.Tensor,
    cu_seqlens_q: ?bind.Tensor,
    cu_seqlens_k: ?bind.Tensor,
    max_seqlen_q: i64,
    max_seqlen_k: i64,
    softmax_scale: f64,
    window_left: i64,
    window_right: i64,
    out: bind.MutTensor,
    lse: bind.MutTensor,
    workspace: ?bind.MutTensor,
};

pub const AttnBwdParams = struct {
    q: bind.Tensor,
    k: bind.Tensor,
    v: bind.Tensor,
    out: bind.Tensor,
    dout: bind.Tensor,
    lse: bind.Tensor,
    cu_seqlens_q: ?bind.Tensor,
    cu_seqlens_k: ?bind.Tensor,
    max_seqlen_q: i64,
    max_seqlen_k: i64,
    softmax_scale: f64,
    window_left: i64,
    window_right: i64,
    dq: bind.MutTensor,
    dk: bind.MutTensor,
    dv: bind.MutTensor,
    workspace: bind.MutTensor,
};

pub const PrepareInterSeqMetaParams = struct {
    cu_seqlens_q: bind.Tensor,
    cu_seqlens_k: bind.Tensor,
    visibility_bits: bind.Tensor,
    visibility_bits_t: bind.MutTensor,
    cu_visible_k: bind.MutTensor,
    cu_visible_q: bind.MutTensor,
};

pub const InterSeqAttnFwdParams = struct {
    q: bind.Tensor,
    k: bind.Tensor,
    v: bind.Tensor,
    cu_seqlens_q: bind.Tensor,
    cu_seqlens_k: bind.Tensor,
    visibility_bits: bind.Tensor,
    cu_visible_k: bind.Tensor,
    window_sizes: ?bind.Tensor,
    softmax_scale: f64,
    window_left: i64,
    window_right: i64,
    out: bind.MutTensor,
    lse: bind.MutTensor,
    workspace: bind.MutTensor,
};

pub const InterSeqAttnBwdParams = struct {
    q: bind.Tensor,
    k: bind.Tensor,
    v: bind.Tensor,
    out: bind.Tensor,
    dout: bind.Tensor,
    lse: bind.Tensor,
    cu_seqlens_q: bind.Tensor,
    cu_seqlens_k: bind.Tensor,
    visibility_bits_t: bind.Tensor,
    cu_visible_q: bind.Tensor,
    window_sizes: ?bind.Tensor,
    softmax_scale: f64,
    window_left: i64,
    window_right: i64,
    dq: bind.MutTensor,
    dk: bind.MutTensor,
    dv: bind.MutTensor,
    workspace: bind.MutTensor,
};

const Strides3 = struct { b: u64, r: u64, h: u64 };
const LseStrides = struct { b: u64, h: u64 };

fn tensorStrides3(dl: *const bind.DLTensor, varlen: bool) Strides3 {
    if (varlen) {
        return .{ .b = 0, .r = dl.stride(0), .h = dl.stride(1) };
    }
    return .{ .b = dl.stride(0), .r = dl.stride(1), .h = dl.stride(2) };
}

fn lseStrides(dl: *const bind.DLTensor, varlen: bool) LseStrides {
    if (varlen) {
        return .{ .b = 0, .h = dl.stride(0) };
    }
    return .{ .b = dl.stride(0), .h = dl.stride(1) };
}

fn accumStrides(batch_seq: u32, accum_rows: u64, head_dim: u32, varlen: bool) Strides3 {
    return .{
        .b = if (varlen) 0 else @as(u64, batch_seq) * head_dim,
        .r = head_dim,
        .h = accum_rows * head_dim,
    };
}

fn encodeAttnMap(
    dl: *const bind.DLTensor,
    varlen: bool,
    box_cols: u32,
    box_heads: u32,
    box_rows: u32,
    swizzle_bytes: u32,
) !tma.CUtensorMap {
    const b: u64 = if (varlen) 1 else dl.dim(0);
    const s: u64 = if (varlen) dl.dim(0) else dl.dim(1);
    const h: u64 = if (varlen) dl.dim(1) else dl.dim(2);
    const d: u64 = if (varlen) dl.dim(2) else dl.dim(3);
    const st = tensorStrides3(dl, varlen);
    const sb: u64 = if (varlen) s * st.r else st.b;
    return tma.encodeAttn4D(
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

fn ptrArg(p: anytype) ?*anyopaque {
    return @ptrCast(@constCast(p));
}

fn rowBlocks(rows: u32, batch: u32, blk: u32, varlen: bool, sched_meta: bool) u32 {
    if (!varlen or sched_meta) return ceilDiv(rows, blk);
    return sel.varlenBlocks(rows, batch, blk);
}

fn launchPrepareVarlen(
    dev_id: i32,
    mod_idx: u16,
    kind: types.AttnKernelKind,
    table_ptr: u64,
    cu_seqlens_ptr: u64,
    cu_seqlens_other_ptr: u64,
    num_batch: u32,
    num_block: u32,
    stream: bind.CUstream,
) !void {
    if (num_block == 0) return;
    const func = try registry.getAttnFunction(dev_id, mod_idx, kind);
    var p_table = table_ptr;
    var p_cu = cu_seqlens_ptr;
    var p_other = cu_seqlens_other_ptr;
    var p_nb = num_batch;
    var p_nblk = num_block;
    var args = [_]?*anyopaque{
        ptrArg(&p_table),
        ptrArg(&p_cu),
        ptrArg(&p_other),
        ptrArg(&p_nb),
        ptrArg(&p_nblk),
    };
    const cfg: types.LaunchConfig = .{
        .grid = .{ ceilDiv(num_block, 1024), 1, 1 },
        .block = .{ 1024, 1, 1 },
        .pdl = false,
    };
    try driver.launch(func, cfg, &args, stream);
}

fn launchBwdClear(
    dev_id: i32,
    mod_idx: u16,
    accum_ptr: u64,
    chunks: u32,
    stream: bind.CUstream,
) !void {
    if (chunks == 0) return;
    const func = try registry.getAttnFunction(dev_id, mod_idx, .bwd_clear);
    var p_acc = accum_ptr;
    var p_chunks = chunks;
    var args = [_]?*anyopaque{ ptrArg(&p_acc), ptrArg(&p_chunks) };
    try driver.launch(func, .{
        .grid = .{ 512, 1, 1 },
        .block = .{ 256, 1, 1 },
    }, &args, stream);
}

fn launchBwdPreprocess(
    dev_id: i32,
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
    stream: bind.CUstream,
) !void {
    const func = try registry.getAttnFunction(dev_id, mod_idx, .bwd_preprocess);
    var p_o = out_dl.addr();
    var p_do = dout_dl.addr();
    var p_lse = lse_dl.addr();
    var p_lse2 = lse_log2_ptr;
    var p_dpsum = dpsum_ptr;
    var p_psum = pivot_sum_ptr;
    var p_pkey = pivot_key_ptr;
    var p_dqa = dq_accum_ptr;
    var p_cu_q = cu_q_ptr;
    var p_sq = seqlen_q;
    const o_st = tensorStrides3(out_dl, varlen);
    const do_st = tensorStrides3(dout_dl, varlen);
    const l_st = lseStrides(lse_dl, varlen);
    var o_b = o_st.b;
    var o_r = o_st.r;
    var o_h = o_st.h;
    var do_b = do_st.b;
    var do_r = do_st.r;
    var do_h = do_st.h;
    var l_b = l_st.b;
    var l_h = l_st.h;
    var dqa_b = dq_accum_st.b;
    var dqa_r = dq_accum_st.r;
    var dqa_h = dq_accum_st.h;
    var p_nb = num_batch;
    var p_dks = dk_states_ptr;
    var p_dksc = dk_state_chunks;

    var args = [_]?*anyopaque{
        ptrArg(&p_o),     ptrArg(&p_do),   ptrArg(&p_lse),  ptrArg(&p_lse2),
        ptrArg(&p_dpsum), ptrArg(&p_psum), ptrArg(&p_pkey), ptrArg(&p_dqa),
        ptrArg(&p_cu_q),  ptrArg(&p_sq),   ptrArg(&o_b),    ptrArg(&o_r),
        ptrArg(&o_h),     ptrArg(&do_b),   ptrArg(&do_r),   ptrArg(&do_h),
        ptrArg(&l_b),     ptrArg(&l_h),    ptrArg(&dqa_b),  ptrArg(&dqa_r),
        ptrArg(&dqa_h),   ptrArg(&p_nb),   ptrArg(&p_dks),  ptrArg(&p_dksc),
    };
    try driver.launch(func, .{
        .grid = .{ grid_x, num_head, grid_z },
        .block = .{ 256, 1, 1 },
        .pdl = pdl,
    }, &args, stream);
}

fn launchBwdPostprocess(
    dev_id: i32,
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
    stream: bind.CUstream,
) !void {
    const func = try registry.getAttnFunction(dev_id, mod_idx, .bwd_postprocess);
    var p_dqa = dq_accum_ptr;
    var p_dq = dq_ptr;
    var p_psum = pivot_sum_ptr;
    var p_pkey = pivot_key_ptr;
    var p_q = q_ptr;
    var p_k = k_ptr;
    var p_dka = dk_accum_ptr;
    var p_dks = dk_states_ptr;
    var p_cu_q = cu_q_ptr;
    var p_sq = seqlen_q;
    var p_qpk = qhead_per_kvhead;
    var p_scale = softmax_scale;
    var dqa_b = dqa_st.b;
    var dqa_r = dqa_st.r;
    var dqa_h = dqa_st.h;
    var dq_b = dq_st.b;
    var dq_r = dq_st.r;
    var dq_h = dq_st.h;
    var q_b = q_st.b;
    var q_r = q_st.r;
    var q_h = q_st.h;
    var k_b = k_st.b;
    var k_r = k_st.r;
    var k_h = k_st.h;
    var dka_b = dka_st.b;
    var dka_r = dka_st.r;
    var dka_h = dka_st.h;
    var l_b = l_st.b;
    var l_h = l_st.h;
    var p_nb = num_batch;

    var args = [_]?*anyopaque{
        ptrArg(&p_dqa),  ptrArg(&p_dq),  ptrArg(&p_psum), ptrArg(&p_pkey),
        ptrArg(&p_q),    ptrArg(&p_k),   ptrArg(&p_dka),  ptrArg(&p_dks),
        ptrArg(&p_cu_q), ptrArg(&p_sq),  ptrArg(&p_qpk),  ptrArg(&p_scale),
        ptrArg(&dqa_b),  ptrArg(&dqa_r), ptrArg(&dqa_h),  ptrArg(&dq_b),
        ptrArg(&dq_r),   ptrArg(&dq_h),  ptrArg(&q_b),    ptrArg(&q_r),
        ptrArg(&q_h),    ptrArg(&k_b),   ptrArg(&k_r),    ptrArg(&k_h),
        ptrArg(&dka_b),  ptrArg(&dka_r), ptrArg(&dka_h),  ptrArg(&l_b),
        ptrArg(&l_h),    ptrArg(&p_nb),
    };
    try driver.launch(func, .{
        .grid = .{ grid_x, grid_y, grid_z },
        .block = .{ 256, 1, 1 },
        .pdl = pdl,
    }, &args, stream);
}

fn launchBwdFixDk(
    dev_id: i32,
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
    stream: bind.CUstream,
) !void {
    const rows: u32 = num_head_kv * accum_rows;
    const chunks = @as(u64, rows) * (head_dim / 8);
    const dev = try device.getInfo(dev_id);
    const max_blocks: u64 = @max(@as(u64, 1), @as(u64, dev.sm_count) * 2);
    const blocks: u32 = @intCast(@min(ceilDiv(chunks, 256), max_blocks));
    if (blocks == 0) return;

    const func = try registry.getAttnFunction(dev_id, mod_idx, .bwd_fix_dk);
    const dk_st = tensorStrides3(dk_dl, varlen);
    var p_dka = dk_accum_ptr;
    var p_dks = dk_states_ptr;
    var p_dk = dk_dl.addr();
    var p_rows = rows;
    var p_ar = accum_rows;
    var p_br = batch_rows;
    var dk_b = dk_st.b;
    var dk_r = dk_st.r;
    var dk_h = dk_st.h;

    var args = [_]?*anyopaque{
        ptrArg(&p_dka),  ptrArg(&p_dks), ptrArg(&p_dk),
        ptrArg(&p_rows), ptrArg(&p_ar),  ptrArg(&p_br),
        ptrArg(&dk_b),   ptrArg(&dk_r),  ptrArg(&dk_h),
    };
    try driver.launch(func, .{
        .grid = .{ blocks, 1, 1 },
        .block = .{ 256, 1, 1 },
        .pdl = pdl,
    }, &args, stream);
}

fn launchInterSeqBlockTable(
    dev_id: i32,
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
    stream: bind.CUstream,
) !void {
    const func = try registry.getAttnFunction(dev_id, table_mod_idx, .inter_seq_block_table);
    const record_ctas: u32 = if (seq_records_ptr != 0) ceilDiv(num_seq, 256) else 0;
    var p_cu_q = cu_q_ptr;
    var p_cu_k = cu_k_ptr;
    var p_cvk = cu_vis_k_ptr;
    var p_vis = vis_bits_ptr;
    var p_ws = ws_ptr;
    var p_cap = capacity;
    var p_ns = num_seq;
    var p_sc = split_counters_ptr;
    var p_scc = split_counter_count;
    var p_sr = seq_records_ptr;
    var p_win = win_sizes_ptr;
    var p_wl = wl;
    var p_wr = wr;
    var p_pack = packing;

    var args = [_]?*anyopaque{
        ptrArg(&p_cu_q), ptrArg(&p_cu_k), ptrArg(&p_cvk), ptrArg(&p_vis),
        ptrArg(&p_ws),   ptrArg(&p_cap),  ptrArg(&p_ns),  ptrArg(&p_sc),
        ptrArg(&p_scc),  ptrArg(&p_sr),   ptrArg(&p_win), ptrArg(&p_wl),
        ptrArg(&p_wr),   ptrArg(&p_pack),
    };
    try driver.launch(func, .{
        .grid = .{ 1 + record_ctas, 1, 1 },
        .block = .{ 256, 1, 1 },
        .pdl = false,
    }, &args, stream);
}

pub fn launchAttnFwd(p: AttnFwdParams, stream: bind.CUstream) !void {
    const q_dl = p.q.dl;
    const k_dl = p.k.dl;
    const v_dl = p.v.dl;
    const o_dl = p.out.dl;
    const lse_dl = p.lse.dl;
    const varlen = q_dl.ndim == 3;
    const dev_id = q_dl.device.device_id;
    const dev = try device.getInfo(dev_id);

    const row_q: u32 = @intCast(if (varlen) q_dl.dim(0) else q_dl.dim(1));
    if (row_q == 0) return;
    const row_k: u32 = @intCast(if (varlen) k_dl.dim(0) else k_dl.dim(1));
    const num_head_q: u32 = @intCast(if (varlen) q_dl.dim(1) else q_dl.dim(2));
    const num_head_kv: u32 = @intCast(if (varlen) k_dl.dim(1) else k_dl.dim(2));
    const head_dim: u32 = @intCast(if (varlen) q_dl.dim(2) else q_dl.dim(3));
    const batch: u32 = if (varlen)
        @intCast(p.cu_seqlens_q.?.dl.dim(0) - 1)
    else
        @intCast(q_dl.dim(0));
    const qpk = num_head_q / num_head_kv;
    const wl: i32 = @intCast(p.window_left);
    const wr: i32 = @intCast(p.window_right);
    const window: sel.Window = .{ .left = wl, .right = wr };
    const facts = sel.ShapeFacts.init(varlen, batch, row_q, row_k, num_head_q, num_head_kv, head_dim, p.max_seqlen_q, p.max_seqlen_k);

    const raw_ws = try workspace.resolve(dev_id, stream, p.workspace);
    const ws_aligned = if (raw_ws.bytes > 0) types.alignUp(raw_ws.ptr, sel.workspace_align) else 0;
    const ws_pad = if (raw_ws.bytes > 0) ws_aligned - raw_ws.ptr else 0;
    const ws_budget = if (raw_ws.bytes > ws_pad) raw_ws.bytes - ws_pad else 0;
    const ws_base = if (ws_budget > 0) ws_aligned else 0;

    var mod_idx = try sel.selectAttnFwd(dev, facts, window, null, ws_budget);
    var entry = types.attn_modules[mod_idx];
    var info = entry.launch;
    var func = try registry.getAttnFunction(dev_id, mod_idx, .fwd);
    const bps: u32 = if (info.split_kv != 0)
        driver.occupancyMaxActiveBlocks(func, info.threads, info.shared_bytes)
    else
        1;
    var ws_layout = sel.computeFwdWorkspace(dev, info, facts, window, bps, ws_budget);
    if (info.split_kv != 0 and !ws_layout.has_split_kv) {
        mod_idx = try sel.selectAttnFwd(dev, facts, window, bps, ws_budget);
        entry = types.attn_modules[mod_idx];
        info = entry.launch;
        func = try registry.getAttnFunction(dev_id, mod_idx, .fwd);
        ws_layout = sel.computeFwdWorkspace(dev, info, facts, window, 1, ws_budget);
    }
    if (ws_layout.total_bytes > ws_budget) {
        return if (ws_budget == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
    }

    const cu_q: u64 = if (p.cu_seqlens_q) |t| t.dl.addr() else 0;
    const cu_k: u64 = if (p.cu_seqlens_k) |t| t.dl.addr() else 0;
    const packed_heads: u32 = if (info.pack_gqa != 0) qpk else 1;
    const num_head_packed: u32 = num_head_q / packed_heads;
    const cluster_ctas: u32 = @max(info.cluster_ctas, 1);
    const cbm: u32 = cluster_ctas * info.block_m;
    const num_m_blocks: u32 = if (ws_layout.has_sched_meta)
        ws_layout.sched_meta_entries
    else if (varlen)
        sel.varlenBlocks(row_q, batch, cbm)
    else
        ceilDiv(row_q * packed_heads, cbm);
    const grid_z: u32 = if (varlen) 1 else batch;
    const sched_meta_ptr: u64 = if (ws_layout.has_sched_meta) ws_base + ws_layout.sched_meta_off else 0;
    const sem_ptr: u64 = if (ws_layout.has_semaphore) ws_base + ws_layout.semaphore_off else 0;

    if (ws_layout.has_semaphore) {
        try driver.memsetD32Async(sem_ptr, 0, 1, stream);
    }
    if (ws_layout.has_sched_meta) {
        try launchPrepareVarlen(dev_id, mod_idx, .fwd_prepare, sched_meta_ptr, cu_q, cu_k, batch, num_m_blocks, stream);
    }
    if (ws_layout.has_split_kv) {
        try driver.memsetD32Async(ws_base + ws_layout.split_kv_off, 0, ws_layout.split_plan.tiles, stream);
    }

    var p_o = o_dl.addr();
    var p_lse = lse_dl.addr();
    var p_cu_q = cu_q;
    var p_cu_k = cu_k;
    var p_sq = row_q;
    var p_sk = row_k;
    var p_qpk = qpk;
    var p_scale_log2: f32 = @floatCast(p.softmax_scale * std.math.log2e);
    var p_wl = wl;
    var p_wr = wr;
    const o_st = tensorStrides3(o_dl, varlen);
    const l_st = lseStrides(lse_dl, varlen);
    var o_b = o_st.b;
    var o_r = o_st.r;
    var o_h = o_st.h;
    var l_b = l_st.b;
    var l_h = l_st.h;
    var p_nb = batch;
    var p_nmb = num_m_blocks;
    var p_nhp = num_head_packed;
    var p_sem = sem_ptr;
    var p_sm = sched_meta_ptr;
    var p_l2 = dev.l2_cache_bytes;

    const pdl = info.pdl != 0;

    if (entry.source == .flash_fwd_sm80) {
        const q_st = tensorStrides3(q_dl, varlen);
        const k_st = tensorStrides3(k_dl, varlen);
        const v_st = tensorStrides3(v_dl, varlen);
        var p_q = q_dl.addr();
        var p_k = k_dl.addr();
        var p_v = v_dl.addr();
        var q_b = q_st.b;
        var q_r = q_st.r;
        var q_h = q_st.h;
        var k_b = k_st.b;
        var k_r = k_st.r;
        var k_h = k_st.h;
        var v_b = v_st.b;
        var v_r = v_st.r;
        var v_h = v_st.h;
        const splits: u32 = if (ws_layout.has_split_kv) ws_layout.split_plan.splits else 1;
        var p_oacc: u64 = if (ws_layout.has_split_kv)
            ws_base + ws_layout.split_kv_off + @as(u64, ws_layout.split_plan.counter_words) * 4
        else
            0;
        var p_scnt: u64 = if (ws_layout.has_split_kv) ws_base + ws_layout.split_kv_off else 0;
        var p_nspl = splits;
        var p_oaw = ws_layout.split_plan.o_accum_warps;

        var args: [33]?*anyopaque = undefined;
        var n: usize = 0;
        const base = [_]?*anyopaque{
            ptrArg(&p_q),   ptrArg(&p_k),    ptrArg(&p_v),          ptrArg(&p_o),
            ptrArg(&p_lse), ptrArg(&p_cu_q), ptrArg(&p_cu_k),       ptrArg(&p_sq),
            ptrArg(&p_sk),  ptrArg(&p_qpk),  ptrArg(&p_scale_log2), ptrArg(&p_wl),
            ptrArg(&p_wr),  ptrArg(&q_b),    ptrArg(&q_r),          ptrArg(&q_h),
            ptrArg(&k_b),   ptrArg(&k_r),    ptrArg(&k_h),          ptrArg(&v_b),
            ptrArg(&v_r),   ptrArg(&v_h),    ptrArg(&o_b),          ptrArg(&o_r),
            ptrArg(&o_h),   ptrArg(&l_b),    ptrArg(&l_h),          ptrArg(&p_nb),
        };
        @memcpy(args[0..base.len], &base);
        n = base.len;
        if (info.scheduler_metadata != 0) {
            args[n] = ptrArg(&p_sm);
            n += 1;
        }
        if (info.split_kv != 0) {
            args[n] = ptrArg(&p_oacc);
            args[n + 1] = ptrArg(&p_scnt);
            args[n + 2] = ptrArg(&p_nspl);
            args[n + 3] = ptrArg(&p_oaw);
            n += 4;
        }
        args[n] = ptrArg(&p_l2);
        n += 1;
        try driver.launch(func, .{
            .grid = .{ num_m_blocks * splits, num_head_packed, grid_z },
            .block = .{ info.threads, 1, 1 },
            .shared_bytes = info.shared_bytes,
            .pdl = pdl,
        }, &args, stream);
        return;
    }

    // TMA forward paths (SM120, SM90, SM100)
    const q_rows: u32 = if (info.q_box_rows != 0) info.q_box_rows else info.block_m;
    var q_map = try encodeAttnMap(q_dl, varlen, info.box_columns, packed_heads, q_rows / packed_heads, info.swizzle_bytes);
    var k_map = if (row_k > 0)
        try encodeAttnMap(k_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
    else
        q_map;
    var v_map = if (row_k > 0)
        try encodeAttnMap(v_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
    else
        q_map;

    if (entry.source == .flash_fwd_sm120) {
        var args: [21]?*anyopaque = undefined;
        const base = [_]?*anyopaque{
            ptrArg(&q_map), ptrArg(&k_map),  ptrArg(&v_map),        ptrArg(&p_o),
            ptrArg(&p_lse), ptrArg(&p_cu_q), ptrArg(&p_cu_k),       ptrArg(&p_sq),
            ptrArg(&p_sk),  ptrArg(&p_qpk),  ptrArg(&p_scale_log2), ptrArg(&p_wl),
            ptrArg(&p_wr),  ptrArg(&o_b),    ptrArg(&o_r),          ptrArg(&o_h),
            ptrArg(&l_b),   ptrArg(&l_h),    ptrArg(&p_nb),
        };
        @memcpy(args[0..base.len], &base);
        var n: usize = base.len;
        if (info.scheduler_metadata != 0) {
            args[n] = ptrArg(&p_sm);
            n += 1;
        }
        args[n] = ptrArg(&p_l2);
        n += 1;
        try driver.launch(func, .{
            .grid = .{ num_m_blocks, num_head_packed, grid_z },
            .block = .{ info.threads, 1, 1 },
            .shared_bytes = info.shared_bytes,
            .pdl = false,
        }, &args, stream);
        return;
    }

    const tiles: u32 = num_m_blocks * num_head_packed * grid_z;

    if (entry.source == .flash_fwd_sm90) {
        var args: [24]?*anyopaque = undefined;
        const base = [_]?*anyopaque{
            ptrArg(&q_map), ptrArg(&k_map),  ptrArg(&v_map),        ptrArg(&p_o),
            ptrArg(&p_lse), ptrArg(&p_cu_q), ptrArg(&p_cu_k),       ptrArg(&p_sq),
            ptrArg(&p_sk),  ptrArg(&p_qpk),  ptrArg(&p_scale_log2), ptrArg(&p_wl),
            ptrArg(&p_wr),  ptrArg(&p_nmb),  ptrArg(&p_nhp),        ptrArg(&p_nb),
            ptrArg(&o_b),   ptrArg(&o_r),    ptrArg(&o_h),          ptrArg(&l_b),
            ptrArg(&l_h),   ptrArg(&p_sem),
        };
        @memcpy(args[0..base.len], &base);
        var n: usize = base.len;
        if (info.scheduler_metadata != 0) {
            args[n] = ptrArg(&p_sm);
            n += 1;
        }
        args[n] = ptrArg(&p_l2);
        n += 1;
        try driver.launch(func, .{
            .grid = .{ @min(tiles, dev.sm_count), 1, 1 },
            .block = .{ info.threads, 1, 1 },
            .shared_bytes = info.shared_bytes,
            .pdl = pdl,
        }, &args, stream);
        return;
    }

    // SM100
    var o_map = try encodeAttnMap(o_dl, varlen, info.box_columns, packed_heads, info.q_box_rows / packed_heads, info.swizzle_bytes);
    const windowed = wl != -1 or wr != -1;
    const resident: u32 = if (windowed) tiles else (dev.sm_count / cluster_ctas);
    const grid_x: u32 = @min(tiles, resident) * cluster_ctas;
    var args: [24]?*anyopaque = undefined;
    const base = [_]?*anyopaque{
        ptrArg(&q_map), ptrArg(&k_map), ptrArg(&v_map),  ptrArg(&o_map),
        ptrArg(&p_o),   ptrArg(&p_lse), ptrArg(&p_cu_q), ptrArg(&p_cu_k),
        ptrArg(&p_sq),  ptrArg(&p_sk),  ptrArg(&p_qpk),  ptrArg(&p_scale_log2),
        ptrArg(&p_wl),  ptrArg(&p_wr),  ptrArg(&p_nmb),  ptrArg(&p_nhp),
        ptrArg(&p_nb),  ptrArg(&o_b),   ptrArg(&o_r),    ptrArg(&o_h),
        ptrArg(&l_b),   ptrArg(&l_h),
    };
    @memcpy(args[0..base.len], &base);
    var n: usize = base.len;
    if (info.scheduler_metadata != 0) {
        args[n] = ptrArg(&p_sm);
        n += 1;
    }
    args[n] = ptrArg(&p_l2);
    n += 1;
    try driver.launch(func, .{
        .grid = .{ grid_x, 1, 1 },
        .block = .{ info.threads, 1, 1 },
        .shared_bytes = info.shared_bytes,
        .pdl = pdl,
    }, &args, stream);
}

pub fn launchAttnBwd(p: AttnBwdParams, stream: bind.CUstream) !void {
    const q_dl = p.q.dl;
    const k_dl = p.k.dl;
    const v_dl = p.v.dl;
    const o_dl = p.out.dl;
    const do_dl = p.dout.dl;
    const lse_dl = p.lse.dl;
    const dq_dl = p.dq.dl;
    const dk_dl = p.dk.dl;
    const dv_dl = p.dv.dl;
    const varlen = q_dl.ndim == 3;
    const dev_id = q_dl.device.device_id;
    const dev = try device.getInfo(dev_id);

    const row_q: u32 = @intCast(if (varlen) q_dl.dim(0) else q_dl.dim(1));
    const row_k: u32 = @intCast(if (varlen) k_dl.dim(0) else k_dl.dim(1));
    if (row_q == 0 and row_k == 0) return;

    const num_head_q: u32 = @intCast(if (varlen) q_dl.dim(1) else q_dl.dim(2));
    const num_head_kv: u32 = @intCast(if (varlen) k_dl.dim(1) else k_dl.dim(2));
    const head_dim: u32 = @intCast(if (varlen) q_dl.dim(2) else q_dl.dim(3));
    const batch: u32 = if (varlen)
        @intCast(p.cu_seqlens_q.?.dl.dim(0) - 1)
    else
        @intCast(q_dl.dim(0));
    const qpk = num_head_q / num_head_kv;
    const wl: i32 = @intCast(p.window_left);
    const wr: i32 = @intCast(p.window_right);
    const window: sel.Window = .{ .left = wl, .right = wr };
    const facts = sel.ShapeFacts.init(varlen, batch, row_q, row_k, num_head_q, num_head_kv, head_dim, p.max_seqlen_q, p.max_seqlen_k);

    const ws_bytes = p.workspace.dl.nbytes();
    const mod_idx = try sel.selectAttnBwd(dev, facts, window, ws_bytes);
    const entry = types.attn_modules[mod_idx];
    const info = entry.launch;
    const ws = sel.computeBwdWorkspace(dev, info, facts, window, ws_bytes);
    if (ws_bytes < ws.total_bytes) return error.WorkspaceTooSmall;

    const ws_base = p.workspace.dl.addr();
    const lse_log2_ptr = ws_base + ws.lse_log2_off;
    const dpsum_ptr = ws_base + ws.dpsum_off;
    const pivot_sum_ptr = ws_base + ws.pivot_sum_off;
    const pivot_key_ptr = ws_base + ws.pivot_key_off;
    const dq_accum_ptr = ws_base + ws.dq_accum_off;
    const dkv_or_dk_fix_ptr = ws_base + ws.dkv_or_dk_fix_off;
    const dk_states_ptr: u64 = if (ws.use_dk_fix) ws_base + ws.dk_states_off else 0;
    const sched_meta_ptr: u64 = if (ws.has_sched_meta) ws_base + ws.sched_meta_off else 0;

    const cu_q: u64 = if (p.cu_seqlens_q) |t| t.dl.addr() else 0;
    const cu_k: u64 = if (p.cu_seqlens_k) |t| t.dl.addr() else 0;
    const grid_z: u32 = if (varlen) 1 else batch;
    const cluster_ctas: u32 = @max(info.cluster_ctas, 1);
    const key_block: u32 = cluster_ctas * info.block_n;
    const num_n_blocks: u32 = if (ws.has_sched_meta)
        ws.sched_meta_entries
    else if (varlen)
        sel.varlenBlocks(row_k, batch, key_block)
    else
        ceilDiv(row_k, key_block);

    const dqa_st = accumStrides(row_q, ws.accum_rows_q, head_dim, varlen);
    const dka_st = accumStrides(row_k, ws.accum_rows_k, head_dim, varlen);
    const l_st = lseStrides(lse_dl, varlen);
    const pdl = info.pdl != 0;

    // 1. Optional clear for head-split dkv_accum
    if (ws.use_dkv_accum) {
        const clear_chunks: u32 = @intCast(ws.dk_half_elems / 2);
        try launchBwdClear(dev_id, mod_idx, dkv_or_dk_fix_ptr, clear_chunks, stream);
    }

    // 2. Optional varlen scheduler metadata
    if (ws.has_sched_meta) {
        try launchPrepareVarlen(dev_id, mod_idx, .bwd_prepare, sched_meta_ptr, cu_k, cu_q, batch, num_n_blocks, stream);
    }

    // 3. Preprocess
    if (row_q > 0) {
        const pre_gx = rowBlocks(row_q, batch, 32, varlen, ws.has_sched_meta);
        const pre_dks = if (ws.use_dk_fix) dk_states_ptr else 0;
        const pre_dksc: u32 = if (ws.use_dk_fix) @intCast(ws.dk_state_chunks) else 0;
        try launchBwdPreprocess(
            dev_id,
            mod_idx,
            o_dl,
            do_dl,
            lse_dl,
            lse_log2_ptr,
            dpsum_ptr,
            pivot_sum_ptr,
            pivot_key_ptr,
            dq_accum_ptr,
            dqa_st,
            cu_q,
            row_q,
            batch,
            num_head_q,
            pre_gx,
            grid_z,
            varlen,
            pre_dks,
            pre_dksc,
            pdl,
            stream,
        );
    }

    var p_lse2 = lse_log2_ptr;
    var p_dpsum = dpsum_ptr;
    var p_psum = pivot_sum_ptr;
    var p_pkey = pivot_key_ptr;
    var p_dqa = dq_accum_ptr;
    var p_dk = if (ws.use_dkv_accum) dkv_or_dk_fix_ptr else dk_dl.addr();
    var p_dv = if (ws.use_dkv_accum) dkv_or_dk_fix_ptr + ws.dk_half_elems * 4 else dv_dl.addr();
    var p_cu_q = cu_q;
    var p_cu_k = cu_k;
    var p_sq = row_q;
    var p_sk = row_k;
    var p_qpk = qpk;
    var p_scale_log2: f32 = @floatCast(p.softmax_scale * std.math.log2e);
    var p_scale: f32 = @floatCast(p.softmax_scale);
    var p_wl = wl;
    var p_wr = wr;
    const dk_st = if (ws.use_dkv_accum) dka_st else tensorStrides3(dk_dl, varlen);
    const dv_st = if (ws.use_dkv_accum) dka_st else tensorStrides3(dv_dl, varlen);
    var dk_b = dk_st.b;
    var dk_r = dk_st.r;
    var dk_h = dk_st.h;
    var dv_b = dv_st.b;
    var dv_r = dv_st.r;
    var dv_h = dv_st.h;
    var dqa_b = dqa_st.b;
    var dqa_r = dqa_st.r;
    var dqa_h = dqa_st.h;
    var l_b = l_st.b;
    var l_h = l_st.h;
    var p_nb = batch;
    var p_sm = sched_meta_ptr;
    var p_l2 = dev.l2_cache_bytes;

    const num_qhead_splits: u32 = if (info.cluster_ctas == 0)
        sel.qheadSplits(dev, info, qpk, window, cluster_ctas * num_n_blocks * num_head_kv * grid_z)
    else
        1;
    const main_gx: u32 = cluster_ctas * num_n_blocks * ws.head_splits;
    const main_gy: u32 = num_head_kv * num_qhead_splits;
    const dyn_cluster: [3]u32 = if (num_qhead_splits > 1) .{ 1, num_qhead_splits, 1 } else .{ 1, 1, 1 };

    // 4. Main backward kernel(s)
    if (info.dq_block_m != 0) {
        // SM100 hd256 split: flash_attn_bwd_dq FIRST, then flash_attn_bwd (dKdV).
        var q_map = try encodeAttnMap(q_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes);
        var k_map = if (row_k > 0)
            try encodeAttnMap(k_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
        else
            q_map;
        var v_map = if (row_k > 0)
            try encodeAttnMap(v_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
        else
            q_map;
        var do_map = try encodeAttnMap(do_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes);

        const dq_st = tensorStrides3(dq_dl, varlen);
        const k_st = tensorStrides3(k_dl, varlen);
        var p_dq = dq_dl.addr();
        var p_k = k_dl.addr();
        var dq_b = dq_st.b;
        var dq_r = dq_st.r;
        var dq_h = dq_st.h;
        var k_b = k_st.b;
        var k_r = k_st.r;
        var k_h = k_st.h;

        if (row_q > 0) {
            const dq_func = try registry.getAttnFunction(dev_id, mod_idx, .bwd_dq);
            const dq_blocks = if (varlen) sel.varlenBlocks(row_q, batch, info.dq_block_m) else ceilDiv(row_q, info.dq_block_m);
            var dq_args = [_]?*anyopaque{
                ptrArg(&q_map),   ptrArg(&k_map),   ptrArg(&v_map),  ptrArg(&do_map),
                ptrArg(&p_lse2),  ptrArg(&p_dpsum), ptrArg(&p_psum), ptrArg(&p_pkey),
                ptrArg(&p_dq),    ptrArg(&p_k),     ptrArg(&p_cu_q), ptrArg(&p_cu_k),
                ptrArg(&p_sq),    ptrArg(&p_sk),    ptrArg(&p_qpk),  ptrArg(&p_scale_log2),
                ptrArg(&p_scale), ptrArg(&p_wl),    ptrArg(&p_wr),   ptrArg(&dq_b),
                ptrArg(&dq_r),    ptrArg(&dq_h),    ptrArg(&k_b),    ptrArg(&k_r),
                ptrArg(&k_h),     ptrArg(&l_b),     ptrArg(&l_h),    ptrArg(&p_nb),
                ptrArg(&p_l2),
            };
            try driver.launch(dq_func, .{
                .grid = .{ 2 * dq_blocks, num_head_q, grid_z },
                .block = .{ info.threads, 1, 1 },
                .shared_bytes = info.shared_bytes,
                .pdl = pdl,
            }, &dq_args, stream);
        }

        if (num_n_blocks > 0) {
            const bwd_func = try registry.getAttnFunction(dev_id, mod_idx, .bwd);
            var dkdv_args = [_]?*anyopaque{
                ptrArg(&q_map),        ptrArg(&k_map),   ptrArg(&v_map),  ptrArg(&do_map),
                ptrArg(&p_lse2),       ptrArg(&p_dpsum), ptrArg(&p_psum), ptrArg(&p_pkey),
                ptrArg(&p_dqa),        ptrArg(&p_dk),    ptrArg(&p_dv),   ptrArg(&p_cu_q),
                ptrArg(&p_cu_k),       ptrArg(&p_sq),    ptrArg(&p_sk),   ptrArg(&p_qpk),
                ptrArg(&p_scale_log2), ptrArg(&p_scale), ptrArg(&p_wl),   ptrArg(&p_wr),
                ptrArg(&dk_b),         ptrArg(&dk_r),    ptrArg(&dk_h),   ptrArg(&dv_b),
                ptrArg(&dv_r),         ptrArg(&dv_h),    ptrArg(&dqa_b),  ptrArg(&dqa_r),
                ptrArg(&dqa_h),        ptrArg(&l_b),     ptrArg(&l_h),    ptrArg(&p_nb),
                ptrArg(&p_l2),
            };
            try driver.launch(bwd_func, .{
                .grid = .{ 2 * num_n_blocks, num_head_kv, grid_z },
                .block = .{ info.threads, 1, 1 },
                .shared_bytes = info.shared_bytes,
                .pdl = pdl,
            }, &dkdv_args, stream);
        }
        return; // SM100 hd256 skips postprocess, fix_dk, clear.
    }

    if (num_n_blocks > 0) {
        const bwd_func = try registry.getAttnFunction(dev_id, mod_idx, .bwd);
        if (entry.source == .flash_bwd_sm80) {
            const q_st = tensorStrides3(q_dl, varlen);
            const k_st = tensorStrides3(k_dl, varlen);
            const v_st = tensorStrides3(v_dl, varlen);
            const do_st = tensorStrides3(do_dl, varlen);
            var p_q = q_dl.addr();
            var p_k = k_dl.addr();
            var p_v = v_dl.addr();
            var p_do = do_dl.addr();
            var q_b = q_st.b;
            var q_r = q_st.r;
            var q_h = q_st.h;
            var k_b = k_st.b;
            var k_r = k_st.r;
            var k_h = k_st.h;
            var v_b = v_st.b;
            var v_r = v_st.r;
            var v_h = v_st.h;
            var do_b = do_st.b;
            var do_r = do_st.r;
            var do_h = do_st.h;

            var args: [46]?*anyopaque = undefined;
            const base = [_]?*anyopaque{
                ptrArg(&p_q),          ptrArg(&p_k),     ptrArg(&p_v),    ptrArg(&p_do),
                ptrArg(&p_lse2),       ptrArg(&p_dpsum), ptrArg(&p_psum), ptrArg(&p_pkey),
                ptrArg(&p_dqa),        ptrArg(&p_dk),    ptrArg(&p_dv),   ptrArg(&p_cu_q),
                ptrArg(&p_cu_k),       ptrArg(&p_sq),    ptrArg(&p_sk),   ptrArg(&p_qpk),
                ptrArg(&p_scale_log2), ptrArg(&p_scale), ptrArg(&p_wl),   ptrArg(&p_wr),
                ptrArg(&q_b),          ptrArg(&q_r),     ptrArg(&q_h),    ptrArg(&k_b),
                ptrArg(&k_r),          ptrArg(&k_h),     ptrArg(&v_b),    ptrArg(&v_r),
                ptrArg(&v_h),          ptrArg(&do_b),    ptrArg(&do_r),   ptrArg(&do_h),
                ptrArg(&dk_b),         ptrArg(&dk_r),    ptrArg(&dk_h),   ptrArg(&dv_b),
                ptrArg(&dv_r),         ptrArg(&dv_h),    ptrArg(&dqa_b),  ptrArg(&dqa_r),
                ptrArg(&dqa_h),        ptrArg(&l_b),     ptrArg(&l_h),    ptrArg(&p_nb),
            };
            @memcpy(args[0..base.len], &base);
            var n: usize = base.len;
            if (info.scheduler_metadata != 0) {
                args[n] = ptrArg(&p_sm);
                n += 1;
            }
            args[n] = ptrArg(&p_l2);
            n += 1;
            try driver.launch(bwd_func, .{
                .grid = .{ main_gx, main_gy, grid_z },
                .block = .{ info.threads, 1, 1 },
                .cluster = dyn_cluster,
                .shared_bytes = info.shared_bytes,
                .pdl = pdl,
            }, &args, stream);
        } else if (entry.source == .flash_bwd_sm120 and info.bulk_reduce == 0) {
            var q_map = try encodeAttnMap(q_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes);
            var k_map = if (row_k > 0)
                try encodeAttnMap(k_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
            else
                q_map;
            var v_map = if (row_k > 0)
                try encodeAttnMap(v_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
            else
                q_map;
            var do_map = try encodeAttnMap(do_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes);

            var args: [34]?*anyopaque = undefined;
            const base = [_]?*anyopaque{
                ptrArg(&q_map),        ptrArg(&k_map),   ptrArg(&v_map),  ptrArg(&do_map),
                ptrArg(&p_lse2),       ptrArg(&p_dpsum), ptrArg(&p_psum), ptrArg(&p_pkey),
                ptrArg(&p_dqa),        ptrArg(&p_dk),    ptrArg(&p_dv),   ptrArg(&p_cu_q),
                ptrArg(&p_cu_k),       ptrArg(&p_sq),    ptrArg(&p_sk),   ptrArg(&p_qpk),
                ptrArg(&p_scale_log2), ptrArg(&p_scale), ptrArg(&p_wl),   ptrArg(&p_wr),
                ptrArg(&dk_b),         ptrArg(&dk_r),    ptrArg(&dk_h),   ptrArg(&dv_b),
                ptrArg(&dv_r),         ptrArg(&dv_h),    ptrArg(&dqa_b),  ptrArg(&dqa_r),
                ptrArg(&dqa_h),        ptrArg(&l_b),     ptrArg(&l_h),    ptrArg(&p_nb),
            };
            @memcpy(args[0..base.len], &base);
            var n: usize = base.len;
            if (info.scheduler_metadata != 0) {
                args[n] = ptrArg(&p_sm);
                n += 1;
            }
            args[n] = ptrArg(&p_l2);
            n += 1;
            try driver.launch(bwd_func, .{
                .grid = .{ main_gx, main_gy, grid_z },
                .block = .{ info.threads, 1, 1 },
                .cluster = dyn_cluster,
                .shared_bytes = info.shared_bytes,
                .pdl = pdl,
            }, &args, stream);
        } else {
            // bulk_reduce == 1 (SM120, SM90, SM100 1-CTA/2-CTA hd64..128)
            var dqa_map = if (info.dq_accum_interleave != 0)
                try tma.encodeDqAccum5D(dq_accum_ptr, num_head_q, ws.accum_rows_q, head_dim, info.block_m, info.dq_accum_box_columns)
            else blk: {
                const box_r: u32 = if (info.dq_accum_box_rows != 0) info.dq_accum_box_rows else info.block_m;
                break :blk try tma.encodeDqAccum4D(dq_accum_ptr, num_head_q, ws.accum_rows_q, head_dim, info.dq_accum_box_columns, box_r);
            };
            var q_map = if (row_q > 0)
                try encodeAttnMap(q_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes)
            else
                dqa_map;
            var k_map = if (row_k > 0)
                try encodeAttnMap(k_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
            else
                dqa_map;
            var v_map = if (row_k > 0)
                try encodeAttnMap(v_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
            else
                dqa_map;
            var do_map = if (row_q > 0)
                try encodeAttnMap(do_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes)
            else
                dqa_map;
            var dk_map: tma.CUtensorMap = undefined;
            var dv_map: tma.CUtensorMap = undefined;
            if (info.dkv_box_rows != 0) {
                dk_map = if (row_k > 0)
                    try encodeAttnMap(dk_dl, varlen, info.box_columns, 1, info.dkv_box_rows, info.swizzle_bytes)
                else
                    dqa_map;
                dv_map = if (row_k > 0)
                    try encodeAttnMap(dv_dl, varlen, info.box_columns, 1, info.dkv_box_rows, info.swizzle_bytes)
                else
                    dqa_map;
            }

            var args: [33]?*anyopaque = undefined;
            const base = [_]?*anyopaque{
                ptrArg(&q_map),        ptrArg(&k_map),   ptrArg(&v_map),   ptrArg(&do_map),
                ptrArg(&dqa_map),      ptrArg(&p_lse2),  ptrArg(&p_dpsum), ptrArg(&p_psum),
                ptrArg(&p_pkey),       ptrArg(&p_dk),    ptrArg(&p_dv),    ptrArg(&p_cu_q),
                ptrArg(&p_cu_k),       ptrArg(&p_sq),    ptrArg(&p_sk),    ptrArg(&p_qpk),
                ptrArg(&p_scale_log2), ptrArg(&p_scale), ptrArg(&p_wl),    ptrArg(&p_wr),
                ptrArg(&dk_b),         ptrArg(&dk_r),    ptrArg(&dk_h),    ptrArg(&dv_b),
                ptrArg(&dv_r),         ptrArg(&dv_h),    ptrArg(&l_b),     ptrArg(&l_h),
                ptrArg(&p_nb),
            };
            @memcpy(args[0..base.len], &base);
            var n: usize = base.len;
            if (info.scheduler_metadata != 0) {
                args[n] = ptrArg(&p_sm);
                n += 1;
            }
            if (info.dkv_box_rows != 0) {
                args[n] = ptrArg(&dk_map);
                args[n + 1] = ptrArg(&dv_map);
                n += 2;
            }
            args[n] = ptrArg(&p_l2);
            n += 1;
            try driver.launch(bwd_func, .{
                .grid = .{ main_gx, main_gy, grid_z },
                .block = .{ info.threads, 1, 1 },
                .cluster = dyn_cluster,
                .shared_bytes = info.shared_bytes,
                .pdl = pdl,
            }, &args, stream);
        }
    }

    // 5. Postprocess (dQ convert + pivot scatter)
    if (row_q > 0) {
        const post_gx = rowBlocks(row_q, batch, 16, varlen, ws.has_sched_meta);
        const zero_st: Strides3 = .{ .b = 0, .r = 0, .h = 0 };
        try launchBwdPostprocess(
            dev_id,
            mod_idx,
            dq_accum_ptr,
            dq_dl.addr(),
            pivot_sum_ptr,
            pivot_key_ptr,
            q_dl.addr(),
            k_dl.addr(),
            if (ws.use_dk_fix) dkv_or_dk_fix_ptr else 0,
            if (ws.use_dk_fix) dk_states_ptr else 0,
            cu_q,
            row_q,
            qpk,
            p_scale,
            dqa_st,
            tensorStrides3(dq_dl, varlen),
            tensorStrides3(q_dl, varlen),
            tensorStrides3(k_dl, varlen),
            if (ws.use_dk_fix) dka_st else zero_st,
            l_st,
            batch,
            post_gx,
            num_head_q,
            grid_z,
            pdl,
            stream,
        );
    }

    // 6. Optional dK/dV postprocess for head_split OR fix_dk
    if (ws.use_dkv_accum) {
        const kv_gx = ceilDiv(row_k, 16);
        const zero_st: Strides3 = .{ .b = 0, .r = 0, .h = 0 };
        const zero_lse: LseStrides = .{ .b = 0, .h = 0 };
        // dK
        try launchBwdPostprocess(
            dev_id,
            mod_idx,
            dkv_or_dk_fix_ptr,
            dk_dl.addr(),
            0,
            0,
            0,
            0,
            0,
            0,
            cu_k,
            row_k,
            1,
            1.0,
            dka_st,
            tensorStrides3(dk_dl, varlen),
            zero_st,
            zero_st,
            zero_st,
            zero_lse,
            batch,
            kv_gx,
            num_head_kv,
            grid_z,
            pdl,
            stream,
        );
        // dV
        try launchBwdPostprocess(
            dev_id,
            mod_idx,
            dkv_or_dk_fix_ptr + ws.dk_half_elems * 4,
            dv_dl.addr(),
            0,
            0,
            0,
            0,
            0,
            0,
            cu_k,
            row_k,
            1,
            1.0,
            dka_st,
            tensorStrides3(dv_dl, varlen),
            zero_st,
            zero_st,
            zero_st,
            zero_lse,
            batch,
            kv_gx,
            num_head_kv,
            grid_z,
            pdl,
            stream,
        );
    } else if (ws.use_dk_fix) {
        const batch_rows: u32 = if (varlen) @intCast(ws.accum_rows_k) else row_k;
        try launchBwdFixDk(
            dev_id,
            mod_idx,
            dkv_or_dk_fix_ptr,
            dk_states_ptr,
            dk_dl,
            num_head_kv,
            @intCast(ws.accum_rows_k),
            batch_rows,
            head_dim,
            varlen,
            pdl,
            stream,
        );
    }
}

pub fn launchPrepareInterSeqMeta(p: PrepareInterSeqMetaParams, stream: bind.CUstream) !void {
    const cu_q_dl = p.cu_seqlens_q.dl;
    const num_seq: u32 = @intCast(cu_q_dl.dim(0) - 1);
    if (num_seq == 0) return;

    const dev_id = cu_q_dl.device.device_id;
    const dev = try device.getInfo(dev_id);
    const meta_mod = try sel.selectInterSeqMetaModule(dev);

    // 1. inter_sequence_transpose
    {
        const func = try registry.getAttnFunction(dev_id, meta_mod, .inter_seq_transpose);
        const words = ceilDiv(num_seq, 32);
        var p_vis = p.visibility_bits.dl.addr();
        var p_vist = p.visibility_bits_t.dl.addr();
        var p_ns = num_seq;
        var args = [_]?*anyopaque{ ptrArg(&p_vis), ptrArg(&p_vist), ptrArg(&p_ns) };
        try driver.launch(func, .{
            .grid = .{ ceilDiv(words * words, 8), 1, 1 },
            .block = .{ 256, 1, 1 },
        }, &args, stream);
    }

    // 2. inter_sequence_count_visible_tokens
    {
        const func = try registry.getAttnFunction(dev_id, meta_mod, .inter_seq_count);
        var p_vis = p.visibility_bits.dl.addr();
        var p_vist = p.visibility_bits_t.dl.addr();
        var p_cu_q = cu_q_dl.addr();
        var p_cu_k = p.cu_seqlens_k.dl.addr();
        var p_cvk = p.cu_visible_k.dl.addr();
        var p_cvq = p.cu_visible_q.dl.addr();
        var p_ns = num_seq;
        var args = [_]?*anyopaque{
            ptrArg(&p_vis), ptrArg(&p_vist), ptrArg(&p_cu_q), ptrArg(&p_cu_k),
            ptrArg(&p_cvk), ptrArg(&p_cvq),  ptrArg(&p_ns),
        };
        try driver.launch(func, .{
            .grid = .{ 1, 1, 1 },
            .block = .{ 1024, 1, 1 },
        }, &args, stream);
    }
}

pub fn launchInterSeqAttnFwd(p: InterSeqAttnFwdParams, stream: bind.CUstream) !void {
    const q_dl = p.q.dl;
    const k_dl = p.k.dl;
    const v_dl = p.v.dl;
    const o_dl = p.out.dl;
    const lse_dl = p.lse.dl;
    const total_q: u32 = @intCast(q_dl.dim(0));
    if (total_q == 0) return;

    const total_k: u32 = @intCast(k_dl.dim(0));
    const num_head_q: u32 = @intCast(q_dl.dim(1));
    const num_head_kv: u32 = @intCast(k_dl.dim(1));
    const head_dim: u32 = @intCast(q_dl.dim(2));
    const num_seq: u32 = @intCast(p.cu_seqlens_q.dl.dim(0) - 1);
    const qpk = num_head_q / num_head_kv;
    const wl: i32 = @intCast(p.window_left);
    const wr: i32 = @intCast(p.window_right);

    const dev_id = q_dl.device.device_id;
    const dev = try device.getInfo(dev_id);
    const choice = try sel.selectInterSeqFwd(dev, head_dim, qpk);
    const entry = types.attn_modules[choice.mod_idx];
    const info = entry.launch;
    const func = try registry.getAttnFunction(dev_id, choice.mod_idx, .fwd);
    const bps = driver.occupancyMaxActiveBlocks(func, info.threads, info.shared_bytes);
    const resident_ctas: u32 = dev.sm_count * @max(bps, 1);

    const ws_bytes = p.workspace.dl.nbytes();
    const ws = sel.computeInterSeqFwdWorkspace(dev, info, choice.persistent, choice.packing, num_seq, total_q, head_dim, resident_ctas, ws_bytes);
    if (ws_bytes < ws.total_bytes) return error.WorkspaceTooSmall;
    const ws_base = p.workspace.dl.addr();

    const win_sizes_ptr: u64 = if (p.window_sizes) |t| t.dl.addr() else 0;
    const cu_q = p.cu_seqlens_q.dl.addr();
    const cu_k = p.cu_seqlens_k.dl.addr();
    const vis = p.visibility_bits.dl.addr();
    const cvk = p.cu_visible_k.dl.addr();
    const seq_rec_ptr = ws_base + ws.sequence_records_off;
    const split_counters_ptr: u64 = if (ws.o_accum_splits > 0) ws_base + ws.split_counters_off else 0;

    // 1. Build block table (always from unpacked persistent instance when persistent).
    try launchInterSeqBlockTable(
        dev_id,
        choice.table_mod_idx,
        cu_q,
        cu_k,
        cvk,
        vis,
        ws_base,
        ws.capacity,
        num_seq,
        split_counters_ptr,
        ws.o_accum_splits,
        seq_rec_ptr,
        win_sizes_ptr,
        wl,
        wr,
        choice.packing,
        stream,
    );

    const q_st = tensorStrides3(q_dl, true);
    const k_st = tensorStrides3(k_dl, true);
    const v_st = tensorStrides3(v_dl, true);
    const o_st = tensorStrides3(o_dl, true);
    const l_st = lseStrides(lse_dl, true);
    const sec_heads = sel.sectionHeads(dev, num_head_q, num_head_kv, head_dim, total_k);
    var p_scale_log2: f32 = @floatCast(p.softmax_scale * std.math.log2e);
    var p_wl = wl;
    var p_wr = wr;
    var p_cu_q = cu_q;
    var p_cu_k = cu_k;
    var p_vis = vis;
    var p_win = win_sizes_ptr;
    var p_sr = seq_rec_ptr;
    var p_o = o_dl.addr();
    var p_lse = lse_dl.addr();
    var q_r = q_st.r;
    var q_h = q_st.h;
    var k_r = k_st.r;
    var k_h = k_st.h;
    var v_r = v_st.r;
    var v_h = v_st.h;
    var o_r = o_st.r;
    var o_h = o_st.h;
    var l_h = l_st.h;
    var p_ns = num_seq;
    var p_nh = num_head_q;
    var p_qpk = qpk;

    if (!choice.persistent) {
        // Single-tile SM80 hd256 inter-sequence (34 params)
        var p_q = q_dl.addr();
        var p_k = k_dl.addr();
        var p_v = v_dl.addr();
        var p_sq = total_q;
        var p_sk = total_k;
        var q_b: u64 = 0;
        var k_b: u64 = 0;
        var v_b: u64 = 0;
        var o_b: u64 = 0;
        var l_b: u64 = 0;
        var p_bt = ws_base;
        var p_l2 = dev.l2_cache_bytes;
        var args = [_]?*anyopaque{
            ptrArg(&p_q),   ptrArg(&p_k),    ptrArg(&p_v),          ptrArg(&p_o),
            ptrArg(&p_lse), ptrArg(&p_cu_q), ptrArg(&p_cu_k),       ptrArg(&p_sq),
            ptrArg(&p_sk),  ptrArg(&p_qpk),  ptrArg(&p_scale_log2), ptrArg(&p_wl),
            ptrArg(&p_wr),  ptrArg(&q_b),    ptrArg(&q_r),          ptrArg(&q_h),
            ptrArg(&k_b),   ptrArg(&k_r),    ptrArg(&k_h),          ptrArg(&v_b),
            ptrArg(&v_r),   ptrArg(&v_h),    ptrArg(&o_b),          ptrArg(&o_r),
            ptrArg(&o_h),   ptrArg(&l_b),    ptrArg(&l_h),          ptrArg(&p_ns),
            ptrArg(&p_vis), ptrArg(&p_win),  ptrArg(&p_bt),         ptrArg(&p_sr),
            ptrArg(&p_nh),  ptrArg(&p_l2),
        };
        const heads = @max(@as(u32, 1), sec_heads / choice.packing);
        const sections = (num_head_q / choice.packing) / heads;
        try driver.launch(func, .{
            .grid = .{ ws.capacity * heads, sections, 1 },
            .block = .{ info.threads, 1, 1 },
            .shared_bytes = info.shared_bytes,
            .pdl = false,
        }, &args, stream);
        return;
    }

    // Persistent inter-sequence forward (34 params)
    var bt0 = ws_base + ws.block_table_m64_off;
    var bt1 = ws_base + ws.block_table_m128_off;
    var bt2 = ws_base + ws.block_table_m192_off;
    var bt3 = ws_base + ws.block_table_m256_off;
    var p_sec = sec_heads;
    var p_cap = ws.capacity;
    var p_oacc: u64 = if (ws.o_accum_splits > 0) ws_base + ws.o_accum_off else 0;
    var p_ospl = ws.o_accum_splits;
    var p_nsm = dev.sm_count;

    const grid_x: u32 = if (info.scheduling_mode == .clc) blk: {
        const blocks = sel.varlenBlocks(total_q * choice.packing, num_seq, info.block_m);
        const extra: u32 = if (ws.o_accum_splits > 0) 3 * resident_ctas else 0;
        break :blk blocks * (num_head_q / choice.packing) + extra;
    } else resident_ctas;

    if (entry.source == .flash_fwd_persistent_sm80) {
        var p_q = q_dl.addr();
        var p_k = k_dl.addr();
        var p_v = v_dl.addr();
        var args = [_]?*anyopaque{
            ptrArg(&p_q),          ptrArg(&p_k),   ptrArg(&p_v),    ptrArg(&p_o),
            ptrArg(&p_lse),        ptrArg(&q_r),   ptrArg(&q_h),    ptrArg(&k_r),
            ptrArg(&k_h),          ptrArg(&v_r),   ptrArg(&v_h),    ptrArg(&o_r),
            ptrArg(&o_h),          ptrArg(&l_h),   ptrArg(&p_cu_q), ptrArg(&p_cu_k),
            ptrArg(&p_vis),        ptrArg(&p_win), ptrArg(&p_wl),   ptrArg(&p_wr),
            ptrArg(&p_scale_log2), ptrArg(&p_ns),  ptrArg(&p_nh),   ptrArg(&p_qpk),
            ptrArg(&bt0),          ptrArg(&bt1),   ptrArg(&bt2),    ptrArg(&bt3),
            ptrArg(&p_sr),         ptrArg(&p_sec), ptrArg(&p_cap),  ptrArg(&p_oacc),
            ptrArg(&p_ospl),       ptrArg(&p_nsm),
        };
        try driver.launch(func, .{
            .grid = .{ grid_x, 1, 1 },
            .block = .{ info.threads, 1, 1 },
            .shared_bytes = info.shared_bytes,
            .pdl = false,
        }, &args, stream);
        return;
    }

    // TMA persistent (SM90, SM100, SM120): q_map, k_map, v_map + strides still passed!
    const q_rows = info.q_box_rows;
    var q_map = try encodeAttnMap(q_dl, true, info.box_columns, choice.packing, q_rows / choice.packing, info.swizzle_bytes);
    var k_map = if (total_k > 0)
        try encodeAttnMap(k_dl, true, info.box_columns, 1, info.block_n, info.swizzle_bytes)
    else
        q_map;
    var v_map = if (total_k > 0)
        try encodeAttnMap(v_dl, true, info.box_columns, 1, info.block_n, info.swizzle_bytes)
    else
        q_map;

    var args = [_]?*anyopaque{
        ptrArg(&q_map),        ptrArg(&k_map), ptrArg(&v_map),  ptrArg(&p_o),
        ptrArg(&p_lse),        ptrArg(&q_r),   ptrArg(&q_h),    ptrArg(&k_r),
        ptrArg(&k_h),          ptrArg(&v_r),   ptrArg(&v_h),    ptrArg(&o_r),
        ptrArg(&o_h),          ptrArg(&l_h),   ptrArg(&p_cu_q), ptrArg(&p_cu_k),
        ptrArg(&p_vis),        ptrArg(&p_win), ptrArg(&p_wl),   ptrArg(&p_wr),
        ptrArg(&p_scale_log2), ptrArg(&p_ns),  ptrArg(&p_nh),   ptrArg(&p_qpk),
        ptrArg(&bt0),          ptrArg(&bt1),   ptrArg(&bt2),    ptrArg(&bt3),
        ptrArg(&p_sr),         ptrArg(&p_sec), ptrArg(&p_cap),  ptrArg(&p_oacc),
        ptrArg(&p_ospl),       ptrArg(&p_nsm),
    };
    try driver.launch(func, .{
        .grid = .{ grid_x, 1, 1 },
        .block = .{ info.threads, 1, 1 },
        .shared_bytes = info.shared_bytes,
        .pdl = info.pdl != 0,
    }, &args, stream);
}

pub fn launchInterSeqAttnBwd(p: InterSeqAttnBwdParams, stream: bind.CUstream) !void {
    const q_dl = p.q.dl;
    const k_dl = p.k.dl;
    const v_dl = p.v.dl;
    const o_dl = p.out.dl;
    const do_dl = p.dout.dl;
    const lse_dl = p.lse.dl;
    const dq_dl = p.dq.dl;
    const dk_dl = p.dk.dl;
    const dv_dl = p.dv.dl;

    const total_q: u32 = @intCast(q_dl.dim(0));
    const total_k: u32 = @intCast(k_dl.dim(0));
    if (total_q == 0 and total_k == 0) return;

    const num_head_q: u32 = @intCast(q_dl.dim(1));
    const num_head_kv: u32 = @intCast(k_dl.dim(1));
    const head_dim: u32 = @intCast(q_dl.dim(2));
    const num_seq: u32 = @intCast(p.cu_seqlens_q.dl.dim(0) - 1);
    const qpk = num_head_q / num_head_kv;
    const wl: i32 = @intCast(p.window_left);
    const wr: i32 = @intCast(p.window_right);
    const window: sel.Window = .{ .left = wl, .right = wr };

    const dev_id = q_dl.device.device_id;
    const dev = try device.getInfo(dev_id);
    const mod_idx = try sel.selectInterSeqBwd(dev, head_dim);
    const entry = types.attn_modules[mod_idx];
    const info = entry.launch;
    const ws = sel.computeInterSeqBwdWorkspace(info, num_seq, total_q, total_k, num_head_q, num_head_kv, head_dim);
    if (p.workspace.dl.nbytes() < ws.total_bytes) return error.WorkspaceTooSmall;
    const ws_base = p.workspace.dl.addr();

    const lse_log2_ptr = ws_base + ws.lse_log2_off;
    const dpsum_ptr = ws_base + ws.dpsum_off;
    const pivot_sum_ptr = ws_base + ws.pivot_sum_off;
    const pivot_key_ptr = ws_base + ws.pivot_key_off;
    const dq_accum_ptr = ws_base + ws.dq_accum_off;
    const dk_accum_ptr = ws_base + ws.dk_accum_off;
    const dk_states_ptr = ws_base + ws.dk_states_off;
    const sched_meta_ptr: u64 = if (ws.has_sched_meta) ws_base + ws.sched_meta_off else 0;

    const cu_q = p.cu_seqlens_q.dl.addr();
    const cu_k = p.cu_seqlens_k.dl.addr();
    const cu_vis_q = p.cu_visible_q.dl.addr();
    const vis_t = p.visibility_bits_t.dl.addr();
    const win_sizes_ptr: u64 = if (p.window_sizes) |t| t.dl.addr() else 0;

    const dqa_st = accumStrides(total_q, ws.accum_rows_q, head_dim, true);
    const dka_st = accumStrides(total_k, ws.accum_rows_k, head_dim, true);
    const l_st = lseStrides(lse_dl, true);
    const fixes_dk = total_q > 0 and total_k > 0;
    const pdl = info.box_columns != 0 and info.pdl != 0;

    const cluster_ctas: u32 = @max(info.cluster_ctas, 1);
    const key_block: u32 = cluster_ctas * info.block_n;
    const num_n_blocks: u32 = if (ws.has_sched_meta)
        ws.sched_meta_entries
    else
        sel.varlenBlocks(total_k, num_seq, key_block);

    // 1. Optional scheduler metadata (uses cu_visible_q!)
    if (ws.has_sched_meta) {
        try launchPrepareVarlen(dev_id, mod_idx, .bwd_prepare, sched_meta_ptr, cu_k, cu_vis_q, num_seq, num_n_blocks, stream);
    }

    // 2. Preprocess
    if (total_q > 0) {
        const pre_gx = rowBlocks(total_q, num_seq, 32, true, ws.has_sched_meta);
        try launchBwdPreprocess(
            dev_id,
            mod_idx,
            o_dl,
            do_dl,
            lse_dl,
            lse_log2_ptr,
            dpsum_ptr,
            pivot_sum_ptr,
            pivot_key_ptr,
            dq_accum_ptr,
            dqa_st,
            cu_q,
            total_q,
            num_seq,
            num_head_q,
            pre_gx,
            1,
            true,
            if (fixes_dk) dk_states_ptr else 0,
            if (fixes_dk) @intCast(ws.dk_state_chunks) else 0,
            pdl,
            stream,
        );
    }

    // 3. Main inter-sequence backward
    if (num_n_blocks > 0) {
        const bwd_func = try registry.getAttnFunction(dev_id, mod_idx, .bwd);
        var p_lse2 = lse_log2_ptr;
        var p_dpsum = dpsum_ptr;
        var p_psum = pivot_sum_ptr;
        var p_pkey = pivot_key_ptr;
        var p_dqa = dq_accum_ptr;
        var p_dk = dk_dl.addr();
        var p_dv = dv_dl.addr();
        var p_cu_q = cu_q;
        var p_cu_k = cu_k;
        var p_sq = total_q;
        var p_sk = total_k;
        var p_qpk = qpk;
        var p_scale_log2: f32 = @floatCast(p.softmax_scale * std.math.log2e);
        var p_scale: f32 = @floatCast(p.softmax_scale);
        var p_wl = wl;
        var p_wr = wr;
        const dk_st = tensorStrides3(dk_dl, true);
        const dv_st = tensorStrides3(dv_dl, true);
        var dk_b = dk_st.b;
        var dk_r = dk_st.r;
        var dk_h = dk_st.h;
        var dv_b = dv_st.b;
        var dv_r = dv_st.r;
        var dv_h = dv_st.h;
        var dqa_b = dqa_st.b;
        var dqa_r = dqa_st.r;
        var dqa_h = dqa_st.h;
        var l_b = l_st.b;
        var l_h = l_st.h;
        var p_ns = num_seq;
        var p_sm = sched_meta_ptr;
        var p_vist = vis_t;
        var p_win = win_sizes_ptr;
        var p_l2 = dev.l2_cache_bytes;

        const num_qhead_splits: u32 = if (info.box_columns != 0 and info.cluster_ctas == 0)
            sel.qheadSplits(dev, info, qpk, window, cluster_ctas * num_n_blocks * num_head_kv)
        else
            1;
        const dyn_cluster: [3]u32 = if (num_qhead_splits > 1) .{ 1, num_qhead_splits, 1 } else .{ 1, 1, 1 };

        if (entry.source == .flash_bwd_sm80) {
            const q_st = tensorStrides3(q_dl, true);
            const k_st = tensorStrides3(k_dl, true);
            const v_st = tensorStrides3(v_dl, true);
            const do_st = tensorStrides3(do_dl, true);
            var p_q = q_dl.addr();
            var p_k = k_dl.addr();
            var p_v = v_dl.addr();
            var p_do = do_dl.addr();
            var q_b = q_st.b;
            var q_r = q_st.r;
            var q_h = q_st.h;
            var k_b = k_st.b;
            var k_r = k_st.r;
            var k_h = k_st.h;
            var v_b = v_st.b;
            var v_r = v_st.r;
            var v_h = v_st.h;
            var do_b = do_st.b;
            var do_r = do_st.r;
            var do_h = do_st.h;

            var args: [48]?*anyopaque = undefined;
            const base = [_]?*anyopaque{
                ptrArg(&p_q),          ptrArg(&p_k),     ptrArg(&p_v),    ptrArg(&p_do),
                ptrArg(&p_lse2),       ptrArg(&p_dpsum), ptrArg(&p_psum), ptrArg(&p_pkey),
                ptrArg(&p_dqa),        ptrArg(&p_dk),    ptrArg(&p_dv),   ptrArg(&p_cu_q),
                ptrArg(&p_cu_k),       ptrArg(&p_sq),    ptrArg(&p_sk),   ptrArg(&p_qpk),
                ptrArg(&p_scale_log2), ptrArg(&p_scale), ptrArg(&p_wl),   ptrArg(&p_wr),
                ptrArg(&q_b),          ptrArg(&q_r),     ptrArg(&q_h),    ptrArg(&k_b),
                ptrArg(&k_r),          ptrArg(&k_h),     ptrArg(&v_b),    ptrArg(&v_r),
                ptrArg(&v_h),          ptrArg(&do_b),    ptrArg(&do_r),   ptrArg(&do_h),
                ptrArg(&dk_b),         ptrArg(&dk_r),    ptrArg(&dk_h),   ptrArg(&dv_b),
                ptrArg(&dv_r),         ptrArg(&dv_h),    ptrArg(&dqa_b),  ptrArg(&dqa_r),
                ptrArg(&dqa_h),        ptrArg(&l_b),     ptrArg(&l_h),    ptrArg(&p_ns),
            };
            @memcpy(args[0..base.len], &base);
            var n: usize = base.len;
            if (info.scheduler_metadata != 0) {
                args[n] = ptrArg(&p_sm);
                n += 1;
            }
            args[n] = ptrArg(&p_vist);
            args[n + 1] = ptrArg(&p_win);
            args[n + 2] = ptrArg(&p_l2);
            n += 3;
            try driver.launch(bwd_func, .{
                .grid = .{ cluster_ctas * num_n_blocks, num_head_kv * num_qhead_splits, 1 },
                .block = .{ info.threads, 1, 1 },
                .cluster = dyn_cluster,
                .shared_bytes = info.shared_bytes,
                .pdl = pdl,
            }, &args, stream);
        } else {
            // TMA inter-sequence backward (SM90, SM100)
            var dqa_map = if (info.dq_accum_interleave != 0)
                try tma.encodeDqAccum5D(dq_accum_ptr, num_head_q, ws.accum_rows_q, head_dim, info.block_m, info.dq_accum_box_columns)
            else blk: {
                const box_r: u32 = if (info.dq_accum_box_rows != 0) info.dq_accum_box_rows else info.block_m;
                break :blk try tma.encodeDqAccum4D(dq_accum_ptr, num_head_q, ws.accum_rows_q, head_dim, info.dq_accum_box_columns, box_r);
            };
            var q_map = if (total_q > 0)
                try encodeAttnMap(q_dl, true, info.box_columns, 1, info.block_m, info.swizzle_bytes)
            else
                dqa_map;
            var k_map = if (total_k > 0)
                try encodeAttnMap(k_dl, true, info.box_columns, 1, info.block_n, info.swizzle_bytes)
            else
                dqa_map;
            var v_map = if (total_k > 0)
                try encodeAttnMap(v_dl, true, info.box_columns, 1, info.block_n, info.swizzle_bytes)
            else
                dqa_map;
            var do_map = if (total_q > 0)
                try encodeAttnMap(do_dl, true, info.box_columns, 1, info.block_m, info.swizzle_bytes)
            else
                dqa_map;
            var dk_map: tma.CUtensorMap = undefined;
            var dv_map: tma.CUtensorMap = undefined;
            if (info.dkv_box_rows != 0) {
                dk_map = if (total_k > 0)
                    try encodeAttnMap(dk_dl, true, info.box_columns, 1, info.dkv_box_rows, info.swizzle_bytes)
                else
                    dqa_map;
                dv_map = if (total_k > 0)
                    try encodeAttnMap(dv_dl, true, info.box_columns, 1, info.dkv_box_rows, info.swizzle_bytes)
                else
                    dqa_map;
            }

            var args: [35]?*anyopaque = undefined;
            const base = [_]?*anyopaque{
                ptrArg(&q_map),        ptrArg(&k_map),   ptrArg(&v_map),   ptrArg(&do_map),
                ptrArg(&dqa_map),      ptrArg(&p_lse2),  ptrArg(&p_dpsum), ptrArg(&p_psum),
                ptrArg(&p_pkey),       ptrArg(&p_dk),    ptrArg(&p_dv),    ptrArg(&p_cu_q),
                ptrArg(&p_cu_k),       ptrArg(&p_sq),    ptrArg(&p_sk),    ptrArg(&p_qpk),
                ptrArg(&p_scale_log2), ptrArg(&p_scale), ptrArg(&p_wl),    ptrArg(&p_wr),
                ptrArg(&dk_b),         ptrArg(&dk_r),    ptrArg(&dk_h),    ptrArg(&dv_b),
                ptrArg(&dv_r),         ptrArg(&dv_h),    ptrArg(&l_b),     ptrArg(&l_h),
                ptrArg(&p_ns),
            };
            @memcpy(args[0..base.len], &base);
            var n: usize = base.len;
            if (info.scheduler_metadata != 0) {
                args[n] = ptrArg(&p_sm);
                n += 1;
            }
            if (info.dkv_box_rows != 0) {
                args[n] = ptrArg(&dk_map);
                args[n + 1] = ptrArg(&dv_map);
                n += 2;
            }
            args[n] = ptrArg(&p_vist);
            args[n + 1] = ptrArg(&p_win);
            args[n + 2] = ptrArg(&p_l2);
            n += 3;
            try driver.launch(bwd_func, .{
                .grid = .{ cluster_ctas * num_n_blocks, num_head_kv * num_qhead_splits, 1 },
                .block = .{ info.threads, 1, 1 },
                .cluster = dyn_cluster,
                .shared_bytes = info.shared_bytes,
                .pdl = pdl,
            }, &args, stream);
        }
    }

    // 4. Postprocess
    if (total_q > 0) {
        const post_gx = rowBlocks(total_q, num_seq, 16, true, ws.has_sched_meta);
        const zero_st: Strides3 = .{ .b = 0, .r = 0, .h = 0 };
        try launchBwdPostprocess(
            dev_id,
            mod_idx,
            dq_accum_ptr,
            dq_dl.addr(),
            pivot_sum_ptr,
            pivot_key_ptr,
            q_dl.addr(),
            k_dl.addr(),
            if (fixes_dk) dk_accum_ptr else 0,
            if (fixes_dk) dk_states_ptr else 0,
            cu_q,
            total_q,
            qpk,
            @floatCast(p.softmax_scale),
            dqa_st,
            tensorStrides3(dq_dl, true),
            tensorStrides3(q_dl, true),
            tensorStrides3(k_dl, true),
            if (fixes_dk) dka_st else zero_st,
            l_st,
            num_seq,
            post_gx,
            num_head_q,
            1,
            pdl,
            stream,
        );
    }

    // 5. Fix dK (only if both total_q > 0 and total_k > 0)
    if (fixes_dk) {
        try launchBwdFixDk(
            dev_id,
            mod_idx,
            dk_accum_ptr,
            dk_states_ptr,
            dk_dl,
            num_head_kv,
            @intCast(ws.accum_rows_k),
            @intCast(ws.accum_rows_k),
            head_dim,
            true,
            pdl,
            stream,
        );
    }
}

// ============================================================================
// BindOp descriptors (outputLayouts, workspace policies, workCounts, launch)
// ============================================================================

fn attnFlops(b: u64, sq: u64, sk: u64, hq: u64, d: u64, wl: i64, wr: i64, comptime mult: u64) u64 {
    const raw = mult * b * hq * sq * sk * d;
    return if (wl < 0 and wr == 0) raw / 2 else raw;
}

fn varlenAttnFlops(tq: u64, tk: u64, b: u64, hq: u64, d: u64, wl: i64, wr: i64, comptime mult: u64) u64 {
    const denom = @max(b, 1);
    const raw = mult * hq * tq * (tk / denom) * d;
    return if (wl < 0 and wr == 0) raw / 2 else raw;
}

pub const attn_fwd = struct {
    pub const Params = AttnFwdParams;
    pub const extent_scalar_fields: []const []const u8 = &.{ "max_seqlen_q", "max_seqlen_k" };
    pub const layout_branches = .{
        .cu_seqlens_q = bind.LayoutBranch.presence,
    };

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            return sel.attnFwdWorkspaceBytes(
                dev,
                @intCast(w.b),
                @intCast(w.sq),
                @intCast(w.sk),
                @intCast(w.hq),
                @intCast(w.hkv),
                @intCast(w.d),
                w.varlen,
                @intCast(w.max_sq),
                @intCast(w.max_sk),
                @intCast(w.wl),
                @intCast(w.wr),
            );
        }

        pub fn boundBytes(eval: anytype, w: anytype) @TypeOf(eval.*).Extent {
            if (w.varlen) {
                return eval.add(eval.alignUp(eval.mul(w.sq, eval.constant(8)), 256), eval.constant(512));
            }
            const tiles = eval.mul(eval.mul(w.b, w.hq), eval.ceilDiv(w.sq, eval.constant(64)));
            const res = eval.max(tiles, eval.mul(eval.constant(16), eval.deviceSmCount()));
            const split_bytes = eval.mul(
                eval.mul(res, eval.constant(4096)),
                eval.add(eval.divFloor(w.d, eval.constant(8)), eval.constant(1)),
            );
            const total_raw = eval.add(eval.add(eval.mul(tiles, eval.constant(4)), eval.constant(16)), split_bytes);
            return eval.add(eval.alignUp(total_raw, 256), eval.constant(512));
        }
    };

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OpOutputLayoutArgs(@TypeOf(eval.*), @This()),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.q);
        try eval.requireSameCudaDevice(args.q, args.k);
        try eval.requireSameCudaDevice(args.q, args.v);
        try eval.requireElementIn(args.q, &.{ .bf16, .f16 });
        try eval.requireElementIn(args.k, &.{ .bf16, .f16 });
        try eval.requireElementIn(args.v, &.{ .bf16, .f16 });
        const dev = eval.deviceOf(args.q);
        const dt = eval.elementOf(args.q);

        if (args.cu_seqlens_q) |cu_q| {
            try eval.requireRank(args.q, 3);
            try eval.requireRank(args.k, 3);
            try eval.requireRank(args.v, 3);
            try eval.requireRank(cu_q, 1);
            try eval.requireElement(cu_q, .i32, error.InvalidDtype);
            try eval.requireSameCudaDevice(args.q, cu_q);
            if (args.cu_seqlens_k) |cu_k| {
                try eval.requireRank(cu_k, 1);
                try eval.requireElement(cu_k, .i32, error.InvalidDtype);
                try eval.requireSameCudaDevice(args.q, cu_k);
            }
            const tq = eval.axis(args.q, 0);
            const tk = eval.axis(args.k, 0);
            const hq = eval.axis(args.q, 1);
            const hkv = eval.axis(args.k, 1);
            const d = eval.axis(args.q, 2);
            const b = eval.sub(eval.axis(cu_q, 0), eval.constant(1));
            const ws = try eval.deviceWorkspace(Workspace, .{
                .b = b,
                .sq = tq,
                .sk = tk,
                .hq = hq,
                .hkv = hkv,
                .d = d,
                .varlen = true,
                .max_sq = args.max_seqlen_q,
                .max_sk = args.max_seqlen_k,
                .wl = args.window_left,
                .wr = args.window_right,
            }, dev);
            return .{
                .out = eval.matchingShape(args.q, dt, .contiguous),
                .lse = eval.buffer(&.{ hq, tq }, .f32, dev, .contiguous),
                .workspace = ws,
            };
        }

        try eval.requireRank(args.q, 4);
        try eval.requireRank(args.k, 4);
        try eval.requireRank(args.v, 4);
        const b = eval.axis(args.q, 0);
        const sq = eval.axis(args.q, 1);
        const sk = eval.axis(args.k, 1);
        const hq = eval.axis(args.q, 2);
        const hkv = eval.axis(args.k, 2);
        const d = eval.axis(args.q, 3);
        const ws = try eval.deviceWorkspace(Workspace, .{
            .b = b,
            .sq = sq,
            .sk = sk,
            .hq = hq,
            .hkv = hkv,
            .d = d,
            .varlen = false,
            .max_sq = args.max_seqlen_q,
            .max_sk = args.max_seqlen_k,
            .wl = args.window_left,
            .wr = args.window_right,
        }, dev);
        return .{
            .out = eval.matchingShape(args.q, dt, .contiguous),
            .lse = eval.buffer(&.{ b, hq, sq }, .f32, dev, .contiguous),
            .workspace = ws,
        };
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        const varlen = p.q.dl.ndim == 3;
        const flops = if (varlen) blk: {
            const b: u64 = if (p.cu_seqlens_q) |c| c.dl.dim(0) - 1 else 1;
            break :blk varlenAttnFlops(p.q.dl.dim(0), p.k.dl.dim(0), b, p.q.dl.dim(1), p.q.dl.dim(2), p.window_left, p.window_right, 4);
        } else attnFlops(p.q.dl.dim(0), p.q.dl.dim(1), p.k.dl.dim(1), p.q.dl.dim(2), p.q.dl.dim(3), p.window_left, p.window_right, 4);
        const read_bytes = p.q.dl.nbytes() + p.k.dl.nbytes() + p.v.dl.nbytes() +
            bind.optionalBytesDL(p.cu_seqlens_q) + bind.optionalBytesDL(p.cu_seqlens_k);
        const write_bytes = p.out.dl.nbytes() + p.lse.dl.nbytes();
        return .{
            .flop_count = flops,
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = .bf16_tensor_core,
        };
    }

    pub const launch = launchAttnFwd;
};

pub const attn_bwd = struct {
    pub const Params = AttnBwdParams;
    pub const extent_scalar_fields: []const []const u8 = &.{ "max_seqlen_q", "max_seqlen_k" };
    pub const layout_branches = .{
        .cu_seqlens_q = bind.LayoutBranch.presence,
    };

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            return sel.attnBwdWorkspaceBytes(
                dev,
                @intCast(w.b),
                @intCast(w.sq),
                @intCast(w.sk),
                @intCast(w.hq),
                @intCast(w.hkv),
                @intCast(w.d),
                w.varlen,
                @intCast(w.max_sq),
                @intCast(w.max_sk),
                @intCast(w.wl),
                @intCast(w.wr),
            );
        }

        pub fn boundBytes(eval: anytype, w: anytype) @TypeOf(eval.*).Extent {
            const rows_q = if (w.varlen) w.sq else eval.mul(w.b, w.sq);
            const rows_k = if (w.varlen) w.sk else eval.mul(w.b, w.sk);
            const accum_pad = if (w.varlen)
                eval.add(eval.constant(256), eval.mul(eval.constant(8), w.b))
            else
                eval.constant(256);

            const lse_elems = eval.add(eval.mul(w.hq, rows_q), eval.constant(256));
            const pivot_stride = eval.alignUp(lse_elems, 4);
            const accum_rows_q = eval.add(rows_q, accum_pad);
            const accum_rows_k = eval.add(rows_k, accum_pad);
            const dq_accum_elems = eval.mul(eval.mul(w.hq, accum_rows_q), w.d);
            const dk_half_elems = eval.mul(eval.mul(w.hkv, accum_rows_k), w.d);
            const state_chunks = eval.ceilDiv(
                eval.mul(eval.mul(w.hkv, accum_rows_k), eval.divFloor(w.d, eval.constant(8))),
                eval.constant(4),
            );

            const lse_bytes = eval.alignUp(eval.mul(lse_elems, eval.constant(4)), 256);
            const pivot_bytes = eval.alignUp(eval.mul(pivot_stride, eval.constant(8)), 256);
            const dq_bytes = eval.alignUp(eval.mul(dq_accum_elems, eval.constant(4)), 256);
            const dkv_accum_bytes = eval.alignUp(eval.mul(dk_half_elems, eval.constant(8)), 256);
            const dk_fix_bytes = eval.alignUp(
                eval.add(eval.mul(dk_half_elems, eval.constant(4)), eval.mul(state_chunks, eval.constant(16))),
                256,
            );
            const base = eval.add(
                eval.add(eval.mul(lse_bytes, eval.constant(2)), pivot_bytes),
                eval.add(dq_bytes, eval.max(dkv_accum_bytes, dk_fix_bytes)),
            );
            if (w.varlen) {
                return eval.add(base, eval.alignUp(eval.mul(rows_k, eval.constant(8)), 256));
            }
            return base;
        }
    };

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OpOutputLayoutArgs(@TypeOf(eval.*), @This()),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.q);
        try eval.requireSameCudaDevice(args.q, args.k);
        try eval.requireSameCudaDevice(args.q, args.v);
        try eval.requireSameCudaDevice(args.q, args.out);
        try eval.requireSameCudaDevice(args.q, args.dout);
        try eval.requireSameCudaDevice(args.q, args.lse);
        try eval.requireElementIn(args.q, &.{ .bf16, .f16 });
        try eval.requireElement(args.lse, .f32, error.InvalidDtype);
        const dev = eval.deviceOf(args.q);
        const dt = eval.elementOf(args.q);

        if (args.cu_seqlens_q) |cu_q| {
            try eval.requireRank(args.q, 3);
            try eval.requireRank(args.k, 3);
            try eval.requireRank(args.v, 3);
            try eval.requireRank(cu_q, 1);
            try eval.requireElement(cu_q, .i32, error.InvalidDtype);
            try eval.requireSameCudaDevice(args.q, cu_q);
            if (args.cu_seqlens_k) |cu_k| {
                try eval.requireRank(cu_k, 1);
                try eval.requireElement(cu_k, .i32, error.InvalidDtype);
                try eval.requireSameCudaDevice(args.q, cu_k);
            }
            const tq = eval.axis(args.q, 0);
            const tk = eval.axis(args.k, 0);
            const hq = eval.axis(args.q, 1);
            const hkv = eval.axis(args.k, 1);
            const d = eval.axis(args.q, 2);
            const b = eval.sub(eval.axis(cu_q, 0), eval.constant(1));
            const ws = try eval.deviceWorkspace(Workspace, .{
                .b = b,
                .sq = tq,
                .sk = tk,
                .hq = hq,
                .hkv = hkv,
                .d = d,
                .varlen = true,
                .max_sq = args.max_seqlen_q,
                .max_sk = args.max_seqlen_k,
                .wl = args.window_left,
                .wr = args.window_right,
            }, dev);
            return .{
                .dq = eval.matchingShape(args.q, dt, .contiguous),
                .dk = eval.matchingShape(args.k, dt, .contiguous),
                .dv = eval.matchingShape(args.v, dt, .contiguous),
                .workspace = ws,
            };
        }

        try eval.requireRank(args.q, 4);
        try eval.requireRank(args.k, 4);
        try eval.requireRank(args.v, 4);
        const b = eval.axis(args.q, 0);
        const sq = eval.axis(args.q, 1);
        const sk = eval.axis(args.k, 1);
        const hq = eval.axis(args.q, 2);
        const hkv = eval.axis(args.k, 2);
        const d = eval.axis(args.q, 3);
        const ws = try eval.deviceWorkspace(Workspace, .{
            .b = b,
            .sq = sq,
            .sk = sk,
            .hq = hq,
            .hkv = hkv,
            .d = d,
            .varlen = false,
            .max_sq = args.max_seqlen_q,
            .max_sk = args.max_seqlen_k,
            .wl = args.window_left,
            .wr = args.window_right,
        }, dev);
        return .{
            .dq = eval.matchingShape(args.q, dt, .contiguous),
            .dk = eval.matchingShape(args.k, dt, .contiguous),
            .dv = eval.matchingShape(args.v, dt, .contiguous),
            .workspace = ws,
        };
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        const varlen = p.q.dl.ndim == 3;
        const flops = if (varlen) blk: {
            const b: u64 = if (p.cu_seqlens_q) |c| c.dl.dim(0) - 1 else 1;
            break :blk varlenAttnFlops(p.q.dl.dim(0), p.k.dl.dim(0), b, p.q.dl.dim(1), p.q.dl.dim(2), p.window_left, p.window_right, 10);
        } else attnFlops(p.q.dl.dim(0), p.q.dl.dim(1), p.k.dl.dim(1), p.q.dl.dim(2), p.q.dl.dim(3), p.window_left, p.window_right, 10);
        const read_bytes = p.q.dl.nbytes() + p.k.dl.nbytes() + p.v.dl.nbytes() +
            p.out.dl.nbytes() + p.dout.dl.nbytes() + p.lse.dl.nbytes() +
            bind.optionalBytesDL(p.cu_seqlens_q) + bind.optionalBytesDL(p.cu_seqlens_k);
        const write_bytes = p.dq.dl.nbytes() + p.dk.dl.nbytes() + p.dv.dl.nbytes();
        return .{
            .flop_count = flops,
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = .bf16_tensor_core,
        };
    }

    pub const launch = launchAttnBwd;
};

pub const prepare_inter_seq_meta = struct {
    pub const Params = PrepareInterSeqMetaParams;

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OpOutputLayoutArgs(@TypeOf(eval.*), @This()),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.cu_seqlens_q);
        try eval.requireSameCudaDevice(args.cu_seqlens_q, args.cu_seqlens_k);
        try eval.requireSameCudaDevice(args.cu_seqlens_q, args.visibility_bits);
        try eval.requireRank(args.cu_seqlens_q, 1);
        try eval.requireRank(args.cu_seqlens_k, 1);
        try eval.requireRank(args.visibility_bits, 2);
        try eval.requireElement(args.cu_seqlens_q, .i32, error.InvalidDtype);
        try eval.requireElement(args.cu_seqlens_k, .i32, error.InvalidDtype);
        try eval.requireElement(args.visibility_bits, .i32, error.InvalidDtype);

        const dev = eval.deviceOf(args.cu_seqlens_q);
        const nseq_plus_1 = eval.axis(args.cu_seqlens_q, 0);
        const nseq = eval.sub(nseq_plus_1, eval.constant(1));
        const nwords = eval.ceilDiv(nseq, eval.constant(32));
        return .{
            .visibility_bits_t = eval.buffer(&.{ nseq, nwords }, .i32, dev, .contiguous),
            .cu_visible_k = eval.buffer(&.{nseq_plus_1}, .i32, dev, .contiguous),
            .cu_visible_q = eval.buffer(&.{nseq_plus_1}, .i32, dev, .contiguous),
        };
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        return .{
            .flop_count = 0,
            .read_bytes = p.cu_seqlens_q.dl.nbytes() + p.cu_seqlens_k.dl.nbytes() + p.visibility_bits.dl.nbytes(),
            .write_bytes = p.visibility_bits_t.dl.nbytes() + p.cu_visible_k.dl.nbytes() + p.cu_visible_q.dl.nbytes(),
            .compute_unit = .none,
        };
    }

    pub const launch = launchPrepareInterSeqMeta;
};

pub const inter_seq_attn_fwd = struct {
    pub const Params = InterSeqAttnFwdParams;

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            return sel.interSeqFwdWorkspaceBytes(
                dev,
                @intCast(w.num_seq),
                @intCast(w.tq),
                @intCast(w.tk),
                @intCast(w.hq),
                @intCast(w.hkv),
                @intCast(w.d),
            );
        }

        pub fn boundBytes(eval: anytype, w: anytype) @TypeOf(eval.*).Extent {
            const capacity = eval.mul(w.tq, eval.divExact(w.hq, w.hkv));
            const bt_bytes = eval.mul(
                eval.constant(4),
                eval.add(eval.constant(16), eval.mul(eval.constant(32), capacity)),
            );
            const seq_bytes = eval.add(eval.mul(eval.constant(68), w.num_seq), eval.constant(512));
            const d_eff = eval.min(w.d, eval.constant(256));
            const per_cta = eval.add(
                eval.mul(eval.constant(8192), eval.add(eval.divFloor(d_eff, eval.constant(8)), eval.constant(1))),
                eval.constant(4),
            );
            const split_bytes = eval.mul(eval.mul(eval.constant(4), eval.deviceSmCount()), per_cta);
            return eval.add(eval.add(bt_bytes, seq_bytes), eval.add(split_bytes, eval.constant(1024)));
        }
    };

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OpOutputLayoutArgs(@TypeOf(eval.*), @This()),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.q);
        try eval.requireSameCudaDevice(args.q, args.k);
        try eval.requireSameCudaDevice(args.q, args.v);
        try eval.requireSameCudaDevice(args.q, args.cu_seqlens_q);
        try eval.requireSameCudaDevice(args.q, args.cu_seqlens_k);
        try eval.requireSameCudaDevice(args.q, args.visibility_bits);
        try eval.requireSameCudaDevice(args.q, args.cu_visible_k);
        try eval.requireRank(args.q, 3);
        try eval.requireRank(args.k, 3);
        try eval.requireRank(args.v, 3);
        try eval.requireRank(args.cu_seqlens_q, 1);
        try eval.requireElementIn(args.q, &.{ .bf16, .f16 });
        const dev = eval.deviceOf(args.q);
        const dt = eval.elementOf(args.q);
        const tq = eval.axis(args.q, 0);
        const tk = eval.axis(args.k, 0);
        const hq = eval.axis(args.q, 1);
        const hkv = eval.axis(args.k, 1);
        const d = eval.axis(args.q, 2);
        const num_seq = eval.sub(eval.axis(args.cu_seqlens_q, 0), eval.constant(1));
        const ws = try eval.deviceWorkspace(Workspace, .{
            .num_seq = num_seq,
            .tq = tq,
            .tk = tk,
            .hq = hq,
            .hkv = hkv,
            .d = d,
        }, dev);
        return .{
            .out = eval.matchingShape(args.q, dt, .contiguous),
            .lse = eval.buffer(&.{ hq, tq }, .f32, dev, .contiguous),
            .workspace = ws,
        };
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        const num_seq = p.cu_seqlens_q.dl.dim(0) - 1;
        const flops = varlenAttnFlops(p.q.dl.dim(0), p.k.dl.dim(0), num_seq, p.q.dl.dim(1), p.q.dl.dim(2), p.window_left, p.window_right, 4);
        const read_bytes = p.q.dl.nbytes() + p.k.dl.nbytes() + p.v.dl.nbytes() +
            p.cu_seqlens_q.dl.nbytes() + p.cu_seqlens_k.dl.nbytes() +
            p.visibility_bits.dl.nbytes() + p.cu_visible_k.dl.nbytes() +
            bind.optionalBytesDL(p.window_sizes);
        const write_bytes = p.out.dl.nbytes() + p.lse.dl.nbytes();
        return .{
            .flop_count = flops,
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = .bf16_tensor_core,
        };
    }

    pub const launch = launchInterSeqAttnFwd;
};

pub const inter_seq_attn_bwd = struct {
    pub const Params = InterSeqAttnBwdParams;

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            return sel.interSeqBwdWorkspaceBytes(
                dev,
                @intCast(w.num_seq),
                @intCast(w.tq),
                @intCast(w.tk),
                @intCast(w.hq),
                @intCast(w.hkv),
                @intCast(w.d),
            );
        }

        pub fn boundBytes(eval: anytype, w: anytype) @TypeOf(eval.*).Extent {
            const padding = eval.add(eval.constant(256), eval.mul(eval.constant(8), w.num_seq));
            const lse_elems = eval.add(eval.mul(w.hq, w.tq), eval.constant(256));
            const pivot_stride = eval.alignUp(lse_elems, 4);
            const accum_rows_q = eval.add(w.tq, padding);
            const accum_rows_k = eval.add(w.tk, padding);
            const dq_accum_elems = eval.mul(eval.mul(w.hq, accum_rows_q), w.d);
            const dk_half_elems = eval.mul(eval.mul(w.hkv, accum_rows_k), w.d);
            const state_chunks = eval.ceilDiv(
                eval.mul(eval.mul(w.hkv, accum_rows_k), eval.divFloor(w.d, eval.constant(8))),
                eval.constant(4),
            );

            const lse_bytes = eval.alignUp(eval.mul(lse_elems, eval.constant(4)), 256);
            const pivot_bytes = eval.alignUp(eval.mul(pivot_stride, eval.constant(8)), 256);
            const dq_bytes = eval.alignUp(eval.mul(dq_accum_elems, eval.constant(4)), 256);
            const dk_fix_bytes = eval.alignUp(
                eval.add(eval.mul(dk_half_elems, eval.constant(4)), eval.mul(state_chunks, eval.constant(16))),
                256,
            );
            const sched_bytes = eval.alignUp(eval.mul(w.tk, eval.constant(8)), 256);
            return eval.add(
                eval.add(eval.mul(lse_bytes, eval.constant(2)), pivot_bytes),
                eval.add(eval.add(dq_bytes, dk_fix_bytes), sched_bytes),
            );
        }
    };

    pub fn outputLayouts(
        eval: anytype,
        args: bind.OpOutputLayoutArgs(@TypeOf(eval.*), @This()),
    ) !bind.OutputLayouts(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.q);
        try eval.requireSameCudaDevice(args.q, args.k);
        try eval.requireSameCudaDevice(args.q, args.v);
        try eval.requireSameCudaDevice(args.q, args.out);
        try eval.requireSameCudaDevice(args.q, args.dout);
        try eval.requireSameCudaDevice(args.q, args.lse);
        try eval.requireSameCudaDevice(args.q, args.cu_seqlens_q);
        try eval.requireSameCudaDevice(args.q, args.cu_seqlens_k);
        try eval.requireSameCudaDevice(args.q, args.visibility_bits_t);
        try eval.requireSameCudaDevice(args.q, args.cu_visible_q);
        try eval.requireRank(args.q, 3);
        try eval.requireRank(args.k, 3);
        try eval.requireRank(args.v, 3);
        try eval.requireRank(args.cu_seqlens_q, 1);
        try eval.requireElementIn(args.q, &.{ .bf16, .f16 });
        try eval.requireElement(args.lse, .f32, error.InvalidDtype);
        const dev = eval.deviceOf(args.q);
        const dt = eval.elementOf(args.q);
        const tq = eval.axis(args.q, 0);
        const tk = eval.axis(args.k, 0);
        const hq = eval.axis(args.q, 1);
        const hkv = eval.axis(args.k, 1);
        const d = eval.axis(args.q, 2);
        const num_seq = eval.sub(eval.axis(args.cu_seqlens_q, 0), eval.constant(1));
        const ws = try eval.deviceWorkspace(Workspace, .{
            .num_seq = num_seq,
            .tq = tq,
            .tk = tk,
            .hq = hq,
            .hkv = hkv,
            .d = d,
        }, dev);
        return .{
            .dq = eval.matchingShape(args.q, dt, .contiguous),
            .dk = eval.matchingShape(args.k, dt, .contiguous),
            .dv = eval.matchingShape(args.v, dt, .contiguous),
            .workspace = ws,
        };
    }

    pub fn workCounts(p: Params) bind.WorkCounts {
        const num_seq = p.cu_seqlens_q.dl.dim(0) - 1;
        const flops = varlenAttnFlops(p.q.dl.dim(0), p.k.dl.dim(0), num_seq, p.q.dl.dim(1), p.q.dl.dim(2), p.window_left, p.window_right, 10);
        const read_bytes = p.q.dl.nbytes() + p.k.dl.nbytes() + p.v.dl.nbytes() +
            p.out.dl.nbytes() + p.dout.dl.nbytes() + p.lse.dl.nbytes() +
            p.cu_seqlens_q.dl.nbytes() + p.cu_seqlens_k.dl.nbytes() +
            p.visibility_bits_t.dl.nbytes() + p.cu_visible_q.dl.nbytes() +
            bind.optionalBytesDL(p.window_sizes);
        const write_bytes = p.dq.dl.nbytes() + p.dk.dl.nbytes() + p.dv.dl.nbytes();
        return .{
            .flop_count = flops,
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = .bf16_tensor_core,
        };
    }

    pub const launch = launchInterSeqAttnBwd;
};
