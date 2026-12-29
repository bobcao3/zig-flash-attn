const configs = @import("configs");
const std = @import("std");
const host = @import("host");
const types = host.device_table;
const bind = host.layout;
const kernel_abi = configs.kernel_abi;
const selection = @import("root.zig").selection;
const Strides3 = @import("root.zig").Strides3;
const tensorStrides3 = @import("root.zig").tensorStrides3;
const lseStrides = @import("root.zig").lseStrides;
const accumStrides = @import("root.zig").accumStrides;
const encodeAttnMap = @import("root.zig").encodeAttnMap;
const rowBlocks = @import("root.zig").rowBlocks;
const launchPrepareVarlen = @import("root.zig").launchPrepareVarlen;
const launchBwdPreprocess = @import("root.zig").launchBwdPreprocess;
const launchBwdPostprocess = @import("root.zig").launchBwdPostprocess;
const launchBwdFixDk = @import("root.zig").launchBwdFixDk;
const launchInterSeqBlockTable = @import("root.zig").launchInterSeqBlockTable;
const varlenAttnFlops = @import("root.zig").varlenAttnFlops;
const fwdSlot = @import("root.zig").fwdSlot;
const submit = @import("root.zig").submit;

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

pub const PrepareInterSeqMetaParams = struct {
    cu_seqlens_q: bind.Tensor,
    cu_seqlens_k: bind.Tensor,
    visibility_bits: bind.Tensor,
    visibility_bits_t: bind.MutTensor,
    cu_visible_k: bind.MutTensor,
    cu_visible_q: bind.MutTensor,
};

pub const prepare_inter_seq_meta = struct {
    pub const Params = PrepareInterSeqMetaParams;

    pub fn layouts(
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

    pub const Exec = struct {
        cu_q_dl: *const bind.DLTensor,
        num_seq: u32,
        meta_mod: u16,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        const cu_q_dl = p.cu_seqlens_q.dl;
        const num_seq: u32 = @intCast(cu_q_dl.dim(0) - 1);
        if (num_seq == 0) return null;

        const dev = env.dev;
        const meta_mod = try selection.selectInterSeqMetaModule(dev);
        return .{
            .cu_q_dl = cu_q_dl,
            .num_seq = num_seq,
            .meta_mod = meta_mod,
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const cu_q_dl = exec.cu_q_dl;
        const num_seq = exec.num_seq;
        const meta_mod = exec.meta_mod;
        // 1. inter_sequence_transpose
        {
            const words = types.ceilDiv(num_seq, 32);
            const p_vis = p.visibility_bits.dl.addr();
            const p_vist = p.visibility_bits_t.dl.addr();
            const p_ns = num_seq;
            try submit(ctx, meta_mod, .inter_seq_transpose, .{
                .grid = .{ types.ceilDiv(words * words, 8), 1, 1 },
                .block = .{ 256, 1, 1 },
            }, .{
                .visibility_bits = p_vis,
                .visibility_bits_t = p_vist,
                .count = p_ns,
            });
        }

        // 2. inter_sequence_count_visible_tokens
        {
            const p_vis = p.visibility_bits.dl.addr();
            const p_vist = p.visibility_bits_t.dl.addr();
            const p_cu_q = cu_q_dl.addr();
            const p_cu_k = p.cu_seqlens_k.dl.addr();
            const p_cvk = p.cu_visible_k.dl.addr();
            const p_cvq = p.cu_visible_q.dl.addr();
            const p_ns = num_seq;
            try submit(ctx, meta_mod, .inter_seq_count, .{
                .grid = .{ 1, 1, 1 },
                .block = .{ 1024, 1, 1 },
            }, .{
                .visibility_bits = p_vis,
                .visibility_bits_t = p_vist,
                .cu_seqlens_q = p_cu_q,
                .cu_seqlens_k = p_cu_k,
                .cu_visible_k = p_cvk,
                .cu_visible_q = p_cvq,
                .count = p_ns,
            });
        }
    }
};

const Request = struct { num_seq: u32, tq: u32, tk: u32, hq: u32, hkv: u32, d: u32, budget: u64 = std.math.maxInt(u64), bps: u32 = 1 };
pub const inter_seq_attn_fwd = struct {
    pub const Params = InterSeqAttnFwdParams;

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            const selected = select(dev, .{ .num_seq = @intCast(w.num_seq), .tq = @intCast(w.tq), .tk = @intCast(w.tk), .hq = @intCast(w.hq), .hkv = @intCast(w.hkv), .d = @intCast(w.d) }) catch return 0;
            return selected.ws.total_bytes;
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

    pub fn layouts(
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
            .out = eval.matchingShape(args.q, dt, .last_axis_contiguous),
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

    const Selected = struct { choice: selection.InterSeqFwdChoice, ws: selection.InterSeqFwdWorkspaceLayout };
    fn select(dev: types.DeviceInfo, req: Request) !Selected {
        const choice = try selection.selectInterSeqFwd(dev, req.d, if (req.hkv > 0) req.hq / req.hkv else 1);
        const info = types.attn_modules[choice.mod_idx].launch;
        const ws = selection.computeInterSeqFwdWorkspace(dev, info, choice.persistent, choice.packing, req.num_seq, req.tq, req.d, dev.sm_count * @max(req.bps, 1), req.budget);
        if (req.budget < ws.total_bytes) return error.WorkspaceTooSmall;
        return .{ .ws = ws, .choice = choice };
    }
    pub const Exec = struct {
        q_dl: *const bind.DLTensor,
        k_dl: *const bind.DLTensor,
        v_dl: *const bind.DLTensor,
        o_dl: *const bind.DLTensor,
        lse_dl: *const bind.DLTensor,
        total_q: u32,
        total_k: u32,
        num_head_q: u32,
        num_head_kv: u32,
        head_dim: u32,
        num_seq: u32,
        qpk: u32,
        wl: i32,
        wr: i32,
        dev: types.DeviceInfo,
        choice: selection.InterSeqFwdChoice,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        const q_dl = p.q.dl;
        const k_dl = p.k.dl;
        const v_dl = p.v.dl;
        const o_dl = p.out.dl;
        const lse_dl = p.lse.dl;
        const total_q: u32 = @intCast(q_dl.dim(0));
        if (total_q == 0) return null;

        const total_k: u32 = @intCast(k_dl.dim(0));
        const num_head_q: u32 = @intCast(q_dl.dim(1));
        const num_head_kv: u32 = @intCast(k_dl.dim(1));
        const head_dim: u32 = @intCast(q_dl.dim(2));
        const num_seq: u32 = @intCast(p.cu_seqlens_q.dl.dim(0) - 1);
        if (num_head_kv == 0 or num_head_q % num_head_kv != 0) return error.InvalidShape;
        const qpk = num_head_q / num_head_kv;
        const wl: i32 = @intCast(p.window_left);
        const wr: i32 = @intCast(p.window_right);

        const dev = env.dev;
        const choice = (try select(dev, .{ .num_seq = num_seq, .tq = total_q, .tk = total_k, .hq = num_head_q, .hkv = num_head_kv, .d = head_dim, .budget = env.workspace.bytes })).choice;
        return .{
            .q_dl = q_dl,
            .k_dl = k_dl,
            .v_dl = v_dl,
            .o_dl = o_dl,
            .lse_dl = lse_dl,
            .total_q = total_q,
            .total_k = total_k,
            .num_head_q = num_head_q,
            .num_head_kv = num_head_kv,
            .head_dim = head_dim,
            .num_seq = num_seq,
            .qpk = qpk,
            .wl = wl,
            .wr = wr,
            .dev = dev,
            .choice = choice,
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const q_dl = exec.q_dl;
        const k_dl = exec.k_dl;
        const v_dl = exec.v_dl;
        const o_dl = exec.o_dl;
        const lse_dl = exec.lse_dl;
        const total_q = exec.total_q;
        const total_k = exec.total_k;
        const num_head_q = exec.num_head_q;
        const num_head_kv = exec.num_head_kv;
        const head_dim = exec.head_dim;
        const num_seq = exec.num_seq;
        const qpk = exec.qpk;
        const wl = exec.wl;
        const wr = exec.wr;
        const dev = exec.dev;
        const choice = exec.choice;
        const entry = types.attn_modules[choice.mod_idx];
        const info = entry.launch;

        const bps = try ctx.occupancy(fwdSlot(choice.mod_idx), info.threads, info.shared_bytes);
        const resident_ctas: u32 = dev.sm_count * @max(bps, 1);
        const ws = (try select(dev, .{ .num_seq = num_seq, .tq = total_q, .tk = total_k, .hq = num_head_q, .hkv = num_head_kv, .d = head_dim, .budget = ctx.workspace().bytes, .bps = bps })).ws;
        const ws_base = ctx.workspace().ptr;

        const win_sizes_ptr: u64 = if (p.window_sizes) |t| t.dl.addr() else 0;
        const cu_q = p.cu_seqlens_q.dl.addr();
        const cu_k = p.cu_seqlens_k.dl.addr();
        const vis = p.visibility_bits.dl.addr();
        const cvk = p.cu_visible_k.dl.addr();
        const seq_rec_ptr = ws_base + ws.sequence_records_off;
        const split_counters_ptr: u64 = if (ws.o_accum_splits > 0) ws_base + ws.split_counters_off else 0;

        // 1. Build block table (always from unpacked persistent instance when persistent).
        try launchInterSeqBlockTable(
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
            ctx,
        );

        const q_st = tensorStrides3(q_dl, true);
        const k_st = tensorStrides3(k_dl, true);
        const v_st = tensorStrides3(v_dl, true);
        const o_st = tensorStrides3(o_dl, true);
        const l_st = lseStrides(lse_dl, true);
        const sec_heads = selection.sectionHeads(dev, num_head_q, num_head_kv, head_dim, total_k);
        const p_scale_log2: f32 = @floatCast(p.softmax_scale * std.math.log2e);
        const p_wl = wl;
        const p_wr = wr;
        const p_cu_q = cu_q;
        const p_cu_k = cu_k;
        const p_vis = vis;
        const p_win = win_sizes_ptr;
        const p_sr = seq_rec_ptr;
        const p_o = o_dl.addr();
        const p_lse = lse_dl.addr();
        const q_r = q_st.r;
        const q_h = q_st.h;
        const k_r = k_st.r;
        const k_h = k_st.h;
        const v_r = v_st.r;
        const v_h = v_st.h;
        const o_r = o_st.r;
        const o_h = o_st.h;
        const l_h = l_st.h;
        const p_ns = num_seq;
        const p_nh = num_head_q;
        const p_qpk = qpk;

        if (!choice.persistent) {
            // Single-tile SM80 hd256 inter-sequence (34 params)
            const p_q = q_dl.addr();
            const p_k = k_dl.addr();
            const p_v = v_dl.addr();
            const p_sq = total_q;
            const p_sk = total_k;
            const q_b: u64 = 0;
            const k_b: u64 = 0;
            const v_b: u64 = 0;
            const o_b: u64 = 0;
            const heads = @max(@as(u32, 1), sec_heads / choice.packing);
            const sections = (num_head_q / choice.packing) / heads;
            const l_b: u64 = 0;
            const p_bt = ws_base;
            const p_l2 = dev.l2_cache_bytes;
            try submit(ctx, choice.mod_idx, .fwd, .{
                .grid = .{ ws.capacity * heads, sections, 1 },
                .block = .{ info.threads, 1, 1 },
                .shared_bytes = info.shared_bytes,
                .pdl = false,
            }, .{
                .q = p_q,
                .k = p_k,
                .v = p_v,
                .o = p_o,
                .lse = p_lse,
                .cu_seqlens_q = p_cu_q,
                .cu_seqlens_k = p_cu_k,
                .seqlen_q = p_sq,
                .seqlen_k = p_sk,
                .qhead_per_kvhead = p_qpk,
                .softmax_scale_log2 = p_scale_log2,
                .window_size_left = p_wl,
                .window_size_right = p_wr,
                .q_batch_stride = q_b,
                .q_row_stride = q_r,
                .q_head_stride = q_h,
                .k_batch_stride = k_b,
                .k_row_stride = k_r,
                .k_head_stride = k_h,
                .v_batch_stride = v_b,
                .v_row_stride = v_r,
                .v_head_stride = v_h,
                .o_batch_stride = o_b,
                .o_row_stride = o_r,
                .o_head_stride = o_h,
                .lse_batch_stride = l_b,
                .lse_head_stride = l_h,
                .num_batch = p_ns,
                .visibility_bits = p_vis,
                .window_sizes = p_win,
                .block_table = p_bt,
                .sequence_records = p_sr,
                .num_head = p_nh,
                .l2_bytes = p_l2,
            });
            return;
        }

        // Persistent inter-sequence forward (34 params)
        const bt0 = ws_base + ws.block_table_m64_off;
        const bt1 = ws_base + ws.block_table_m128_off;
        const bt2 = ws_base + ws.block_table_m192_off;
        const bt3 = ws_base + ws.block_table_m256_off;
        const p_sec = sec_heads;
        const p_cap = ws.capacity;
        const p_oacc: u64 = if (ws.o_accum_splits > 0) ws_base + ws.o_accum_off else 0;
        const p_ospl = ws.o_accum_splits;
        const p_nsm = dev.sm_count;

        const grid_x: u32 = if (info.scheduling_mode == .clc) blk: {
            const blocks = selection.varlenBlocks(total_q * choice.packing, num_seq, info.block_m);
            const extra: u32 = if (ws.o_accum_splits > 0) 3 * resident_ctas else 0;
            break :blk blocks * (num_head_q / choice.packing) + extra;
        } else resident_ctas;

        if (entry.source == .flash_fwd_persistent_sm80) {
            const p_q = q_dl.addr();
            const p_k = k_dl.addr();
            const p_v = v_dl.addr();
            try submit(ctx, choice.mod_idx, .fwd, .{
                .grid = .{ grid_x, 1, 1 },
                .block = .{ info.threads, 1, 1 },
                .shared_bytes = info.shared_bytes,
                .pdl = false,
            }, .{
                .q = p_q,
                .k = p_k,
                .v = p_v,
                .o = p_o,
                .lse = p_lse,
                .q_row_stride = q_r,
                .q_head_stride = q_h,
                .k_row_stride = k_r,
                .k_head_stride = k_h,
                .v_row_stride = v_r,
                .v_head_stride = v_h,
                .o_row_stride = o_r,
                .o_head_stride = o_h,
                .lse_head_stride = l_h,
                .cu_seqlens_q = p_cu_q,
                .cu_seqlens_k = p_cu_k,
                .visibility_bits = p_vis,
                .window_sizes = p_win,
                .window_size_left = p_wl,
                .window_size_right = p_wr,
                .softmax_scale_log2 = p_scale_log2,
                .num_sequences = p_ns,
                .num_head = p_nh,
                .qhead_per_kvhead = p_qpk,
                .block_table_m64 = bt0,
                .block_table_m128 = bt1,
                .block_table_m192 = bt2,
                .block_table_m256 = bt3,
                .sequence_records = p_sr,
                .section_heads = p_sec,
                .table_capacity = p_cap,
                .o_accum = p_oacc,
                .o_accum_splits = p_ospl,
                .num_sm = p_nsm,
            });
            return;
        }

        // TMA persistent (SM90, SM100, SM120): q_map, k_map, v_map + strides still passed!
        const q_rows = info.q_box_rows;
        const q_map = try encodeAttnMap(ctx, q_dl, true, info.box_columns, choice.packing, q_rows / choice.packing, info.swizzle_bytes);
        const k_map = if (total_k > 0)
            try encodeAttnMap(ctx, k_dl, true, info.box_columns, 1, info.block_n, info.swizzle_bytes)
        else
            q_map;
        const v_map = if (total_k > 0)
            try encodeAttnMap(ctx, v_dl, true, info.box_columns, 1, info.block_n, info.swizzle_bytes)
        else
            q_map;

        try submit(ctx, choice.mod_idx, .fwd, .{
            .grid = .{ grid_x, 1, 1 },
            .block = .{ info.threads, 1, 1 },
            .shared_bytes = info.shared_bytes,
            .pdl = info.pdl != 0,
        }, .{
            .q_map = q_map,
            .k_map = k_map,
            .v_map = v_map,
            .o = p_o,
            .lse = p_lse,
            .q_row_stride = q_r,
            .q_head_stride = q_h,
            .k_row_stride = k_r,
            .k_head_stride = k_h,
            .v_row_stride = v_r,
            .v_head_stride = v_h,
            .o_row_stride = o_r,
            .o_head_stride = o_h,
            .lse_head_stride = l_h,
            .cu_seqlens_q = p_cu_q,
            .cu_seqlens_k = p_cu_k,
            .visibility_bits = p_vis,
            .window_sizes = p_win,
            .window_size_left = p_wl,
            .window_size_right = p_wr,
            .softmax_scale_log2 = p_scale_log2,
            .num_sequences = p_ns,
            .num_head = p_nh,
            .qhead_per_kvhead = p_qpk,
            .block_table_m64 = bt0,
            .block_table_m128 = bt1,
            .block_table_m192 = bt2,
            .block_table_m256 = bt3,
            .sequence_records = p_sr,
            .section_heads = p_sec,
            .table_capacity = p_cap,
            .o_accum = p_oacc,
            .o_accum_splits = p_ospl,
            .num_sm = p_nsm,
        });
    }
};

pub const inter_seq_attn_bwd = struct {
    const Selected = struct { mod_idx: u16, ws: selection.InterSeqBwdWorkspaceLayout };
    fn select(dev: types.DeviceInfo, req: Request) !Selected {
        const idx = try selection.selectInterSeqBwd(dev, req.d);
        const ws = selection.computeInterSeqBwdWorkspace(types.attn_modules[idx].launch, req.num_seq, req.tq, req.tk, req.hq, req.hkv, req.d);
        if (req.budget < ws.total_bytes) return error.WorkspaceTooSmall;
        return .{ .ws = ws, .mod_idx = idx };
    }
    pub const Params = InterSeqAttnBwdParams;

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            const selected = select(dev, .{ .num_seq = @intCast(w.num_seq), .tq = @intCast(w.tq), .tk = @intCast(w.tk), .hq = @intCast(w.hq), .hkv = @intCast(w.hkv), .d = @intCast(w.d) }) catch return 0;
            return selected.ws.total_bytes;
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

    pub fn layouts(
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

    pub const Exec = struct {
        q_dl: *const bind.DLTensor,
        k_dl: *const bind.DLTensor,
        v_dl: *const bind.DLTensor,
        o_dl: *const bind.DLTensor,
        do_dl: *const bind.DLTensor,
        lse_dl: *const bind.DLTensor,
        dq_dl: *const bind.DLTensor,
        dk_dl: *const bind.DLTensor,
        dv_dl: *const bind.DLTensor,
        total_q: u32,
        total_k: u32,
        num_head_q: u32,
        num_head_kv: u32,
        head_dim: u32,
        num_seq: u32,
        qpk: u32,
        wl: i32,
        wr: i32,
        window: selection.Window,
        dev: types.DeviceInfo,
        mod_idx: u16,
        entry: types.AttnModuleEntry,
        info: types.AttnLaunch,
        ws: selection.InterSeqBwdWorkspaceLayout,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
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
        if (total_q == 0 and total_k == 0) return null;

        const num_head_q: u32 = @intCast(q_dl.dim(1));
        const num_head_kv: u32 = @intCast(k_dl.dim(1));
        const head_dim: u32 = @intCast(q_dl.dim(2));
        const num_seq: u32 = @intCast(p.cu_seqlens_q.dl.dim(0) - 1);
        if (num_head_kv == 0 or num_head_q % num_head_kv != 0) return error.InvalidShape;
        const qpk = num_head_q / num_head_kv;
        const wl: i32 = @intCast(p.window_left);
        const wr: i32 = @intCast(p.window_right);
        const window: selection.Window = .{ .left = wl, .right = wr };

        const dev = env.dev;
        const selected = try select(dev, .{ .num_seq = num_seq, .tq = total_q, .tk = total_k, .hq = num_head_q, .hkv = num_head_kv, .d = head_dim, .budget = env.workspace.bytes });
        const mod_idx = selected.mod_idx;
        const entry = types.attn_modules[mod_idx];
        const info = entry.launch;
        const ws = selected.ws;
        if (env.workspace.bytes < ws.total_bytes) return error.WorkspaceTooSmall;
        return .{
            .q_dl = q_dl,
            .k_dl = k_dl,
            .v_dl = v_dl,
            .o_dl = o_dl,
            .do_dl = do_dl,
            .lse_dl = lse_dl,
            .dq_dl = dq_dl,
            .dk_dl = dk_dl,
            .dv_dl = dv_dl,
            .total_q = total_q,
            .total_k = total_k,
            .num_head_q = num_head_q,
            .num_head_kv = num_head_kv,
            .head_dim = head_dim,
            .num_seq = num_seq,
            .qpk = qpk,
            .wl = wl,
            .wr = wr,
            .window = window,
            .dev = dev,
            .mod_idx = mod_idx,
            .entry = entry,
            .info = info,
            .ws = ws,
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const q_dl = exec.q_dl;
        const k_dl = exec.k_dl;
        const v_dl = exec.v_dl;
        const o_dl = exec.o_dl;
        const do_dl = exec.do_dl;
        const lse_dl = exec.lse_dl;
        const dq_dl = exec.dq_dl;
        const dk_dl = exec.dk_dl;
        const dv_dl = exec.dv_dl;
        const total_q = exec.total_q;
        const total_k = exec.total_k;
        const num_head_q = exec.num_head_q;
        const num_head_kv = exec.num_head_kv;
        const head_dim = exec.head_dim;
        const num_seq = exec.num_seq;
        const qpk = exec.qpk;
        const wl = exec.wl;
        const wr = exec.wr;
        const window = exec.window;
        const dev = exec.dev;
        const mod_idx = exec.mod_idx;
        const entry = exec.entry;
        const info = exec.info;
        const ws = exec.ws;
        const ws_base = ctx.workspace().ptr;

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
            selection.varlenBlocks(total_k, num_seq, key_block);

        // 1. Optional scheduler metadata (uses cu_visible_q!)
        if (ws.has_sched_meta) {
            try launchPrepareVarlen(mod_idx, .bwd_prepare, sched_meta_ptr, cu_k, cu_vis_q, num_seq, num_n_blocks, ctx);
        }

        // 2. Preprocess
        if (total_q > 0) {
            const pre_gx = rowBlocks(total_q, num_seq, 32, true, ws.has_sched_meta);
            try launchBwdPreprocess(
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
                ctx,
            );
        }

        // 3. Main inter-sequence backward
        if (num_n_blocks > 0) {
            const p_lse2 = lse_log2_ptr;
            const p_dpsum = dpsum_ptr;
            const p_psum = pivot_sum_ptr;
            const p_pkey = pivot_key_ptr;
            const p_dqa = dq_accum_ptr;
            const p_dk = dk_dl.addr();
            const p_dv = dv_dl.addr();
            const p_cu_q = cu_q;
            const p_cu_k = cu_k;
            const p_sq = total_q;
            const p_sk = total_k;
            const p_qpk = qpk;
            const p_scale_log2: f32 = @floatCast(p.softmax_scale * std.math.log2e);
            const p_scale: f32 = @floatCast(p.softmax_scale);
            const p_wl = wl;
            const p_wr = wr;
            const dk_st = tensorStrides3(dk_dl, true);
            const dv_st = tensorStrides3(dv_dl, true);
            const dk_b = dk_st.b;
            const dk_r = dk_st.r;
            const dk_h = dk_st.h;
            const dv_b = dv_st.b;
            const dv_r = dv_st.r;
            const dv_h = dv_st.h;
            const dqa_b = dqa_st.b;
            const dqa_r = dqa_st.r;
            const dqa_h = dqa_st.h;
            const l_b = l_st.b;
            const l_h = l_st.h;
            const p_ns = num_seq;
            const p_sm = sched_meta_ptr;
            const p_vist = vis_t;
            const p_win = win_sizes_ptr;
            const p_l2 = dev.l2_cache_bytes;

            const num_qhead_splits: u32 = if (info.box_columns != 0 and info.cluster_ctas == 0)
                selection.qheadSplits(dev, info, qpk, window, cluster_ctas * num_n_blocks * num_head_kv)
            else
                1;
            const dyn_cluster: [3]u32 = if (num_qhead_splits > 1) .{ 1, num_qhead_splits, 1 } else .{ 1, 1, 1 };

            if (entry.source == .flash_bwd_sm80) {
                const q_st = tensorStrides3(q_dl, true);
                const k_st = tensorStrides3(k_dl, true);
                const v_st = tensorStrides3(v_dl, true);
                const do_st = tensorStrides3(do_dl, true);
                const p_q = q_dl.addr();
                const p_k = k_dl.addr();
                const p_v = v_dl.addr();
                const p_do = do_dl.addr();
                const q_b = q_st.b;
                const q_r = q_st.r;
                const q_h = q_st.h;
                const k_b = k_st.b;
                const k_r = k_st.r;
                const k_h = k_st.h;
                const v_b = v_st.b;
                const v_r = v_st.r;
                const v_h = v_st.h;
                const do_b = do_st.b;
                const do_r = do_st.r;
                const do_h = do_st.h;

                try submit(ctx, mod_idx, .bwd, .{
                    .grid = .{ cluster_ctas * num_n_blocks, num_head_kv * num_qhead_splits, 1 },
                    .block = .{ info.threads, 1, 1 },
                    .cluster = dyn_cluster,
                    .shared_bytes = info.shared_bytes,
                    .pdl = pdl,
                }, .{
                    .q = p_q,
                    .k = p_k,
                    .v = p_v,
                    .do = p_do,
                    .lse_log2 = p_lse2,
                    .dpsum = p_dpsum,
                    .pivot_sum = p_psum,
                    .pivot_key = p_pkey,
                    .dq_accum = p_dqa,
                    .dk = p_dk,
                    .dv = p_dv,
                    .cu_seqlens_q = p_cu_q,
                    .cu_seqlens_k = p_cu_k,
                    .seqlen_q = p_sq,
                    .seqlen_k = p_sk,
                    .qhead_per_kvhead = p_qpk,
                    .softmax_scale_log2 = p_scale_log2,
                    .softmax_scale = p_scale,
                    .window_size_left = p_wl,
                    .window_size_right = p_wr,
                    .q_batch_stride = q_b,
                    .q_row_stride = q_r,
                    .q_head_stride = q_h,
                    .k_batch_stride = k_b,
                    .k_row_stride = k_r,
                    .k_head_stride = k_h,
                    .v_batch_stride = v_b,
                    .v_row_stride = v_r,
                    .v_head_stride = v_h,
                    .do_batch_stride = do_b,
                    .do_row_stride = do_r,
                    .do_head_stride = do_h,
                    .dk_batch_stride = dk_b,
                    .dk_row_stride = dk_r,
                    .dk_head_stride = dk_h,
                    .dv_batch_stride = dv_b,
                    .dv_row_stride = dv_r,
                    .dv_head_stride = dv_h,
                    .dq_accum_batch_stride = dqa_b,
                    .dq_accum_row_stride = dqa_r,
                    .dq_accum_head_stride = dqa_h,
                    .lse_batch_stride = l_b,
                    .lse_head_stride = l_h,
                    .num_batch = p_ns,
                    .scheduler_metadata = p_sm,
                    .visibility_bits = p_vist,
                    .window_sizes = p_win,
                    .l2_bytes = p_l2,
                });
            } else {
                // TMA inter-sequence backward (SM90, SM100)
                const dqa_map = if (info.dq_accum_interleave != 0)
                    try ctx.encodeTmaDqAccum5D(dq_accum_ptr, num_head_q, ws.accum_rows_q, head_dim, info.block_m, info.dq_accum_box_columns)
                else blk: {
                    const box_r: u32 = if (info.dq_accum_box_rows != 0) info.dq_accum_box_rows else info.block_m;
                    break :blk try ctx.encodeTmaDqAccum4D(dq_accum_ptr, num_head_q, ws.accum_rows_q, head_dim, info.dq_accum_box_columns, box_r);
                };
                const q_map = if (total_q > 0)
                    try encodeAttnMap(ctx, q_dl, true, info.box_columns, 1, info.block_m, info.swizzle_bytes)
                else
                    dqa_map;
                const k_map = if (total_k > 0)
                    try encodeAttnMap(ctx, k_dl, true, info.box_columns, 1, info.block_n, info.swizzle_bytes)
                else
                    dqa_map;
                const v_map = if (total_k > 0)
                    try encodeAttnMap(ctx, v_dl, true, info.box_columns, 1, info.block_n, info.swizzle_bytes)
                else
                    dqa_map;
                const do_map = if (total_q > 0)
                    try encodeAttnMap(ctx, do_dl, true, info.box_columns, 1, info.block_m, info.swizzle_bytes)
                else
                    dqa_map;
                var dk_map: kernel_abi.TensorMap = undefined;
                var dv_map: kernel_abi.TensorMap = undefined;
                if (info.dkv_box_rows != 0) {
                    dk_map = if (total_k > 0)
                        try encodeAttnMap(ctx, dk_dl, true, info.box_columns, 1, info.dkv_box_rows, info.swizzle_bytes)
                    else
                        dqa_map;
                    dv_map = if (total_k > 0)
                        try encodeAttnMap(ctx, dv_dl, true, info.box_columns, 1, info.dkv_box_rows, info.swizzle_bytes)
                    else
                        dqa_map;
                }

                try submit(ctx, mod_idx, .bwd, .{
                    .grid = .{ cluster_ctas * num_n_blocks, num_head_kv * num_qhead_splits, 1 },
                    .block = .{ info.threads, 1, 1 },
                    .cluster = dyn_cluster,
                    .shared_bytes = info.shared_bytes,
                    .pdl = pdl,
                }, .{
                    .q_map = q_map,
                    .k_map = k_map,
                    .v_map = v_map,
                    .do_map = do_map,
                    .dq_accum_map = dqa_map,
                    .lse_log2 = p_lse2,
                    .dpsum = p_dpsum,
                    .pivot_sum = p_psum,
                    .pivot_key = p_pkey,
                    .dk = p_dk,
                    .dv = p_dv,
                    .cu_seqlens_q = p_cu_q,
                    .cu_seqlens_k = p_cu_k,
                    .seqlen_q = p_sq,
                    .seqlen_k = p_sk,
                    .qhead_per_kvhead = p_qpk,
                    .softmax_scale_log2 = p_scale_log2,
                    .softmax_scale = p_scale,
                    .window_size_left = p_wl,
                    .window_size_right = p_wr,
                    .dk_batch_stride = dk_b,
                    .dk_row_stride = dk_r,
                    .dk_head_stride = dk_h,
                    .dv_batch_stride = dv_b,
                    .dv_row_stride = dv_r,
                    .dv_head_stride = dv_h,
                    .lse_batch_stride = l_b,
                    .lse_head_stride = l_h,
                    .num_batch = p_ns,
                    .scheduler_metadata = p_sm,
                    .dk_map = dk_map,
                    .dv_map = dv_map,
                    .visibility_bits = p_vist,
                    .window_sizes = p_win,
                    .l2_bytes = p_l2,
                });
            }
        }

        // 4. Postprocess
        if (total_q > 0) {
            const post_gx = rowBlocks(total_q, num_seq, 16, true, ws.has_sched_meta);
            const zero_st: Strides3 = .{ .b = 0, .r = 0, .h = 0 };
            try launchBwdPostprocess(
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
                ctx,
            );
        }

        // 5. Fix dK (only if both total_q > 0 and total_k > 0)
        if (fixes_dk) {
            try launchBwdFixDk(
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
                ctx,
            );
        }
    }
};
