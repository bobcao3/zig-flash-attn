const configs = @import("configs");
const std = @import("std");
const host = @import("host");
const types = host.device_table;
const bind = host.layout;
const kernel_abi = configs.kernel_abi;
const selection = @import("root.zig").selection;
const Strides3 = @import("root.zig").Strides3;
const LseStrides = @import("root.zig").LseStrides;
const tensorStrides3 = @import("root.zig").tensorStrides3;
const lseStrides = @import("root.zig").lseStrides;
const accumStrides = @import("root.zig").accumStrides;
const encodeAttnMap = @import("root.zig").encodeAttnMap;
const rowBlocks = @import("root.zig").rowBlocks;
const launchPrepareVarlen = @import("root.zig").launchPrepareVarlen;
const launchBwdClear = @import("root.zig").launchBwdClear;
const launchBwdPreprocess = @import("root.zig").launchBwdPreprocess;
const launchBwdPostprocess = @import("root.zig").launchBwdPostprocess;
const launchBwdFixDk = @import("root.zig").launchBwdFixDk;
const attnFlops = @import("root.zig").attnFlops;
const varlenAttnFlops = @import("root.zig").varlenAttnFlops;
const submit = @import("root.zig").submit;

pub const AttnBwdParams = struct {
    q: bind.Tensor,
    k: bind.Tensor,
    v: bind.Tensor,
    out: bind.Tensor,
    dout: bind.Tensor,
    lse: bind.Tensor,
    cu_seqlens_q: ?bind.Tensor,
    cu_seqlens_k: ?bind.Tensor,
    max_seqlen_q: host.Dim,
    max_seqlen_k: host.Dim,
    softmax_scale: f64,
    window_left: i64,
    window_right: i64,
    dq: bind.MutTensor,
    dk: bind.MutTensor,
    dv: bind.MutTensor,
    workspace: bind.MutTensor,
};

pub const attn_bwd = struct {
    pub const Params = AttnBwdParams;
    pub const layout_branches = .{
        .cu_seqlens_q = bind.LayoutBranch.presence,
    };

    const Request = struct {
        facts: selection.ShapeFacts,
        window: selection.Window,
        budget: u64,
    };
    const Selected = struct { mod_idx: u16, ws: selection.BwdWorkspaceLayout };
    fn select(dev: types.DeviceInfo, req: Request) !Selected {
        const idx = try selection.selectAttnBwd(dev, req.facts, req.window, req.budget);
        const info = types.attn_modules[idx].launch;
        const ws = selection.computeBwdWorkspace(dev, info, req.facts, req.window, req.budget);
        if (ws.total_bytes > req.budget) return if (req.budget == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
        return .{ .mod_idx = idx, .ws = ws };
    }
    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            const req: Request = .{ .facts = selection.ShapeFacts.init(w.varlen, @intCast(w.b), @intCast(w.sq), @intCast(w.sk), @intCast(w.hq), @intCast(w.hkv), @intCast(w.d), @intCast(w.max_sq), @intCast(w.max_sk)), .window = .{ .left = @intCast(w.wl), .right = @intCast(w.wr) }, .budget = std.math.maxInt(u64) };
            const selected = select(dev, req) catch return 0;
            return selected.ws.total_bytes;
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
        varlen: bool,
        dev: types.DeviceInfo,
        row_q: u32,
        row_k: u32,
        num_head_q: u32,
        num_head_kv: u32,
        head_dim: u32,
        batch: u32,
        qpk: u32,
        wl: i32,
        wr: i32,
        window: selection.Window,
        mod_idx: u16,
        entry: types.AttnModuleEntry,
        info: types.AttnLaunch,
        ws: selection.BwdWorkspaceLayout,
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
        const varlen = q_dl.ndim == 3;

        const dev = env.dev;

        const row_q: u32 = @intCast(if (varlen) q_dl.dim(0) else q_dl.dim(1));
        const row_k: u32 = @intCast(if (varlen) k_dl.dim(0) else k_dl.dim(1));
        if (row_q == 0 and row_k == 0) return null;

        const num_head_q: u32 = @intCast(if (varlen) q_dl.dim(1) else q_dl.dim(2));
        const num_head_kv: u32 = @intCast(if (varlen) k_dl.dim(1) else k_dl.dim(2));
        const head_dim: u32 = @intCast(if (varlen) q_dl.dim(2) else q_dl.dim(3));
        const batch: u32 = if (varlen)
            @intCast(p.cu_seqlens_q.?.dl.dim(0) - 1)
        else
            @intCast(q_dl.dim(0));
        if (num_head_kv == 0 or num_head_q % num_head_kv != 0) return error.InvalidShape;
        const qpk = num_head_q / num_head_kv;
        const wl: i32 = @intCast(p.window_left);
        const wr: i32 = @intCast(p.window_right);
        const window: selection.Window = .{ .left = wl, .right = wr };
        const facts = selection.ShapeFacts.init(varlen, batch, row_q, row_k, num_head_q, num_head_kv, head_dim, @backingInt(p.max_seqlen_q), @backingInt(p.max_seqlen_k));

        const ws_bytes = env.workspace.bytes;
        const selected = try select(dev, .{ .facts = facts, .window = window, .budget = ws_bytes });
        const mod_idx = selected.mod_idx;
        const entry = types.attn_modules[mod_idx];
        const info = entry.launch;
        const ws = selected.ws;
        if (ws_bytes < ws.total_bytes) return error.WorkspaceTooSmall;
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
            .varlen = varlen,
            .dev = dev,
            .row_q = row_q,
            .row_k = row_k,
            .num_head_q = num_head_q,
            .num_head_kv = num_head_kv,
            .head_dim = head_dim,
            .batch = batch,
            .qpk = qpk,
            .wl = wl,
            .wr = wr,
            .window = window,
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
        const varlen = exec.varlen;
        const dev = exec.dev;
        const row_q = exec.row_q;
        const row_k = exec.row_k;
        const num_head_q = exec.num_head_q;
        const num_head_kv = exec.num_head_kv;
        const head_dim = exec.head_dim;
        const batch = exec.batch;
        const qpk = exec.qpk;
        const wl = exec.wl;
        const wr = exec.wr;
        const window = exec.window;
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
            selection.varlenBlocks(row_k, batch, key_block)
        else
            types.ceilDiv(row_k, key_block);

        const dqa_st = accumStrides(row_q, ws.accum_rows_q, head_dim, varlen);
        const dka_st = accumStrides(row_k, ws.accum_rows_k, head_dim, varlen);
        const l_st = lseStrides(lse_dl, varlen);
        const pdl = info.pdl != 0;

        // 1. Optional clear for head-split dkv_accum
        if (ws.use_dkv_accum) {
            const clear_chunks: u32 = @intCast(ws.dk_half_elems / 2);
            try launchBwdClear(mod_idx, dkv_or_dk_fix_ptr, clear_chunks, ctx);
        }

        // 2. Optional varlen scheduler metadata
        if (ws.has_sched_meta) {
            try launchPrepareVarlen(mod_idx, .bwd_prepare, sched_meta_ptr, cu_k, cu_q, batch, num_n_blocks, ctx);
        }

        // 3. Preprocess
        if (row_q > 0) {
            const pre_gx = rowBlocks(row_q, batch, 32, varlen, ws.has_sched_meta);
            const pre_dks = if (ws.use_dk_fix) dk_states_ptr else 0;
            const pre_dksc: u32 = if (ws.use_dk_fix) @intCast(ws.dk_state_chunks) else 0;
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
                row_q,
                batch,
                num_head_q,
                pre_gx,
                grid_z,
                varlen,
                pre_dks,
                pre_dksc,
                pdl,
                ctx,
            );
        }

        const p_lse2 = lse_log2_ptr;
        const p_dpsum = dpsum_ptr;
        const p_psum = pivot_sum_ptr;
        const p_pkey = pivot_key_ptr;
        const p_dqa = dq_accum_ptr;
        const p_dk = if (ws.use_dkv_accum) dkv_or_dk_fix_ptr else dk_dl.addr();
        const p_dv = if (ws.use_dkv_accum) dkv_or_dk_fix_ptr + ws.dk_half_elems * 4 else dv_dl.addr();
        const p_cu_q = cu_q;
        const p_cu_k = cu_k;
        const p_sq = row_q;
        const p_sk = row_k;
        const p_qpk = qpk;
        const p_scale_log2: f32 = @floatCast(p.softmax_scale * std.math.log2e);
        const p_scale: f32 = @floatCast(p.softmax_scale);
        const p_wl = wl;
        const p_wr = wr;
        const dk_st = if (ws.use_dkv_accum) dka_st else tensorStrides3(dk_dl, varlen);
        const dv_st = if (ws.use_dkv_accum) dka_st else tensorStrides3(dv_dl, varlen);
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
        const p_nb = batch;
        const p_sm = sched_meta_ptr;
        const p_l2 = dev.l2_cache_bytes;

        const num_qhead_splits: u32 = if (info.cluster_ctas == 0)
            selection.qheadSplits(dev, info, qpk, window, cluster_ctas * num_n_blocks * num_head_kv * grid_z)
        else
            1;
        const main_gx: u32 = cluster_ctas * num_n_blocks * ws.head_splits;
        const main_gy: u32 = num_head_kv * num_qhead_splits;
        const dyn_cluster: [3]u32 = if (num_qhead_splits > 1) .{ 1, num_qhead_splits, 1 } else .{ 1, 1, 1 };

        // 4. Main backward kernel(s)
        if (info.dq_block_m != 0) {
            // SM100 hd256 split: flash_attn_bwd_dq FIRST, then flash_attn_bwd (dKdV).
            const q_map = try encodeAttnMap(ctx, q_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes);
            const k_map = if (row_k > 0)
                try encodeAttnMap(ctx, k_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
            else
                q_map;
            const v_map = if (row_k > 0)
                try encodeAttnMap(ctx, v_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
            else
                q_map;
            const do_map = try encodeAttnMap(ctx, do_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes);

            const dq_st = tensorStrides3(dq_dl, varlen);
            const k_st = tensorStrides3(k_dl, varlen);
            const p_dq = dq_dl.addr();
            const p_k = k_dl.addr();
            const dq_b = dq_st.b;
            const dq_r = dq_st.r;
            const dq_h = dq_st.h;
            const k_b = k_st.b;
            const k_r = k_st.r;
            const k_h = k_st.h;

            if (row_q > 0) {
                const dq_blocks = if (varlen) selection.varlenBlocks(row_q, batch, info.dq_block_m) else types.ceilDiv(row_q, info.dq_block_m);
                try submit(ctx, mod_idx, .bwd_dq, .{
                    .grid = .{ 2 * dq_blocks, num_head_q, grid_z },
                    .block = .{ info.threads, 1, 1 },
                    .shared_bytes = info.shared_bytes,
                    .pdl = pdl,
                }, .{
                    .q_map = q_map,
                    .k_map = k_map,
                    .v_map = v_map,
                    .do_map = do_map,
                    .lse_log2 = p_lse2,
                    .dpsum = p_dpsum,
                    .pivot_sum = p_psum,
                    .pivot_key = p_pkey,
                    .dq = p_dq,
                    .k = p_k,
                    .cu_seqlens_q = p_cu_q,
                    .cu_seqlens_k = p_cu_k,
                    .seqlen_q = p_sq,
                    .seqlen_k = p_sk,
                    .qhead_per_kvhead = p_qpk,
                    .softmax_scale_log2 = p_scale_log2,
                    .softmax_scale = p_scale,
                    .window_size_left = p_wl,
                    .window_size_right = p_wr,
                    .dq_batch_stride = dq_b,
                    .dq_row_stride = dq_r,
                    .dq_head_stride = dq_h,
                    .k_batch_stride = k_b,
                    .k_row_stride = k_r,
                    .k_head_stride = k_h,
                    .lse_batch_stride = l_b,
                    .lse_head_stride = l_h,
                    .num_batch = p_nb,
                    .l2_bytes = p_l2,
                });
            }

            if (num_n_blocks > 0) {
                try submit(ctx, mod_idx, .bwd, .{
                    .grid = .{ 2 * num_n_blocks, num_head_kv, grid_z },
                    .block = .{ info.threads, 1, 1 },
                    .shared_bytes = info.shared_bytes,
                    .pdl = pdl,
                }, .{
                    .q_map = q_map,
                    .k_map = k_map,
                    .v_map = v_map,
                    .do_map = do_map,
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
                    .num_batch = p_nb,
                    .l2_bytes = p_l2,
                });
            }
            return; // SM100 hd256 skips postprocess, fix_dk, clear.
        }

        if (num_n_blocks > 0) {
            if (entry.source == .flash_bwd_sm80) {
                const q_st = tensorStrides3(q_dl, varlen);
                const k_st = tensorStrides3(k_dl, varlen);
                const v_st = tensorStrides3(v_dl, varlen);
                const do_st = tensorStrides3(do_dl, varlen);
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
                    .grid = .{ main_gx, main_gy, grid_z },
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
                    .num_batch = p_nb,
                    .scheduler_metadata = p_sm,
                    .l2_bytes = p_l2,
                });
            } else if (entry.source == .flash_bwd_sm120 and info.bulk_reduce == 0) {
                const q_map = try encodeAttnMap(ctx, q_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes);
                const k_map = if (row_k > 0)
                    try encodeAttnMap(ctx, k_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
                else
                    q_map;
                const v_map = if (row_k > 0)
                    try encodeAttnMap(ctx, v_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
                else
                    q_map;
                const do_map = try encodeAttnMap(ctx, do_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes);

                try submit(ctx, mod_idx, .bwd, .{
                    .grid = .{ main_gx, main_gy, grid_z },
                    .block = .{ info.threads, 1, 1 },
                    .cluster = dyn_cluster,
                    .shared_bytes = info.shared_bytes,
                    .pdl = pdl,
                }, .{
                    .q_map = q_map,
                    .k_map = k_map,
                    .v_map = v_map,
                    .do_map = do_map,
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
                    .num_batch = p_nb,
                    .scheduler_metadata = p_sm,
                    .l2_bytes = p_l2,
                });
            } else {
                // bulk_reduce == 1 (SM120, SM90, SM100 1-CTA/2-CTA hd64..128)
                const dqa_map = if (info.dq_accum_interleave != 0)
                    try ctx.encodeTmaDqAccum5D(dq_accum_ptr, num_head_q, ws.accum_rows_q, head_dim, info.block_m, info.dq_accum_box_columns)
                else blk: {
                    const box_r: u32 = if (info.dq_accum_box_rows != 0) info.dq_accum_box_rows else info.block_m;
                    break :blk try ctx.encodeTmaDqAccum4D(dq_accum_ptr, num_head_q, ws.accum_rows_q, head_dim, info.dq_accum_box_columns, box_r);
                };
                const q_map = if (row_q > 0)
                    try encodeAttnMap(ctx, q_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes)
                else
                    dqa_map;
                const k_map = if (row_k > 0)
                    try encodeAttnMap(ctx, k_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
                else
                    dqa_map;
                const v_map = if (row_k > 0)
                    try encodeAttnMap(ctx, v_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
                else
                    dqa_map;
                const do_map = if (row_q > 0)
                    try encodeAttnMap(ctx, do_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes)
                else
                    dqa_map;
                var dk_map: kernel_abi.TensorMap = undefined;
                var dv_map: kernel_abi.TensorMap = undefined;
                if (info.dkv_box_rows != 0) {
                    dk_map = if (row_k > 0)
                        try encodeAttnMap(ctx, dk_dl, varlen, info.box_columns, 1, info.dkv_box_rows, info.swizzle_bytes)
                    else
                        dqa_map;
                    dv_map = if (row_k > 0)
                        try encodeAttnMap(ctx, dv_dl, varlen, info.box_columns, 1, info.dkv_box_rows, info.swizzle_bytes)
                    else
                        dqa_map;
                }

                try submit(ctx, mod_idx, .bwd, .{
                    .grid = .{ main_gx, main_gy, grid_z },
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
                    .num_batch = p_nb,
                    .scheduler_metadata = p_sm,
                    .dk_map = dk_map,
                    .dv_map = dv_map,
                    .l2_bytes = p_l2,
                });
            }
        }

        // 5. Postprocess (dQ convert + pivot scatter)
        if (row_q > 0) {
            const post_gx = rowBlocks(row_q, batch, 16, varlen, ws.has_sched_meta);
            const zero_st: Strides3 = .{ .b = 0, .r = 0, .h = 0 };
            try launchBwdPostprocess(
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
                ctx,
            );
        }

        // 6. Optional dK/dV postprocess for head_split OR fix_dk
        if (ws.use_dkv_accum) {
            const kv_gx = types.ceilDiv(row_k, 16);
            const zero_st: Strides3 = .{ .b = 0, .r = 0, .h = 0 };
            const zero_lse: LseStrides = .{ .b = 0, .h = 0 };
            // dK
            try launchBwdPostprocess(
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
                ctx,
            );
            // dV
            try launchBwdPostprocess(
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
                ctx,
            );
        } else if (ws.use_dk_fix) {
            const batch_rows: u32 = if (varlen) @intCast(ws.accum_rows_k) else row_k;
            try launchBwdFixDk(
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
                ctx,
            );
        }
    }
};
