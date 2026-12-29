const std = @import("std");
const host = @import("host");
const types = host.device_table;
const bind = host.layout;
const selection = @import("root.zig").selection;
const tensorStrides3 = @import("root.zig").tensorStrides3;
const lseStrides = @import("root.zig").lseStrides;
const encodeAttnMap = @import("root.zig").encodeAttnMap;
const launchPrepareVarlen = @import("root.zig").launchPrepareVarlen;
const attnFlops = @import("root.zig").attnFlops;
const varlenAttnFlops = @import("root.zig").varlenAttnFlops;
const fwdSlot = @import("root.zig").fwdSlot;
const submit = @import("root.zig").submit;

pub const AttnFwdParams = struct {
    q: bind.Tensor,
    k: bind.Tensor,
    v: bind.Tensor,
    cu_seqlens_q: ?bind.Tensor,
    cu_seqlens_k: ?bind.Tensor,
    max_seqlen_q: host.Dim,
    max_seqlen_k: host.Dim,
    softmax_scale: f64,
    window_left: i64,
    window_right: i64,
    out: bind.MutTensor,
    lse: bind.MutTensor,
    workspace: ?bind.MutTensor,
};

pub const attn_fwd = struct {
    pub const Params = AttnFwdParams;
    pub const layout_branches = .{
        .cu_seqlens_q = bind.LayoutBranch.presence,
    };

    pub const Workspace = struct {
        pub fn exactBytes(dev: bind.DeviceInfo, w: anytype) !u64 {
            const req: Request = .{ .facts = selection.ShapeFacts.init(w.varlen, @intCast(w.b), @intCast(w.sq), @intCast(w.sk), @intCast(w.hq), @intCast(w.hkv), @intCast(w.d), @intCast(w.max_sq), @intCast(w.max_sk)), .window = .{ .left = @intCast(w.wl), .right = @intCast(w.wr) }, .budget = std.math.maxInt(u64) };
            const selected = select(dev, req) catch return 0;
            return selected.ws.total_bytes;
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

    pub fn layouts(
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
                .out = eval.matchingShape(args.q, dt, .last_axis_contiguous),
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
            .out = eval.matchingShape(args.q, dt, .last_axis_contiguous),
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

    const Request = struct {
        facts: selection.ShapeFacts,
        window: selection.Window,
        budget: u64,
        bps: ?u32 = null,
    };
    const Selected = struct { mod_idx: u16, ws: selection.FwdWorkspaceLayout };
    fn select(dev: types.DeviceInfo, req: Request) !Selected {
        const idx = try selection.selectAttnFwd(dev, req.facts, req.window, req.bps, req.budget);
        const info = types.attn_modules[idx].launch;
        const ws = selection.computeFwdWorkspace(dev, info, req.facts, req.window, req.bps orelse selection.conservativeBlocksPerSm(dev, info), req.budget);
        if (ws.total_bytes > req.budget) return if (req.budget == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
        return .{ .mod_idx = idx, .ws = ws };
    }
    pub const Exec = struct {
        q_dl: *const bind.DLTensor,
        k_dl: *const bind.DLTensor,
        v_dl: *const bind.DLTensor,
        o_dl: *const bind.DLTensor,
        lse_dl: *const bind.DLTensor,
        varlen: bool,
        dev: types.DeviceInfo,
        row_q: u32,
        row_k: u32,
        num_head_q: u32,
        batch: u32,
        qpk: u32,
        wl: i32,
        wr: i32,
        window: selection.Window,
        facts: selection.ShapeFacts,
        ws_budget: u64,
        ws_base: u64,
        selected: Selected,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        const q_dl = p.q.dl;
        const k_dl = p.k.dl;
        const v_dl = p.v.dl;
        const o_dl = p.out.dl;
        const lse_dl = p.lse.dl;
        const varlen = q_dl.ndim == 3;

        const dev = env.dev;

        const row_q: u32 = @intCast(if (varlen) q_dl.dim(0) else q_dl.dim(1));
        if (row_q == 0) return null;
        const row_k: u32 = @intCast(if (varlen) k_dl.dim(0) else k_dl.dim(1));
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

        const raw_ws = env.workspace;
        const ws_aligned = if (raw_ws.bytes > 0) types.alignUp(raw_ws.ptr, selection.workspace_align) else 0;
        const ws_pad = if (raw_ws.bytes > 0) ws_aligned - raw_ws.ptr else 0;
        const ws_budget = if (raw_ws.bytes > ws_pad) raw_ws.bytes - ws_pad else 0;
        const ws_base = if (ws_budget > 0) ws_aligned else 0;

        const selected = try select(dev, .{ .facts = facts, .window = window, .budget = ws_budget });
        return .{
            .q_dl = q_dl,
            .k_dl = k_dl,
            .v_dl = v_dl,
            .o_dl = o_dl,
            .lse_dl = lse_dl,
            .varlen = varlen,
            .dev = dev,
            .row_q = row_q,
            .row_k = row_k,
            .num_head_q = num_head_q,
            .batch = batch,
            .qpk = qpk,
            .wl = wl,
            .wr = wr,
            .window = window,
            .facts = facts,
            .ws_budget = ws_budget,
            .ws_base = ws_base,
            .selected = selected,
        };
    }
    pub fn run(ctx: host.Context, p: Params, exec: Exec) !void {
        const q_dl = exec.q_dl;
        const k_dl = exec.k_dl;
        const v_dl = exec.v_dl;
        const o_dl = exec.o_dl;
        const lse_dl = exec.lse_dl;
        const varlen = exec.varlen;
        const dev = exec.dev;
        const row_q = exec.row_q;
        const row_k = exec.row_k;
        const num_head_q = exec.num_head_q;
        const batch = exec.batch;
        const qpk = exec.qpk;
        const wl = exec.wl;
        const wr = exec.wr;
        const window = exec.window;
        const facts = exec.facts;
        const ws_budget = exec.ws_budget;
        const ws_base = exec.ws_base;
        const initial = types.attn_modules[exec.selected.mod_idx].launch;
        const chosen = if (initial.split_kv != 0) try select(dev, .{ .facts = facts, .window = window, .budget = ws_budget, .bps = try ctx.occupancy(fwdSlot(exec.selected.mod_idx), initial.threads, initial.shared_bytes) }) else exec.selected;
        const mod_idx = chosen.mod_idx;
        const entry = types.attn_modules[mod_idx];
        const info = entry.launch;
        const ws_layout = chosen.ws;
        const cu_q: u64 = if (p.cu_seqlens_q) |t| t.dl.addr() else 0;
        const cu_k: u64 = if (p.cu_seqlens_k) |t| t.dl.addr() else 0;
        const packed_heads: u32 = if (info.pack_gqa != 0) qpk else 1;
        const num_head_packed: u32 = num_head_q / packed_heads;
        const cluster_ctas: u32 = @max(info.cluster_ctas, 1);
        const cbm: u32 = cluster_ctas * info.block_m;
        const num_m_blocks: u32 = if (ws_layout.has_sched_meta)
            ws_layout.sched_meta_entries
        else if (varlen)
            selection.varlenBlocks(row_q, batch, cbm)
        else
            types.ceilDiv(row_q * packed_heads, cbm);
        const grid_z: u32 = if (varlen) 1 else batch;
        const sched_meta_ptr: u64 = if (ws_layout.has_sched_meta) ws_base + ws_layout.sched_meta_off else 0;
        const sem_ptr: u64 = if (ws_layout.has_semaphore) ws_base + ws_layout.semaphore_off else 0;

        if (ws_layout.has_semaphore) {
            try ctx.memsetD32(sem_ptr, 0, 1);
        }
        if (ws_layout.has_sched_meta) {
            try launchPrepareVarlen(mod_idx, .fwd_prepare, sched_meta_ptr, cu_q, cu_k, batch, num_m_blocks, ctx);
        }
        if (ws_layout.has_split_kv) {
            try ctx.memsetD32(ws_base + ws_layout.split_kv_off, 0, ws_layout.split_plan.tiles);
        }

        const p_o = o_dl.addr();
        const p_lse = lse_dl.addr();
        const p_cu_q = cu_q;
        const p_cu_k = cu_k;
        const p_sq = row_q;
        const p_sk = row_k;
        const p_qpk = qpk;
        const p_scale_log2: f32 = @floatCast(p.softmax_scale * std.math.log2e);
        const p_wl = wl;
        const p_wr = wr;
        const o_st = tensorStrides3(o_dl, varlen);
        const l_st = lseStrides(lse_dl, varlen);
        const o_b = o_st.b;
        const o_r = o_st.r;
        const o_h = o_st.h;
        const l_b = l_st.b;
        const l_h = l_st.h;
        const p_nb = batch;
        const p_nmb = num_m_blocks;
        const p_nhp = num_head_packed;
        const p_sem = sem_ptr;
        const p_sm = sched_meta_ptr;
        const p_l2 = dev.l2_cache_bytes;

        const pdl = info.pdl != 0;

        if (entry.source == .flash_fwd_sm80) {
            const q_st = tensorStrides3(q_dl, varlen);
            const k_st = tensorStrides3(k_dl, varlen);
            const v_st = tensorStrides3(v_dl, varlen);
            const p_q = q_dl.addr();
            const p_k = k_dl.addr();
            const p_v = v_dl.addr();
            const q_b = q_st.b;
            const q_r = q_st.r;
            const q_h = q_st.h;
            const k_b = k_st.b;
            const k_r = k_st.r;
            const k_h = k_st.h;
            const v_b = v_st.b;
            const v_r = v_st.r;
            const v_h = v_st.h;
            const splits: u32 = if (ws_layout.has_split_kv) ws_layout.split_plan.splits else 1;
            const p_oacc: u64 = if (ws_layout.has_split_kv)
                ws_base + ws_layout.split_kv_off + @as(u64, ws_layout.split_plan.counter_words) * 4
            else
                0;
            const p_scnt: u64 = if (ws_layout.has_split_kv) ws_base + ws_layout.split_kv_off else 0;
            const p_nspl = splits;
            const p_oaw = ws_layout.split_plan.o_accum_warps;

            try submit(ctx, mod_idx, .fwd, .{
                .grid = .{ num_m_blocks * splits, num_head_packed, grid_z },
                .block = .{ info.threads, 1, 1 },
                .shared_bytes = info.shared_bytes,
                .pdl = pdl,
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
                .num_batch = p_nb,
                .scheduler_metadata = p_sm,
                .o_accum = p_oacc,
                .split_counters = p_scnt,
                .num_splits = p_nspl,
                .o_accum_warps = p_oaw,
                .l2_bytes = p_l2,
            });
            return;
        }

        // TMA forward paths (SM120, SM90, SM100)
        const q_rows: u32 = if (info.q_box_rows != 0) info.q_box_rows else info.block_m;
        const q_map = try encodeAttnMap(ctx, q_dl, varlen, info.box_columns, packed_heads, q_rows / packed_heads, info.swizzle_bytes);
        const k_map = if (row_k > 0)
            try encodeAttnMap(ctx, k_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
        else
            q_map;
        const v_map = if (row_k > 0)
            try encodeAttnMap(ctx, v_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
        else
            q_map;

        if (entry.source == .flash_fwd_sm120) {
            try submit(ctx, mod_idx, .fwd, .{
                .grid = .{ num_m_blocks, num_head_packed, grid_z },
                .block = .{ info.threads, 1, 1 },
                .shared_bytes = info.shared_bytes,
                .pdl = false,
            }, .{
                .q_map = q_map,
                .k_map = k_map,
                .v_map = v_map,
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
                .o_batch_stride = o_b,
                .o_row_stride = o_r,
                .o_head_stride = o_h,
                .lse_batch_stride = l_b,
                .lse_head_stride = l_h,
                .num_batch = p_nb,
                .scheduler_metadata = p_sm,
                .l2_bytes = p_l2,
            });
            return;
        }

        const tiles: u32 = num_m_blocks * num_head_packed * grid_z;

        if (entry.source == .flash_fwd_sm90) {
            try submit(ctx, mod_idx, .fwd, .{
                .grid = .{ @min(tiles, dev.sm_count), 1, 1 },
                .block = .{ info.threads, 1, 1 },
                .shared_bytes = info.shared_bytes,
                .pdl = pdl,
            }, .{
                .q_map = q_map,
                .k_map = k_map,
                .v_map = v_map,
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
                .num_m_blocks = p_nmb,
                .num_head = p_nhp,
                .num_batch = p_nb,
                .o_batch_stride = o_b,
                .o_row_stride = o_r,
                .o_head_stride = o_h,
                .lse_batch_stride = l_b,
                .lse_head_stride = l_h,
                .tile_count_semaphore = p_sem,
                .scheduler_metadata = p_sm,
                .l2_bytes = p_l2,
            });
            return;
        }

        // SM100
        const o_map = try encodeAttnMap(ctx, o_dl, varlen, info.box_columns, packed_heads, info.q_box_rows / packed_heads, info.swizzle_bytes);
        const windowed = wl != -1 or wr != -1;
        const resident: u32 = if (windowed) tiles else (dev.sm_count / cluster_ctas);
        const grid_x: u32 = @min(tiles, resident) * cluster_ctas;
        try submit(ctx, mod_idx, .fwd, .{
            .grid = .{ grid_x, 1, 1 },
            .block = .{ info.threads, 1, 1 },
            .shared_bytes = info.shared_bytes,
            .pdl = pdl,
        }, .{
            .q_map = q_map,
            .k_map = k_map,
            .v_map = v_map,
            .o_map = o_map,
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
            .num_m_blocks = p_nmb,
            .num_head = p_nhp,
            .num_batch = p_nb,
            .o_batch_stride = o_b,
            .o_row_stride = o_r,
            .o_head_stride = o_h,
            .lse_batch_stride = l_b,
            .lse_head_stride = l_h,
            .scheduler_metadata = p_sm,
            .l2_bytes = p_l2,
        });
    }
};

test "forward planning accounts for 256 byte alignment and permits padded output rows" {
    var dims = [_]i64{ 2, 1024, 16, 128 };
    var kv_dims = [_]i64{ 2, 1024, 4, 128 };
    var lse_dims = [_]i64{ 2, 16, 1024 };
    var strides = [_]i64{ 1024 * 2064, 2064, 128, 1 };
    const q: bind.DLTensor = .{ .data = @ptrFromInt(0x1000), .device = .{ .device_type = bind.kDLCUDA, .device_id = 0 }, .ndim = 4, .dtype = .{ .code = bind.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &dims, .strides = null, .byte_offset = 0 };
    var kv = q;
    kv.shape = &kv_dims;
    var out = q;
    out.strides = &strides;
    var lse = q;
    lse.ndim = 3;
    lse.shape = &lse_dims;
    lse.dtype = .{ .code = bind.kDLFloat, .bits = 32, .lanes = 1 };
    const p: AttnFwdParams = .{ .q = .{ .dl = &q }, .k = .{ .dl = &kv }, .v = .{ .dl = &kv }, .out = .{ .dl = &out }, .lse = .{ .dl = &lse }, .cu_seqlens_q = null, .cu_seqlens_k = null, .softmax_scale = 1, .window_left = -1, .window_right = -1, .max_seqlen_q = @fromBackingInt(1024), .max_seqlen_k = @fromBackingInt(1024), .workspace = null };
    const dev = host.DeviceInfo.synthetic(90, 132);
    try host.validateOutputBuffers(attn_fwd, dev, p);
    try std.testing.expectError(error.WorkspaceTooSmall, attn_fwd.plan(.{ .dev = dev, .workspace = .{ .ptr = 0x1010, .bytes = 495 } }, p));
    const exec = (try attn_fwd.plan(.{ .dev = dev, .workspace = .{ .ptr = 0x1010, .bytes = 496 } }, p)).?;
    try std.testing.expectEqual(0x1100, exec.ws_base);
    try std.testing.expectEqual(256, exec.ws_budget);
    strides[3] = 2;
    try std.testing.expectError(error.InvalidStride, host.validateOutputBuffers(attn_fwd, dev, p));
}
