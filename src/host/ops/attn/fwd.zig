const std = @import("std");
const host = @import("host");
const dt = host.device_table;
const selection = @import("root.zig").selection;
const tensorStrides3 = @import("root.zig").tensorStrides3;
const lseStrides = @import("root.zig").lseStrides;
const encodeAttnMap = @import("root.zig").encodeAttnMap;
const launchPrepareVarlen = @import("root.zig").launchPrepareVarlen;
const attnFlops = @import("root.zig").attnFlops;
const varlenAttnFlops = @import("root.zig").varlenAttnFlops;
const fwdSlot = @import("root.zig").fwdSlot;
const submit = @import("root.zig").submit;
const requireTmaAligned = @import("root.zig").requireTmaAligned;
const validateAttnDataTensor = @import("root.zig").validateAttnDataTensor;
const validateLseTensor = @import("root.zig").validateLseTensor;
const validatePackedI32Vec = @import("root.zig").validatePackedI32Vec;

pub const AttnFwdParams = struct {
    q: host.Tensor,
    k: host.Tensor,
    v: host.Tensor,
    cu_seqlens_q: ?host.Tensor,
    cu_seqlens_k: ?host.Tensor,
    max_seqlen_q: host.Dim,
    max_seqlen_k: host.Dim,
    softmax_scale: f64,
    window_left: i64,
    window_right: i64,
    out: host.MutTensor,
    lse: host.MutTensor,
    workspace: ?host.MutTensor,
};

pub const attn_fwd = struct {
    pub const Params = AttnFwdParams;
    pub const layout_branches = .{
        .cu_seqlens_q = host.LayoutBranch.presence,
    };

    pub const Workspace = struct {
        pub fn exactBytes(dev: host.DeviceInfo, w: anytype) !u64 {
            const wl = std.math.cast(i32, w.wl) orelse return error.InvalidShape;
            const wr = std.math.cast(i32, w.wr) orelse return error.InvalidShape;
            const b = try dt.toU32(w.b);
            const sq = try dt.toU32(w.sq);
            const sk = try dt.toU32(w.sk);
            const hq = try dt.toU32(w.hq);
            const hkv = try dt.toU32(w.hkv);
            const d = try dt.toU32(w.d);
            const max_sq = try dt.toU32(w.max_sq);
            const max_sk = try dt.toU32(w.max_sk);
            if (b == 0 or sq == 0) return 0;
            const req: Request = .{
                .facts = selection.ShapeFacts.init(
                    w.varlen,
                    b,
                    sq,
                    sk,
                    hq,
                    hkv,
                    d,
                    max_sq,
                    max_sk,
                ),
                .window = .{ .left = wl, .right = wr },
                .budget = std.math.maxInt(u64),
            };
            const selected = select(dev, req) catch |err| switch (err) {
                error.ShapeOverflow => return error.ShapeOverflow,
                else => return 0,
            };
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
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.q);
        try eval.requireSameCudaDevice(args.q, args.k);
        try eval.requireSameCudaDevice(args.q, args.v);
        try eval.requireElement(args.q, .bf16, error.InvalidDtype);
        try eval.requireElement(args.k, .bf16, error.InvalidDtype);
        try eval.requireElement(args.v, .bf16, error.InvalidDtype);
        const dev = eval.deviceOf(args.q);
        const elem = eval.elementOf(args.q);
        if (comptime !@TypeOf(eval.*).is_symbolic) {
            if ((args.cu_seqlens_q == null) != (args.cu_seqlens_k == null)) return error.InvalidBatch;
        }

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
                try eval.requireExtentEq(eval.axis(cu_q, 0), eval.axis(cu_k, 0));
            }
            const tq = eval.axis(args.q, 0);
            const tk = eval.axis(args.k, 0);
            const hq = eval.axis(args.q, 1);
            const hkv = eval.axis(args.k, 1);
            const d = eval.axis(args.q, 2);
            try eval.requireExtentEq(tk, eval.axis(args.v, 0));
            try eval.requireExtentEq(hkv, eval.axis(args.v, 1));
            try eval.requireExtentEq(d, eval.axis(args.k, 2));
            try eval.requireExtentEq(d, eval.axis(args.v, 2));
            try eval.requirePositive(eval.axis(cu_q, 0), error.InvalidBatch);
            const b = eval.sub(eval.axis(cu_q, 0), eval.constant(1));
            if (comptime !@TypeOf(eval.*).is_symbolic) {
                if (b == 0 and (tq > 0 or tk > 0)) return error.InvalidBatch;
            }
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
                .out = eval.matchingShape(args.q, elem, .last_axis_contiguous),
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
        try eval.requireExtentEq(b, eval.axis(args.k, 0));
        try eval.requireExtentEq(b, eval.axis(args.v, 0));
        try eval.requireExtentEq(sk, eval.axis(args.v, 1));
        try eval.requireExtentEq(hkv, eval.axis(args.v, 2));
        try eval.requireExtentEq(d, eval.axis(args.k, 3));
        try eval.requireExtentEq(d, eval.axis(args.v, 3));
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
            .out = eval.matchingShape(args.q, elem, .last_axis_contiguous),
            .lse = eval.buffer(&.{ b, hq, sq }, .f32, dev, .contiguous),
            .workspace = ws,
        };
    }

    pub fn workCounts(p: Params) !host.WorkCounts {
        if ((p.cu_seqlens_q == null) != (p.cu_seqlens_k == null)) return error.InvalidBatch;
        const varlen = p.cu_seqlens_q != null;
        const expected_ndim: i32 = if (varlen) 3 else 4;
        if (p.q.dl.ndim != expected_ndim or p.k.dl.ndim != expected_ndim or p.v.dl.ndim != expected_ndim or
            p.out.dl.ndim != expected_ndim or p.lse.dl.ndim != expected_ndim - 1)
        {
            return error.InvalidRank;
        }
        if (varlen) {
            if (p.cu_seqlens_q.?.dl.ndim != 1 or p.cu_seqlens_k.?.dl.ndim != 1) return error.InvalidRank;
        }
        const ca = host.layout.checkedAddU64;
        const read_bytes = try ca(
            try ca(try ca(try p.q.dl.checkedNbytes(), try p.k.dl.checkedNbytes()), try p.v.dl.checkedNbytes()),
            try ca(try host.layout.checkedOptionalBytesDL(p.cu_seqlens_q), try host.layout.checkedOptionalBytesDL(p.cu_seqlens_k)),
        );
        const write_bytes = try ca(try p.out.dl.checkedNbytes(), try p.lse.dl.checkedNbytes());
        const flops: u64 = if (varlen) blk: {
            const cu_len = try p.cu_seqlens_q.?.dl.checkedDim(0);
            if (cu_len == 0) return error.InvalidBatch;
            break :blk try varlenAttnFlops(
                try p.q.dl.checkedDim(0),
                try p.k.dl.checkedDim(0),
                cu_len - 1,
                try p.q.dl.checkedDim(1),
                try p.q.dl.checkedDim(2),
                p.window_left,
                p.window_right,
                4,
            );
        } else try attnFlops(
            try p.q.dl.checkedDim(0),
            try p.q.dl.checkedDim(1),
            try p.k.dl.checkedDim(1),
            try p.q.dl.checkedDim(2),
            try p.q.dl.checkedDim(3),
            p.window_left,
            p.window_right,
            4,
        );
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
    fn select(dev: dt.DeviceInfo, req: Request) !Selected {
        const idx = try selection.selectAttnFwd(dev, req.facts, req.window, req.bps, req.budget);
        const info = dt.attn_modules[idx].launch;
        const ws = try selection.computeFwdWorkspace(dev, info, req.facts, req.window, req.bps orelse selection.conservativeBlocksPerSm(dev, info), req.budget);
        if (ws.total_bytes > req.budget) return if (req.budget == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
        return .{ .mod_idx = idx, .ws = ws };
    }
    pub const Exec = struct {
        q_dl: *const host.DLTensor,
        k_dl: *const host.DLTensor,
        v_dl: *const host.DLTensor,
        o_dl: *const host.DLTensor,
        lse_dl: *const host.DLTensor,
        varlen: bool,
        dev: dt.DeviceInfo,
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
        if ((p.cu_seqlens_q == null) != (p.cu_seqlens_k == null)) return error.InvalidBatch;
        const varlen = p.cu_seqlens_q != null;
        const expected_ndim: i32 = if (varlen) 3 else 4;
        if (!q_dl.isCuda()) return error.ExpectedCudaTensor;
        const dev_id = q_dl.device.device_id;
        try validateAttnDataTensor(dev_id, q_dl, expected_ndim, false);
        try validateAttnDataTensor(dev_id, k_dl, expected_ndim, false);
        try validateAttnDataTensor(dev_id, v_dl, expected_ndim, false);
        try validateAttnDataTensor(dev_id, o_dl, expected_ndim, true);
        try validateLseTensor(dev_id, lse_dl, expected_ndim - 1);

        const dev = env.dev;

        const batch = if (varlen) blk: {
            const cu_q_len = try validatePackedI32Vec(dev_id, p.cu_seqlens_q.?.dl, null);
            if (cu_q_len == 0) return error.InvalidBatch;
            _ = try validatePackedI32Vec(dev_id, p.cu_seqlens_k.?.dl, cu_q_len);
            break :blk try dt.toU32(cu_q_len - 1);
        } else try dt.toU32(try q_dl.checkedDim(0));

        const row_q = try dt.toU32(try q_dl.checkedDim(if (varlen) 0 else 1));
        const row_k = try dt.toU32(try k_dl.checkedDim(if (varlen) 0 else 1));
        const num_head_q = try dt.toU32(try q_dl.checkedDim(if (varlen) 1 else 2));
        const num_head_kv = try dt.toU32(try k_dl.checkedDim(if (varlen) 1 else 2));
        const head_dim = try dt.toU32(try q_dl.checkedDim(if (varlen) 2 else 3));
        if (num_head_q == 0 or num_head_kv == 0 or num_head_q % num_head_kv != 0) return error.InvalidShape;
        if (batch == 0) {
            if (varlen and (row_q > 0 or row_k > 0)) return error.InvalidBatch;
            return null;
        }
        if (row_q == 0) return null;
        std.debug.assert(batch > 0);
        std.debug.assert(row_q > 0);
        const qpk = num_head_q / num_head_kv;
        const wl = std.math.cast(i32, p.window_left) orelse return error.InvalidShape;
        const wr = std.math.cast(i32, p.window_right) orelse return error.InvalidShape;
        const window: selection.Window = .{ .left = wl, .right = wr };
        const facts = selection.ShapeFacts.init(varlen, batch, row_q, row_k, num_head_q, num_head_kv, head_dim, @backingInt(p.max_seqlen_q), @backingInt(p.max_seqlen_k));

        const raw_ws = env.workspace;
        const ws_rem: u64 = if (raw_ws.bytes > 0) raw_ws.ptr % selection.workspace_align else 0;
        const ws_pad: u64 = if (ws_rem == 0) 0 else selection.workspace_align - ws_rem;
        const ws_budget: u64 = if (raw_ws.bytes > ws_pad) raw_ws.bytes - ws_pad else 0;
        const ws_base: u64 = if (ws_budget > 0)
            (std.math.add(u64, raw_ws.ptr, ws_pad) catch return error.AddressOverflow)
        else
            0;
        std.debug.assert(ws_budget <= raw_ws.bytes);
        if (ws_budget > 0) {
            std.debug.assert(ws_base >= raw_ws.ptr);
            std.debug.assert(ws_base % selection.workspace_align == 0);
            std.debug.assert(ws_base - raw_ws.ptr <= raw_ws.bytes - ws_budget);
        }

        const selected = try select(dev, .{ .facts = facts, .window = window, .budget = ws_budget });
        const entry = dt.attn_modules[selected.mod_idx];
        if (entry.source != .flash_fwd_sm80) {
            try requireTmaAligned(q_dl, varlen, true);
            try requireTmaAligned(k_dl, varlen, row_k > 0);
            try requireTmaAligned(v_dl, varlen, row_k > 0);
            if (entry.source == .flash_fwd_sm100) {
                try requireTmaAligned(o_dl, varlen, true);
            }
        }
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
        const initial = dt.attn_modules[exec.selected.mod_idx].launch;
        const chosen = if (initial.split_kv != 0) try select(dev, .{ .facts = facts, .window = window, .budget = ws_budget, .bps = try ctx.occupancy(fwdSlot(exec.selected.mod_idx), initial.threads, initial.shared_bytes) }) else exec.selected;
        const mod_idx = chosen.mod_idx;
        const entry = dt.attn_modules[mod_idx];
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
            dt.ceilDiv(row_q * packed_heads, cbm);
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

        const o_addr = o_dl.addr();
        const lse_addr = lse_dl.addr();
        const scale_log2: f32 = @floatCast(p.softmax_scale * std.math.log2e);
        const o_st = tensorStrides3(o_dl, varlen);
        const l_st = lseStrides(lse_dl, varlen);
        const pdl = info.pdl != 0;

        if (entry.source == .flash_fwd_sm80) {
            const q_st = tensorStrides3(q_dl, varlen);
            const k_st = tensorStrides3(k_dl, varlen);
            const v_st = tensorStrides3(v_dl, varlen);
            const splits: u32 = if (ws_layout.has_split_kv) ws_layout.split_plan.splits else 1;
            const o_accum_addr: u64 = if (ws_layout.has_split_kv)
                ws_base + ws_layout.split_kv_off + @as(u64, ws_layout.split_plan.counter_words) * 4
            else
                0;
            const split_counters_addr: u64 = if (ws_layout.has_split_kv) ws_base + ws_layout.split_kv_off else 0;

            try submit(ctx, mod_idx, .fwd, .{
                .grid = .{ num_m_blocks * splits, num_head_packed, grid_z },
                .block = .{ info.threads, 1, 1 },
                .shared_bytes = info.shared_bytes,
                .pdl = pdl,
            }, .{
                .q = q_dl.addr(),
                .k = if (row_k > 0) k_dl.addr() else 0,
                .v = if (row_k > 0) v_dl.addr() else 0,
                .o = o_addr,
                .lse = lse_addr,
                .cu_seqlens_q = cu_q,
                .cu_seqlens_k = cu_k,
                .seqlen_q = row_q,
                .seqlen_k = row_k,
                .qhead_per_kvhead = qpk,
                .softmax_scale_log2 = scale_log2,
                .window_size_left = wl,
                .window_size_right = wr,
                .q_batch_stride = q_st.b,
                .q_row_stride = q_st.r,
                .q_head_stride = q_st.h,
                .k_batch_stride = k_st.b,
                .k_row_stride = k_st.r,
                .k_head_stride = k_st.h,
                .v_batch_stride = v_st.b,
                .v_row_stride = v_st.r,
                .v_head_stride = v_st.h,
                .o_batch_stride = o_st.b,
                .o_row_stride = o_st.r,
                .o_head_stride = o_st.h,
                .lse_batch_stride = l_st.b,
                .lse_head_stride = l_st.h,
                .num_batch = batch,
                .scheduler_metadata = sched_meta_ptr,
                .o_accum = o_accum_addr,
                .split_counters = split_counters_addr,
                .num_splits = splits,
                .o_accum_warps = ws_layout.split_plan.o_accum_warps,
                .l2_bytes = dev.l2_cache_bytes,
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
                .o = o_addr,
                .lse = lse_addr,
                .cu_seqlens_q = cu_q,
                .cu_seqlens_k = cu_k,
                .seqlen_q = row_q,
                .seqlen_k = row_k,
                .qhead_per_kvhead = qpk,
                .softmax_scale_log2 = scale_log2,
                .window_size_left = wl,
                .window_size_right = wr,
                .o_batch_stride = o_st.b,
                .o_row_stride = o_st.r,
                .o_head_stride = o_st.h,
                .lse_batch_stride = l_st.b,
                .lse_head_stride = l_st.h,
                .num_batch = batch,
                .scheduler_metadata = sched_meta_ptr,
                .l2_bytes = dev.l2_cache_bytes,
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
                .o = o_addr,
                .lse = lse_addr,
                .cu_seqlens_q = cu_q,
                .cu_seqlens_k = cu_k,
                .seqlen_q = row_q,
                .seqlen_k = row_k,
                .qhead_per_kvhead = qpk,
                .softmax_scale_log2 = scale_log2,
                .window_size_left = wl,
                .window_size_right = wr,
                .num_m_blocks = num_m_blocks,
                .num_head = num_head_packed,
                .num_batch = batch,
                .o_batch_stride = o_st.b,
                .o_row_stride = o_st.r,
                .o_head_stride = o_st.h,
                .lse_batch_stride = l_st.b,
                .lse_head_stride = l_st.h,
                .tile_count_semaphore = sem_ptr,
                .scheduler_metadata = sched_meta_ptr,
                .l2_bytes = dev.l2_cache_bytes,
            });
            return;
        }

        // SM100
        const o_map = try encodeAttnMap(ctx, o_dl, varlen, info.box_columns, packed_heads, info.q_box_rows / packed_heads, info.swizzle_bytes);
        const windowed = wl >= 0 or wr >= 0;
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
            .o = o_addr,
            .lse = lse_addr,
            .cu_seqlens_q = cu_q,
            .cu_seqlens_k = cu_k,
            .seqlen_q = row_q,
            .seqlen_k = row_k,
            .qhead_per_kvhead = qpk,
            .softmax_scale_log2 = scale_log2,
            .window_size_left = wl,
            .window_size_right = wr,
            .num_m_blocks = num_m_blocks,
            .num_head = num_head_packed,
            .num_batch = batch,
            .o_batch_stride = o_st.b,
            .o_row_stride = o_st.r,
            .o_head_stride = o_st.h,
            .lse_batch_stride = l_st.b,
            .lse_head_stride = l_st.h,
            .scheduler_metadata = sched_meta_ptr,
            .l2_bytes = dev.l2_cache_bytes,
        });
    }
};

test "forward planning accounts for 256 byte alignment and permits padded output rows" {
    var dims = [_]i64{ 2, 1024, 16, 128 };
    var kv_dims = [_]i64{ 2, 1024, 4, 128 };
    var lse_dims = [_]i64{ 2, 16, 1024 };
    var strides = [_]i64{ 1024 * 2064, 2064, 128, 1 };
    const q: host.DLTensor = .{ .data = @ptrFromInt(0x1000), .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 }, .ndim = 4, .dtype = .{ .code = host.layout.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &dims, .strides = null, .byte_offset = 0 };
    var kv = q;
    kv.shape = &kv_dims;
    var out = q;
    out.strides = &strides;
    var lse = q;
    lse.ndim = 3;
    lse.shape = &lse_dims;
    lse.dtype = .{ .code = host.layout.kDLFloat, .bits = 32, .lanes = 1 };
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

test "attn_fwd handles batch == 0 cleanly in dense and varlen layouts and plan" {
    const HostEval = host.HostLayoutEvaluator;
    const tensor = HostEval.TensorDescriptor.init;

    // Dense [0, 128, 8, 128] with null data pointer: layouts and plan both treat as a clean zero-workspace no-op.
    var dense_q_sh = [_]i64{ 0, 128, 8, 128 };
    var dense_lse_sh = [_]i64{ 0, 8, 128 };
    const dense_q: host.DLTensor = .{
        .data = null,
        .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
        .ndim = 4,
        .dtype = host.layout.ElementType.bf16.toDL(),
        .shape = &dense_q_sh,
        .strides = null,
        .byte_offset = 0,
    };
    const dense_lse: host.DLTensor = .{
        .data = null,
        .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
        .ndim = 3,
        .dtype = host.layout.ElementType.f32.toDL(),
        .shape = &dense_lse_sh,
        .strides = null,
        .byte_offset = 0,
    };
    const dense_p: AttnFwdParams = .{
        .q = .{ .dl = &dense_q },
        .k = .{ .dl = &dense_q },
        .v = .{ .dl = &dense_q },
        .cu_seqlens_q = null,
        .cu_seqlens_k = null,
        .max_seqlen_q = @fromBackingInt(128),
        .max_seqlen_k = @fromBackingInt(128),
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &dense_q },
        .lse = .{ .dl = &dense_lse },
        .workspace = null,
    };
    for ([_]u32{ 80, 90, 100, 120 }) |arch| {
        const dev = host.DeviceInfo.synthetic(arch, 132);
        const out = try host.resolveHostOutputLayouts(attn_fwd, dev, .{
            .q = tensor(&.{ 0, 128, 8, 128 }, .bf16),
            .k = tensor(&.{ 0, 128, 8, 128 }, .bf16),
            .v = tensor(&.{ 0, 128, 8, 128 }, .bf16),
            .max_seqlen_q = 128,
            .max_seqlen_k = 128,
            .softmax_scale = 0.088388,
            .window_left = -1,
            .window_right = -1,
        });
        try std.testing.expectEqualSlices(u64, &.{ 0, 128, 8, 128 }, out.out.dims());
        try std.testing.expectEqualSlices(u64, &.{ 0, 8, 128 }, out.lse.dims());
        try std.testing.expectEqual(@as(u64, 0), if (out.workspace) |w| try w.nbytes() else 0);
        try host.validateOutputBuffers(attn_fwd, dev, dense_p);
        try std.testing.expectEqual(@as(?attn_fwd.Exec, null), try attn_fwd.plan(.{ .dev = dev }, dense_p));
    }

    // Varlen cu_seqlens.len == 1 (batch == 0): empty tokens -> clean no-op; non-empty tokens -> error.InvalidBatch.
    var cu1_sh = [_]i64{1};
    var q0_sh = [_]i64{ 0, 8, 128 };
    var lse0_sh = [_]i64{ 8, 0 };
    var q16_sh = [_]i64{ 16, 8, 128 };
    var lse16_sh = [_]i64{ 8, 16 };
    const cu1_dl: host.DLTensor = .{
        .data = @ptrFromInt(0x10000),
        .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
        .ndim = 1,
        .dtype = host.layout.ElementType.i32.toDL(),
        .shape = &cu1_sh,
        .strides = null,
        .byte_offset = 0,
    };
    const q0_dl: host.DLTensor = .{
        .data = null,
        .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
        .ndim = 3,
        .dtype = host.layout.ElementType.bf16.toDL(),
        .shape = &q0_sh,
        .strides = null,
        .byte_offset = 0,
    };
    const lse0_dl: host.DLTensor = .{
        .data = null,
        .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
        .ndim = 2,
        .dtype = host.layout.ElementType.f32.toDL(),
        .shape = &lse0_sh,
        .strides = null,
        .byte_offset = 0,
    };
    const q16_dl: host.DLTensor = .{
        .data = @ptrFromInt(0x20000),
        .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
        .ndim = 3,
        .dtype = host.layout.ElementType.bf16.toDL(),
        .shape = &q16_sh,
        .strides = null,
        .byte_offset = 0,
    };
    const lse16_dl: host.DLTensor = .{
        .data = @ptrFromInt(0x30000),
        .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
        .ndim = 2,
        .dtype = host.layout.ElementType.f32.toDL(),
        .shape = &lse16_sh,
        .strides = null,
        .byte_offset = 0,
    };
    const varlen_empty_p: AttnFwdParams = .{
        .q = .{ .dl = &q0_dl },
        .k = .{ .dl = &q0_dl },
        .v = .{ .dl = &q0_dl },
        .cu_seqlens_q = .{ .dl = &cu1_dl },
        .cu_seqlens_k = .{ .dl = &cu1_dl },
        .max_seqlen_q = @fromBackingInt(0),
        .max_seqlen_k = @fromBackingInt(0),
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &q0_dl },
        .lse = .{ .dl = &lse0_dl },
        .workspace = null,
    };
    const varlen_nonempty_q_p: AttnFwdParams = .{
        .q = .{ .dl = &q16_dl },
        .k = .{ .dl = &q16_dl },
        .v = .{ .dl = &q16_dl },
        .cu_seqlens_q = .{ .dl = &cu1_dl },
        .cu_seqlens_k = .{ .dl = &cu1_dl },
        .max_seqlen_q = @fromBackingInt(16),
        .max_seqlen_k = @fromBackingInt(16),
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &q16_dl },
        .lse = .{ .dl = &lse16_dl },
        .workspace = null,
    };
    const varlen_nonempty_k_p: AttnFwdParams = .{
        .q = .{ .dl = &q0_dl },
        .k = .{ .dl = &q16_dl },
        .v = .{ .dl = &q16_dl },
        .cu_seqlens_q = .{ .dl = &cu1_dl },
        .cu_seqlens_k = .{ .dl = &cu1_dl },
        .max_seqlen_q = @fromBackingInt(0),
        .max_seqlen_k = @fromBackingInt(16),
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &q0_dl },
        .lse = .{ .dl = &lse0_dl },
        .workspace = null,
    };
    const dev90 = host.DeviceInfo.synthetic(90, 132);
    const vl_out = try host.resolveHostOutputLayouts(attn_fwd, dev90, .{
        .q = tensor(&.{ 0, 8, 128 }, .bf16),
        .k = tensor(&.{ 0, 8, 128 }, .bf16),
        .v = tensor(&.{ 0, 8, 128 }, .bf16),
        .cu_seqlens_q = tensor(&.{1}, .i32),
        .cu_seqlens_k = tensor(&.{1}, .i32),
        .max_seqlen_q = 0,
        .max_seqlen_k = 0,
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
    });
    try std.testing.expectEqualSlices(u64, &.{ 0, 8, 128 }, vl_out.out.dims());
    try std.testing.expectEqualSlices(u64, &.{ 8, 0 }, vl_out.lse.dims());
    try std.testing.expectEqual(@as(u64, 0), if (vl_out.workspace) |w| try w.nbytes() else 0);
    try host.validateOutputBuffers(attn_fwd, dev90, varlen_empty_p);
    try std.testing.expectEqual(@as(?attn_fwd.Exec, null), try attn_fwd.plan(.{ .dev = dev90 }, varlen_empty_p));

    try std.testing.expectError(error.InvalidBatch, host.resolveHostOutputLayouts(attn_fwd, dev90, .{
        .q = tensor(&.{ 16, 8, 128 }, .bf16),
        .k = tensor(&.{ 16, 8, 128 }, .bf16),
        .v = tensor(&.{ 16, 8, 128 }, .bf16),
        .cu_seqlens_q = tensor(&.{1}, .i32),
        .cu_seqlens_k = tensor(&.{1}, .i32),
        .max_seqlen_q = 16,
        .max_seqlen_k = 16,
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
    }));
    try std.testing.expectError(error.InvalidBatch, host.validateOutputBuffers(attn_fwd, dev90, varlen_nonempty_q_p));
    try std.testing.expectError(error.InvalidBatch, attn_fwd.plan(.{ .dev = dev90 }, varlen_nonempty_q_p));
    try std.testing.expectError(error.InvalidBatch, host.validateOutputBuffers(attn_fwd, dev90, varlen_nonempty_k_p));
    try std.testing.expectError(error.InvalidBatch, attn_fwd.plan(.{ .dev = dev90 }, varlen_nonempty_k_p));
}

test "attn_fwd plan treats negative window bounds below -1 identically to -1" {
    var dims = [_]i64{ 2, 512, 16, 128 };
    var kv_dims = [_]i64{ 2, 512, 4, 128 };
    var lse_dims = [_]i64{ 2, 16, 512 };
    const q: host.DLTensor = .{
        .data = @ptrFromInt(0x10000),
        .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
        .ndim = 4,
        .dtype = host.layout.ElementType.bf16.toDL(),
        .shape = &dims,
        .strides = null,
        .byte_offset = 0,
    };
    var kv = q;
    kv.shape = &kv_dims;
    var lse = q;
    lse.ndim = 3;
    lse.shape = &lse_dims;
    lse.dtype = host.layout.ElementType.f32.toDL();

    const base: AttnFwdParams = .{
        .q = .{ .dl = &q },
        .k = .{ .dl = &kv },
        .v = .{ .dl = &kv },
        .cu_seqlens_q = null,
        .cu_seqlens_k = null,
        .max_seqlen_q = @fromBackingInt(512),
        .max_seqlen_k = @fromBackingInt(512),
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &q },
        .lse = .{ .dl = &lse },
        .workspace = null,
    };
    for ([_]u32{ 80, 90, 100, 120 }) |arch| {
        const env: host.PlanEnv = .{ .dev = host.DeviceInfo.synthetic(arch, 132), .workspace = .{ .ptr = 0x100000, .bytes = 16 * 1024 * 1024 } };
        const ref_unb = (try attn_fwd.plan(env, base)).?;
        var p_neg = base;
        p_neg.window_left = -2;
        p_neg.window_right = -2;
        const got_unb = (try attn_fwd.plan(env, p_neg)).?;
        try std.testing.expectEqual(ref_unb.selected.mod_idx, got_unb.selected.mod_idx);
        try std.testing.expectEqual(ref_unb.selected.ws.total_bytes, got_unb.selected.ws.total_bytes);

        var p_causal_ref = base;
        p_causal_ref.window_right = 0;
        var p_causal_neg = p_causal_ref;
        p_causal_neg.window_left = -2;
        const ref_causal = (try attn_fwd.plan(env, p_causal_ref)).?;
        const got_causal = (try attn_fwd.plan(env, p_causal_neg)).?;
        try std.testing.expectEqual(ref_causal.selected.mod_idx, got_causal.selected.mod_idx);
        try std.testing.expectEqual(ref_causal.selected.ws.total_bytes, got_causal.selected.ws.total_bytes);
    }
}
