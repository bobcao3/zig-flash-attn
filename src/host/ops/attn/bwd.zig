const configs = @import("configs");
const std = @import("std");
const host = @import("host");
const dt = host.device_table;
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
const requireTmaAligned = @import("root.zig").requireTmaAligned;
const validateAttnDataTensor = @import("root.zig").validateAttnDataTensor;
const validateLseTensor = @import("root.zig").validateLseTensor;
const validatePackedI32Vec = @import("root.zig").validatePackedI32Vec;

pub const AttnBwdParams = struct {
    q: host.Tensor,
    k: host.Tensor,
    v: host.Tensor,
    out: host.Tensor,
    dout: host.Tensor,
    lse: host.Tensor,
    cu_seqlens_q: ?host.Tensor,
    cu_seqlens_k: ?host.Tensor,
    max_seqlen_q: host.Dim,
    max_seqlen_k: host.Dim,
    softmax_scale: f64,
    window_left: i64,
    window_right: i64,
    dq: host.MutTensor,
    dk: host.MutTensor,
    dv: host.MutTensor,
    workspace: host.MutTensor,
};

pub const attn_bwd = struct {
    pub const Params = AttnBwdParams;
    pub const layout_branches = .{
        .cu_seqlens_q = host.LayoutBranch.presence,
    };

    const Request = struct {
        facts: selection.ShapeFacts,
        window: selection.Window,
        budget: u64,
    };
    const Selected = struct { mod_idx: u16, ws: selection.BwdWorkspaceLayout };
    fn select(dev: dt.DeviceInfo, req: Request) !Selected {
        const idx = try selection.selectAttnBwd(dev, req.facts, req.window, req.budget);
        const info = dt.attn_modules[idx].launch;
        const ws = try selection.computeBwdWorkspace(dev, info, req.facts, req.window, req.budget);
        if (ws.total_bytes > req.budget) return if (req.budget == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
        return .{ .mod_idx = idx, .ws = ws };
    }
    pub const Workspace = struct {
        pub fn exactBytes(dev: host.DeviceInfo, w: anytype) !u64 {
            const wl = std.math.cast(i32, w.wl) orelse return error.InvalidShape;
            const wr = std.math.cast(i32, w.wr) orelse return error.InvalidShape;
            const req: Request = .{
                .facts = selection.ShapeFacts.init(
                    w.varlen,
                    try dt.toU32(w.b),
                    try dt.toU32(w.sq),
                    try dt.toU32(w.sk),
                    try dt.toU32(w.hq),
                    try dt.toU32(w.hkv),
                    try dt.toU32(w.d),
                    try dt.toU32(w.max_sq),
                    try dt.toU32(w.max_sk),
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
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
        try eval.requireCuda(args.q);
        try eval.requireSameCudaDevice(args.q, args.k);
        try eval.requireSameCudaDevice(args.q, args.v);
        try eval.requireSameCudaDevice(args.q, args.out);
        try eval.requireSameCudaDevice(args.q, args.dout);
        try eval.requireSameCudaDevice(args.q, args.lse);
        try eval.requireElement(args.q, .bf16, error.InvalidDtype);
        try eval.requireElement(args.k, .bf16, error.InvalidDtype);
        try eval.requireElement(args.v, .bf16, error.InvalidDtype);
        try eval.requireElement(args.out, .bf16, error.InvalidDtype);
        try eval.requireElement(args.dout, .bf16, error.InvalidDtype);
        try eval.requireElement(args.lse, .f32, error.InvalidDtype);
        const dev = eval.deviceOf(args.q);
        const elem = eval.elementOf(args.q);
        if (comptime !@TypeOf(eval.*).is_symbolic) {
            if ((args.cu_seqlens_q == null) != (args.cu_seqlens_k == null)) return error.InvalidBatch;
        }

        if (args.cu_seqlens_q) |cu_q| {
            try eval.requireRank(args.q, 3);
            try eval.requireRank(args.k, 3);
            try eval.requireRank(args.v, 3);
            try eval.requireRank(args.out, 3);
            try eval.requireRank(args.dout, 3);
            try eval.requireRank(args.lse, 2);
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
            try eval.requireExtentEq(tq, eval.axis(args.out, 0));
            try eval.requireExtentEq(hq, eval.axis(args.out, 1));
            try eval.requireExtentEq(d, eval.axis(args.out, 2));
            try eval.requireExtentEq(tq, eval.axis(args.dout, 0));
            try eval.requireExtentEq(hq, eval.axis(args.dout, 1));
            try eval.requireExtentEq(d, eval.axis(args.dout, 2));
            try eval.requireExtentEq(hq, eval.axis(args.lse, 0));
            try eval.requireExtentEq(tq, eval.axis(args.lse, 1));
            try eval.requirePositive(eval.axis(cu_q, 0), error.InvalidBatch);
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
                .dq = eval.matchingShape(args.q, elem, .contiguous),
                .dk = eval.matchingShape(args.k, elem, .contiguous),
                .dv = eval.matchingShape(args.v, elem, .contiguous),
                .workspace = ws,
            };
        }

        try eval.requireRank(args.q, 4);
        try eval.requireRank(args.k, 4);
        try eval.requireRank(args.v, 4);
        try eval.requireRank(args.out, 4);
        try eval.requireRank(args.dout, 4);
        try eval.requireRank(args.lse, 3);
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
        try eval.requireExtentEq(b, eval.axis(args.out, 0));
        try eval.requireExtentEq(sq, eval.axis(args.out, 1));
        try eval.requireExtentEq(hq, eval.axis(args.out, 2));
        try eval.requireExtentEq(d, eval.axis(args.out, 3));
        try eval.requireExtentEq(b, eval.axis(args.dout, 0));
        try eval.requireExtentEq(sq, eval.axis(args.dout, 1));
        try eval.requireExtentEq(hq, eval.axis(args.dout, 2));
        try eval.requireExtentEq(d, eval.axis(args.dout, 3));
        try eval.requireExtentEq(b, eval.axis(args.lse, 0));
        try eval.requireExtentEq(hq, eval.axis(args.lse, 1));
        try eval.requireExtentEq(sq, eval.axis(args.lse, 2));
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
            .dq = eval.matchingShape(args.q, elem, .contiguous),
            .dk = eval.matchingShape(args.k, elem, .contiguous),
            .dv = eval.matchingShape(args.v, elem, .contiguous),
            .workspace = ws,
        };
    }

    pub fn workCounts(p: Params) !host.WorkCounts {
        if ((p.cu_seqlens_q == null) != (p.cu_seqlens_k == null)) return error.InvalidBatch;
        const varlen = p.cu_seqlens_q != null;
        const expected_ndim: i32 = if (varlen) 3 else 4;
        if (p.q.dl.ndim != expected_ndim or p.k.dl.ndim != expected_ndim or p.v.dl.ndim != expected_ndim or
            p.out.dl.ndim != expected_ndim or p.dout.dl.ndim != expected_ndim or
            p.dq.dl.ndim != expected_ndim or p.dk.dl.ndim != expected_ndim or p.dv.dl.ndim != expected_ndim or
            p.lse.dl.ndim != expected_ndim - 1)
        {
            return error.InvalidRank;
        }
        if (varlen) {
            if (p.cu_seqlens_q.?.dl.ndim != 1 or p.cu_seqlens_k.?.dl.ndim != 1) return error.InvalidRank;
        }
        const ca = host.layout.checkedAddU64;
        const read_bytes = try ca(
            try ca(
                try ca(try p.q.dl.checkedNbytes(), try p.k.dl.checkedNbytes()),
                try ca(try p.v.dl.checkedNbytes(), try p.out.dl.checkedNbytes()),
            ),
            try ca(
                try ca(try p.dout.dl.checkedNbytes(), try p.lse.dl.checkedNbytes()),
                try ca(try host.layout.checkedOptionalBytesDL(p.cu_seqlens_q), try host.layout.checkedOptionalBytesDL(p.cu_seqlens_k)),
            ),
        );
        const write_bytes = try ca(try ca(try p.dq.dl.checkedNbytes(), try p.dk.dl.checkedNbytes()), try p.dv.dl.checkedNbytes());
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
                10,
            );
        } else try attnFlops(
            try p.q.dl.checkedDim(0),
            try p.q.dl.checkedDim(1),
            try p.k.dl.checkedDim(1),
            try p.q.dl.checkedDim(2),
            try p.q.dl.checkedDim(3),
            p.window_left,
            p.window_right,
            10,
        );
        return .{
            .flop_count = flops,
            .read_bytes = read_bytes,
            .write_bytes = write_bytes,
            .compute_unit = .bf16_tensor_core,
        };
    }

    pub const Exec = struct {
        q_dl: *const host.DLTensor,
        k_dl: *const host.DLTensor,
        v_dl: *const host.DLTensor,
        o_dl: *const host.DLTensor,
        do_dl: *const host.DLTensor,
        lse_dl: *const host.DLTensor,
        dq_dl: *const host.DLTensor,
        dk_dl: *const host.DLTensor,
        dv_dl: *const host.DLTensor,
        varlen: bool,
        dev: dt.DeviceInfo,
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
        entry: dt.AttnModuleEntry,
        info: dt.AttnLaunch,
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
        if ((p.cu_seqlens_q == null) != (p.cu_seqlens_k == null)) return error.InvalidBatch;
        const varlen = p.cu_seqlens_q != null;
        const expected_ndim: i32 = if (varlen) 3 else 4;
        if (!q_dl.isCuda()) return error.ExpectedCudaTensor;
        const dev_id = q_dl.device.device_id;
        try validateAttnDataTensor(dev_id, q_dl, expected_ndim, false);
        try validateAttnDataTensor(dev_id, k_dl, expected_ndim, false);
        try validateAttnDataTensor(dev_id, v_dl, expected_ndim, false);
        try validateAttnDataTensor(dev_id, o_dl, expected_ndim, false);
        try validateAttnDataTensor(dev_id, do_dl, expected_ndim, false);
        try validateAttnDataTensor(dev_id, dq_dl, expected_ndim, true);
        try validateAttnDataTensor(dev_id, dk_dl, expected_ndim, true);
        try validateAttnDataTensor(dev_id, dv_dl, expected_ndim, true);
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
        if (row_q == 0 and row_k == 0) return null;
        const qpk = num_head_q / num_head_kv;
        const wl = std.math.cast(i32, p.window_left) orelse return error.InvalidShape;
        const wr = std.math.cast(i32, p.window_right) orelse return error.InvalidShape;
        const window: selection.Window = .{ .left = wl, .right = wr };
        const facts = selection.ShapeFacts.init(varlen, batch, row_q, row_k, num_head_q, num_head_kv, head_dim, @backingInt(p.max_seqlen_q), @backingInt(p.max_seqlen_k));

        const ws_bytes = env.workspace.bytes;
        const selected = try select(dev, .{ .facts = facts, .window = window, .budget = ws_bytes });
        const mod_idx = selected.mod_idx;
        const entry = dt.attn_modules[mod_idx];
        const info = entry.launch;
        const ws = selected.ws;
        if (ws_bytes < ws.total_bytes) return error.WorkspaceTooSmall;
        if (ws.total_bytes > 0 and env.workspace.ptr == 0) return error.NullPointer;
        const grid_z: u32 = if (varlen) 1 else batch;
        if (grid_z > std.math.maxInt(u16) or num_head_q > std.math.maxInt(u16) or num_head_kv > std.math.maxInt(u16)) {
            return error.GridDimOverflow;
        }
        const cluster_ctas: u32 = @max(info.cluster_ctas, 1);
        const key_block: u32 = cluster_ctas * info.block_n;
        const num_n_blocks: u32 = if (ws.has_sched_meta)
            ws.sched_meta_entries
        else if (varlen)
            try selection.checkedVarlenBlocks(row_k, batch, key_block)
        else
            dt.ceilDiv(row_k, key_block);
        _ = try dt.toGridDim(@as(u64, cluster_ctas) * num_n_blocks * ws.head_splits);
        const ctas_u64 = (@as(u64, cluster_ctas) *| num_n_blocks) *| (@as(u64, num_head_kv) *| grid_z);
        const num_qhead_splits: u32 = if (info.cluster_ctas == 0)
            selection.qheadSplits(dev, info, qpk, window, @intCast(@min(ctas_u64, std.math.maxInt(u32))))
        else
            1;
        if (@as(u64, num_head_kv) * num_qhead_splits > std.math.maxInt(u16)) return error.GridDimOverflow;
        if (info.dq_block_m != 0) {
            if (row_q > 0) {
                const dq_blocks: u32 = if (varlen)
                    try selection.checkedVarlenBlocks(row_q, batch, info.dq_block_m)
                else
                    dt.ceilDiv(row_q, info.dq_block_m);
                _ = try dt.toGridDim(@as(u64, 2) * dq_blocks);
            }
            if (num_n_blocks > 0) {
                _ = try dt.toGridDim(@as(u64, 2) * num_n_blocks);
            }
        }
        if (row_q > 0) {
            const pre_gx: u32 = if (!varlen or ws.has_sched_meta)
                dt.ceilDiv(row_q, 32)
            else
                try selection.checkedVarlenBlocks(row_q, batch, 32);
            _ = try dt.toGridDim(pre_gx);
            const pre_blocks = std.math.mul(u64, @as(u64, pre_gx) * num_head_q, grid_z) catch return error.GridDimOverflow;
            _ = std.math.mul(u64, pre_blocks, 256) catch return error.GridDimOverflow;
            const post_gx: u32 = if (!varlen or ws.has_sched_meta)
                dt.ceilDiv(row_q, 16)
            else
                try selection.checkedVarlenBlocks(row_q, batch, 16);
            _ = try dt.toGridDim(post_gx);
        }
        if (ws.use_dkv_accum and row_k > 0) {
            _ = try dt.toGridDim(dt.ceilDiv(row_k, 16));
        }
        if (entry.source != .flash_bwd_sm80) {
            if (info.bulk_reduce != 0 and ws.total_bytes > 0 and !dt.isAligned(env.workspace.ptr, 16)) {
                return error.AlignmentRequired;
            }
            try requireTmaAligned(q_dl, varlen, row_q > 0);
            try requireTmaAligned(do_dl, varlen, row_q > 0);
            try requireTmaAligned(k_dl, varlen, row_k > 0);
            try requireTmaAligned(v_dl, varlen, row_k > 0);
            if (info.dkv_box_rows != 0) {
                try requireTmaAligned(dk_dl, varlen, row_k > 0);
                try requireTmaAligned(dv_dl, varlen, row_k > 0);
            }
        }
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
            dt.ceilDiv(row_k, key_block);

        const dqa_st = accumStrides(row_q, ws.accum_rows_q, head_dim, varlen);
        const dka_st = accumStrides(row_k, ws.accum_rows_k, head_dim, varlen);
        const l_st = lseStrides(lse_dl, varlen);
        const pdl = info.pdl != 0;

        const use_dk_fix = ws.use_dk_fix and row_k > 0;
        // 1. Optional clear for head-split dkv_accum
        if (ws.use_dkv_accum and row_k > 0) {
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
            const pre_dks = if (use_dk_fix) dk_states_ptr else 0;
            const pre_dksc: u32 = if (use_dk_fix) @intCast(ws.dk_state_chunks) else 0;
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

        const p_dk = if (ws.use_dkv_accum) dkv_or_dk_fix_ptr else dk_dl.addr();
        const p_dv = if (ws.use_dkv_accum) dkv_or_dk_fix_ptr + ws.dk_half_elems * 4 else dv_dl.addr();
        const p_scale_log2: f32 = @floatCast(p.softmax_scale * std.math.log2e);
        const p_scale: f32 = @floatCast(p.softmax_scale);
        const dk_st = if (ws.use_dkv_accum) dka_st else tensorStrides3(dk_dl, varlen);
        const dv_st = if (ws.use_dkv_accum) dka_st else tensorStrides3(dv_dl, varlen);

        const ctas_u64: u64 = (@as(u64, cluster_ctas) *| num_n_blocks) *| (@as(u64, num_head_kv) *| grid_z);
        const num_qhead_splits: u32 = if (info.cluster_ctas == 0)
            selection.qheadSplits(dev, info, qpk, window, @intCast(@min(ctas_u64, std.math.maxInt(u32))))
        else
            1;
        const main_gx: u32 = cluster_ctas * num_n_blocks * ws.head_splits;
        const main_gy: u32 = num_head_kv * num_qhead_splits;
        const dyn_cluster: [3]u32 = if (num_qhead_splits > 1) .{ 1, num_qhead_splits, 1 } else .{ 1, 1, 1 };

        // 4. Main backward kernel(s)
        if (info.dq_block_m != 0) {
            // SM100 hd256 split: flash_attn_bwd_dq FIRST, then flash_attn_bwd (dKdV).
            const k_map = if (row_k > 0)
                try encodeAttnMap(ctx, k_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
            else
                try encodeAttnMap(ctx, q_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes);
            const v_map = if (row_k > 0)
                try encodeAttnMap(ctx, v_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
            else
                k_map;
            const q_map = if (row_q > 0)
                try encodeAttnMap(ctx, q_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes)
            else
                k_map;
            const do_map = if (row_q > 0)
                try encodeAttnMap(ctx, do_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes)
            else
                k_map;

            const dq_st = tensorStrides3(dq_dl, varlen);
            const k_st = tensorStrides3(k_dl, varlen);

            if (row_q > 0) {
                const dq_blocks = if (varlen) selection.varlenBlocks(row_q, batch, info.dq_block_m) else dt.ceilDiv(row_q, info.dq_block_m);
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
                    .lse_log2 = lse_log2_ptr,
                    .dpsum = dpsum_ptr,
                    .pivot_sum = pivot_sum_ptr,
                    .pivot_key = pivot_key_ptr,
                    .dq = dq_dl.addr(),
                    .k = k_dl.addr(),
                    .cu_seqlens_q = cu_q,
                    .cu_seqlens_k = cu_k,
                    .seqlen_q = row_q,
                    .seqlen_k = row_k,
                    .qhead_per_kvhead = qpk,
                    .softmax_scale_log2 = p_scale_log2,
                    .softmax_scale = p_scale,
                    .window_size_left = wl,
                    .window_size_right = wr,
                    .dq_batch_stride = dq_st.b,
                    .dq_row_stride = dq_st.r,
                    .dq_head_stride = dq_st.h,
                    .k_batch_stride = k_st.b,
                    .k_row_stride = k_st.r,
                    .k_head_stride = k_st.h,
                    .lse_batch_stride = l_st.b,
                    .lse_head_stride = l_st.h,
                    .num_batch = batch,
                    .l2_bytes = dev.l2_cache_bytes,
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
                    .lse_log2 = lse_log2_ptr,
                    .dpsum = dpsum_ptr,
                    .pivot_sum = pivot_sum_ptr,
                    .pivot_key = pivot_key_ptr,
                    .dq_accum = dq_accum_ptr,
                    .dk = p_dk,
                    .dv = p_dv,
                    .cu_seqlens_q = cu_q,
                    .cu_seqlens_k = cu_k,
                    .seqlen_q = row_q,
                    .seqlen_k = row_k,
                    .qhead_per_kvhead = qpk,
                    .softmax_scale_log2 = p_scale_log2,
                    .softmax_scale = p_scale,
                    .window_size_left = wl,
                    .window_size_right = wr,
                    .dk_batch_stride = dk_st.b,
                    .dk_row_stride = dk_st.r,
                    .dk_head_stride = dk_st.h,
                    .dv_batch_stride = dv_st.b,
                    .dv_row_stride = dv_st.r,
                    .dv_head_stride = dv_st.h,
                    .dq_accum_batch_stride = dqa_st.b,
                    .dq_accum_row_stride = dqa_st.r,
                    .dq_accum_head_stride = dqa_st.h,
                    .lse_batch_stride = l_st.b,
                    .lse_head_stride = l_st.h,
                    .num_batch = batch,
                    .l2_bytes = dev.l2_cache_bytes,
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

                try submit(ctx, mod_idx, .bwd, .{
                    .grid = .{ main_gx, main_gy, grid_z },
                    .block = .{ info.threads, 1, 1 },
                    .cluster = dyn_cluster,
                    .shared_bytes = info.shared_bytes,
                    .pdl = pdl,
                }, .{
                    .q = q_dl.addr(),
                    .k = k_dl.addr(),
                    .v = v_dl.addr(),
                    .do = do_dl.addr(),
                    .lse_log2 = lse_log2_ptr,
                    .dpsum = dpsum_ptr,
                    .pivot_sum = pivot_sum_ptr,
                    .pivot_key = pivot_key_ptr,
                    .dq_accum = dq_accum_ptr,
                    .dk = p_dk,
                    .dv = p_dv,
                    .cu_seqlens_q = cu_q,
                    .cu_seqlens_k = cu_k,
                    .seqlen_q = row_q,
                    .seqlen_k = row_k,
                    .qhead_per_kvhead = qpk,
                    .softmax_scale_log2 = p_scale_log2,
                    .softmax_scale = p_scale,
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
                    .do_batch_stride = do_st.b,
                    .do_row_stride = do_st.r,
                    .do_head_stride = do_st.h,
                    .dk_batch_stride = dk_st.b,
                    .dk_row_stride = dk_st.r,
                    .dk_head_stride = dk_st.h,
                    .dv_batch_stride = dv_st.b,
                    .dv_row_stride = dv_st.r,
                    .dv_head_stride = dv_st.h,
                    .dq_accum_batch_stride = dqa_st.b,
                    .dq_accum_row_stride = dqa_st.r,
                    .dq_accum_head_stride = dqa_st.h,
                    .lse_batch_stride = l_st.b,
                    .lse_head_stride = l_st.h,
                    .num_batch = batch,
                    .scheduler_metadata = sched_meta_ptr,
                    .l2_bytes = dev.l2_cache_bytes,
                });
            } else if (entry.source == .flash_bwd_sm120 and info.bulk_reduce == 0) {
                const k_map = if (row_k > 0)
                    try encodeAttnMap(ctx, k_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
                else
                    try encodeAttnMap(ctx, q_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes);
                const v_map = if (row_k > 0)
                    try encodeAttnMap(ctx, v_dl, varlen, info.box_columns, 1, info.block_n, info.swizzle_bytes)
                else
                    k_map;
                const q_map = if (row_q > 0)
                    try encodeAttnMap(ctx, q_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes)
                else
                    k_map;
                const do_map = if (row_q > 0)
                    try encodeAttnMap(ctx, do_dl, varlen, info.box_columns, 1, info.block_m, info.swizzle_bytes)
                else
                    k_map;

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
                    .lse_log2 = lse_log2_ptr,
                    .dpsum = dpsum_ptr,
                    .pivot_sum = pivot_sum_ptr,
                    .pivot_key = pivot_key_ptr,
                    .dq_accum = dq_accum_ptr,
                    .dk = p_dk,
                    .dv = p_dv,
                    .cu_seqlens_q = cu_q,
                    .cu_seqlens_k = cu_k,
                    .seqlen_q = row_q,
                    .seqlen_k = row_k,
                    .qhead_per_kvhead = qpk,
                    .softmax_scale_log2 = p_scale_log2,
                    .softmax_scale = p_scale,
                    .window_size_left = wl,
                    .window_size_right = wr,
                    .dk_batch_stride = dk_st.b,
                    .dk_row_stride = dk_st.r,
                    .dk_head_stride = dk_st.h,
                    .dv_batch_stride = dv_st.b,
                    .dv_row_stride = dv_st.r,
                    .dv_head_stride = dv_st.h,
                    .dq_accum_batch_stride = dqa_st.b,
                    .dq_accum_row_stride = dqa_st.r,
                    .dq_accum_head_stride = dqa_st.h,
                    .lse_batch_stride = l_st.b,
                    .lse_head_stride = l_st.h,
                    .num_batch = batch,
                    .scheduler_metadata = sched_meta_ptr,
                    .l2_bytes = dev.l2_cache_bytes,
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
                    .lse_log2 = lse_log2_ptr,
                    .dpsum = dpsum_ptr,
                    .pivot_sum = pivot_sum_ptr,
                    .pivot_key = pivot_key_ptr,
                    .dk = p_dk,
                    .dv = p_dv,
                    .cu_seqlens_q = cu_q,
                    .cu_seqlens_k = cu_k,
                    .seqlen_q = row_q,
                    .seqlen_k = row_k,
                    .qhead_per_kvhead = qpk,
                    .softmax_scale_log2 = p_scale_log2,
                    .softmax_scale = p_scale,
                    .window_size_left = wl,
                    .window_size_right = wr,
                    .dk_batch_stride = dk_st.b,
                    .dk_row_stride = dk_st.r,
                    .dk_head_stride = dk_st.h,
                    .dv_batch_stride = dv_st.b,
                    .dv_row_stride = dv_st.r,
                    .dv_head_stride = dv_st.h,
                    .lse_batch_stride = l_st.b,
                    .lse_head_stride = l_st.h,
                    .num_batch = batch,
                    .scheduler_metadata = sched_meta_ptr,
                    .dk_map = dk_map,
                    .dv_map = dv_map,
                    .l2_bytes = dev.l2_cache_bytes,
                });
            }
        }

        // 5. Postprocess (dQ convert + pivot scatter)
        if (row_q > 0) {
            const post_gx = rowBlocks(row_q, batch, 16, varlen, ws.has_sched_meta);
            const zero_st: Strides3 = .{ .b = 0, .r = 0, .h = 0 };
            const has_dk_accum = (ws.use_dk_fix or ws.use_dkv_accum) and row_k > 0;
            try launchBwdPostprocess(
                mod_idx,
                dq_accum_ptr,
                dq_dl.addr(),
                pivot_sum_ptr,
                pivot_key_ptr,
                q_dl.addr(),
                k_dl.addr(),
                if (has_dk_accum) dkv_or_dk_fix_ptr else 0,
                if (use_dk_fix) dk_states_ptr else 0,
                cu_q,
                row_q,
                qpk,
                p_scale,
                dqa_st,
                tensorStrides3(dq_dl, varlen),
                tensorStrides3(q_dl, varlen),
                tensorStrides3(k_dl, varlen),
                if (has_dk_accum) dka_st else zero_st,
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
        if (ws.use_dkv_accum and row_k > 0) {
            const kv_gx = dt.ceilDiv(row_k, 16);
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
        } else if (use_dk_fix and row_q > 0) {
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
