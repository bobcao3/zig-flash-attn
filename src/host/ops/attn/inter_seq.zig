const configs = @import("configs");
const std = @import("std");
const host = @import("host");
const dt = host.device_table;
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
const requireTmaAligned = @import("root.zig").requireTmaAligned;
const validateAttnDataTensor = @import("root.zig").validateAttnDataTensor;
const validateLseTensor = @import("root.zig").validateLseTensor;
const validatePackedI32Vec = @import("root.zig").validatePackedI32Vec;
const validatePackedI32Matrix = @import("root.zig").validatePackedI32Matrix;
const validateWindowSizes = @import("root.zig").validateWindowSizes;

pub const InterSeqAttnBwdParams = struct {
    q: host.Tensor,
    k: host.Tensor,
    v: host.Tensor,
    out: host.Tensor,
    dout: host.Tensor,
    lse: host.Tensor,
    cu_seqlens_q: host.Tensor,
    cu_seqlens_k: host.Tensor,
    visibility_bits_t: host.Tensor,
    cu_visible_q: host.Tensor,
    window_sizes: ?host.Tensor,
    softmax_scale: f64,
    window_left: i64,
    window_right: i64,
    dq: host.MutTensor,
    dk: host.MutTensor,
    dv: host.MutTensor,
    workspace: host.MutTensor,
};

pub const InterSeqAttnFwdParams = struct {
    q: host.Tensor,
    k: host.Tensor,
    v: host.Tensor,
    cu_seqlens_q: host.Tensor,
    cu_seqlens_k: host.Tensor,
    visibility_bits: host.Tensor,
    cu_visible_k: host.Tensor,
    window_sizes: ?host.Tensor,
    softmax_scale: f64,
    window_left: i64,
    window_right: i64,
    out: host.MutTensor,
    lse: host.MutTensor,
    workspace: host.MutTensor,
};

pub const PrepareInterSeqMetaParams = struct {
    cu_seqlens_q: host.Tensor,
    cu_seqlens_k: host.Tensor,
    visibility_bits: host.Tensor,
    visibility_bits_t: host.MutTensor,
    cu_visible_k: host.MutTensor,
    cu_visible_q: host.MutTensor,
};

pub const prepare_inter_seq_meta = struct {
    pub const Params = PrepareInterSeqMetaParams;

    pub fn layouts(
        eval: anytype,
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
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
        try eval.requirePositive(nseq_plus_1, error.InvalidBatch);
        try eval.requireExtentEq(nseq_plus_1, eval.axis(args.cu_seqlens_k, 0));
        const nseq = eval.sub(nseq_plus_1, eval.constant(1));
        const nwords = eval.ceilDiv(nseq, eval.constant(32));
        try eval.requireExtentEq(eval.axis(args.visibility_bits, 0), nseq);
        try eval.requireExtentEq(eval.axis(args.visibility_bits, 1), nwords);
        return .{
            .visibility_bits_t = eval.buffer(&.{ nseq, nwords }, .i32, dev, .contiguous),
            .cu_visible_k = eval.buffer(&.{nseq_plus_1}, .i32, dev, .contiguous),
            .cu_visible_q = eval.buffer(&.{nseq_plus_1}, .i32, dev, .contiguous),
        };
    }

    pub fn workCounts(p: Params) !host.WorkCounts {
        if (p.cu_seqlens_q.dl.ndim != 1 or p.cu_seqlens_k.dl.ndim != 1 or
            p.cu_visible_k.dl.ndim != 1 or p.cu_visible_q.dl.ndim != 1 or
            p.visibility_bits.dl.ndim != 2 or p.visibility_bits_t.dl.ndim != 2)
        {
            return error.InvalidRank;
        }
        const ca = host.layout.checkedAddU64;
        return .{
            .flop_count = 0,
            .read_bytes = try ca(try ca(try p.cu_seqlens_q.dl.checkedNbytes(), try p.cu_seqlens_k.dl.checkedNbytes()), try p.visibility_bits.dl.checkedNbytes()),
            .write_bytes = try ca(try ca(try p.visibility_bits_t.dl.checkedNbytes(), try p.cu_visible_k.dl.checkedNbytes()), try p.cu_visible_q.dl.checkedNbytes()),
            .compute_unit = .none,
        };
    }

    pub const Exec = struct {
        cu_q_dl: *const host.DLTensor,
        num_seq: u32,
        meta_mod: ?u16,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        const cu_q_dl = p.cu_seqlens_q.dl;
        if (!cu_q_dl.isCuda()) return error.ExpectedCudaTensor;
        const dev_id = cu_q_dl.device.device_id;
        const nseq_plus_1 = try validatePackedI32Vec(dev_id, cu_q_dl, null);
        if (nseq_plus_1 == 0) return error.InvalidBatch;
        _ = try validatePackedI32Vec(dev_id, p.cu_seqlens_k.dl, nseq_plus_1);
        const num_seq = try dt.toU32(nseq_plus_1 - 1);
        const words = dt.ceilDiv(num_seq, 32);
        try validatePackedI32Matrix(dev_id, p.visibility_bits.dl, num_seq, words);
        try validatePackedI32Matrix(dev_id, p.visibility_bits_t.dl, num_seq, words);
        _ = try validatePackedI32Vec(dev_id, p.cu_visible_k.dl, nseq_plus_1);
        _ = try validatePackedI32Vec(dev_id, p.cu_visible_q.dl, nseq_plus_1);
        if (num_seq == 0) {
            return .{
                .cu_q_dl = cu_q_dl,
                .num_seq = 0,
                .meta_mod = null,
            };
        }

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
        if (num_seq == 0) {
            // Initialize the single-element prefix arrays `[0]` when there are zero sequences.
            try ctx.memsetD32(p.cu_visible_k.dl.addr(), 0, 1);
            try ctx.memsetD32(p.cu_visible_q.dl.addr(), 0, 1);
            return;
        }
        const meta_mod = exec.meta_mod.?;
        // 1. inter_sequence_transpose
        {
            const words = dt.ceilDiv(num_seq, 32);
            try submit(ctx, meta_mod, .inter_seq_transpose, .{
                .grid = .{ dt.ceilDiv(words * words, 8), 1, 1 },
                .block = .{ 256, 1, 1 },
            }, .{
                .visibility_bits = p.visibility_bits.dl.addr(),
                .visibility_bits_t = p.visibility_bits_t.dl.addr(),
                .count = num_seq,
            });
        }

        // 2. inter_sequence_count_visible_tokens
        {
            try submit(ctx, meta_mod, .inter_seq_count, .{
                .grid = .{ 1, 1, 1 },
                .block = .{ 1024, 1, 1 },
            }, .{
                .visibility_bits = p.visibility_bits.dl.addr(),
                .visibility_bits_t = p.visibility_bits_t.dl.addr(),
                .cu_seqlens_q = cu_q_dl.addr(),
                .cu_seqlens_k = p.cu_seqlens_k.dl.addr(),
                .cu_visible_k = p.cu_visible_k.dl.addr(),
                .cu_visible_q = p.cu_visible_q.dl.addr(),
                .count = num_seq,
            });
        }
    }
};

const Request = struct { num_seq: u32, tq: u32, tk: u32, hq: u32, hkv: u32, d: u32, budget: u64 = std.math.maxInt(u64), bps: u32 = 1 };
pub const inter_seq_attn_fwd = struct {
    pub const Params = InterSeqAttnFwdParams;

    pub const Workspace = struct {
        pub fn exactBytes(dev: host.DeviceInfo, w: anytype) !u64 {
            const selected = select(dev, .{
                .num_seq = try dt.toU32(w.num_seq),
                .tq = try dt.toU32(w.tq),
                .tk = try dt.toU32(w.tk),
                .hq = try dt.toU32(w.hq),
                .hkv = try dt.toU32(w.hkv),
                .d = try dt.toU32(w.d),
            }) catch |err| switch (err) {
                error.ShapeOverflow => return error.ShapeOverflow,
                else => return 0,
            };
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
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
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
        try eval.requireRank(args.cu_seqlens_k, 1);
        try eval.requireRank(args.visibility_bits, 2);
        try eval.requireRank(args.cu_visible_k, 1);
        try eval.requireElement(args.q, .bf16, error.InvalidDtype);
        try eval.requireElement(args.k, .bf16, error.InvalidDtype);
        try eval.requireElement(args.v, .bf16, error.InvalidDtype);
        try eval.requireElement(args.cu_seqlens_q, .i32, error.InvalidDtype);
        try eval.requireElement(args.cu_seqlens_k, .i32, error.InvalidDtype);
        try eval.requireElement(args.visibility_bits, .i32, error.InvalidDtype);
        try eval.requireElement(args.cu_visible_k, .i32, error.InvalidDtype);
        const dev = eval.deviceOf(args.q);
        const elem = eval.elementOf(args.q);
        const tq = eval.axis(args.q, 0);
        const tk = eval.axis(args.k, 0);
        const hq = eval.axis(args.q, 1);
        const hkv = eval.axis(args.k, 1);
        const d = eval.axis(args.q, 2);
        try eval.requireExtentEq(tk, eval.axis(args.v, 0));
        try eval.requireExtentEq(hkv, eval.axis(args.v, 1));
        try eval.requireExtentEq(d, eval.axis(args.k, 2));
        try eval.requireExtentEq(d, eval.axis(args.v, 2));
        const nseq_plus_1 = eval.axis(args.cu_seqlens_q, 0);
        try eval.requirePositive(nseq_plus_1, error.InvalidBatch);
        try eval.requireExtentEq(nseq_plus_1, eval.axis(args.cu_seqlens_k, 0));
        try eval.requireExtentEq(nseq_plus_1, eval.axis(args.cu_visible_k, 0));
        const num_seq = eval.sub(nseq_plus_1, eval.constant(1));
        const nwords = eval.ceilDiv(num_seq, eval.constant(32));
        try eval.requireExtentEq(eval.axis(args.visibility_bits, 0), num_seq);
        try eval.requireExtentEq(eval.axis(args.visibility_bits, 1), nwords);
        if (comptime !@TypeOf(eval.*).is_symbolic) {
            if (num_seq == 0 and (tq > 0 or tk > 0)) return error.InvalidBatch;
            if (args.window_sizes) |ws_desc| {
                try eval.requireSameCudaDevice(args.q, ws_desc);
                try eval.requireElement(ws_desc, .i32, error.InvalidDtype);
                if (ws_desc.ndim != 1 and ws_desc.ndim != 2) return error.InvalidRank;
                const expected_win = try host.layout.checkedMulU64(2, num_seq);
                var actual_win: u64 = 1;
                for (0..ws_desc.ndim) |i| actual_win = try host.layout.checkedMulU64(actual_win, ws_desc.shape[i]);
                if (actual_win != expected_win) return error.ShapeMismatch;
                if (ws_desc.ndim == 2 and (ws_desc.shape[0] != 2 or ws_desc.shape[1] != num_seq)) {
                    return error.ShapeMismatch;
                }
            }
        }
        const ws = try eval.deviceWorkspace(Workspace, .{
            .num_seq = num_seq,
            .tq = tq,
            .tk = tk,
            .hq = hq,
            .hkv = hkv,
            .d = d,
        }, dev);
        return .{
            .out = eval.matchingShape(args.q, elem, .last_axis_contiguous),
            .lse = eval.buffer(&.{ hq, tq }, .f32, dev, .contiguous),
            .workspace = ws,
        };
    }

    pub fn workCounts(p: Params) !host.WorkCounts {
        if (p.q.dl.ndim != 3 or p.k.dl.ndim != 3 or p.v.dl.ndim != 3 or p.out.dl.ndim != 3 or
            p.lse.dl.ndim != 2 or p.cu_seqlens_q.dl.ndim != 1 or p.cu_seqlens_k.dl.ndim != 1 or
            p.cu_visible_k.dl.ndim != 1 or p.visibility_bits.dl.ndim != 2)
        {
            return error.InvalidRank;
        }
        if (p.window_sizes) |ws| {
            if (ws.dl.ndim != 1 and ws.dl.ndim != 2) return error.InvalidRank;
        }
        const ca = host.layout.checkedAddU64;
        const read_bytes = try ca(
            try ca(
                try ca(try p.q.dl.checkedNbytes(), try p.k.dl.checkedNbytes()),
                try ca(try p.v.dl.checkedNbytes(), try p.cu_seqlens_q.dl.checkedNbytes()),
            ),
            try ca(
                try ca(try p.cu_seqlens_k.dl.checkedNbytes(), try p.visibility_bits.dl.checkedNbytes()),
                try ca(try p.cu_visible_k.dl.checkedNbytes(), try host.layout.checkedOptionalBytesDL(p.window_sizes)),
            ),
        );
        const write_bytes = try ca(try p.out.dl.checkedNbytes(), try p.lse.dl.checkedNbytes());
        const cu_len = try p.cu_seqlens_q.dl.checkedDim(0);
        if (cu_len == 0) return error.InvalidBatch;
        const flops = try varlenAttnFlops(
            try p.q.dl.checkedDim(0),
            try p.k.dl.checkedDim(0),
            cu_len - 1,
            try p.q.dl.checkedDim(1),
            try p.q.dl.checkedDim(2),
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

    const Selected = struct { choice: selection.InterSeqFwdChoice, ws: selection.InterSeqFwdWorkspaceLayout };
    fn select(dev: dt.DeviceInfo, req: Request) !Selected {
        const choice = try selection.selectInterSeqFwd(dev, req.d, if (req.hkv > 0) req.hq / req.hkv else 1);
        const info = dt.attn_modules[choice.mod_idx].launch;
        const ws = try selection.computeInterSeqFwdWorkspace(dev, info, choice.persistent, choice.packing, req.num_seq, req.tq, req.d, dev.sm_count * @max(req.bps, 1), req.budget);
        if (req.budget < ws.total_bytes) return error.WorkspaceTooSmall;
        return .{ .ws = ws, .choice = choice };
    }
    pub const Exec = struct {
        q_dl: *const host.DLTensor,
        k_dl: *const host.DLTensor,
        v_dl: *const host.DLTensor,
        o_dl: *const host.DLTensor,
        lse_dl: *const host.DLTensor,
        total_q: u32,
        total_k: u32,
        num_head_q: u32,
        num_head_kv: u32,
        head_dim: u32,
        num_seq: u32,
        qpk: u32,
        wl: i32,
        wr: i32,
        dev: dt.DeviceInfo,
        choice: selection.InterSeqFwdChoice,
        ws: selection.InterSeqFwdWorkspaceLayout,
    };
    pub fn plan(env: host.PlanEnv, p: Params) !?Exec {
        const q_dl = p.q.dl;
        const k_dl = p.k.dl;
        const v_dl = p.v.dl;
        const o_dl = p.out.dl;
        const lse_dl = p.lse.dl;
        if (!q_dl.isCuda()) return error.ExpectedCudaTensor;
        const dev_id = q_dl.device.device_id;
        try validateAttnDataTensor(dev_id, q_dl, 3, false);
        try validateAttnDataTensor(dev_id, k_dl, 3, false);
        try validateAttnDataTensor(dev_id, v_dl, 3, false);
        try validateAttnDataTensor(dev_id, o_dl, 3, true);
        try validateLseTensor(dev_id, lse_dl, 2);

        const nseq_plus_1 = try validatePackedI32Vec(dev_id, p.cu_seqlens_q.dl, null);
        if (nseq_plus_1 == 0) return error.InvalidBatch;
        _ = try validatePackedI32Vec(dev_id, p.cu_seqlens_k.dl, nseq_plus_1);
        _ = try validatePackedI32Vec(dev_id, p.cu_visible_k.dl, nseq_plus_1);
        const num_seq = try dt.toU32(nseq_plus_1 - 1);
        try validatePackedI32Matrix(dev_id, p.visibility_bits.dl, num_seq, dt.ceilDiv(num_seq, 32));
        if (p.window_sizes) |win| try validateWindowSizes(dev_id, win.dl, num_seq);

        const total_q = try dt.toU32(try q_dl.checkedDim(0));
        const total_k = try dt.toU32(try k_dl.checkedDim(0));
        const num_head_q = try dt.toU32(try q_dl.checkedDim(1));
        const num_head_kv = try dt.toU32(try k_dl.checkedDim(1));
        const head_dim = try dt.toU32(try q_dl.checkedDim(2));
        if (num_head_q == 0 or num_head_kv == 0 or num_head_q % num_head_kv != 0) return error.InvalidShape;
        if (num_seq == 0) {
            if (total_q > 0 or total_k > 0) return error.InvalidBatch;
            return null;
        }
        if (total_q == 0) return null;
        const qpk = num_head_q / num_head_kv;
        const wl = std.math.cast(i32, p.window_left) orelse return error.InvalidShape;
        const wr = std.math.cast(i32, p.window_right) orelse return error.InvalidShape;

        const dev = env.dev;
        const selected = try select(dev, .{ .num_seq = num_seq, .tq = total_q, .tk = total_k, .hq = num_head_q, .hkv = num_head_kv, .d = head_dim, .budget = env.workspace.bytes });
        const choice = selected.choice;
        if (choice.persistent and dt.attn_modules[choice.mod_idx].source != .flash_fwd_persistent_sm80) {
            try requireTmaAligned(q_dl, true, true);
            try requireTmaAligned(k_dl, true, total_k > 0);
            try requireTmaAligned(v_dl, true, total_k > 0);
        }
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
            .ws = selected.ws,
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
        const entry = dt.attn_modules[choice.mod_idx];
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
        const sec_heads = selection.sectionHeads(dev, num_head_q, num_head_kv, head_dim, total_k);
        const max_block_work: u64 = @as(u64, info.block_m / 64) * dt.ceilDiv(total_k, 64);
        const may_split = entry.source != .flash_fwd_persistent_sm120 or
            sec_heads < num_head_q or
            max_block_work >= configs.inter_sequence_splits.min_block_work;
        const effective_splits: u32 = if (may_split) ws.o_accum_splits else 0;
        const seq_rec_ptr = ws_base + ws.sequence_records_off;
        const split_counters_ptr: u64 = if (effective_splits > 0) ws_base + ws.split_counters_off else 0;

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
            effective_splits,
            seq_rec_ptr,
            win_sizes_ptr,
            wl,
            wr,
            choice.packing,
            info.pdl != 0,
            ctx,
        );

        const q_st = tensorStrides3(q_dl, true);
        const k_st = tensorStrides3(k_dl, true);
        const v_st = tensorStrides3(v_dl, true);
        const o_st = tensorStrides3(o_dl, true);
        const l_st = lseStrides(lse_dl, true);
        const scale_log2: f32 = @floatCast(p.softmax_scale * std.math.log2e);
        const o_addr = o_dl.addr();
        const lse_addr = lse_dl.addr();

        if (!choice.persistent) {
            // Single-tile SM80 hd256 inter-sequence (34 params)
            const heads = @max(@as(u32, 1), sec_heads / choice.packing);
            const sections = (num_head_q / choice.packing) / heads;
            try submit(ctx, choice.mod_idx, .fwd, .{
                .grid = .{ ws.capacity * heads, sections, 1 },
                .block = .{ info.threads, 1, 1 },
                .shared_bytes = info.shared_bytes,
                .pdl = false,
            }, .{
                .q = q_dl.addr(),
                .k = if (total_k > 0) k_dl.addr() else 0,
                .v = if (total_k > 0) v_dl.addr() else 0,
                .o = o_addr,
                .lse = lse_addr,
                .cu_seqlens_q = cu_q,
                .cu_seqlens_k = cu_k,
                .seqlen_q = total_q,
                .seqlen_k = total_k,
                .qhead_per_kvhead = qpk,
                .softmax_scale_log2 = scale_log2,
                .window_size_left = wl,
                .window_size_right = wr,
                .q_batch_stride = 0,
                .q_row_stride = q_st.r,
                .q_head_stride = q_st.h,
                .k_batch_stride = 0,
                .k_row_stride = k_st.r,
                .k_head_stride = k_st.h,
                .v_batch_stride = 0,
                .v_row_stride = v_st.r,
                .v_head_stride = v_st.h,
                .o_batch_stride = 0,
                .o_row_stride = o_st.r,
                .o_head_stride = o_st.h,
                .lse_batch_stride = 0,
                .lse_head_stride = l_st.h,
                .num_batch = num_seq,
                .visibility_bits = vis,
                .window_sizes = win_sizes_ptr,
                .block_table = ws_base,
                .sequence_records = seq_rec_ptr,
                .num_head = num_head_q,
                .l2_bytes = dev.l2_cache_bytes,
            });
            return;
        }

        // Persistent inter-sequence forward (34 params)
        const bt0 = ws_base + ws.block_table_m64_off;
        const bt1 = ws_base + ws.block_table_m128_off;
        const bt2 = ws_base + ws.block_table_m192_off;
        const bt3 = ws_base + ws.block_table_m256_off;
        const o_accum_addr: u64 = if (effective_splits > 0) ws_base + ws.o_accum_off else 0;

        const grid_x: u32 = if (info.scheduling_mode == .clc) blk: {
            comptime std.debug.assert(configs.inter_sequence_splits.max_splits == 4);
            const blocks = selection.varlenBlocks(total_q * choice.packing, num_seq, info.block_m);
            const base_tiles = blocks * (num_head_q / choice.packing);
            const extra: u32 = if (effective_splits > 0)
                @intCast(@min(
                    @as(u64, 3) * base_tiles,
                    (@as(u64, 4) * resident_ctas) / 3,
                ))
            else
                0;
            break :blk base_tiles + extra;
        } else resident_ctas;

        if (entry.source == .flash_fwd_persistent_sm80) {
            try submit(ctx, choice.mod_idx, .fwd, .{
                .grid = .{ grid_x, 1, 1 },
                .block = .{ info.threads, 1, 1 },
                .shared_bytes = info.shared_bytes,
                .pdl = false,
            }, .{
                .q = q_dl.addr(),
                .k = if (total_k > 0) k_dl.addr() else 0,
                .v = if (total_k > 0) v_dl.addr() else 0,
                .o = o_addr,
                .lse = lse_addr,
                .q_row_stride = q_st.r,
                .q_head_stride = q_st.h,
                .k_row_stride = k_st.r,
                .k_head_stride = k_st.h,
                .v_row_stride = v_st.r,
                .v_head_stride = v_st.h,
                .o_row_stride = o_st.r,
                .o_head_stride = o_st.h,
                .lse_head_stride = l_st.h,
                .cu_seqlens_q = cu_q,
                .cu_seqlens_k = cu_k,
                .visibility_bits = vis,
                .window_sizes = win_sizes_ptr,
                .window_size_left = wl,
                .window_size_right = wr,
                .softmax_scale_log2 = scale_log2,
                .num_sequences = num_seq,
                .num_head = num_head_q,
                .qhead_per_kvhead = qpk,
                .block_table_m64 = bt0,
                .block_table_m128 = bt1,
                .block_table_m192 = bt2,
                .block_table_m256 = bt3,
                .sequence_records = seq_rec_ptr,
                .section_heads = sec_heads,
                .table_capacity = ws.capacity,
                .o_accum = o_accum_addr,
                .o_accum_splits = ws.o_accum_splits,
                .num_sm = dev.sm_count,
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
            .o = o_addr,
            .lse = lse_addr,
            .q_row_stride = q_st.r,
            .q_head_stride = q_st.h,
            .k_row_stride = k_st.r,
            .k_head_stride = k_st.h,
            .v_row_stride = v_st.r,
            .v_head_stride = v_st.h,
            .o_row_stride = o_st.r,
            .o_head_stride = o_st.h,
            .lse_head_stride = l_st.h,
            .cu_seqlens_q = cu_q,
            .cu_seqlens_k = cu_k,
            .visibility_bits = vis,
            .window_sizes = win_sizes_ptr,
            .window_size_left = wl,
            .window_size_right = wr,
            .softmax_scale_log2 = scale_log2,
            .num_sequences = num_seq,
            .num_head = num_head_q,
            .qhead_per_kvhead = qpk,
            .block_table_m64 = bt0,
            .block_table_m128 = bt1,
            .block_table_m192 = bt2,
            .block_table_m256 = bt3,
            .sequence_records = seq_rec_ptr,
            .section_heads = sec_heads,
            .table_capacity = ws.capacity,
            .o_accum = o_accum_addr,
            .o_accum_splits = effective_splits,
            .num_sm = dev.sm_count,
        });
    }
};

pub const inter_seq_attn_bwd = struct {
    const Selected = struct { mod_idx: u16, ws: selection.InterSeqBwdWorkspaceLayout };
    fn select(dev: dt.DeviceInfo, req: Request) !Selected {
        const idx = try selection.selectInterSeqBwd(dev, req.d);
        const ws = try selection.computeInterSeqBwdWorkspace(dt.attn_modules[idx].launch, req.num_seq, req.tq, req.tk, req.hq, req.hkv, req.d);
        if (req.budget < ws.total_bytes) return error.WorkspaceTooSmall;
        return .{ .ws = ws, .mod_idx = idx };
    }
    pub const Params = InterSeqAttnBwdParams;

    pub const Workspace = struct {
        pub fn exactBytes(dev: host.DeviceInfo, w: anytype) !u64 {
            const selected = select(dev, .{
                .num_seq = try dt.toU32(w.num_seq),
                .tq = try dt.toU32(w.tq),
                .tk = try dt.toU32(w.tk),
                .hq = try dt.toU32(w.hq),
                .hkv = try dt.toU32(w.hkv),
                .d = try dt.toU32(w.d),
            }) catch |err| switch (err) {
                error.ShapeOverflow => return error.ShapeOverflow,
                else => return 0,
            };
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
        args: host.LayoutArgs(@TypeOf(eval.*), Params),
    ) !host.LayoutResults(@TypeOf(eval.*), Params) {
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
        try eval.requireRank(args.out, 3);
        try eval.requireRank(args.dout, 3);
        try eval.requireRank(args.lse, 2);
        try eval.requireRank(args.cu_seqlens_q, 1);
        try eval.requireRank(args.cu_seqlens_k, 1);
        try eval.requireRank(args.visibility_bits_t, 2);
        try eval.requireRank(args.cu_visible_q, 1);
        try eval.requireElement(args.q, .bf16, error.InvalidDtype);
        try eval.requireElement(args.k, .bf16, error.InvalidDtype);
        try eval.requireElement(args.v, .bf16, error.InvalidDtype);
        try eval.requireElement(args.out, .bf16, error.InvalidDtype);
        try eval.requireElement(args.dout, .bf16, error.InvalidDtype);
        try eval.requireElement(args.lse, .f32, error.InvalidDtype);
        try eval.requireElement(args.cu_seqlens_q, .i32, error.InvalidDtype);
        try eval.requireElement(args.cu_seqlens_k, .i32, error.InvalidDtype);
        try eval.requireElement(args.visibility_bits_t, .i32, error.InvalidDtype);
        try eval.requireElement(args.cu_visible_q, .i32, error.InvalidDtype);
        const dev = eval.deviceOf(args.q);
        const elem = eval.elementOf(args.q);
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
        const nseq_plus_1 = eval.axis(args.cu_seqlens_q, 0);
        try eval.requirePositive(nseq_plus_1, error.InvalidBatch);
        try eval.requireExtentEq(nseq_plus_1, eval.axis(args.cu_seqlens_k, 0));
        try eval.requireExtentEq(nseq_plus_1, eval.axis(args.cu_visible_q, 0));
        const num_seq = eval.sub(nseq_plus_1, eval.constant(1));
        const nwords = eval.ceilDiv(num_seq, eval.constant(32));
        try eval.requireExtentEq(eval.axis(args.visibility_bits_t, 0), num_seq);
        try eval.requireExtentEq(eval.axis(args.visibility_bits_t, 1), nwords);
        if (comptime !@TypeOf(eval.*).is_symbolic) {
            if (num_seq == 0 and (tq > 0 or tk > 0)) return error.InvalidBatch;
            if (args.window_sizes) |ws_desc| {
                try eval.requireSameCudaDevice(args.q, ws_desc);
                try eval.requireElement(ws_desc, .i32, error.InvalidDtype);
                if (ws_desc.ndim != 1 and ws_desc.ndim != 2) return error.InvalidRank;
                const expected_win = try host.layout.checkedMulU64(2, num_seq);
                var actual_win: u64 = 1;
                for (0..ws_desc.ndim) |i| actual_win = try host.layout.checkedMulU64(actual_win, ws_desc.shape[i]);
                if (actual_win != expected_win) return error.ShapeMismatch;
                if (ws_desc.ndim == 2 and (ws_desc.shape[0] != 2 or ws_desc.shape[1] != num_seq)) {
                    return error.ShapeMismatch;
                }
            }
        }
        const ws = try eval.deviceWorkspace(Workspace, .{
            .num_seq = num_seq,
            .tq = tq,
            .tk = tk,
            .hq = hq,
            .hkv = hkv,
            .d = d,
        }, dev);
        return .{
            .dq = eval.matchingShape(args.q, elem, .contiguous),
            .dk = eval.matchingShape(args.k, elem, .contiguous),
            .dv = eval.matchingShape(args.v, elem, .contiguous),
            .workspace = ws,
        };
    }

    pub fn workCounts(p: Params) !host.WorkCounts {
        if (p.q.dl.ndim != 3 or p.k.dl.ndim != 3 or p.v.dl.ndim != 3 or p.out.dl.ndim != 3 or
            p.dout.dl.ndim != 3 or p.dq.dl.ndim != 3 or p.dk.dl.ndim != 3 or p.dv.dl.ndim != 3 or
            p.lse.dl.ndim != 2 or p.cu_seqlens_q.dl.ndim != 1 or p.cu_seqlens_k.dl.ndim != 1 or
            p.cu_visible_q.dl.ndim != 1 or p.visibility_bits_t.dl.ndim != 2)
        {
            return error.InvalidRank;
        }
        if (p.window_sizes) |ws| {
            if (ws.dl.ndim != 1 and ws.dl.ndim != 2) return error.InvalidRank;
        }
        const ca = host.layout.checkedAddU64;
        const read_bytes = try ca(
            try ca(
                try ca(try p.q.dl.checkedNbytes(), try p.k.dl.checkedNbytes()),
                try ca(try p.v.dl.checkedNbytes(), try p.out.dl.checkedNbytes()),
            ),
            try ca(
                try ca(
                    try ca(try p.dout.dl.checkedNbytes(), try p.lse.dl.checkedNbytes()),
                    try ca(try p.cu_seqlens_q.dl.checkedNbytes(), try p.cu_seqlens_k.dl.checkedNbytes()),
                ),
                try ca(
                    try ca(try p.visibility_bits_t.dl.checkedNbytes(), try p.cu_visible_q.dl.checkedNbytes()),
                    try host.layout.checkedOptionalBytesDL(p.window_sizes),
                ),
            ),
        );
        const write_bytes = try ca(try ca(try p.dq.dl.checkedNbytes(), try p.dk.dl.checkedNbytes()), try p.dv.dl.checkedNbytes());
        const cu_len = try p.cu_seqlens_q.dl.checkedDim(0);
        if (cu_len == 0) return error.InvalidBatch;
        const flops = try varlenAttnFlops(
            try p.q.dl.checkedDim(0),
            try p.k.dl.checkedDim(0),
            cu_len - 1,
            try p.q.dl.checkedDim(1),
            try p.q.dl.checkedDim(2),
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
        dev: dt.DeviceInfo,
        mod_idx: u16,
        entry: dt.AttnModuleEntry,
        info: dt.AttnLaunch,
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
        if (!q_dl.isCuda()) return error.ExpectedCudaTensor;
        const dev_id = q_dl.device.device_id;
        try validateAttnDataTensor(dev_id, q_dl, 3, false);
        try validateAttnDataTensor(dev_id, k_dl, 3, false);
        try validateAttnDataTensor(dev_id, v_dl, 3, false);
        try validateAttnDataTensor(dev_id, o_dl, 3, false);
        try validateAttnDataTensor(dev_id, do_dl, 3, false);
        try validateAttnDataTensor(dev_id, dq_dl, 3, true);
        try validateAttnDataTensor(dev_id, dk_dl, 3, true);
        try validateAttnDataTensor(dev_id, dv_dl, 3, true);
        try validateLseTensor(dev_id, lse_dl, 2);

        const nseq_plus_1 = try validatePackedI32Vec(dev_id, p.cu_seqlens_q.dl, null);
        if (nseq_plus_1 == 0) return error.InvalidBatch;
        _ = try validatePackedI32Vec(dev_id, p.cu_seqlens_k.dl, nseq_plus_1);
        _ = try validatePackedI32Vec(dev_id, p.cu_visible_q.dl, nseq_plus_1);
        const num_seq = try dt.toU32(nseq_plus_1 - 1);
        try validatePackedI32Matrix(dev_id, p.visibility_bits_t.dl, num_seq, dt.ceilDiv(num_seq, 32));
        if (p.window_sizes) |win| try validateWindowSizes(dev_id, win.dl, num_seq);

        const total_q = try dt.toU32(try q_dl.checkedDim(0));
        const total_k = try dt.toU32(try k_dl.checkedDim(0));
        const num_head_q = try dt.toU32(try q_dl.checkedDim(1));
        const num_head_kv = try dt.toU32(try k_dl.checkedDim(1));
        const head_dim = try dt.toU32(try q_dl.checkedDim(2));
        if (num_head_q == 0 or num_head_kv == 0 or num_head_q % num_head_kv != 0) return error.InvalidShape;
        if (num_seq == 0) {
            if (total_q > 0 or total_k > 0) return error.InvalidBatch;
            return null;
        }
        if (total_q == 0 and total_k == 0) return null;
        const qpk = num_head_q / num_head_kv;
        const wl = std.math.cast(i32, p.window_left) orelse return error.InvalidShape;
        const wr = std.math.cast(i32, p.window_right) orelse return error.InvalidShape;
        const window: selection.Window = .{ .left = wl, .right = wr };

        const dev = env.dev;
        const selected = try select(dev, .{ .num_seq = num_seq, .tq = total_q, .tk = total_k, .hq = num_head_q, .hkv = num_head_kv, .d = head_dim, .budget = env.workspace.bytes });
        const mod_idx = selected.mod_idx;
        const entry = dt.attn_modules[mod_idx];
        const info = entry.launch;
        const ws = selected.ws;
        if (env.workspace.bytes < ws.total_bytes) return error.WorkspaceTooSmall;
        if (ws.total_bytes > 0 and env.workspace.ptr == 0) return error.NullPointer;
        if (num_head_q > std.math.maxInt(u16) or num_head_kv > std.math.maxInt(u16)) {
            return error.GridDimOverflow;
        }
        const cluster_ctas: u32 = @max(info.cluster_ctas, 1);
        const key_block: u32 = cluster_ctas * info.block_n;
        const num_n_blocks: u32 = if (ws.has_sched_meta)
            ws.sched_meta_entries
        else
            try selection.checkedVarlenBlocks(total_k, num_seq, key_block);
        _ = try dt.toGridDim(@as(u64, cluster_ctas) * num_n_blocks);
        const ctas_u64: u64 = @as(u64, cluster_ctas) * num_n_blocks * num_head_kv;
        const num_qhead_splits: u32 = if (info.box_columns != 0 and info.cluster_ctas == 0)
            selection.qheadSplits(dev, info, qpk, window, @intCast(@min(ctas_u64, std.math.maxInt(u32))))
        else
            1;
        if (@as(u64, num_head_kv) * num_qhead_splits > std.math.maxInt(u16)) return error.GridDimOverflow;
        if (total_q > 0) {
            const pre_gx: u32 = if (ws.has_sched_meta)
                dt.ceilDiv(total_q, 32)
            else
                try selection.checkedVarlenBlocks(total_q, num_seq, 32);
            _ = try dt.toGridDim(pre_gx);
            _ = std.math.mul(u64, @as(u64, pre_gx) * num_head_q, 256) catch return error.GridDimOverflow;
            const post_gx: u32 = if (ws.has_sched_meta)
                dt.ceilDiv(total_q, 16)
            else
                try selection.checkedVarlenBlocks(total_q, num_seq, 16);
            _ = try dt.toGridDim(post_gx);
        }
        if (entry.source != .flash_bwd_sm80) {
            if (ws.total_bytes > 0 and !dt.isAligned(env.workspace.ptr, 16)) {
                return error.AlignmentRequired;
            }
            try requireTmaAligned(q_dl, true, total_q > 0);
            try requireTmaAligned(do_dl, true, total_q > 0);
            try requireTmaAligned(k_dl, true, total_k > 0);
            try requireTmaAligned(v_dl, true, total_k > 0);
            if (info.dkv_box_rows != 0) {
                try requireTmaAligned(dk_dl, true, total_k > 0);
                try requireTmaAligned(dv_dl, true, total_k > 0);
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
            const dk_addr = dk_dl.addr();
            const dv_addr = dv_dl.addr();
            const scale_log2: f32 = @floatCast(p.softmax_scale * std.math.log2e);
            const scale: f32 = @floatCast(p.softmax_scale);
            const dk_st = tensorStrides3(dk_dl, true);
            const dv_st = tensorStrides3(dv_dl, true);

            const ctas_u64: u64 = @as(u64, cluster_ctas) * num_n_blocks * num_head_kv;
            const num_qhead_splits: u32 = if (info.box_columns != 0 and info.cluster_ctas == 0)
                selection.qheadSplits(dev, info, qpk, window, @intCast(@min(ctas_u64, std.math.maxInt(u32))))
            else
                1;
            const dyn_cluster: [3]u32 = if (num_qhead_splits > 1) .{ 1, num_qhead_splits, 1 } else .{ 1, 1, 1 };

            if (entry.source == .flash_bwd_sm80) {
                const q_st = tensorStrides3(q_dl, true);
                const k_st = tensorStrides3(k_dl, true);
                const v_st = tensorStrides3(v_dl, true);
                const do_st = tensorStrides3(do_dl, true);

                try submit(ctx, mod_idx, .bwd, .{
                    .grid = .{ cluster_ctas * num_n_blocks, num_head_kv * num_qhead_splits, 1 },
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
                    .dk = dk_addr,
                    .dv = dv_addr,
                    .cu_seqlens_q = cu_q,
                    .cu_seqlens_k = cu_k,
                    .seqlen_q = total_q,
                    .seqlen_k = total_k,
                    .qhead_per_kvhead = qpk,
                    .softmax_scale_log2 = scale_log2,
                    .softmax_scale = scale,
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
                    .num_batch = num_seq,
                    .scheduler_metadata = sched_meta_ptr,
                    .visibility_bits = vis_t,
                    .window_sizes = win_sizes_ptr,
                    .l2_bytes = dev.l2_cache_bytes,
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
                    .lse_log2 = lse_log2_ptr,
                    .dpsum = dpsum_ptr,
                    .pivot_sum = pivot_sum_ptr,
                    .pivot_key = pivot_key_ptr,
                    .dk = dk_addr,
                    .dv = dv_addr,
                    .cu_seqlens_q = cu_q,
                    .cu_seqlens_k = cu_k,
                    .seqlen_q = total_q,
                    .seqlen_k = total_k,
                    .qhead_per_kvhead = qpk,
                    .softmax_scale_log2 = scale_log2,
                    .softmax_scale = scale,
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
                    .num_batch = num_seq,
                    .scheduler_metadata = sched_meta_ptr,
                    .dk_map = dk_map,
                    .dv_map = dv_map,
                    .visibility_bits = vis_t,
                    .window_sizes = win_sizes_ptr,
                    .l2_bytes = dev.l2_cache_bytes,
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

test "inter_seq_attn_fwd plan enforces workspace budget, zero-query no-op, contiguity, and alignment" {
    const FakeBuf = struct {
        shape: [3]i64 = .{ 0, 0, 0 },
        strides: [3]i64 = .{ 0, 0, 0 },
        dl: host.DLTensor = undefined,

        fn init(self: *@This(), addr: usize, et: host.layout.ElementType, dims: []const u64) void {
            var st: i64 = 1;
            var i = dims.len;
            while (i > 0) {
                i -= 1;
                self.shape[i] = @intCast(dims[i]);
                self.strides[i] = st;
                st *= @max(self.shape[i], 1);
            }
            self.dl = .{
                .data = @ptrFromInt(addr),
                .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
                .ndim = @intCast(dims.len),
                .dtype = et.toDL(),
                .shape = &self.shape,
                .strides = &self.strides,
                .byte_offset = 0,
            };
        }
    };

    const dev = dt.DeviceInfo.synthetic(120, 128);
    const num_seq: u64 = 33;
    const tq: u64 = 389;
    const tk: u64 = 463;
    const hq: u64 = 8;
    const hkv: u64 = 2;
    const d: u64 = 64;
    const exact = try inter_seq_attn_fwd.Workspace.exactBytes(dev, .{
        .num_seq = num_seq,
        .tq = tq,
        .tk = tk,
        .hq = hq,
        .hkv = hkv,
        .d = d,
    });
    try std.testing.expect(exact > 0);

    var q_b: FakeBuf = .{};
    var k_b: FakeBuf = .{};
    var v_b: FakeBuf = .{};
    var o_b: FakeBuf = .{};
    var lse_b: FakeBuf = .{};
    var cuq_b: FakeBuf = .{};
    var cuk_b: FakeBuf = .{};
    var vis_b: FakeBuf = .{};
    var cvk_b: FakeBuf = .{};
    var win_b: FakeBuf = .{};
    var ws_b: FakeBuf = .{};
    q_b.init(0x20_0000, .bf16, &.{ tq, hq, d });
    k_b.init(0x40_0000, .bf16, &.{ tk, hkv, d });
    v_b.init(0x60_0000, .bf16, &.{ tk, hkv, d });
    o_b.init(0x80_0000, .bf16, &.{ tq, hq, d });
    lse_b.init(0xa0_0000, .f32, &.{ hq, tq });
    cuq_b.init(0xc0_0000, .i32, &.{num_seq + 1});
    cuk_b.init(0xc1_0000, .i32, &.{num_seq + 1});
    vis_b.init(0xc2_0000, .i32, &.{ num_seq, 2 });
    cvk_b.init(0xc3_0000, .i32, &.{num_seq + 1});
    win_b.init(0xc4_0000, .i32, &.{ 2, num_seq });
    ws_b.init(0x100_0000, .u8, &.{exact});

    const params: InterSeqAttnFwdParams = .{
        .q = .{ .dl = &q_b.dl },
        .k = .{ .dl = &k_b.dl },
        .v = .{ .dl = &v_b.dl },
        .cu_seqlens_q = .{ .dl = &cuq_b.dl },
        .cu_seqlens_k = .{ .dl = &cuk_b.dl },
        .visibility_bits = .{ .dl = &vis_b.dl },
        .cu_visible_k = .{ .dl = &cvk_b.dl },
        .window_sizes = .{ .dl = &win_b.dl },
        .softmax_scale = 0.125,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &o_b.dl },
        .lse = .{ .dl = &lse_b.dl },
        .workspace = .{ .dl = &ws_b.dl },
    };

    const ok_env: host.PlanEnv = .{ .dev = dev, .workspace = .{ .ptr = 0x100_0000, .bytes = exact } };
    const exec = (try inter_seq_attn_fwd.plan(ok_env, params)).?;
    try std.testing.expectEqual(@as(u32, num_seq), exec.num_seq);
    try std.testing.expectEqual(exact, exec.ws.total_bytes);

    // Budget below the unsplit metadata floor (block tables + sequence records) must fail.
    const floor_exec = (try inter_seq_attn_fwd.plan(.{ .dev = dev, .workspace = .{ .ptr = 0x100_0000, .bytes = exact - 1 } }, params)).?;
    try std.testing.expectEqual(@as(u32, 0), floor_exec.ws.o_accum_splits);
    try std.testing.expect(floor_exec.ws.total_bytes > 0 and floor_exec.ws.total_bytes < exact);
    const short_env: host.PlanEnv = .{ .dev = dev, .workspace = .{ .ptr = 0x100_0000, .bytes = floor_exec.ws.total_bytes - 1 } };
    try std.testing.expectError(error.WorkspaceTooSmall, inter_seq_attn_fwd.plan(short_env, params));

    // Non-contiguous window_sizes must be rejected at plan time.
    var bad_win = win_b;
    bad_win.dl.shape = &bad_win.shape;
    bad_win.dl.strides = &bad_win.strides;
    bad_win.strides[0] = @intCast(num_seq + 4);
    var p_bad_win = params;
    p_bad_win.window_sizes = .{ .dl = &bad_win.dl };
    try std.testing.expectError(error.ExpectedContiguous, inter_seq_attn_fwd.plan(ok_env, p_bad_win));

    // Misaligned TMA tensor (not 16-byte aligned on SM120) must be rejected.
    var unaligned_q = q_b;
    unaligned_q.dl.shape = &unaligned_q.shape;
    unaligned_q.dl.strides = &unaligned_q.strides;
    unaligned_q.dl.data = @ptrFromInt(0x20_0002);
    var p_unaligned = params;
    p_unaligned.q = .{ .dl = &unaligned_q.dl };
    try std.testing.expectError(error.AlignmentRequired, inter_seq_attn_fwd.plan(ok_env, p_unaligned));

    // Zero total queries with non-zero keys is a valid no-op plan (returns null).
    var zq: FakeBuf = .{};
    var zo: FakeBuf = .{};
    var zlse: FakeBuf = .{};
    zq.init(0x20_0000, .bf16, &.{ 0, hq, d });
    zo.init(0x80_0000, .bf16, &.{ 0, hq, d });
    zlse.init(0xa0_0000, .f32, &.{ hq, 0 });
    var p_zero_q = params;
    p_zero_q.q = .{ .dl = &zq.dl };
    p_zero_q.out = .{ .dl = &zo.dl };
    p_zero_q.lse = .{ .dl = &zlse.dl };
    try std.testing.expectEqual(@as(?inter_seq_attn_fwd.Exec, null), try inter_seq_attn_fwd.plan(ok_env, p_zero_q));
}

test "inter_seq_attn_fwd plans hd=512 MHA and GQA 16:1 on SM90 and SM100 via sm80 persistent fallback" {
    const HostEval = host.HostLayoutEvaluator;
    const tensor = HostEval.TensorDescriptor.init;
    const FakeBuf = struct {
        shape: [3]i64 = .{ 0, 0, 0 },
        strides: [3]i64 = .{ 0, 0, 0 },
        dl: host.DLTensor = undefined,

        fn init(self: *@This(), addr: usize, et: host.layout.ElementType, dims: []const u64) void {
            var st: i64 = 1;
            var i = dims.len;
            while (i > 0) {
                i -= 1;
                self.shape[i] = @intCast(dims[i]);
                self.strides[i] = st;
                st *= @max(self.shape[i], 1);
            }
            self.dl = .{
                .data = @ptrFromInt(addr),
                .device = .{ .device_type = host.layout.kDLCUDA, .device_id = 0 },
                .ndim = @intCast(dims.len),
                .dtype = et.toDL(),
                .shape = &self.shape,
                .strides = &self.strides,
                .byte_offset = 0,
            };
        }
    };

    const num_seq: u64 = 4;
    const tq: u64 = 256;
    const tk: u64 = 256;
    const d: u64 = 512;
    const devices = [_]dt.DeviceInfo{
        dt.DeviceInfo.synthetic(90, 132),
        dt.DeviceInfo.synthetic(100, 148),
    };
    const head_configs = [_]struct { hq: u64, hkv: u64 }{
        .{ .hq = 8, .hkv = 8 },
        .{ .hq = 16, .hkv = 1 },
    };

    for (devices) |dev| {
        const eval: HostEval = .{ .device = dev };
        for (head_configs) |hc| {
            const out_layouts = try host.resolveHostOutputLayouts(inter_seq_attn_fwd, dev, .{
                .q = tensor(&.{ tq, hc.hq, d }, .bf16),
                .k = tensor(&.{ tk, hc.hkv, d }, .bf16),
                .v = tensor(&.{ tk, hc.hkv, d }, .bf16),
                .cu_seqlens_q = tensor(&.{num_seq + 1}, .i32),
                .cu_seqlens_k = tensor(&.{num_seq + 1}, .i32),
                .visibility_bits = tensor(&.{ num_seq, 1 }, .i32),
                .cu_visible_k = tensor(&.{num_seq + 1}, .i32),
                .softmax_scale = 0.044194,
                .window_left = -1,
                .window_right = -1,
            });
            const exact = try out_layouts.workspace.nbytes();
            const bound = inter_seq_attn_fwd.Workspace.boundBytes(&eval, .{
                .num_seq = num_seq,
                .tq = tq,
                .tk = tk,
                .hq = hc.hq,
                .hkv = hc.hkv,
                .d = d,
            });
            try std.testing.expect(exact > 0);
            try std.testing.expect(exact <= bound);

            var q_b: FakeBuf = .{};
            var k_b: FakeBuf = .{};
            var v_b: FakeBuf = .{};
            var o_b: FakeBuf = .{};
            var lse_b: FakeBuf = .{};
            var cuq_b: FakeBuf = .{};
            var cuk_b: FakeBuf = .{};
            var vis_b: FakeBuf = .{};
            var cvk_b: FakeBuf = .{};
            var ws_b: FakeBuf = .{};
            q_b.init(0x20_0000, .bf16, &.{ tq, hc.hq, d });
            k_b.init(0x40_0000, .bf16, &.{ tk, hc.hkv, d });
            v_b.init(0x60_0000, .bf16, &.{ tk, hc.hkv, d });
            o_b.init(0x80_0000, .bf16, &.{ tq, hc.hq, d });
            lse_b.init(0xa0_0000, .f32, &.{ hc.hq, tq });
            cuq_b.init(0xc0_0000, .i32, &.{num_seq + 1});
            cuk_b.init(0xc1_0000, .i32, &.{num_seq + 1});
            vis_b.init(0xc2_0000, .i32, &.{ num_seq, 1 });
            cvk_b.init(0xc3_0000, .i32, &.{num_seq + 1});
            ws_b.init(0x100_0000, .u8, &.{exact});

            const params: InterSeqAttnFwdParams = .{
                .q = .{ .dl = &q_b.dl },
                .k = .{ .dl = &k_b.dl },
                .v = .{ .dl = &v_b.dl },
                .cu_seqlens_q = .{ .dl = &cuq_b.dl },
                .cu_seqlens_k = .{ .dl = &cuk_b.dl },
                .visibility_bits = .{ .dl = &vis_b.dl },
                .cu_visible_k = .{ .dl = &cvk_b.dl },
                .window_sizes = null,
                .softmax_scale = 0.044194,
                .window_left = -1,
                .window_right = -1,
                .out = .{ .dl = &o_b.dl },
                .lse = .{ .dl = &lse_b.dl },
                .workspace = .{ .dl = &ws_b.dl },
            };

            const env: host.PlanEnv = .{ .dev = dev, .workspace = .{ .ptr = 0x100_0000, .bytes = exact } };
            const exec = (try inter_seq_attn_fwd.plan(env, params)).?;
            try std.testing.expect(exec.choice.persistent);
            try std.testing.expectEqual(dt.Source.flash_fwd_persistent_sm80, dt.attn_modules[exec.choice.mod_idx].source);
            try std.testing.expectEqual(@as(u32, 512), dt.attn_modules[exec.choice.mod_idx].head_dim);
            try std.testing.expectEqual(@as(u32, @intCast(hc.hq / hc.hkv)), exec.choice.packing);
            try std.testing.expectEqual(exact, exec.ws.total_bytes);
        }
    }
}
