//! Declarative test and benchmark cases for FlashAttention ops.

const std = @import("std");
const host = @import("host");
const kc = @import("../kernel_case.zig");
const ib = @import("../input_builder.zig");

const attn = host.ops.attn;
const Axis = kc.Axis;

const attn_out_tol: kc.OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 2e-2, .rtol = 2e-2 } },
};

const attn_lse_tol: kc.OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 1e-2, .rtol = 1e-2 } },
};

const bitwise_tol: kc.OutputTolerance = .{
    .default = .bitwise,
};

fn invSqrtF64(comptime d: u64) f64 {
    return 1.0 / @sqrt(@as(f64, @floatFromInt(d)));
}

fn logLenF32(comptime n: u64) f32 {
    return @log(@as(f32, @floatFromInt(n)));
}

fn denseFwdCase(
    comptime id: []const u8,
    comptime b: u64,
    comptime sq: u64,
    comptime sk: u64,
    comptime hq: u64,
    comptime hkv: u64,
    comptime d: u64,
    comptime wl: i64,
    comptime wr: i64,
    comptime dynamic_group: ?[]const u8,
    comptime benchmark: bool,
) kc.KernelCase(attn.attn_fwd.Params) {
    const sq_axis = if (dynamic_group != null)
        Axis.dynamic("sq", sq, .{ .min = 64, .max = 8192, .multiple_of = 64 })
    else
        Axis.fixed(sq);
    const sk_axis = if (dynamic_group != null)
        Axis.dynamic("sk", sk, .{ .min = 64, .max = 8192, .multiple_of = 64 })
    else
        Axis.fixed(sk);
    return .{
        .id = id,
        .dynamic_group = dynamic_group,
        .benchmark = benchmark,
        .min_sm_arch = 80,
        .inputs = .{
            .q = ib.gaussian(.{ Axis.fixed(b), sq_axis, Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.5),
            .k = ib.gaussian(.{ Axis.fixed(b), sk_axis, Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.5),
            .v = ib.gaussian(.{ Axis.fixed(b), sk_axis, Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.5),
            .cu_seqlens_q = null,
            .cu_seqlens_k = null,
            .max_seqlen_q = @intCast(sq),
            .max_seqlen_k = @intCast(sk),
            .softmax_scale = invSqrtF64(d),
            .window_left = wl,
            .window_right = wr,
        },
        .tolerances = .{
            .out = attn_out_tol,
            .lse = attn_lse_tol,
        },
    };
}

fn varlenFwdCase(
    comptime id: []const u8,
    comptime lengths: []const u32,
    comptime total: u64,
    comptime max_seq: u64,
    comptime hq: u64,
    comptime hkv: u64,
    comptime d: u64,
    comptime wl: i64,
    comptime wr: i64,
) kc.KernelCase(attn.attn_fwd.Params) {
    return .{
        .id = id,
        .min_sm_arch = 80,
        .inputs = .{
            .q = ib.gaussian(.{ Axis.fixed(total), Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.5),
            .k = ib.gaussian(.{ Axis.fixed(total), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.5),
            .v = ib.gaussian(.{ Axis.fixed(total), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.5),
            .cu_seqlens_q = ib.varlenSeqlens(lengths),
            .cu_seqlens_k = ib.varlenSeqlens(lengths),
            .max_seqlen_q = @intCast(max_seq),
            .max_seqlen_k = @intCast(max_seq),
            .softmax_scale = invSqrtF64(d),
            .window_left = wl,
            .window_right = wr,
        },
        .tolerances = .{
            .out = attn_out_tol,
            .lse = attn_lse_tol,
        },
    };
}

pub const attn_fwd_cases = [_]kc.KernelCase(attn.attn_fwd.Params){
    denseFwdCase("attn_fwd_dense_hd64_128", 2, 128, 128, 8, 8, 64, -1, -1, null, false),
    denseFwdCase("attn_fwd_causal_hd64_128", 2, 128, 128, 8, 8, 64, -1, 0, null, false),
    denseFwdCase("attn_fwd_dense_hd128_256", 2, 256, 256, 8, 8, 128, -1, -1, "attn_fwd_hd128", false),
    denseFwdCase("attn_fwd_causal_hd128_1024", 2, 1024, 1024, 8, 8, 128, -1, 0, "attn_fwd_hd128", true),
    denseFwdCase("attn_fwd_causal_hd128_4096", 2, 4096, 4096, 8, 8, 128, -1, 0, "attn_fwd_hd128", true),
    denseFwdCase("attn_fwd_gqa_hd128_256", 2, 256, 256, 16, 4, 128, -1, -1, null, false),
    denseFwdCase("attn_fwd_gqa_causal_hd128_256", 2, 256, 256, 16, 4, 128, -1, 0, null, false),
    denseFwdCase("attn_fwd_sliding_hd128_256", 2, 256, 256, 8, 8, 128, 64, 0, null, false),
    varlenFwdCase("attn_fwd_varlen_hd128_320", &.{ 64, 128, 32, 96 }, 320, 128, 8, 8, 128, -1, -1),
    varlenFwdCase("attn_fwd_varlen_causal_gqa_hd128_320", &.{ 64, 128, 64, 64 }, 320, 128, 16, 4, 128, -1, 0),
};

fn denseBwdCase(
    comptime id: []const u8,
    comptime b: u64,
    comptime sq: u64,
    comptime sk: u64,
    comptime hq: u64,
    comptime hkv: u64,
    comptime d: u64,
    comptime wl: i64,
    comptime wr: i64,
    comptime dynamic_group: ?[]const u8,
    comptime benchmark: bool,
) kc.KernelCase(attn.attn_bwd.Params) {
    const sq_axis = if (dynamic_group != null)
        Axis.dynamic("sq", sq, .{ .min = 64, .max = 2048, .multiple_of = 64 })
    else
        Axis.fixed(sq);
    const sk_axis = if (dynamic_group != null)
        Axis.dynamic("sk", sk, .{ .min = 64, .max = 2048, .multiple_of = 64 })
    else
        Axis.fixed(sk);
    return .{
        .id = id,
        .dynamic_group = dynamic_group,
        .benchmark = benchmark,
        .min_sm_arch = 80,
        .inputs = .{
            .q = ib.gaussian(.{ Axis.fixed(b), sq_axis, Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.2),
            .k = ib.gaussian(.{ Axis.fixed(b), sk_axis, Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.2),
            .v = ib.gaussian(.{ Axis.fixed(b), sk_axis, Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.2),
            .out = ib.gaussian(.{ Axis.fixed(b), sq_axis, Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.2),
            .dout = ib.gaussian(.{ Axis.fixed(b), sq_axis, Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.2),
            .lse = ib.constantF32(.{ Axis.fixed(b), Axis.fixed(hq), sq_axis }, logLenF32(sk)),
            .cu_seqlens_q = null,
            .cu_seqlens_k = null,
            .max_seqlen_q = @intCast(sq),
            .max_seqlen_k = @intCast(sk),
            .softmax_scale = invSqrtF64(d),
            .window_left = wl,
            .window_right = wr,
        },
        .tolerances = .{
            .dq = attn_out_tol,
            .dk = attn_out_tol,
            .dv = attn_out_tol,
        },
    };
}

fn varlenBwdCase(
    comptime id: []const u8,
    comptime lengths: []const u32,
    comptime total: u64,
    comptime max_seq: u64,
    comptime hq: u64,
    comptime hkv: u64,
    comptime d: u64,
    comptime wl: i64,
    comptime wr: i64,
) kc.KernelCase(attn.attn_bwd.Params) {
    return .{
        .id = id,
        .min_sm_arch = 80,
        .inputs = .{
            .q = ib.gaussian(.{ Axis.fixed(total), Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.2),
            .k = ib.gaussian(.{ Axis.fixed(total), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.2),
            .v = ib.gaussian(.{ Axis.fixed(total), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.2),
            .out = ib.gaussian(.{ Axis.fixed(total), Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.2),
            .dout = ib.gaussian(.{ Axis.fixed(total), Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.2),
            .lse = ib.constantF32(.{ Axis.fixed(hq), Axis.fixed(total) }, logLenF32(max_seq)),
            .cu_seqlens_q = ib.varlenSeqlens(lengths),
            .cu_seqlens_k = ib.varlenSeqlens(lengths),
            .max_seqlen_q = @intCast(max_seq),
            .max_seqlen_k = @intCast(max_seq),
            .softmax_scale = invSqrtF64(d),
            .window_left = wl,
            .window_right = wr,
        },
        .tolerances = .{
            .dq = attn_out_tol,
            .dk = attn_out_tol,
            .dv = attn_out_tol,
        },
    };
}

pub const attn_bwd_cases = [_]kc.KernelCase(attn.attn_bwd.Params){
    denseBwdCase("attn_bwd_dense_hd64_128", 2, 128, 128, 8, 8, 64, -1, -1, null, false),
    denseBwdCase("attn_bwd_causal_hd64_128", 2, 128, 128, 8, 8, 64, -1, 0, null, false),
    denseBwdCase("attn_bwd_dense_hd128_256", 2, 256, 256, 8, 8, 128, -1, -1, "attn_bwd_hd128", false),
    denseBwdCase("attn_bwd_causal_hd128_1024", 2, 1024, 1024, 8, 8, 128, -1, 0, "attn_bwd_hd128", true),
    denseBwdCase("attn_bwd_gqa_hd128_128", 2, 128, 128, 16, 4, 128, -1, -1, null, false),
    denseBwdCase("attn_bwd_gqa_causal_hd128_128", 2, 128, 128, 16, 4, 128, -1, 0, null, false),
    varlenBwdCase("attn_bwd_varlen_hd128_320", &.{ 64, 128, 32, 96 }, 320, 128, 8, 8, 128, -1, -1),
    varlenBwdCase("attn_bwd_varlen_causal_hd128_320", &.{ 64, 128, 64, 64 }, 320, 128, 8, 8, 128, -1, 0),
};

fn uniformLengths(comptime n: usize, comptime val: u32) [n]u32 {
    return @splat(val);
}

const lengths_4 = [_]u32{ 32, 64, 48, 96 };
const lengths_32 = uniformLengths(32, 64);
const lengths_64 = uniformLengths(64, 32);

// Ragged non-aligned segments covering zero-query, short (<= 8), m64 (<= 64 and
// partial tail > 128), m128 (> 64 filling), and both q < k and q > k.
const ragged_q = [_]u32{ 7, 0, 33, 65, 131, 8 };
const ragged_k = [_]u32{ 11, 5, 31, 71, 133, 13 };
const q_33 = ragged_q ++ uniformLengths(26, 3) ++ [_]u32{67};
const k_33 = ragged_k ++ uniformLengths(26, 5) ++ [_]u32{69};

comptime {
    for ([_]struct { q: []const u32, k: []const u32 }{
        .{ .q = &ragged_q, .k = &ragged_k },
        .{ .q = q_33[0..32], .k = k_33[0..32] },
        .{ .q = &q_33, .k = &k_33 },
    }) |pair| {
        const tq = totalLength(pair.q);
        const tk = totalLength(pair.k);
        std.debug.assert(pair.q.len == pair.k.len);
        std.debug.assert(tq != tk);
        std.debug.assert(tq % 16 != 0 and tk % 16 != 0);
        var has_zero_q = false;
        var has_q_lt_k = false;
        var has_q_gt_k = false;
        for (pair.q, pair.k) |nq, nk| {
            std.debug.assert(nk > 0);
            if (nq == 0) has_zero_q = true else {
                if (nq < nk) has_q_lt_k = true;
                if (nq > nk) has_q_gt_k = true;
            }
        }
        std.debug.assert(has_zero_q and has_q_lt_k and has_q_gt_k);
    }
}

pub const prepare_inter_seq_meta_cases = [_]kc.KernelCase(attn.prepare_inter_seq_meta.Params){
    .{
        .id = "prepare_inter_seq_meta_causal_4",
        .min_sm_arch = 80,
        .inputs = .{
            .cu_seqlens_q = ib.varlenSeqlens(&lengths_4),
            .cu_seqlens_k = ib.varlenSeqlens(&lengths_4),
            .visibility_bits = ib.visibilityBits(4, .causal_block),
        },
        .tolerances = .{
            .visibility_bits_t = bitwise_tol,
            .cu_visible_k = bitwise_tol,
            .cu_visible_q = bitwise_tol,
        },
    },
    .{
        .id = "prepare_inter_seq_meta_all_4",
        .min_sm_arch = 80,
        .inputs = .{
            .cu_seqlens_q = ib.varlenSeqlens(&lengths_4),
            .cu_seqlens_k = ib.varlenSeqlens(&lengths_4),
            .visibility_bits = ib.visibilityBits(4, .all_visible),
        },
        .tolerances = .{
            .visibility_bits_t = bitwise_tol,
            .cu_visible_k = bitwise_tol,
            .cu_visible_q = bitwise_tol,
        },
    },
    .{
        .id = "prepare_inter_seq_meta_causal_32",
        .min_sm_arch = 80,
        .inputs = .{
            .cu_seqlens_q = ib.varlenSeqlens(&lengths_32),
            .cu_seqlens_k = ib.varlenSeqlens(&lengths_32),
            .visibility_bits = ib.visibilityBits(32, .causal_block),
        },
        .tolerances = .{
            .visibility_bits_t = bitwise_tol,
            .cu_visible_k = bitwise_tol,
            .cu_visible_q = bitwise_tol,
        },
    },
    .{
        .id = "prepare_inter_seq_meta_causal_asymmetric_33",
        .min_sm_arch = 80,
        .inputs = .{
            .cu_seqlens_q = ib.varlenSeqlens(&q_33),
            .cu_seqlens_k = ib.varlenSeqlens(&k_33),
            .visibility_bits = ib.visibilityBits(q_33.len, .causal_block),
        },
        .tolerances = .{
            .visibility_bits_t = bitwise_tol,
            .cu_visible_k = bitwise_tol,
            .cu_visible_q = bitwise_tol,
        },
    },
    .{
        .id = "prepare_inter_seq_meta_causal_64",
        .benchmark = true,
        .min_sm_arch = 80,
        .inputs = .{
            .cu_seqlens_q = ib.varlenSeqlens(&lengths_64),
            .cu_seqlens_k = ib.varlenSeqlens(&lengths_64),
            .visibility_bits = ib.visibilityBits(64, .causal_block),
        },
        .tolerances = .{
            .visibility_bits_t = bitwise_tol,
            .cu_visible_k = bitwise_tol,
            .cu_visible_q = bitwise_tol,
        },
    },
    .{
        .id = "prepare_inter_seq_meta_all_64",
        .min_sm_arch = 80,
        .inputs = .{
            .cu_seqlens_q = ib.varlenSeqlens(&lengths_64),
            .cu_seqlens_k = ib.varlenSeqlens(&lengths_64),
            .visibility_bits = ib.visibilityBits(64, .all_visible),
        },
        .tolerances = .{
            .visibility_bits_t = bitwise_tol,
            .cu_visible_k = bitwise_tol,
            .cu_visible_q = bitwise_tol,
        },
    },
};

const inter_seq_lengths = [_]u32{ 64, 128, 64, 128 };

const WindowInit = union(enum) {
    uniform: struct { left: i32, right: i32 },
    cyclic: u32,
};

const InterSeq = struct {
    q: []const u32 = &inter_seq_lengths,
    k: []const u32 = &inter_seq_lengths,
    // Pattern stored directly in visibility_bits (forward) or visibility_bits_t (backward).
    pattern: kc.VisibilityPattern = .all_visible,
    left: i64 = -1,
    right: i64 = -1,
    windows: ?WindowInit = null,
    bwd_std_dev: f32 = 0.2,
    bwd_lse_len: ?u64 = null,
    benchmark: bool = false,

    fn windowSizes(comptime self: InterSeq) ?kc.TensorInput {
        if (self.q.len != self.k.len) @compileError("expected one key segment per query segment");
        const win = self.windows orelse return null;
        if (self.left != -1 or self.right != -1) @compileError("tensor windows replace scalar windows");
        const init: kc.InitRule = switch (win) {
            .uniform => |u| .{ .window_sizes = .{ .left = u.left, .right = u.right } },
            .cyclic => |m| .{ .cyclic_i32 = m },
        };
        return .{
            .axes = &.{ Axis.fixed(2), Axis.fixed(self.q.len) },
            .element_type = .i32,
            .init = init,
        };
    }
};

fn totalLength(comptime lengths: []const u32) u64 {
    var sum: u64 = 0;
    for (lengths) |n| sum += n;
    return sum;
}

// Each row has 16 or 17 disjoint runs (> SequenceRecord.max_key_runs == 5).
// Cycling mod 7 across [2, 33] assigns varying per-sequence left/right bounds.
const checkerboard_33: InterSeq = .{
    .q = &q_33,
    .k = &k_33,
    .pattern = .checkerboard,
    .windows = .{ .cyclic = 7 },
    .bwd_std_dev = 0.5,
    .bwd_lse_len = 16,
};

fn interSeqFwdCase(
    comptime id: []const u8,
    comptime hq: u64,
    comptime hkv: u64,
    comptime d: u64,
    comptime spec: InterSeq,
) kc.KernelCase(attn.inter_seq_attn_fwd.Params) {
    const tq = totalLength(spec.q);
    const tk = totalLength(spec.k);
    return .{
        .id = id,
        .benchmark = spec.benchmark,
        .min_sm_arch = 80,
        .inputs = .{
            .q = ib.gaussian(.{ Axis.fixed(tq), Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.5),
            .k = ib.gaussian(.{ Axis.fixed(tk), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.5),
            .v = ib.gaussian(.{ Axis.fixed(tk), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.5),
            .cu_seqlens_q = ib.varlenSeqlens(spec.q),
            .cu_seqlens_k = ib.varlenSeqlens(spec.k),
            .visibility_bits = ib.visibilityBits(spec.q.len, spec.pattern),
            .cu_visible_k = ib.visibleSeqlens(spec.k, spec.pattern),
            .window_sizes = spec.windowSizes(),
            .softmax_scale = invSqrtF64(d),
            .window_left = spec.left,
            .window_right = spec.right,
        },
        .tolerances = .{
            .out = attn_out_tol,
            .lse = attn_lse_tol,
        },
    };
}

fn interSeqImoegenFwdCase(
    comptime id: []const u8,
    comptime seq_len: u32,
    comptime hq: u64,
    comptime hkv: u64,
    comptime d: u64,
) kc.KernelCase(attn.inter_seq_attn_fwd.Params) {
    const lens = [_]u32{ seq_len, seq_len };
    return interSeqFwdCase(id, hq, hkv, d, .{
        .q = &lens,
        .k = &lens,
        .pattern = .diagonal,
        .benchmark = true,
    });
}

pub const inter_seq_attn_fwd_cases = [_]kc.KernelCase(attn.inter_seq_attn_fwd.Params){
    interSeqFwdCase("inter_seq_attn_fwd_mha_hd128_384", 8, 8, 128, .{}),
    interSeqFwdCase("inter_seq_attn_fwd_gqa_hd128_384", 8, 2, 128, .{}),
    interSeqFwdCase("inter_seq_attn_fwd_causal_hd128_384", 8, 8, 128, .{ .right = 0, .benchmark = true }),
    interSeqImoegenFwdCase("inter_seq_attn_fwd_imoegen_1024px_hd128", 1024, 20, 20, 128),
    interSeqImoegenFwdCase("inter_seq_attn_fwd_imoegen_1536px_hd128", 2304, 20, 20, 128),
    interSeqImoegenFwdCase("inter_seq_attn_fwd_imoegen_2048px_hd128", 4096, 20, 20, 128),
    interSeqFwdCase("inter_seq_attn_fwd_mha_hd64_causal_32", 4, 4, 64, .{
        .q = q_33[0..32],
        .k = k_33[0..32],
        .pattern = .causal_block,
        .right = 0,
    }),
    interSeqFwdCase("inter_seq_attn_fwd_gqa_hd64_checkerboard_windows_33", 8, 2, 64, checkerboard_33),
    interSeqFwdCase("inter_seq_attn_fwd_mha_hd128_diagonal_windows_6", 4, 4, 128, .{
        .q = &ragged_q,
        .k = &ragged_k,
        .pattern = .diagonal,
        .windows = .{ .uniform = .{ .left = 13, .right = 3 } },
    }),
    interSeqFwdCase("inter_seq_attn_fwd_gqa_hd128_sliding_6", 8, 2, 128, .{
        .q = &ragged_q,
        .k = &ragged_k,
        .left = 17,
        .right = 0,
    }),
};

fn interSeqBwdCase(
    comptime id: []const u8,
    comptime hq: u64,
    comptime hkv: u64,
    comptime d: u64,
    comptime spec: InterSeq,
) kc.KernelCase(attn.inter_seq_attn_bwd.Params) {
    const tq = totalLength(spec.q);
    const tk = totalLength(spec.k);
    const lse_len = spec.bwd_lse_len orelse tk;
    return .{
        .id = id,
        .benchmark = spec.benchmark,
        .min_sm_arch = 80,
        .inputs = .{
            .q = ib.gaussian(.{ Axis.fixed(tq), Axis.fixed(hq), Axis.fixed(d) }, .bf16, spec.bwd_std_dev),
            .k = ib.gaussian(.{ Axis.fixed(tk), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, spec.bwd_std_dev),
            .v = ib.gaussian(.{ Axis.fixed(tk), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, spec.bwd_std_dev),
            .out = ib.gaussian(.{ Axis.fixed(tq), Axis.fixed(hq), Axis.fixed(d) }, .bf16, spec.bwd_std_dev),
            .dout = ib.gaussian(.{ Axis.fixed(tq), Axis.fixed(hq), Axis.fixed(d) }, .bf16, spec.bwd_std_dev),
            .lse = ib.constantF32(.{ Axis.fixed(hq), Axis.fixed(tq) }, logLenF32(lse_len)),
            .cu_seqlens_q = ib.varlenSeqlens(spec.q),
            .cu_seqlens_k = ib.varlenSeqlens(spec.k),
            .visibility_bits_t = ib.visibilityBits(spec.q.len, spec.pattern),
            .cu_visible_q = ib.visibleSeqlens(spec.q, spec.pattern),
            .window_sizes = spec.windowSizes(),
            .softmax_scale = invSqrtF64(d),
            .window_left = spec.left,
            .window_right = spec.right,
        },
        .tolerances = .{
            .dq = attn_out_tol,
            .dk = attn_out_tol,
            .dv = attn_out_tol,
        },
    };
}

pub const inter_seq_attn_bwd_cases = [_]kc.KernelCase(attn.inter_seq_attn_bwd.Params){
    interSeqBwdCase("inter_seq_attn_bwd_mha_hd128_384", 8, 8, 128, .{}),
    interSeqBwdCase("inter_seq_attn_bwd_gqa_hd128_384", 8, 2, 128, .{}),
    interSeqBwdCase("inter_seq_attn_bwd_causal_hd128_384", 8, 8, 128, .{ .right = 0, .benchmark = true }),
    interSeqBwdCase("inter_seq_attn_bwd_gqa_hd64_checkerboard_windows_33", 8, 2, 64, checkerboard_33),
    // Stored lower-triangular visibility_bits_t corresponds to an upper-triangular logical
    // forward visibility relation, exercising non-symmetric transpose orientation in backward.
    interSeqBwdCase("inter_seq_attn_bwd_mha_hd128_asymmetric_33", 8, 8, 128, .{
        .q = &q_33,
        .k = &k_33,
        .pattern = .causal_block,
        .left = 17,
        .right = 0,
        .bwd_std_dev = 0.5,
        .bwd_lse_len = 16,
    }),
};
