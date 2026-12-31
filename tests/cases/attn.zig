//! Declarative test and benchmark cases for FlashAttention ops.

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
const inter_seq_total: u64 = 384;
const inter_seq_vis_counts = [_]u32{ 384, 384, 384, 384 };

fn interSeqFwdCase(
    comptime id: []const u8,
    comptime hq: u64,
    comptime hkv: u64,
    comptime d: u64,
    comptime wl: i64,
    comptime wr: i64,
    comptime benchmark: bool,
) kc.KernelCase(attn.inter_seq_attn_fwd.Params) {
    return .{
        .id = id,
        .benchmark = benchmark,
        .min_sm_arch = 80,
        .inputs = .{
            .q = ib.gaussian(.{ Axis.fixed(inter_seq_total), Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.5),
            .k = ib.gaussian(.{ Axis.fixed(inter_seq_total), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.5),
            .v = ib.gaussian(.{ Axis.fixed(inter_seq_total), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.5),
            .cu_seqlens_q = ib.varlenSeqlens(&inter_seq_lengths),
            .cu_seqlens_k = ib.varlenSeqlens(&inter_seq_lengths),
            .visibility_bits = ib.visibilityBits(inter_seq_lengths.len, .all_visible),
            .cu_visible_k = ib.varlenSeqlens(&inter_seq_vis_counts),
            .window_sizes = null,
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

fn interSeqImoegenFwdCase(
    comptime id: []const u8,
    comptime seq_len: u32,
    comptime hq: u64,
    comptime hkv: u64,
    comptime d: u64,
) kc.KernelCase(attn.inter_seq_attn_fwd.Params) {
    const lens = [_]u32{ seq_len, seq_len };
    const vis = [_]u32{ seq_len, seq_len };
    const total: u64 = @as(u64, seq_len) * 2;
    return .{
        .id = id,
        .benchmark = true,
        .min_sm_arch = 80,
        .inputs = .{
            .q = ib.gaussian(.{ Axis.fixed(total), Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.5),
            .k = ib.gaussian(.{ Axis.fixed(total), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.5),
            .v = ib.gaussian(.{ Axis.fixed(total), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.5),
            .cu_seqlens_q = ib.varlenSeqlens(&lens),
            .cu_seqlens_k = ib.varlenSeqlens(&lens),
            .visibility_bits = ib.visibilityBits(lens.len, .diagonal),
            .cu_visible_k = ib.varlenSeqlens(&vis),
            .window_sizes = null,
            .softmax_scale = invSqrtF64(d),
            .window_left = -1,
            .window_right = -1,
        },
        .tolerances = .{
            .out = attn_out_tol,
            .lse = attn_lse_tol,
        },
    };
}

pub const inter_seq_attn_fwd_cases = [_]kc.KernelCase(attn.inter_seq_attn_fwd.Params){
    interSeqFwdCase("inter_seq_attn_fwd_mha_hd128_384", 8, 8, 128, -1, -1, false),
    interSeqFwdCase("inter_seq_attn_fwd_gqa_hd128_384", 8, 2, 128, -1, -1, false),
    interSeqFwdCase("inter_seq_attn_fwd_causal_hd128_384", 8, 8, 128, -1, 0, true),
    interSeqImoegenFwdCase("inter_seq_attn_fwd_imoegen_1024px_hd128", 1024, 20, 20, 128),
    interSeqImoegenFwdCase("inter_seq_attn_fwd_imoegen_1536px_hd128", 2304, 20, 20, 128),
    interSeqImoegenFwdCase("inter_seq_attn_fwd_imoegen_2048px_hd128", 4096, 20, 20, 128),
};

fn interSeqBwdCase(
    comptime id: []const u8,
    comptime hq: u64,
    comptime hkv: u64,
    comptime d: u64,
    comptime wl: i64,
    comptime wr: i64,
    comptime benchmark: bool,
) kc.KernelCase(attn.inter_seq_attn_bwd.Params) {
    return .{
        .id = id,
        .benchmark = benchmark,
        .min_sm_arch = 80,
        .inputs = .{
            .q = ib.gaussian(.{ Axis.fixed(inter_seq_total), Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.2),
            .k = ib.gaussian(.{ Axis.fixed(inter_seq_total), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.2),
            .v = ib.gaussian(.{ Axis.fixed(inter_seq_total), Axis.fixed(hkv), Axis.fixed(d) }, .bf16, 0.2),
            .out = ib.gaussian(.{ Axis.fixed(inter_seq_total), Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.2),
            .dout = ib.gaussian(.{ Axis.fixed(inter_seq_total), Axis.fixed(hq), Axis.fixed(d) }, .bf16, 0.2),
            .lse = ib.constantF32(.{ Axis.fixed(hq), Axis.fixed(inter_seq_total) }, logLenF32(inter_seq_total)),
            .cu_seqlens_q = ib.varlenSeqlens(&inter_seq_lengths),
            .cu_seqlens_k = ib.varlenSeqlens(&inter_seq_lengths),
            .visibility_bits_t = ib.visibilityBits(inter_seq_lengths.len, .all_visible),
            .cu_visible_q = ib.varlenSeqlens(&inter_seq_vis_counts),
            .window_sizes = null,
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

pub const inter_seq_attn_bwd_cases = [_]kc.KernelCase(attn.inter_seq_attn_bwd.Params){
    interSeqBwdCase("inter_seq_attn_bwd_mha_hd128_384", 8, 8, 128, -1, -1, false),
    interSeqBwdCase("inter_seq_attn_bwd_gqa_hd128_384", 8, 2, 128, -1, -1, false),
    interSeqBwdCase("inter_seq_attn_bwd_causal_hd128_384", 8, 8, 128, -1, 0, true),
};
