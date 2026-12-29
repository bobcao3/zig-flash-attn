const std = @import("std");
const kernel_abi = @import("../kernel_abi.zig");
const cfg = @import("root.zig");
const root_cfg = @import("../root.zig");
pub const backward_sequence = .{
    "cu_seqlens_q",      "cu_seqlens_k",       "seqlen_q",      "seqlen_k",
    "qhead_per_kvhead",  "softmax_scale_log2", "softmax_scale", "window_size_left",
    "window_size_right",
};

pub fn strides(comptime tensor: []const u8) [3][]const u8 {
    return .{ tensor ++ "_batch_stride", tensor ++ "_row_stride", tensor ++ "_head_stride" };
}

pub const AttnPrepareVarlenNumBlocks = struct {
    scheduler_metadata: u64,
    cu_seqlens: u64,
    cu_seqlens_other: u64,
    num_batch: u32,
    num_block: u32,
};
pub const InterSeqTranspose = struct {
    visibility_bits: u64,
    visibility_bits_t: u64,
    count: u32,
};
pub const InterSeqBlockTable = struct {
    cu_seqlens_q: u64,
    cu_seqlens_k: u64,
    cu_visible_k: u64,
    visibility_bits: u64,
    workspace: u64,
    capacity: u32,
    count: u32,
    split_counters: u64,
    split_counter_count: u32,
    sequence_records: u64,
    window_sizes: u64,
    window_size_left: i32,
    window_size_right: i32,
    packing: u32,
};
pub const InterSeqCountVisibleTokens = struct {
    visibility_bits: u64,
    visibility_bits_t: u64,
    cu_seqlens_q: u64,
    cu_seqlens_k: u64,
    cu_visible_k: u64,
    cu_visible_q: u64,
    count: u32,
};
pub const AttnBwdPreprocess = struct {
    o: u64,
    do: u64,
    lse: u64,
    lse_log2: u64,
    dpsum: u64,
    pivot_sum: u64,
    pivot_key: u64,
    dq_accum: u64,
    cu_seqlens_q: u64,
    seqlen_q: u32,
    o_batch_stride: u64,
    o_row_stride: u64,
    o_head_stride: u64,
    do_batch_stride: u64,
    do_row_stride: u64,
    do_head_stride: u64,
    lse_batch_stride: u64,
    lse_head_stride: u64,
    dq_accum_batch_stride: u64,
    dq_accum_row_stride: u64,
    dq_accum_head_stride: u64,
    num_batch: u32,
    dk_states: u64,
    dk_state_chunks: u32,
};
pub const AttnBwdClear = struct {
    accumulator: u64,
    chunks: u32,
};
pub const AttnBwdPostprocess = struct {
    dq_accum: u64,
    dq: u64,
    pivot_sum: u64,
    pivot_key: u64,
    q: u64,
    k: u64,
    dk_accum: u64,
    dk_states: u64,
    cu_seqlens_q: u64,
    seqlen_q: u32,
    qhead_per_kvhead: u32,
    softmax_scale: f32,
    dq_accum_batch_stride: u64,
    dq_accum_row_stride: u64,
    dq_accum_head_stride: u64,
    dq_batch_stride: u64,
    dq_row_stride: u64,
    dq_head_stride: u64,
    q_batch_stride: u64,
    q_row_stride: u64,
    q_head_stride: u64,
    k_batch_stride: u64,
    k_row_stride: u64,
    k_head_stride: u64,
    dk_accum_batch_stride: u64,
    dk_accum_row_stride: u64,
    dk_accum_head_stride: u64,
    lse_batch_stride: u64,
    lse_head_stride: u64,
    num_batch: u32,
};
pub const AttnBwdFixDk = struct {
    dk_accum: u64,
    dk_states: u64,
    dk: u64,
    rows: u32,
    accumulator_rows: u32,
    batch_rows: u32,
    dk_batch_stride: u64,
    dk_row_stride: u64,
    dk_head_stride: u64,
};
pub const AttnInterSeqPersistent = struct {
    q: u64,
    k: u64,
    v: u64,
    o: u64,
    lse: u64,
    q_row_stride: u64,
    q_head_stride: u64,
    k_row_stride: u64,
    k_head_stride: u64,
    v_row_stride: u64,
    v_head_stride: u64,
    o_row_stride: u64,
    o_head_stride: u64,
    lse_head_stride: u64,
    cu_seqlens_q: u64,
    cu_seqlens_k: u64,
    visibility_bits: u64,
    window_sizes: u64,
    window_size_left: i32,
    window_size_right: i32,
    softmax_scale_log2: f32,
    num_sequences: u32,
    num_head: u32,
    qhead_per_kvhead: u32,
    block_table_m64: u64,
    block_table_m128: u64,
    block_table_m192: u64,
    block_table_m256: u64,
    sequence_records: u64,
    section_heads: u32,
    table_capacity: u32,
    o_accum: u64,
    o_accum_splits: u32,
    num_sm: u32,
};

fn physical(comptime names: anytype) type {
    var fields: [names.len][]const u8 = undefined;
    var types: [names.len]type = undefined;
    inline for (0..names.len) |i| {
        const n = names[i];
        fields[i] = n;
        types[i] = if (std.mem.endsWith(u8, n, "_map")) kernel_abi.TensorMap else if (std.mem.startsWith(u8, n, "softmax_scale")) f32 else if (std.mem.startsWith(u8, n, "window_size_")) i32 else if (std.mem.startsWith(u8, n, "num_") or std.mem.startsWith(u8, n, "seqlen_") or std.mem.eql(u8, n, "qhead_per_kvhead") or std.mem.eql(u8, n, "l2_bytes") or std.mem.eql(u8, n, "o_accum_warps")) u32 else u64;
    }
    return @Struct(.auto, null, &fields, &types, &@splat(.{}));
}
fn appendProfilingBuf(comptime Base: type) type {
    if (!root_cfg.profiling) return Base;
    const f = @typeInfo(Base).@"struct";
    const names = f.field_names[0..f.field_names.len].* ++ [_][]const u8{"profiling_buf"};
    const types = f.field_types[0..f.field_types.len].* ++ [_]type{u64};
    return @Struct(.auto, null, &names, &types, &@splat(.{}));
}

pub fn KernelAbi(comptime inst: cfg.Instance, comptime role: cfg.AttnKernelKind) type {
    const info = inst.launch;
    const sched = if (info.scheduler_metadata != 0) .{"scheduler_metadata"} else .{};
    const inter = if (info.inter_sequence != 0) .{ "visibility_bits", "window_sizes" } else .{};
    const end = .{ "lse_batch_stride", "lse_head_stride", "num_batch" };
    const l2 = .{"l2_bytes"};
    const prof = if (root_cfg.profiling) .{"profiling_buf"} else .{};
    const maps = .{ "q_map", "k_map", "v_map" };
    const tma = maps ++ .{"do_map"};
    const grad = .{ "lse_log2", "dpsum", "pivot_sum", "pivot_key" };
    const dkv = .{ "dk", "dv" };
    const tail = backward_sequence ++ strides("dk") ++ strides("dv");
    const pref = .{ "o", "lse", "cu_seqlens_q", "cu_seqlens_k", "seqlen_q", "seqlen_k", "qhead_per_kvhead", "softmax_scale_log2", "window_size_left", "window_size_right" };
    const tma_tail = .{ "num_m_blocks", "num_head", "num_batch" } ++ strides("o") ++ .{ "lse_batch_stride", "lse_head_stride" };
    return switch (role) {
        .fwd_prepare, .bwd_prepare => AttnPrepareVarlenNumBlocks,
        .bwd_clear => AttnBwdClear,
        .bwd_preprocess => AttnBwdPreprocess,
        .bwd_postprocess => AttnBwdPostprocess,
        .bwd_fix_dk => AttnBwdFixDk,
        .inter_seq_transpose => InterSeqTranspose,
        .inter_seq_count => InterSeqCountVisibleTokens,
        .inter_seq_block_table => InterSeqBlockTable,
        .fwd => switch (inst.source) {
            .flash_fwd_sm80 => physical(.{ "q", "k", "v" } ++ pref ++ strides("q") ++ strides("k") ++ strides("v") ++ strides("o") ++ end ++ sched ++
                (if (info.split_kv != 0) .{ "o_accum", "split_counters", "num_splits", "o_accum_warps" } else .{}) ++ inter ++
                (if (info.inter_sequence != 0) .{ "block_table", "sequence_records", "num_head" } else .{}) ++ l2 ++ prof),
            .flash_fwd_sm120 => physical(maps ++ pref ++ strides("o") ++ end ++ sched ++ l2 ++ prof),
            .flash_fwd_sm90 => physical(maps ++ pref ++ tma_tail ++ .{"tile_count_semaphore"} ++ sched ++ l2 ++ prof),
            .flash_fwd_sm100 => physical(maps ++ .{"o_map"} ++ pref ++ tma_tail ++ sched ++ l2 ++ prof),
            .flash_fwd_persistent_sm80 => appendProfilingBuf(AttnInterSeqPersistent),
            else => blk: {
                const f = @typeInfo(AttnInterSeqPersistent).@"struct";
                var names: [f.field_names.len][]const u8 = undefined;
                var types: [names.len]type = undefined;
                for (f.field_names, f.field_types, 0..) |n, T, i| {
                    names[i] = if (i < 3) n ++ "_map" else n;
                    types[i] = if (i < 3) kernel_abi.TensorMap else T;
                }
                break :blk appendProfilingBuf(@Struct(.auto, null, &names, &types, &@splat(.{})));
            },
        },
        .bwd_dq => physical(tma ++ grad ++ .{ "dq", "k" } ++ backward_sequence ++ strides("dq") ++ strides("k") ++ end ++ l2),
        .bwd => if (info.arch == 80) physical(.{ "q", "k", "v", "do" } ++ grad ++ .{"dq_accum"} ++ dkv ++ backward_sequence ++ strides("q") ++ strides("k") ++ strides("v") ++ strides("do") ++ strides("dk") ++ strides("dv") ++ strides("dq_accum") ++ end ++ sched ++ inter ++ l2) else if (info.bulk_reduce == 0) physical(tma ++ grad ++ .{"dq_accum"} ++ dkv ++ tail ++ strides("dq_accum") ++ end ++ sched ++ l2) else physical(tma ++ .{"dq_accum_map"} ++ grad ++ dkv ++ tail ++ end ++ sched ++ (if (info.dkv_box_rows != 0) .{ "dk_map", "dv_map" } else .{}) ++ inter ++ l2),
    };
}
