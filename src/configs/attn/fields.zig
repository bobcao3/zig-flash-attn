const std = @import("std");
const kernel_abi = @import("../kernel_abi.zig");
const attn_types = @import("types.zig");
const profiling = @import("../profiling.zig");

const Field = struct {
    name: []const u8,
    Type: type,
};

fn StructOf(comptime n: usize, comptime fields: [n]Field) type {
    var names: [n][]const u8 = undefined;
    var types: [n]type = undefined;
    for (fields, 0..) |f, i| {
        names[i] = f.name;
        types[i] = f.Type;
    }
    return @Struct(.auto, null, &names, &types, &@splat(.{}));
}

fn structFrom(comptime fields: anytype) type {
    return StructOf(fields.len, fields);
}

fn strideFields(comptime tensor: []const u8) [3]Field {
    return .{
        .{ .name = tensor ++ "_batch_stride", .Type = u64 },
        .{ .name = tensor ++ "_row_stride", .Type = u64 },
        .{ .name = tensor ++ "_head_stride", .Type = u64 },
    };
}

const backward_sequence_fields = [_]Field{
    .{ .name = "cu_seqlens_q", .Type = [*]allowzero const i32 },
    .{ .name = "cu_seqlens_k", .Type = [*]allowzero const i32 },
    .{ .name = "seqlen_q", .Type = u32 },
    .{ .name = "seqlen_k", .Type = u32 },
    .{ .name = "qhead_per_kvhead", .Type = u32 },
    .{ .name = "softmax_scale_log2", .Type = f32 },
    .{ .name = "softmax_scale", .Type = f32 },
    .{ .name = "window_size_left", .Type = i32 },
    .{ .name = "window_size_right", .Type = i32 },
};

pub const AttnPrepareVarlenNumBlocks = struct {
    scheduler_metadata: [*]@Vector(2, u32),
    cu_seqlens: [*]const i32,
    cu_seqlens_other: [*]allowzero const i32,
    num_batch: u32,
    num_block: u32,
};

pub const InterSeqTranspose = struct {
    visibility_bits: [*]const u32,
    visibility_bits_t: [*]u32,
    count: u32,
};

pub const InterSeqBlockTable = struct {
    cu_seqlens_q: [*]const i32,
    cu_seqlens_k: [*]const i32,
    cu_visible_k: [*]const i32,
    visibility_bits: [*]const u32,
    workspace: [*]align(8) u8,
    capacity: u32,
    count: u32,
    split_counters: [*]allowzero u32,
    split_counter_count: u32,
    sequence_records: [*]allowzero align(16) u8,
    window_sizes: [*]allowzero const i32,
    window_size_left: i32,
    window_size_right: i32,
    packing: u32,
};

pub const InterSeqCountVisibleTokens = struct {
    visibility_bits: [*]const u32,
    visibility_bits_t: [*]const u32,
    cu_seqlens_q: [*]const i32,
    cu_seqlens_k: [*]const i32,
    cu_visible_k: [*]i32,
    cu_visible_q: [*]i32,
    count: u32,
};

pub const AttnBwdPreprocess = struct {
    o: [*]const @Vector(4, u32),
    do: [*]const @Vector(4, u32),
    lse: [*]const f32,
    lse_log2: [*]f32,
    dpsum: [*]f32,
    pivot_sum: [*]f32,
    pivot_key: [*]i32,
    dq_accum: [*]allowzero @Vector(4, u32),
    cu_seqlens_q: [*]allowzero const i32,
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
    dk_states: [*]allowzero @Vector(4, u32),
    dk_state_chunks: u32,
};

pub const AttnBwdClear = struct {
    accumulator: [*]@Vector(4, u32),
    chunks: u32,
};

pub const AttnBwdPostprocess = struct {
    dq_accum: [*]const @Vector(4, f32),
    dq: [*]@Vector(4, u32),
    pivot_sum: [*]allowzero const f32,
    pivot_key: [*]allowzero const i32,
    q: [*]allowzero const @Vector(4, u32),
    k: [*]allowzero const @Vector(4, u32),
    dk_accum: [*]allowzero align(16) f32,
    dk_states: [*]allowzero u32,
    cu_seqlens_q: [*]allowzero const i32,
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
    dk_accum: [*]const @Vector(4, f32),
    dk_states: [*]const u32,
    dk: [*]@Vector(4, u32),
    rows: u32,
    accumulator_rows: u32,
    batch_rows: u32,
    dk_batch_stride: u64,
    dk_row_stride: u64,
    dk_head_stride: u64,
};

const qkv_ptrs = [_]Field{
    .{ .name = "q", .Type = [*]const u16 },
    .{ .name = "k", .Type = [*]allowzero const u16 },
    .{ .name = "v", .Type = [*]allowzero const u16 },
};

const qkv_maps = [_]Field{
    .{ .name = "q_map", .Type = kernel_abi.TensorMap },
    .{ .name = "k_map", .Type = kernel_abi.TensorMap },
    .{ .name = "v_map", .Type = kernel_abi.TensorMap },
};

const inter_seq_persistent_tail = [_]Field{
    .{ .name = "o", .Type = [*]u16 },
    .{ .name = "lse", .Type = [*]f32 },
    .{ .name = "q_row_stride", .Type = u64 },
    .{ .name = "q_head_stride", .Type = u64 },
    .{ .name = "k_row_stride", .Type = u64 },
    .{ .name = "k_head_stride", .Type = u64 },
    .{ .name = "v_row_stride", .Type = u64 },
    .{ .name = "v_head_stride", .Type = u64 },
    .{ .name = "o_row_stride", .Type = u64 },
    .{ .name = "o_head_stride", .Type = u64 },
    .{ .name = "lse_head_stride", .Type = u64 },
    .{ .name = "cu_seqlens_q", .Type = [*]const i32 },
    .{ .name = "cu_seqlens_k", .Type = [*]const i32 },
    .{ .name = "visibility_bits", .Type = [*]const u32 },
    .{ .name = "window_sizes", .Type = [*]allowzero const i32 },
    .{ .name = "window_size_left", .Type = i32 },
    .{ .name = "window_size_right", .Type = i32 },
    .{ .name = "softmax_scale_log2", .Type = f32 },
    .{ .name = "num_sequences", .Type = u32 },
    .{ .name = "num_head", .Type = u32 },
    .{ .name = "qhead_per_kvhead", .Type = u32 },
    .{ .name = "block_table_m64", .Type = [*]align(8) u8 },
    .{ .name = "block_table_m128", .Type = [*]align(8) u8 },
    .{ .name = "block_table_m192", .Type = [*]align(8) u8 },
    .{ .name = "block_table_m256", .Type = [*]align(8) u8 },
    .{ .name = "sequence_records", .Type = [*]align(16) const u8 },
    .{ .name = "section_heads", .Type = u32 },
    .{ .name = "table_capacity", .Type = u32 },
    .{ .name = "o_accum", .Type = [*]allowzero align(16) u8 },
    .{ .name = "o_accum_splits", .Type = u32 },
    .{ .name = "num_sm", .Type = u32 },
};

const profiling_field = if (profiling.enabled)
    [_]Field{.{ .name = "profiling_buf", .Type = [*]allowzero align(8) u32 }}
else
    [_]Field{};

pub const AttnInterSeqPersistent = structFrom(qkv_ptrs ++ inter_seq_persistent_tail ++ profiling_field);
pub const AttnInterSeqPersistentTma = structFrom(qkv_maps ++ inter_seq_persistent_tail ++ profiling_field);

pub fn KernelAbi(comptime inst: attn_types.Instance, comptime role: attn_types.AttnKernelKind) type {
    const info = inst.launch;
    const sched = if (info.scheduler_metadata != 0)
        [_]Field{.{ .name = "scheduler_metadata", .Type = [*]allowzero const @Vector(2, u32) }}
    else
        [_]Field{};
    const inter = if (info.inter_sequence != 0)
        [_]Field{
            .{ .name = "visibility_bits", .Type = [*]const u32 },
            .{ .name = "window_sizes", .Type = [*]allowzero const i32 },
        }
    else
        [_]Field{};
    const end = [_]Field{
        .{ .name = "lse_batch_stride", .Type = u64 },
        .{ .name = "lse_head_stride", .Type = u64 },
        .{ .name = "num_batch", .Type = u32 },
    };
    const l2 = [_]Field{.{ .name = "l2_bytes", .Type = u32 }};
    const tma = qkv_maps ++ [_]Field{.{ .name = "do_map", .Type = kernel_abi.TensorMap }};
    const grad = [_]Field{
        .{ .name = "lse_log2", .Type = [*]const f32 },
        .{ .name = "dpsum", .Type = [*]const f32 },
        .{ .name = "pivot_sum", .Type = [*]allowzero f32 },
        .{ .name = "pivot_key", .Type = [*]allowzero i32 },
    };
    const dkv = [_]Field{
        .{ .name = "dk", .Type = [*]allowzero u16 },
        .{ .name = "dv", .Type = [*]allowzero u16 },
    };
    const bwd_tail = backward_sequence_fields ++ strideFields("dk") ++ strideFields("dv");
    const fwd_pref = [_]Field{
        .{ .name = "o", .Type = [*]u16 },
        .{ .name = "lse", .Type = [*]f32 },
        .{ .name = "cu_seqlens_q", .Type = [*]allowzero const i32 },
        .{ .name = "cu_seqlens_k", .Type = [*]allowzero const i32 },
        .{ .name = "seqlen_q", .Type = u32 },
        .{ .name = "seqlen_k", .Type = u32 },
        .{ .name = "qhead_per_kvhead", .Type = u32 },
        .{ .name = "softmax_scale_log2", .Type = f32 },
        .{ .name = "window_size_left", .Type = i32 },
        .{ .name = "window_size_right", .Type = i32 },
    };
    const tma_tail = [_]Field{
        .{ .name = "num_m_blocks", .Type = u32 },
        .{ .name = "num_head", .Type = u32 },
        .{ .name = "num_batch", .Type = u32 },
    } ++ strideFields("o") ++ [_]Field{
        .{ .name = "lse_batch_stride", .Type = u64 },
        .{ .name = "lse_head_stride", .Type = u64 },
    };
    const split_kv = if (info.split_kv != 0)
        [_]Field{
            .{ .name = "o_accum", .Type = [*]allowzero f32 },
            .{ .name = "split_counters", .Type = [*]allowzero u32 },
            .{ .name = "num_splits", .Type = u32 },
            .{ .name = "o_accum_warps", .Type = u32 },
        }
    else
        [_]Field{};
    const inter_sm80 = if (info.inter_sequence != 0)
        [_]Field{
            .{ .name = "block_table", .Type = [*]align(8) const u8 },
            .{ .name = "sequence_records", .Type = [*]align(16) const u8 },
            .{ .name = "num_head", .Type = u32 },
        }
    else
        [_]Field{};
    const dkv_maps = if (info.dkv_box_rows != 0)
        [_]Field{
            .{ .name = "dk_map", .Type = kernel_abi.TensorMap },
            .{ .name = "dv_map", .Type = kernel_abi.TensorMap },
        }
    else
        [_]Field{};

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
            .flash_fwd_sm80 => structFrom(qkv_ptrs ++ fwd_pref ++ strideFields("q") ++ strideFields("k") ++ strideFields("v") ++ strideFields("o") ++ end ++ sched ++ split_kv ++ inter ++ inter_sm80 ++ l2 ++ profiling_field),
            .flash_fwd_sm120 => structFrom(qkv_maps ++ fwd_pref ++ strideFields("o") ++ end ++ sched ++ l2 ++ profiling_field),
            .flash_fwd_sm90 => structFrom(qkv_maps ++ fwd_pref ++ tma_tail ++ [_]Field{.{ .name = "tile_count_semaphore", .Type = [*]allowzero u32 }} ++ sched ++ l2 ++ profiling_field),
            .flash_fwd_sm100 => structFrom(qkv_maps ++ [_]Field{.{ .name = "o_map", .Type = kernel_abi.TensorMap }} ++ fwd_pref ++ tma_tail ++ sched ++ l2 ++ profiling_field),
            .flash_fwd_persistent_sm80 => AttnInterSeqPersistent,
            else => AttnInterSeqPersistentTma,
        },
        .bwd_dq => structFrom(tma ++ grad ++ [_]Field{
            .{ .name = "dq", .Type = [*]allowzero u16 },
            .{ .name = "k", .Type = [*]allowzero const u16 },
        } ++ backward_sequence_fields ++ strideFields("dq") ++ strideFields("k") ++ end ++ l2),
        .bwd => if (info.arch == 80)
            structFrom([_]Field{
                .{ .name = "q", .Type = [*]allowzero const u16 },
                .{ .name = "k", .Type = [*]allowzero const u16 },
                .{ .name = "v", .Type = [*]allowzero const u16 },
                .{ .name = "do", .Type = [*]allowzero const u16 },
            } ++ grad ++ [_]Field{.{ .name = "dq_accum", .Type = [*]f32 }} ++ dkv ++ backward_sequence_fields ++ strideFields("q") ++ strideFields("k") ++ strideFields("v") ++ strideFields("do") ++ strideFields("dk") ++ strideFields("dv") ++ strideFields("dq_accum") ++ end ++ sched ++ inter ++ l2)
        else if (info.bulk_reduce == 0)
            structFrom(tma ++ grad ++ [_]Field{.{ .name = "dq_accum", .Type = [*]f32 }} ++ dkv ++ bwd_tail ++ strideFields("dq_accum") ++ end ++ sched ++ l2)
        else
            structFrom(tma ++ [_]Field{.{ .name = "dq_accum_map", .Type = kernel_abi.TensorMap }} ++ grad ++ dkv ++ bwd_tail ++ end ++ sched ++ dkv_maps ++ inter ++ l2),
    };
}
