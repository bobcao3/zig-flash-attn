const std = @import("std");
const policy = @import("../policy.zig");
const smem_layout = @import("../smem_layout.zig");
const attn_tiling = @import("tiling.zig");

const Mask = policy.Mask;
const BlockOrder = policy.BlockOrder;
const Ex2EmulationPlacement = policy.Ex2EmulationPlacement;
const SequenceLimits = policy.SequenceLimits;
const L2SwizzleRule = policy.L2SwizzleRule;
const L2SwizzlePolicy = policy.L2SwizzlePolicy;
const SchedulingMode = policy.SchedulingMode;
const Variants = policy.Variants;
const VariantList = policy.VariantList;

pub const Sm100FwdTiling = struct {
    head_dim: u32,
    kv_stage: u32,
    block_n: u32 = 128,
    m_block_size: u32 = 128,
    q_stage: u32 = 2,
    staging_buffers: u32 = 2,
    ex2_emulated_pairs: u32 = 0,
    ex2_emulation_placement: Ex2EmulationPlacement = .interleaved,
    load_backoff_ns: u32 = 0,
    l2_swizzle: L2SwizzlePolicy = policy.default_l2_swizzle,
    late_row_sum: bool = false,
    counts_ties_every_block: bool = false,
    p_split_pairs: u32 = 0,
    use_2cta_instrs: bool = false,
    scheduling_mode: SchedulingMode = .clc,
    prefetch_next_work_early: bool = true,
    fragment_stores: bool = false,
    divmod_decode: bool = false,
    prologue_loads: bool = true,
    batch_major: bool = false,

    pub const NumRegs = struct { softmax: u32, correction: u32, other: u32 };
    pub const num_regs_by_q_stage = [2]NumRegs{ .{
        .softmax = 256,
        .correction = 160,
        .other = 88,
    }, .{ .softmax = 192, .correction = 80, .other = 48 } };

    pub fn headDimPadded(tiling: Sm100FwdTiling) u32 {
        return if (tiling.head_dim == 72) 96 else tiling.head_dim;
    }

    pub const rowChunks = attn_tiling.paddedRowChunks;
    pub const swizzleBytes = attn_tiling.paddedSwizzleBytes;
    pub const boxColumns = attn_tiling.paddedBoxColumns;
    pub const tileBytes = attn_tiling.paddedTileBytes;

    pub fn clusterCtas(tiling: Sm100FwdTiling) u32 {
        return if (tiling.use_2cta_instrs) 2 else 1;
    }

    pub fn ctaTilerM(tiling: Sm100FwdTiling) u32 {
        return tiling.q_stage * tiling.m_block_size;
    }

    pub fn clusterTilerM(tiling: Sm100FwdTiling) u32 {
        return tiling.clusterCtas() * tiling.ctaTilerM();
    }

    pub fn threads(tiling: Sm100FwdTiling) u32 {
        return (tiling.q_stage + 2) * 128;
    }

    pub fn sharedBytes(tiling: Sm100FwdTiling) u32 {
        return tiling.tileBytes(tiling.ctaTilerM()) +
            tiling.kv_stage * tiling.tileBytes(tiling.block_n) / tiling.clusterCtas() +
            tiling.staging_buffers *
                tiling.m_block_size * tiling.boxColumns() * smem_layout.element_bytes;
    }
};

pub fn forwardSm100(head_dim: u32) Sm100FwdTiling {
    return switch (head_dim) {
        64 => .{
            .head_dim = 64,
            .kv_stage = 8,
            .ex2_emulated_pairs = 2,
            .l2_swizzle = &.{
                .{ .masks = .initOne(.dense), .size_l2 = L2SwizzleRule.device_l2, .varlen = true },
                .{ .masks = Mask.bounded, .size_l2 = L2SwizzleRule.unlimited, .varlen = true },
            },
            .p_split_pairs = 40,
            .ex2_emulation_placement = .inner_fragments,
            .fragment_stores = true,
            .divmod_decode = true,
        },
        72 => .{
            .head_dim = 72,
            .kv_stage = 6,
            .ex2_emulated_pairs = 2,
            .p_split_pairs = 48,
            .prefetch_next_work_early = false,
        },
        96 => .{
            .head_dim = 96,
            .kv_stage = 6,
            .ex2_emulated_pairs = 2,
            .ex2_emulation_placement = .inner_fragments,
            .late_row_sum = true,
            .p_split_pairs = 48,
            .fragment_stores = true,
            .divmod_decode = true,
        },
        128 => .{
            .head_dim = 128,
            .kv_stage = 4,
            .ex2_emulated_pairs = 2,
            .ex2_emulation_placement = .leading,
            .load_backoff_ns = 100,
            .late_row_sum = true,
            .p_split_pairs = 48,
            .fragment_stores = true,
        },
        256 => .{
            .head_dim = 256,
            .kv_stage = 4,
            .q_stage = 1,
            .use_2cta_instrs = true,
            .prologue_loads = false,
            .counts_ties_every_block = true,
        },
        else => @panic("unsupported head dimension"),
    };
}

pub fn forwardSm100OneQueryStage(head_dim: u32) ?Sm100FwdTiling {
    if (head_dim != 64 and head_dim != 96 and head_dim != 128) return null;
    const regular = forwardSm100(head_dim);
    var tiling = regular;
    tiling.q_stage = 1;
    tiling.block_n = 64;
    tiling.kv_stage = regular.kv_stage * regular.block_n / tiling.block_n;
    tiling.ex2_emulated_pairs = 0;
    tiling.ex2_emulation_placement = .interleaved;
    tiling.p_split_pairs = 0;
    tiling.load_backoff_ns = 0;
    tiling.fragment_stores = false;
    return tiling;
}

pub fn forwardSm100Bounded(head_dim: u32) Sm100FwdTiling {
    var tiling = forwardSm100(head_dim);
    switch (head_dim) {
        64 => {},
        96 => tiling.ex2_emulated_pairs = 1,
        else => {
            tiling.divmod_decode = true;
            return tiling;
        },
    }
    tiling.ex2_emulation_placement = .interleaved;
    tiling.fragment_stores = false;
    return tiling;
}

fn withoutPrologueLoads(sm100_tiling: Sm100FwdTiling) Sm100FwdTiling {
    var tiling = sm100_tiling;
    tiling.divmod_decode = false;
    tiling.prologue_loads = false;
    return tiling;
}

pub fn forwardSm100Variants(comptime head_dim: u32) Variants(Sm100FwdTiling) {
    comptime {
        const regular = forwardSm100(head_dim);
        const one_stage = forwardSm100OneQueryStage(head_dim);
        const bounded = forwardSm100Bounded(head_dim);
        var one_stage_limits: SequenceLimits = .{ .max_seqlen_q = 128 };
        if (head_dim == 128) one_stage_limits.min_seqlen_q = 65;
        var varlen_regular = withoutPrologueLoads(regular);
        if (head_dim != 64 and head_dim != 96) varlen_regular.fragment_stores = false;
        var list: VariantList(Sm100FwdTiling) = .{};
        if (one_stage) |tiling| {
            list.add(withoutPrologueLoads(tiling), policy.varlenSorted(one_stage_limits));
        }
        if (head_dim == 96) list.add(
            withoutPrologueLoads(bounded),
            policy.varlenSorted(.{ .max_seqlen_q = 1024 }),
        );
        switch (head_dim) {
            64, 96, 128 => list.add(varlen_regular, policy.varlen_sorted),
            72 => {
                var tiling = varlen_regular;
                tiling.batch_major = true;
                list.add(tiling, .{ .inputs = .varlen, .limits = .{ .masks = .initOne(.dense) } });
            },
            else => {},
        }
        if (head_dim == 64) {
            var two_sided = policy.grouped_pack;
            two_sided.limits.two_sided_window = true;
            list.add(withoutPrologueLoads(regular), two_sided);
        }
        if (head_dim != 256) list.add(regular, policy.grouped_pack);
        if (one_stage) |tiling| list.add(tiling, .{ .limits = one_stage_limits });
        if (head_dim == 64) list.add(withoutPrologueLoads(bounded), .{
            .inputs = .batched,
            .limits = .{ .max_seqlen_q = 512, .two_sided_window = true },
        });
        list.add(bounded, switch (head_dim) {
            64 => .{ .limits = .{ .max_seqlen_q = 512 } },
            96 => .{ .limits = .{ .max_seqlen_q = 256 } },
            else => .{
                .inputs = .batched,
                .limits = .{ .max_seqlen_q = 1024, .masks = .initOne(.causal) },
            },
        });
        if (head_dim == 64) list.add(withoutPrologueLoads(regular), .{
            .inputs = .batched,
            .limits = .{ .two_sided_window = true },
        });
        list.add(regular, .{});
        return list.slice();
    }
}

pub const Sm100BwdTiling = struct {
    head_dim: u32,
    block_m: u32 = 128,
    block_n: u32 = 128,
    q_stage: u32 = 2,
    do_stage: u32 = 1,
    staging_buffers: u32 = 2,
    head_dim_parts: u32 = 1,
    dq_block_m: u32 = 0,
    use_2cta_instrs: bool = false,
    staged_epilogue: bool = false,
    use_tma_store: bool = false,
    pdl: bool = true,
    min_qhead_per_split: u32 = 4,
    batch_major: bool = false,
    scheduling_mode: SchedulingMode = .single_tile,
    l2_swizzle: L2SwizzlePolicy = &lpt_l2_swizzle,

    pub const dq_reduce_ncol = 32;
    pub const compute_groups = 2;
    pub const other_warps = attn_tiling.warps_per_warp_group;
    pub const num_regs = .{ .reduce = 152, .compute = 144, .other = 72 };
    pub const num_regs_separate_dq = .{ .compute = 200, .empty = 24, .other = 88 };
    pub const dkv_box_rows = 32;
    pub const lpt_l2_swizzle = [_]L2SwizzleRule{
        lptL2Swizzle(.initMany(&.{ .causal, .local_right }), .ascending),
        lptL2Swizzle(.initOne(.local_left), .descending),
        .{ .masks = .full, .size_l2 = L2SwizzleRule.device_l2, .varlen = true },
    };

    fn lptL2Swizzle(masks: std.EnumSet(Mask), block_order: BlockOrder) L2SwizzleRule {
        return .{
            .masks = masks,
            .size_l2 = L2SwizzleRule.unlimited,
            .max_l2_major = 128,
            .max_num_block = 32,
            .max_ctas = 1024,
            .block_order = block_order,
        };
    }

    pub const rowChunks = attn_tiling.paddedRowChunks;
    pub const swizzleBytes = attn_tiling.paddedSwizzleBytes;
    pub const boxColumns = attn_tiling.paddedBoxColumns;
    pub const tileBytes = attn_tiling.paddedTileBytes;

    pub fn headDimPadded(tiling: Sm100BwdTiling) u32 {
        return forwardSm100(tiling.head_dim).headDimPadded();
    }

    pub fn threads(_: Sm100BwdTiling) u32 {
        return 4 * attn_tiling.warps_per_warp_group * 32;
    }

    pub fn sharedBytes(tiling: Sm100BwdTiling) u32 {
        if (tiling.use_2cta_instrs) {
            const key_tiles = 3 * tiling.tileBytes(tiling.block_n);
            const ds = 2 * tiling.block_n * tiling.block_m * smem_layout.element_bytes;
            const staging = 2 * tiling.block_m * dq_reduce_ncol * @sizeOf(f32);
            const exchange = tiling.block_n * tiling.block_m * smem_layout.element_bytes;
            const query_tiles = 4 * tiling.tileBytes(tiling.block_m);
            const vectors = 2 * 2 * 2 * tiling.block_m * @sizeOf(f32);
            return key_tiles + ds + staging + exchange + query_tiles + vectors;
        }
        if (tiling.dq_block_m != 0) {
            const half_tiles =
                2 * tiling.tileBytes(tiling.block_n) + 2 * tiling.tileBytes(tiling.block_m);
            const column_tiles = 2 * tiling.tileBytes(2 * tiling.block_m) / 2;
            const operands = 2 * tiling.block_n * 2 * tiling.block_m * smem_layout.element_bytes;
            const vectors = 4 * 2 * tiling.block_m * @sizeOf(f32);
            return half_tiles + column_tiles + operands + vectors;
        }
        const key_tiles = 2 * tiling.tileBytes(tiling.block_n);
        const query_tiles = (tiling.q_stage + tiling.do_stage) * tiling.tileBytes(tiling.block_m);
        const ds = tiling.block_n * tiling.block_m * smem_layout.element_bytes;
        const staging = tiling.staging_buffers * tiling.block_m * dq_reduce_ncol * @sizeOf(f32);
        const vectors = 2 * tiling.q_stage * tiling.block_m * @sizeOf(f32);
        return key_tiles + query_tiles + ds + staging + vectors;
    }
};

pub fn backwardSm100(head_dim: u32) Sm100BwdTiling {
    return switch (head_dim) {
        64 => .{ .head_dim = 64, .staged_epilogue = true },
        72 => .{ .head_dim = 72, .batch_major = true },
        96 => .{ .head_dim = 96, .use_tma_store = true },
        128 => .{
            .head_dim = 128,
            .min_qhead_per_split = 2,
            .scheduling_mode = .clc,
            .use_tma_store = true,
        },
        256 => .{
            .head_dim = 256,
            .block_m = 64,
            .block_n = 64,
            .dq_block_m = 256,
            .l2_swizzle = policy.default_l2_swizzle,
        },
        else => @panic("unsupported head dimension"),
    };
}

pub fn backwardSm100Variants(comptime head_dim: u32) Variants(Sm100BwdTiling) {
    comptime {
        const plain = backwardSm100(head_dim);
        var list: VariantList(Sm100BwdTiling) = .{};
        if (head_dim == 64) list.add(plain, policy.inter_sequence_sorted);
        if (head_dim != 128) {
            if (head_dim == 64) list.add(plain, policy.varlen_sorted);
            list.add(plain, .{});
            return list.slice();
        }
        const two_cta_tiling: Sm100BwdTiling = .{
            .head_dim = 128,
            .block_m = 64,
            .q_stage = 1,
            .use_2cta_instrs = true,
            .min_qhead_per_split = 0,
            .use_tma_store = true,
        };
        var grouped_varlen = policy.varlen_sorted;
        grouped_varlen.grouped = true;
        list.add(plain, grouped_varlen);
        list.add(plain, policy.varlenSorted(.{ .max_seqlen_q = 3072 }));
        list.add(plain, .{ .inputs = .batched, .grouped = true });
        list.add(plain, .{ .limits = .{ .max_seqlen_q = 1024 } });
        list.add(two_cta_tiling, .{ .head_split = true });
        list.add(two_cta_tiling, policy.inter_sequence_block_table);
        return list.slice();
    }
}
