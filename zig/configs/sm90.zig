const std = @import("std");
const policy = @import("policy.zig");
const swizzle = @import("swizzle.zig");

const SequenceLimits = policy.SequenceLimits;
const L2SwizzlePolicy = policy.L2SwizzlePolicy;
const SchedulingMode = policy.SchedulingMode;
const Variants = policy.Variants;
const VariantList = policy.VariantList;

pub fn registerRequirements(consumer_groups: u32) struct { u32, u32 } {
    return switch (consumer_groups) {
        1 => .{ 56, 256 },
        2 => .{ 24, 240 },
        3 => .{ 32, 160 },
        else => @panic("unsupported consumer group count"),
    };
}

pub const Sm90FwdTiling = struct {
    head_dim: u32,
    block_n: u32,
    stages: u32,
    block_m: u32 = 128,
    rescale_o_before_gemm: bool = false,
    use_scheduler_barrier: bool = true,
    intra_wg_overlap: bool = false,
    separate_masking_iterations: bool = true,
    overlap_so_sv: bool = false,
    suspend_time_hint_ns: u32 = 0,
    hdim_multiple_of: u32 = 16,
    bottom_aligned: bool = false,
    batch_major: bool = false,
    l2_swizzle: L2SwizzlePolicy = policy.causal_l2_swizzle,
    scheduling_mode: SchedulingMode = .dynamic,

    pub const producer_warps = swizzle.warps_per_warp_group;

    pub fn mmaHeadDim(tiling: Sm90FwdTiling) u32 {
        return std.mem.alignForward(u32, tiling.head_dim, 16);
    }

    pub const headDimPadded = swizzle.alignedHeadDim;
    pub const rowChunks = swizzle.paddedRowChunks;
    pub const swizzleBytes = swizzle.paddedSwizzleBytes;
    pub const boxColumns = swizzle.paddedBoxColumns;
    pub const tileBytes = swizzle.paddedTileBytes;

    pub fn consumerGroups(tiling: Sm90FwdTiling) u32 {
        return tiling.block_m / 64;
    }

    pub fn consumerWarps(tiling: Sm90FwdTiling) u32 {
        return tiling.consumerGroups() * swizzle.warps_per_warp_group;
    }

    pub fn threads(tiling: Sm90FwdTiling) u32 {
        return (producer_warps + tiling.consumerWarps()) * 32;
    }

    pub fn stagingColumns(tiling: Sm90FwdTiling) u32 {
        return @min(tiling.mmaHeadDim(), 128);
    }

    pub fn sharedBytes(tiling: Sm90FwdTiling) u32 {
        return tiling.tileBytes(tiling.block_m) +
            tiling.stages * 2 * tiling.tileBytes(tiling.block_n) +
            if (tiling.overlap_so_sv) 0 else tiling.block_m *
                tiling.stagingColumns() * swizzle.element_bytes;
    }
};

pub fn forwardSm90(head_dim: u32) Sm90FwdTiling {
    return switch (head_dim) {
        64 => .{
            .head_dim = 64,
            .block_m = 192,
            .block_n = 128,
            .stages = 2,
            .bottom_aligned = true,
            .suspend_time_hint_ns = 10_000_000,
        },
        72 => .{
            .head_dim = 72,
            .block_m = 192,
            .block_n = 96,
            .stages = 3,
            .use_scheduler_barrier = false,
            .hdim_multiple_of = 64,
            .bottom_aligned = true,
            .batch_major = true,
        },
        96 => .{
            .head_dim = 96,
            .block_m = 192,
            .block_n = 96,
            .stages = 3,
            .use_scheduler_barrier = false,
            .bottom_aligned = true,
        },
        128 => .{ .head_dim = 128, .block_n = 128, .stages = 2, .intra_wg_overlap = true },
        256 => .{
            .head_dim = 256,
            .block_n = 80,
            .stages = 2,
            .rescale_o_before_gemm = true,
            .use_scheduler_barrier = false,
            .overlap_so_sv = true,
            .l2_swizzle = &.{
                policy.capped_causal_l2_swizzle,
                .{ .masks = .initOne(.causal), .size_l2 = 32 << 20, .min_seqlen_other = 4096 },
            },
        },
        else => @panic("unsupported head dimension"),
    };
}

pub fn forwardSm90Bounded(head_dim: u32) ?Sm90FwdTiling {
    var tiling = forwardSm90(head_dim);
    switch (head_dim) {
        64, 96 => {
            tiling.block_m = 128;
            tiling.separate_masking_iterations = false;
        },
        128 => tiling.intra_wg_overlap = false,
        256 => {
            tiling.block_n = 64;
            tiling.overlap_so_sv = false;
            tiling.l2_swizzle = policy.causal_l2_swizzle;
        },
        else => return null,
    }
    return tiling;
}

pub fn forwardSm90Variants(comptime head_dim: u32) Variants(Sm90FwdTiling) {
    comptime {
        const regular = forwardSm90(head_dim);
        const bounded = forwardSm90Bounded(head_dim);
        const bound: SequenceLimits = .{
            .max_seqlen_q = if (regular.intra_wg_overlap or regular.overlap_so_sv) 1024 else 256,
            .max_window_size = if (regular.overlap_so_sv) 1280 else 0,
        };
        var list: VariantList(Sm90FwdTiling) = .{};
        if (head_dim == 64 or head_dim == 128) {
            if (bounded) |bounded_tiling| {
                var tiling = bounded_tiling;
                if (head_dim == 128) tiling.separate_masking_iterations = false;
                var limits = bound;
                if (tiling.block_m != regular.block_m) limits.max_seqlen_q = tiling.block_m;
                list.add(tiling, policy.varlenSorted(limits));
            }
            list.add(regular, policy.varlen_sorted);
        }
        if (head_dim == 64 or head_dim == 96) list.add(regular, policy.grouped_pack);
        if (head_dim == 256) {
            var grouped = policy.grouped_pack;
            grouped.limits = bound;
            grouped.limits.min_seqlen_q = 513;
            list.add(bounded.?, grouped);
        }
        if (bounded) |tiling| {
            var limits = bound;
            if (head_dim == 128) limits.min_seqlen_q = 257;
            list.add(tiling, .{ .limits = limits });
        }
        if (head_dim == 64 or head_dim == 128) {
            var tiling = if (head_dim == 64) regular else bounded.?;
            tiling.separate_masking_iterations = false;
            list.add(tiling, .{ .limits = .{ .max_seqlen_q = if (head_dim == 64) 512 else 256 } });
        }
        list.add(regular, .{});
        return list.slice();
    }
}

pub const Sm90BwdTiling = struct {
    head_dim: u32,
    stages: u32 = 2,
    block_m: u32 = 64,
    block_n: u32 = 128,
    hdim_multiple_of: u32 = 16,
    dq_split: DqSplit = .by_columns,
    staging_buffers: u32 = 2,
    pds_stage: u32 = 2,
    early_exp_tiles: u32 = 0,
    separate_do_pipeline: bool = false,
    batch_major: bool = false,
    separate_masking_iterations: bool = false,
    l2_swizzle: L2SwizzlePolicy = &.{},
    scheduling_mode: SchedulingMode = .single_tile,

    pub const DqSplit = enum { by_columns, by_rows, none };
    pub const dq_accum_box_columns = 32;
    pub const producer_warps = swizzle.warps_per_warp_group;
    pub const consumer_warps = 2 * swizzle.warps_per_warp_group;

    pub const headDimPadded = swizzle.alignedHeadDim;
    pub const rowChunks = swizzle.paddedRowChunks;
    pub const swizzleBytes = swizzle.paddedSwizzleBytes;
    pub const boxColumns = swizzle.paddedBoxColumns;
    pub const tileBytes = swizzle.paddedTileBytes;

    pub fn threads(_: Sm90BwdTiling) u32 {
        return (producer_warps + consumer_warps) * 32;
    }

    pub fn stagingBoxes(tiling: Sm90BwdTiling) u32 {
        return (tiling.headDimPadded() + dq_accum_box_columns - 1) / dq_accum_box_columns;
    }

    pub fn residentStagingBoxes(tiling: Sm90BwdTiling) u32 {
        return if (tiling.pds_stage == 1) tiling.stagingBoxes() / 2 else tiling.stagingBoxes();
    }

    pub fn doStage(tiling: Sm90BwdTiling) u32 {
        return if (tiling.pds_stage == 1) 1 else tiling.stages;
    }

    pub fn sharedBytes(tiling: Sm90BwdTiling) u32 {
        const query_tiles = tiling.stages + tiling.doStage();
        const score_tiles: u32 = if (tiling.pds_stage == 1) 2 else tiling.stages;
        const scores = score_tiles * tiling.block_n * tiling.block_m * swizzle.element_bytes;
        const staging = tiling.staging_buffers *
            tiling.residentStagingBoxes() * tiling.block_m * dq_accum_box_columns * @sizeOf(f32);
        const vectors = query_tiles * tiling.block_m * @sizeOf(f32);
        return 2 * tiling.tileBytes(tiling.block_n) +
            query_tiles * tiling.tileBytes(tiling.block_m) + scores + staging + vectors;
    }
};

pub fn backwardSm90(head_dim: u32) Sm90BwdTiling {
    return switch (head_dim) {
        64 => .{
            .head_dim = 64,
            .block_m = 128,
            .dq_split = .by_rows,
            .early_exp_tiles = 4,
        },
        72 => .{
            .head_dim = 72,
            .dq_split = .none,
            .separate_do_pipeline = true,
            .batch_major = true,
        },
        96 => .{
            .head_dim = 96,
            .dq_split = .none,
            .separate_masking_iterations = true,
        },
        128 => .{ .head_dim = 128, .early_exp_tiles = 4 },
        256 => .{
            .head_dim = 256,
            .block_n = 64,
            .staging_buffers = 1,
            .pds_stage = 1,
        },
        else => @panic("unsupported head dimension"),
    };
}

pub fn backwardSm90Variants(comptime head_dim: u32) Variants(Sm90BwdTiling) {
    comptime {
        const regular = backwardSm90(head_dim);
        const one_dq_part: Sm90BwdTiling = .{ .head_dim = 64, .dq_split = .none };
        const maxq128: SequenceLimits = .{ .max_seqlen_q = 128 };
        var list: VariantList(Sm90BwdTiling) = .{};
        if (head_dim == 64) list.add(one_dq_part, policy.varlenSorted(maxq128));
        if (head_dim == 64 or head_dim == 128) list.add(regular, policy.varlen_sorted);
        if (head_dim == 64 or head_dim == 128) list.add(regular, policy.inter_sequence_sorted);
        if (head_dim == 64) list.add(one_dq_part, .{ .limits = maxq128 });
        if (head_dim == 96) {
            var tiling = regular;
            tiling.separate_masking_iterations = false;
            list.add(tiling, .{ .limits = .{ .max_seqlen_q = 1024 } });
        }
        list.add(regular, .{});
        return list.slice();
    }
}
