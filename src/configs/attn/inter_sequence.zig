const std = @import("std");
const policy = @import("../policy.zig");
const smem_layout = @import("../smem_layout.zig");
const attn_tiling = @import("tiling.zig");
const sm80 = @import("sm80.zig");
const sm90 = @import("sm90.zig");
const sm100 = @import("sm100.zig");

const SchedulingMode = policy.SchedulingMode;
const Variants = policy.Variants;
const VariantList = policy.VariantList;

pub const inter_sequence_persistent = struct {
    pub const block_n = 64;
    pub const cta_warps = 2 * attn_tiling.warps_per_warp_group;
    pub const supported_head_dims = attn_tiling.persistent_sm80_head_dims;

    pub const tile_buffers = 6;
    pub const stages = 3;

    pub fn sharedBytes(head_dim: u32) u32 {
        const row_bytes = smem_layout.pitchChunks(head_dim / smem_layout.chunk_elements) *
            smem_layout.chunk_bytes;
        if (!largeHeadDim(head_dim)) return tile_buffers * block_n * row_bytes;
        const stage_bytes = 2 * large_head_dim_stages * large_head_dim_block_n * row_bytes;
        const lane_scores = large_head_dim_block_n / 8 * @sizeOf(@Vector(4, f32));
        return stage_bytes + 2 * cta_warps * 32 * lane_scores;
    }

    pub fn capsRegisters(head_dim: u32) bool {
        return !largeHeadDim(head_dim) and sm80.forwardSm80(head_dim).max_registers != null;
    }

    pub fn largeHeadDim(head_dim: u32) bool {
        return head_dim > 256;
    }

    pub const large_head_dim_stages = 2;
    pub const large_head_dim_block_n = 16;
};

pub const PersistentTiling = struct {
    head_dim: u32,
    block_m: u32 = inter_sequence_persistent.cta_warps * 16,
    block_n: u32 = inter_sequence_persistent.block_n,
    scheduling_mode: SchedulingMode = .dynamic,

    pub fn threads(_: PersistentTiling) u32 {
        return inter_sequence_persistent.cta_warps * 32;
    }

    pub fn sharedBytes(tiling: PersistentTiling) u32 {
        return inter_sequence_persistent.sharedBytes(tiling.head_dim);
    }
};

pub fn persistentVariants(comptime head_dim: u32) Variants(PersistentTiling) {
    comptime {
        var tiling: PersistentTiling = .{ .head_dim = head_dim };
        if (inter_sequence_persistent.largeHeadDim(head_dim)) {
            tiling.block_m /= 2;
            tiling.block_n = inter_sequence_persistent.large_head_dim_block_n;
        }
        var list: VariantList(PersistentTiling) = .{};
        list.add(tiling, .{});
        list.add(tiling, .{ .grouped = true, .pack_gqa = true });
        return list.slice();
    }
}

pub const inter_sequence_sm120 = struct {
    pub const block_m = inter_sequence_persistent.cta_warps * 16;
    pub const block_n = inter_sequence_persistent.block_n;
    pub const consumer_warps = inter_sequence_persistent.cta_warps;
    pub const producer_warps = attn_tiling.warps_per_warp_group;
    pub const producer_registers = 56;
    pub const consumer_registers = 224;
    pub const slot_rows = 64;
    pub const work_slots = 8;

    pub fn workSlots(head_dim: u32) u32 {
        return if (head_dim > 64) 4 else work_slots;
    }
    pub const box_columns = 64;
    pub const swizzle_bytes = 128;
    pub const supported_head_dims = [_]u32{ 64, 128 };
    pub const ring_bytes = 96 * 1024;
    pub const max_slots = 12;

    pub fn threads() u32 {
        return (consumer_warps + producer_warps) * 32;
    }

    pub fn overlapsScores(head_dim: u32) bool {
        return head_dim <= overlap_max_head_dim;
    }

    pub const overlap_max_head_dim = 64;

    pub fn slotBytes(head_dim: u32) u32 {
        return slot_rows * head_dim * smem_layout.element_bytes;
    }

    pub fn slots(head_dim: u32) u32 {
        return @min(max_slots, ring_bytes / slotBytes(head_dim));
    }

    pub fn sharedBytes(head_dim: u32) u32 {
        return slots(head_dim) * slotBytes(head_dim);
    }
};

pub const PersistentSm120Tiling = struct {
    head_dim: u32,
    block_m: u32 = inter_sequence_sm120.block_m,
    block_n: u32 = inter_sequence_sm120.block_n,
    scheduling_mode: SchedulingMode = .clc,

    pub fn threads(_: PersistentSm120Tiling) u32 {
        return inter_sequence_sm120.threads();
    }

    pub fn sharedBytes(tiling: PersistentSm120Tiling) u32 {
        return inter_sequence_sm120.sharedBytes(tiling.head_dim);
    }

    pub fn boxColumns(_: PersistentSm120Tiling) u32 {
        return inter_sequence_sm120.box_columns;
    }

    pub fn swizzleBytes(_: PersistentSm120Tiling) u32 {
        return inter_sequence_sm120.swizzle_bytes;
    }

    pub fn variants(comptime head_dim: u32) Variants(PersistentSm120Tiling) {
        comptime {
            const tiling: PersistentSm120Tiling = .{ .head_dim = head_dim };
            var list: VariantList(PersistentSm120Tiling) = .{};
            list.add(tiling, .{});
            list.add(tiling, .{ .grouped = true, .pack_gqa = true });
            return list.slice();
        }
    }
};

pub const inter_sequence_sm90 = struct {
    pub const block_n = 128;
    pub const producer_warps = attn_tiling.warps_per_warp_group;
    pub const query_box_rows = 64;
    pub const query_buffers = 2;
    pub const work_slots = 8;
    pub const box_columns = 64;
    pub const swizzle_bytes = 128;
    pub const supported_head_dims = [_]u32{ 64, 128 };
    /// The dynamic and static shared memory of one CTA on an H100, less what the barriers and
    /// the scheduler state take.
    pub const tile_bytes_limit = 227 * 1024 - 3 * 1024;
    pub const max_slots = 12;

    /// The consumer warp groups of the varlen SM90 forward of the same head dimension.
    pub fn groups(head_dim: u32) u32 {
        return sm90.forwardSm90(head_dim).consumerGroups();
    }

    pub fn blockM(head_dim: u32) u32 {
        return groups(head_dim) * query_box_rows;
    }

    pub fn consumerWarps(head_dim: u32) u32 {
        return groups(head_dim) * attn_tiling.warps_per_warp_group;
    }

    pub fn producerRegisters(head_dim: u32) u32 {
        return sm90.registerRequirements(groups(head_dim))[0];
    }

    pub fn consumerRegisters(head_dim: u32) u32 {
        return sm90.registerRequirements(groups(head_dim))[1];
    }

    pub fn threads(head_dim: u32) u32 {
        return (consumerWarps(head_dim) + producer_warps) * 32;
    }

    pub fn slotBytes(head_dim: u32) u32 {
        return block_n * head_dim * smem_layout.element_bytes;
    }

    pub fn queryBytes(head_dim: u32) u32 {
        return query_buffers * blockM(head_dim) * head_dim * smem_layout.element_bytes;
    }

    pub fn slots(head_dim: u32) u32 {
        return @min(max_slots, (tile_bytes_limit - queryBytes(head_dim)) / slotBytes(head_dim));
    }

    pub fn sharedBytes(head_dim: u32) u32 {
        return queryBytes(head_dim) + slots(head_dim) * slotBytes(head_dim);
    }
};

pub const PersistentSm90Tiling = struct {
    head_dim: u32,
    block_m: u32,
    block_n: u32 = inter_sequence_sm90.block_n,
    scheduling_mode: SchedulingMode = .dynamic,

    pub fn threads(tiling: PersistentSm90Tiling) u32 {
        return inter_sequence_sm90.threads(tiling.head_dim);
    }

    pub fn sharedBytes(tiling: PersistentSm90Tiling) u32 {
        return inter_sequence_sm90.sharedBytes(tiling.head_dim);
    }

    pub fn boxColumns(_: PersistentSm90Tiling) u32 {
        return inter_sequence_sm90.box_columns;
    }

    pub fn swizzleBytes(_: PersistentSm90Tiling) u32 {
        return inter_sequence_sm90.swizzle_bytes;
    }

    pub fn variants(comptime head_dim: u32) Variants(PersistentSm90Tiling) {
        comptime {
            const tiling: PersistentSm90Tiling = .{
                .head_dim = head_dim,
                .block_m = inter_sequence_sm90.blockM(head_dim),
            };
            var list: VariantList(PersistentSm90Tiling) = .{};
            list.add(tiling, .{});
            list.add(tiling, .{ .grouped = true, .pack_gqa = true });
            return list.slice();
        }
    }
};

pub const inter_sequence_sm100 = struct {
    pub const supported_head_dims = [_]u32{ 64, 128 };

    /// The SM100 forward with two query stages of 128 rows, which a block of the 256-row block
    /// table fills.
    pub fn forward(head_dim: u32) sm100.Sm100FwdTiling {
        var tiling = sm100.forwardSm100(head_dim);
        tiling.divmod_decode = false;
        tiling.prologue_loads = false;
        tiling.scheduling_mode = .clc;
        return tiling;
    }
};

pub const PersistentSm100Tiling = struct {
    head_dim: u32,
    block_m: u32 = 256,
    block_n: u32 = 128,
    scheduling_mode: SchedulingMode = .clc,

    pub fn forward(tiling: PersistentSm100Tiling) sm100.Sm100FwdTiling {
        return inter_sequence_sm100.forward(tiling.head_dim);
    }

    pub fn threads(tiling: PersistentSm100Tiling) u32 {
        return tiling.forward().threads();
    }

    pub fn sharedBytes(tiling: PersistentSm100Tiling) u32 {
        return tiling.forward().sharedBytes();
    }

    pub fn boxColumns(tiling: PersistentSm100Tiling) u32 {
        return tiling.forward().boxColumns();
    }

    pub fn swizzleBytes(tiling: PersistentSm100Tiling) u32 {
        return tiling.forward().swizzleBytes();
    }

    pub fn variants(comptime head_dim: u32) Variants(PersistentSm100Tiling) {
        comptime {
            const tiling: PersistentSm100Tiling = .{ .head_dim = head_dim };
            std.debug.assert(tiling.forward().ctaTilerM() == tiling.block_m);
            std.debug.assert(tiling.forward().block_n == tiling.block_n);
            var list: VariantList(PersistentSm100Tiling) = .{};
            list.add(tiling, .{});
            list.add(tiling, .{ .grouped = true, .pack_gqa = true });
            return list.slice();
        }
    }
};
