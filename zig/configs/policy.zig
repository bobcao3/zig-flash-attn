const std = @import("std");

pub const SchedulingMode = enum { single_tile, dynamic, clc };

pub const Mask = enum {
    dense,
    causal,
    local_right,
    local_left,
    local_two_sided,

    pub const bounded: std.EnumSet(Mask) =
        .initMany(&.{ .causal, .local_right, .local_left, .local_two_sided });
};

pub const BlockOrder = enum { ascending, descending };

pub const Ex2EmulationPlacement = enum { interleaved, leading, inner_fragments };

pub const Inputs = enum { any, batched, varlen };

pub const SequenceLimits = struct {
    min_seqlen_q: u32 = 0,
    max_seqlen_q: u32 = 0,
    max_seqlen_k: u32 = 0,
    max_window_size: u32 = 0,
    two_sided_window: bool = false,
    masks: std.EnumSet(Mask) = .full,
};

pub const Specialization = struct {
    inputs: Inputs = .any,
    grouped: bool = false,
    inter_sequence: bool = false,
    scheduler_metadata: bool = false,
    sort_batches: bool = false,
    pack_gqa: bool = false,
    head_split: bool = false,
    split_kv: bool = false,
    limits: SequenceLimits = .{},

    pub fn name(comptime specialization: Specialization) []const u8 {
        comptime {
            @setEvalBranchQuota(100_000);
            const limits = specialization.limits;
            var result: []const u8 = "";
            if (specialization.inputs != .any) result = result ++ "_" ++
                @tagName(specialization.inputs);
            if (specialization.grouped) result = result ++ "_gqa";
            if (specialization.inter_sequence) result = result ++ "_inter_sequence";
            if (specialization.split_kv) result = result ++ "_split_kv";
            if (limits.two_sided_window) result = result ++ "_local_two_sided";
            if (!limits.masks.eql(.full)) {
                var separator: []const u8 = "_";
                for (std.enums.values(Mask)) |mask| if (limits.masks.contains(mask)) {
                    result = result ++ separator ++ @tagName(mask);
                    separator = "_or_";
                };
            }
            for ([_]struct { []const u8, u32 }{
                .{ "minq", limits.min_seqlen_q },
                .{ "maxq", limits.max_seqlen_q },
                .{ "maxk", limits.max_seqlen_k },
                .{ "window", limits.max_window_size },
            }) |bound| {
                if (bound[1] != 0) result = result ++ std.fmt.comptimePrint(
                    "_{s}{d}",
                    .{ bound[0], bound[1] },
                );
            }
            return result;
        }
    }
};

pub fn Variant(comptime T: type) type {
    return struct {
        tiling: T,
        specialization: Specialization = .{},
    };
}

pub fn Variants(comptime T: type) type {
    return []const Variant(T);
}

pub fn VariantList(comptime T: type) type {
    return struct {
        items: [16]Variant(T) = undefined,
        len: usize = 0,

        pub fn add(list: *@This(), tiling: T, specialization: Specialization) void {
            list.items[list.len] = .{ .tiling = tiling, .specialization = specialization };
            list.len += 1;
        }

        pub fn slice(comptime list: @This()) Variants(T) {
            const items = list.items[0..list.len].*;
            return &items;
        }
    };
}

pub const L2SwizzleRule = struct {
    masks: std.EnumSet(Mask),
    size_l2: u32,
    max_l2_major: u32 = unlimited,
    min_seqlen_other: u32 = 0,
    max_seqlen_other: u32 = unlimited,
    max_num_block: u32 = unlimited,
    max_ctas: u32 = unlimited,
    varlen: bool = false,
    block_order: ?BlockOrder = null,

    pub const unlimited: u32 = std.math.maxInt(u32);
};

pub const L2SwizzlePolicy = []const L2SwizzleRule;

pub const causal_l2_swizzle: L2SwizzlePolicy = &.{
    .{ .masks = .initOne(.causal), .size_l2 = 16 << 20, .min_seqlen_other = 1024 },
};

pub const capped_causal_l2_swizzle: L2SwizzleRule = capped: {
    var rule = causal_l2_swizzle[0];
    rule.max_seqlen_other = 4095;
    break :capped rule;
};

pub const varlen_sorted: Specialization = .{
    .inputs = .varlen,
    .scheduler_metadata = true,
    .sort_batches = true,
};

pub fn varlenSorted(limits: SequenceLimits) Specialization {
    var specialization = varlen_sorted;
    specialization.limits = limits;
    return specialization;
}

pub const grouped_pack: Specialization = .{ .inputs = .batched, .grouped = true, .pack_gqa = true };
pub const split_kv: Specialization = .{
    .inputs = .batched,
    .split_kv = true,
    .limits = .{ .max_seqlen_q = 256 },
};
pub const grouped_split_kv: Specialization = .{
    .inputs = .batched,
    .grouped = true,
    .pack_gqa = true,
    .split_kv = true,
    .limits = .{ .max_seqlen_q = 256 },
};
pub const grouped_head_split: Specialization = .{
    .inputs = .batched,
    .grouped = true,
    .head_split = true,
};
pub const inter_sequence_sorted: Specialization = .{
    .inputs = .varlen,
    .inter_sequence = true,
    .scheduler_metadata = true,
    .sort_batches = true,
};
pub const inter_sequence_block_table: Specialization = .{
    .inputs = .varlen,
    .inter_sequence = true,
};
pub const inter_sequence_packed: Specialization = .{
    .inputs = .varlen,
    .grouped = true,
    .inter_sequence = true,
    .pack_gqa = true,
};
pub const inter_sequence_head_dims = [_]u32{ 64, 128, 256 };
pub const single_tile_inter_sequence_head_dim = 256;

pub const inter_sequence_splits = struct {
    pub const min_block_work = 16;
    pub const max_splits = 4;
};

pub fn hasInterSequence(head_dim: u32) bool {
    return std.mem.indexOfScalar(u32, &inter_sequence_head_dims, head_dim) != null;
}
