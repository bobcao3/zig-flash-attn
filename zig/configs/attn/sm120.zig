const policy = @import("../policy.zig");
const sm80 = @import("sm80.zig");

const SequenceLimits = policy.SequenceLimits;
const Variants = policy.Variants;
const VariantList = policy.VariantList;
const Sm80FwdTiling = sm80.Sm80FwdTiling;
const Sm80BwdTiling = sm80.Sm80BwdTiling;

fn withTensorMaps(sm80_tiling: Sm80BwdTiling) Sm80BwdTiling {
    var tiling = sm80_tiling;
    tiling.tma = true;
    tiling.bulk_reduce = tiling.head_dim == 96 or tiling.head_dim == 128 or tiling.head_dim == 256;
    tiling.p_first = tiling.head_dim == 64;
    tiling.pdl = true;
    tiling.l2_swizzle = policy.default_l2_swizzle;
    return tiling;
}

pub fn backwardSm120(head_dim: u32) Sm80BwdTiling {
    var tiling = withTensorMaps(sm80.backwardTiling(head_dim));
    if (head_dim == 96) tiling.stages = 2;
    if (head_dim == 72) tiling.batch_major = true;
    return tiling;
}

pub fn backwardSm120Variants(comptime head_dim: u32) Variants(Sm80BwdTiling) {
    comptime {
        const plain = backwardSm120(head_dim);
        var tuned = plain;
        if (head_dim == 64) {
            tuned.stages = 1;
            tuned.bulk_reduce = true;
        }
        if (head_dim == 96) tuned.alternate_gradient_order = true;
        const small_tiles: ?Sm80BwdTiling =
            if (sm80.backwardSm80SmallTiles(head_dim)) |tiling| withTensorMaps(tiling) else null;
        const maxk128: SequenceLimits = .{ .max_seqlen_k = 128 };
        var list: VariantList(Sm80BwdTiling) = .{};
        if (head_dim == 64 or head_dim == 128) {
            if (small_tiles) |tiling| list.add(tiling, policy.varlenSorted(maxk128));
            list.add(tuned, policy.varlen_sorted);
        }
        list.add(plain, policy.grouped_head_split);
        if (small_tiles) |tiling| list.add(tiling, .{ .limits = maxk128 });
        if (head_dim == 64 or head_dim == 96) list.add(plain, .{
            .limits = .{ .max_seqlen_k = 1024 },
        });
        list.add(tuned, .{});
        return list.slice();
    }
}

fn withTma(sm80_tiling: Sm80FwdTiling) Sm80FwdTiling {
    var tiling = sm80_tiling;
    tiling.tma = true;
    tiling.l2_swizzle = policy.default_l2_swizzle;
    return tiling;
}

pub fn forwardSm120Variants(comptime head_dim: u32) Variants(Sm80FwdTiling) {
    comptime {
        var regular = withTma(sm80.forwardSm80(head_dim));
        if (head_dim == 96) {
            regular.stages = 1;
            regular.q_in_regs = false;
            regular.mma_m_per_warp = 2;
            regular.separate_v_empty = true;
        }
        if (head_dim == 72) regular.batch_major = true;
        const small_tiles: ?Sm80FwdTiling = if (head_dim == 96)
            withTma(sm80.forwardSm80(head_dim))
        else if (sm80.forwardSm80SmallTiles(head_dim)) |tiling| withTma(tiling) else null;
        const small_limits: SequenceLimits = if (head_dim == 96)
            .{ .max_seqlen_q = 1024, .max_window_size = 1024 }
        else
            .{ .max_seqlen_q = 256 };
        var list: VariantList(Sm80FwdTiling) = .{};
        if (head_dim == 64 or head_dim == 128) {
            if (small_tiles) |tiling| list.add(tiling, policy.varlenSorted(small_limits));
            list.add(regular, policy.varlen_sorted);
        }
        if (head_dim == 64 or head_dim == 96 or head_dim == 128) {
            var grouped = policy.grouped_pack;
            if (head_dim == 96) grouped.limits.max_seqlen_q = 512;
            list.add(regular, grouped);
        }
        if (small_tiles) |tiling| list.add(tiling, .{ .limits = small_limits });
        if (head_dim == 96) {
            var tiling = withTma(sm80.forwardSm80(head_dim));
            tiling.stages = 2;
            tiling.max_registers = 128;
            list.add(tiling, .{ .limits = .{ .max_seqlen_q = 1024, .max_window_size = 2048 } });
        }
        list.add(regular, .{});
        return list.slice();
    }
}
