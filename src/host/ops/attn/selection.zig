const std = @import("std");
const host = @import("host");
const dt = host.device_table;
const configs = @import("configs");
const ops = configs.device_module;

pub const DeviceInfo = dt.DeviceInfo;
pub const Source = dt.Source;
pub const AttnLaunch = dt.AttnLaunch;
pub const ceilDiv = dt.ceilDiv;
pub const alignUp = dt.alignUp;

pub const Window = struct {
    left: i32,
    right: i32,

    pub const unbounded: Window = .{ .left = -1, .right = -1 };
};

pub fn maskBit(window: Window) u5 {
    if (window.left < 0 and window.right < 0) return 0; // dense
    if (window.left < 0 and window.right == 0) return 1; // causal
    if (window.left < 0 and window.right > 0) return 2; // local_right
    if (window.left >= 0 and window.right < 0) return 3; // local_left
    return 4; // local_two_sided
}

pub const ShapeFacts = struct {
    varlen: bool,
    batch_size: ?u32,
    num_head_q: u32,
    num_head_kv: u32,
    head_dim: u32,
    qhead_per_kvhead: u32,
    row_axis_len_q: u32,
    row_axis_len_k: u32,
    mean_seqlen_q: u32,
    hint_q: ?u32,
    hint_k: ?u32,
    max_seqlen_q_eff: ?u32,
    max_seqlen_k_eff: ?u32,

    pub fn init(
        varlen: bool,
        batch_size: ?u32,
        row_axis_len_q: u32,
        row_axis_len_k: u32,
        num_head_q: u32,
        num_head_kv: u32,
        head_dim: u32,
        max_seqlen_q: i64,
        max_seqlen_k: i64,
    ) ShapeFacts {
        const mean_q: u32 = if (varlen) blk: {
            if (batch_size) |b| {
                if (b > 0) break :blk row_axis_len_q / b;
            }
            break :blk row_axis_len_q;
        } else row_axis_len_q;

        const hint_q: ?u32 = if (max_seqlen_q > 0 and max_seqlen_q <= row_axis_len_q)
            @intCast(max_seqlen_q)
        else
            null;
        const hint_k: ?u32 = if (max_seqlen_k > 0 and max_seqlen_k <= row_axis_len_k)
            @intCast(max_seqlen_k)
        else
            null;

        return .{
            .varlen = varlen,
            .batch_size = batch_size,
            .num_head_q = num_head_q,
            .num_head_kv = num_head_kv,
            .head_dim = head_dim,
            .qhead_per_kvhead = if (num_head_kv > 0) num_head_q / num_head_kv else 0,
            .row_axis_len_q = row_axis_len_q,
            .row_axis_len_k = row_axis_len_k,
            .mean_seqlen_q = mean_q,
            .hint_q = hint_q,
            .hint_k = hint_k,
            .max_seqlen_q_eff = if (varlen) hint_q else row_axis_len_q,
            .max_seqlen_k_eff = if (varlen) hint_k else row_axis_len_k,
        };
    }
};

const pack_efficiency: f64 = 0.75;
const pack_waves_min_rows: u32 = 1024;
const scheduler_metadata_min_batch: u32 = 4;

const split_kv_keys_per_query: u32 = 4;
const split_kv_min_blocks: u32 = 4;
const split_kv_max_splits: u32 = 64;

const head_splits_default: u32 = 4;
const head_split_min_group: u32 = 16;
const head_split_efficiency: f64 = 0.92;
const wave_split_trigger_efficiency: f64 = 0.85;
const wave_split_target_efficiency: f64 = 0.9;
const two_cta_head_split_min_rows: u32 = 4096;

pub const sm80_sequence_row_alignment: u32 = 8;
pub const inter_seq_splits_per_cta: u32 = 4;
pub const workspace_align: u64 = 256;

fn packMaxTiles(arch: u32) u32 {
    return switch (arch) {
        90 => 2,
        else => 1,
    };
}

fn packByWaves(arch: u32) bool {
    return arch == 90;
}

fn packBoundedArch(arch: u32) bool {
    return arch == 90 or arch == 100;
}

fn checkedAddU64(a: u64, b: u64) !u64 {
    return std.math.add(u64, a, b) catch error.ShapeOverflow;
}

fn checkedMulU64(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b) catch error.ShapeOverflow;
}

fn checkedAlignUpU64(a: u64, alignment: u64) !u64 {
    std.debug.assert(alignment > 0);
    const rem = a % alignment;
    if (rem == 0) return a;
    return checkedAddU64(a, alignment - rem);
}

fn checkedCeilDivU64(a: u64, b: u64) !u64 {
    std.debug.assert(b > 0);
    if (a == 0) return 0;
    return (try checkedAddU64(a - 1, b)) / b;
}

fn fillRatio(rows: u32, tile: u32) f64 {
    if (rows == 0 or tile == 0) return 1.0;
    const tiles: u64 = ceilDiv(rows, tile);
    return @as(f64, @floatFromInt(rows)) / @as(f64, @floatFromInt(tiles * tile));
}

pub fn clusterBlockM(info: AttnLaunch) u32 {
    return @max(info.cluster_ctas, 1) * info.block_m;
}

fn varlenBlocksU64(rows: u64, batch: u64, blk: u64) !u64 {
    if (rows == 0 or blk == 0) return 0;
    const pad = try checkedMulU64(batch, blk - 1);
    return (try checkedAddU64(rows, pad)) / blk;
}

pub fn checkedVarlenBlocks(rows: u32, batch: u32, blk: u32) !u32 {
    const blocks = try varlenBlocksU64(rows, batch, blk);
    return dt.toGridDim(blocks);
}

pub fn varlenBlocks(rows: u32, batch: u32, blk: u32) u32 {
    if (rows == 0 or blk == 0) return 0;
    const num: u64 = @as(u64, rows) + @as(u64, batch) * (blk - 1);
    return @intCast(num / blk);
}

pub fn schedulerMetadataEntries(rows: u32, batch: u32, blk: u32) u32 {
    if (rows == 0) return 0;
    if (batch == 0) return rows;
    const blocks = varlenBlocksU64(rows, batch, blk) catch return rows;
    return @intCast(@min(blocks, rows));
}

pub fn dkStateChunks(rows_total: u64, head_dim: u32) !u64 {
    const units = try checkedMulU64(rows_total, head_dim / 8);
    return checkedCeilDivU64(units, 4);
}

pub fn stdArch(dev: DeviceInfo) ?u32 {
    const res = dev.resources() orelse return null;
    return res.attn_std_arch;
}

pub fn interSeqArch(dev: DeviceInfo) ?u32 {
    const res = dev.resources() orelse return null;
    return res.attn_inter_seq_arch;
}

fn fwdSourceForArch(arch: u32) ?Source {
    return switch (arch) {
        80 => .flash_fwd_sm80,
        90 => .flash_fwd_sm90,
        100 => .flash_fwd_sm100,
        120 => .flash_fwd_sm120,
        else => null,
    };
}

fn bwdSourceForArch(arch: u32) ?Source {
    return switch (arch) {
        80 => .flash_bwd_sm80,
        90 => .flash_bwd_sm90,
        100 => .flash_bwd_sm100,
        120 => .flash_bwd_sm120,
        else => null,
    };
}

fn persistentSourceForArch(arch: u32) ?Source {
    return switch (arch) {
        80 => .flash_fwd_persistent_sm80,
        90 => .flash_fwd_persistent_sm90,
        100 => .flash_fwd_persistent_sm100,
        120 => .flash_fwd_persistent_sm120,
        else => null,
    };
}

pub const PersistentSourceList = struct {
    items: [3]Source = undefined,
    len: usize = 0,

    pub fn slice(self: *const PersistentSourceList) []const Source {
        return self.items[0..self.len];
    }

    fn appendUnique(self: *PersistentSourceList, src: Source) void {
        for (self.slice()) |existing| {
            if (existing == src) return;
        }
        std.debug.assert(self.len < self.items.len);
        self.items[self.len] = src;
        self.len += 1;
    }
};

pub fn persistentSources(dev: DeviceInfo) PersistentSourceList {
    var list: PersistentSourceList = .{};
    const std_a = stdArch(dev) orelse return list;
    const is_a = interSeqArch(dev) orelse return list;

    if (std_a != 90 or dev.isSm90a()) {
        if (persistentSourceForArch(std_a)) |s| list.appendUnique(s);
    }
    if (is_a != 90 or dev.isSm90a()) {
        if (persistentSourceForArch(is_a)) |s| list.appendUnique(s);
    }
    // `.flash_fwd_persistent_sm80` is compiled for all supported SM targets and provides
    // head dimensions (e.g. hd=512) not instantiated by the arch-specific TMA persistent sources.
    list.appendUnique(.flash_fwd_persistent_sm80);
    return list;
}

pub fn serves(info: AttnLaunch, facts: ShapeFacts) bool {
    if (info.inter_sequence != 0) return false;
    switch (info.inputs) {
        .any => {},
        .varlen => if (!facts.varlen) return false,
        .batched => if (facts.varlen) return false,
    }
    if (info.grouped != 0 and facts.qhead_per_kvhead == 1) return false;
    return true;
}

pub fn packDivides(info: AttnLaunch, facts: ShapeFacts) bool {
    if (facts.qhead_per_kvhead == 0) return false;
    if (info.box_columns != 0) {
        const rows = if (info.q_box_rows != 0) info.q_box_rows else info.block_m;
        if (rows % facts.qhead_per_kvhead != 0) return false;
    }
    return true;
}

pub fn fewerWaves(dev: DeviceInfo, info: AttnLaunch, facts: ShapeFacts, rows: u32) bool {
    if (rows < pack_waves_min_rows or facts.varlen or info.scheduling_mode == .single_tile) {
        return false;
    }
    const batch = facts.batch_size orelse return false;
    if (batch == 0 or facts.num_head_kv == 0 or dev.sm_count == 0) return false;
    const cbm: u64 = clusterBlockM(info);
    const unpacked: u64 = std.math.mul(u64, std.math.mul(u64, batch, facts.num_head_kv) catch return false, std.math.mul(u64, facts.qhead_per_kvhead, ceilDiv(rows, @as(u32, @intCast(cbm)))) catch return false) catch return false;
    const packed_rows: u64 = @as(u64, rows) * facts.qhead_per_kvhead;
    const packed_row_tiles: u64 = checkedCeilDivU64(packed_rows, cbm) catch return false;
    const packed_tiles: u64 = std.math.mul(u64, std.math.mul(u64, batch, facts.num_head_kv) catch return false, packed_row_tiles) catch return false;
    return (checkedCeilDivU64(packed_tiles, dev.sm_count) catch return false) < (checkedCeilDivU64(unpacked, dev.sm_count) catch return false);
}

pub fn packPays(dev: DeviceInfo, info: AttnLaunch, facts: ShapeFacts, arch: u32) bool {
    if (!packDivides(info, facts)) return false;
    const rows = @min(facts.mean_seqlen_q, facts.hint_q orelse facts.mean_seqlen_q);
    if (packByWaves(arch) and fewerWaves(dev, info, facts, rows)) return true;
    const cbm = clusterBlockM(info);
    if (@as(u64, rows) > @as(u64, packMaxTiles(arch)) * cbm) return false;
    const packed_rows = std.math.cast(u32, @as(u64, rows) * facts.qhead_per_kvhead) orelse return false;
    return fillRatio(rows, cbm) < pack_efficiency * fillRatio(packed_rows, cbm);
}

fn within(seqlen: ?u32, low: u32, high: u32) bool {
    if (high == 0) return true;
    const s = seqlen orelse return false;
    return low <= s and s <= high;
}

pub fn accepts(dev: DeviceInfo, info: AttnLaunch, facts: ShapeFacts, window: Window) bool {
    if (info.two_sided_window != 0 and !(window.left >= 0 and window.right >= 0)) return false;
    if (((info.masks >> maskBit(window)) & 1) == 0) return false;

    const in_small_window = window.left >= 0 and window.right >= 0 and
        (@as(u64, @intCast(window.left)) + @as(u64, @intCast(window.right)) < info.max_window_size);
    if (!in_small_window) {
        const packs_bounded = info.pack_gqa != 0 and info.max_seqlen_q != 0 and
            (window.left >= 0 or window.right >= 0);
        const query_limit = if (packs_bounded) 2 * info.max_seqlen_q else info.max_seqlen_q;
        if (!within(facts.max_seqlen_q_eff, info.min_seqlen_q, query_limit)) return false;
        if (!within(facts.max_seqlen_k_eff, 0, info.max_seqlen_k)) return false;
    }

    if (info.pack_gqa != 0) {
        const packs_window = (window.left >= 0 or window.right >= 0) and
            packBoundedArch(info.arch) and packDivides(info, facts);
        const packs_within_limit = info.max_seqlen_q != 0 and packDivides(info, facts);
        if (!packs_window and !packs_within_limit and !packPays(dev, info, facts, info.arch)) {
            return false;
        }
    }

    if (info.scheduler_metadata != 0 and (facts.batch_size orelse 0) < scheduler_metadata_min_batch) {
        return false;
    }

    return true;
}

pub const SplitKvPlan = struct {
    splits: u32 = 1,
    tiles: u32 = 0,
    o_accum_warps: u32 = 0,
    counter_words: u32 = 0,
    words: u64 = 0,
};

pub fn splitKvPlan(
    dev: DeviceInfo,
    info: AttnLaunch,
    facts: ShapeFacts,
    window: Window,
    blocks_per_sm: u32,
    max_workspace_bytes: u64,
) SplitKvPlan {
    if (facts.varlen) return .{};
    const batch = facts.batch_size orelse return .{};
    const seqlen_q = facts.row_axis_len_q;
    const seqlen_k = facts.row_axis_len_k;
    const packing: u32 = if (info.pack_gqa != 0) facts.qhead_per_kvhead else 1;
    if (packing == 0 or info.block_m == 0 or info.block_n == 0) return .{};
    const rows_u64 = @as(u64, seqlen_q) * packing;
    const row_tiles_u64 = checkedCeilDivU64(rows_u64, info.block_m) catch return .{};
    const tiles_u64 = std.math.mul(u64, @as(u64, batch) * (facts.num_head_q / packing), row_tiles_u64) catch return .{};
    const tiles = std.math.cast(u32, tiles_u64) orelse return .{};
    const keys: u32 = if (window.left < 0)
        seqlen_k
    else blk: {
        const win_span = @as(u64, @intCast(window.left)) + @as(u64, seqlen_q) + @as(u64, @intCast(@max(window.right, 0)));
        break :blk @intCast(@min(@as(u64, seqlen_k), win_span));
    };

    const resident: u64 = @as(u64, dev.sm_count) * @max(blocks_per_sm, 1);
    var splits: u32 = 1;
    if (tiles > 0 and @as(u64, keys) >= @as(u64, split_kv_keys_per_query) * seqlen_q) {
        const cap_res: u64 = resident / tiles;
        const cap_keys: u64 = keys / info.block_n / split_kv_min_blocks;
        splits = @intCast(@max(@as(u64, 1), @min(@min(cap_res, cap_keys), split_kv_max_splits)));
    }

    const warps = info.threads / 32;
    const warp_rows = @max(1, info.block_m / warps);
    const o_accum_warps = @min(warps, ceilDiv(@as(u32, @intCast(@min(rows_u64, info.block_m))), warp_rows));
    const partial_bytes: u64 = @as(u64, warp_rows / 16) * (facts.head_dim / 8 + 1) * 32 * 16;
    const counter_words_u64 = checkedAlignUpU64(tiles, 4) catch return .{};
    const counter_words = std.math.cast(u32, counter_words_u64) orelse return .{};

    if (splits > 1) {
        const usable: u64 = (max_workspace_bytes / workspace_align) * workspace_align;
        const counter_bytes: u64 = @as(u64, counter_words) * 4;
        const per_split_bytes: u64 = std.math.mul(u64, @as(u64, tiles) * o_accum_warps, partial_bytes) catch return .{};
        if (usable <= counter_bytes or per_split_bytes == 0) {
            splits = 1;
        } else {
            const fit: u64 = (usable - counter_bytes) / per_split_bytes;
            const capped: u32 = @intCast(@min(fit, split_kv_max_splits));
            splits = if (capped >= 2) @min(splits, capped) else 1;
        }
    }

    const words: u64 = if (splits > 1) blk: {
        const split_tiles = std.math.mul(u64, @as(u64, tiles) * splits, @as(u64, o_accum_warps) * (partial_bytes / 4)) catch return .{};
        break :blk std.math.add(u64, counter_words, split_tiles) catch return .{};
    } else 0;
    return .{
        .splits = splits,
        .tiles = tiles,
        .o_accum_warps = o_accum_warps,
        .counter_words = counter_words,
        .words = words,
    };
}

pub fn twoCtaHeadSplits(dev: DeviceInfo, info: AttnLaunch, facts: ShapeFacts, window: Window) u32 {
    if (facts.varlen or window.left >= 0 or window.right >= 0 or facts.row_axis_len_q < two_cta_head_split_min_rows) {
        return 1;
    }
    const batch = facts.batch_size orelse return 1;
    const c_ctas = info.cluster_ctas;
    if (c_ctas == 0 or info.block_n == 0) return 1;
    const clusters_u64 = std.math.mul(u64, @as(u64, batch) * facts.num_head_kv, ceilDiv(facts.row_axis_len_k, c_ctas * info.block_n)) catch return 1;
    const clusters = std.math.cast(u32, clusters_u64) orelse return 1;
    const slots = dev.sm_count / c_ctas;
    if (slots == 0) return 1;
    var best_s: u32 = 1;
    var best_eff: f64 = fillRatio(clusters, slots);
    if (best_eff >= wave_split_target_efficiency) return 1;
    var s: u32 = 2;
    while (facts.qhead_per_kvhead % s == 0) : (s *= 2) {
        const scaled = std.math.cast(u32, @as(u64, clusters) * s) orelse break;
        const eff = fillRatio(scaled, slots);
        if (eff >= wave_split_target_efficiency) {
            std.debug.assert(s >= 1);
            std.debug.assert(s <= facts.qhead_per_kvhead);
            std.debug.assert(facts.qhead_per_kvhead % s == 0);
            return s;
        }
        if (eff > best_eff) {
            best_eff = eff;
            best_s = s;
        }
    }
    std.debug.assert(best_s >= 1);
    std.debug.assert(best_s <= facts.qhead_per_kvhead);
    std.debug.assert(facts.qhead_per_kvhead % best_s == 0);
    return best_s;
}

fn sm80HeadSplitMinSeq(head_dim: u32, causal: bool) ?u32 {
    return switch (head_dim) {
        64 => 2048,
        72 => 1024,
        96 => if (causal) 2048 else 4096,
        128 => 2048,
        256 => if (causal) 2048 else 1024,
        else => null,
    };
}

pub fn sm80HeadSplitPays(facts: ShapeFacts, window: Window) bool {
    if (facts.varlen or window.left >= 0 or window.right > 0) return false;
    const min_seq = sm80HeadSplitMinSeq(facts.head_dim, window.right == 0) orelse return false;
    return facts.qhead_per_kvhead >= 4 and
        facts.qhead_per_kvhead % 4 == 0 and
        facts.row_axis_len_q == facts.row_axis_len_k and
        facts.row_axis_len_k >= min_seq;
}

/// Exact LPT min-heap schedule efficiency simulation using a fixed stack buffer (no heap allocation).
pub fn scheduleEfficiency(
    sm_count: u32,
    batch_size: u32,
    num_head_kv: u32,
    seqlen_q: u32,
    seqlen_k: u32,
    block_m: u32,
    block_n: u32,
    qhead_per_kvhead: u32,
) f64 {
    if (sm_count == 0 or batch_size == 0 or num_head_kv == 0 or block_m == 0 or block_n == 0) {
        return 1.0;
    }
    const num_m_blocks = ceilDiv(seqlen_q, block_m);
    const num_n_blocks = ceilDiv(seqlen_k, block_n);
    const slots: usize = @min(sm_count, 256);

    var finish: [256]u64 = @splat(0);
    var total_work: u64 = 0;
    var max_finish: u64 = 0;

    // Ascending `b` yields descending work items -> exact LPT ordering.
    const per_b_items = @as(usize, batch_size) * num_head_kv;
    for (0..num_n_blocks) |b| {
        const b_u32: u32 = @intCast(b);
        const sub: u32 = @intCast((@as(u64, b_u32) * block_n) / block_m);
        if (sub >= num_m_blocks) break;
        const work: u64 = @as(u64, qhead_per_kvhead) * (num_m_blocks - sub);
        for (0..per_b_items) |_| {
            var min_idx: usize = 0;
            var min_val: u64 = finish[0];
            for (1..slots) |i| {
                if (finish[i] < min_val) {
                    min_val = finish[i];
                    min_idx = i;
                }
            }
            const next_val = min_val + work;
            finish[min_idx] = next_val;
            total_work += work;
            if (next_val > max_finish) max_finish = next_val;
        }
    }
    if (max_finish == 0) return 1.0;
    const eff = @as(f64, @floatFromInt(total_work)) / @as(f64, @floatFromInt(slots)) / @as(f64, @floatFromInt(max_finish));
    std.debug.assert(eff > 0.0);
    std.debug.assert(eff <= 1.0 + 1e-12);
    return eff;
}

pub fn headSplitPays(dev: DeviceInfo, info: AttnLaunch, facts: ShapeFacts, window: Window) bool {
    if (info.cluster_ctas != 0) return twoCtaHeadSplits(dev, info, facts, window) > 1;
    if (info.arch == 80 and sm80HeadSplitPays(facts, window)) return true;
    if (facts.varlen) return false;
    if (!(window.left < 0 and window.right == 0)) return false;
    if (facts.qhead_per_kvhead < head_split_min_group or facts.qhead_per_kvhead % head_splits_default != 0) {
        return false;
    }
    if (facts.row_axis_len_q != facts.row_axis_len_k) return false;
    const batch = facts.batch_size orelse return false;
    return scheduleEfficiency(
        dev.sm_count,
        batch,
        facts.num_head_kv,
        facts.row_axis_len_q,
        facts.row_axis_len_k,
        info.block_m,
        info.block_n,
        facts.qhead_per_kvhead,
    ) < head_split_efficiency;
}

pub fn qheadSplits(
    dev: DeviceInfo,
    info: AttnLaunch,
    qhead_per_kvhead: u32,
    window: Window,
    ctas: u32,
) u32 {
    if (info.min_qhead_per_split == 0 or info.max_qhead_splits <= 1 or qhead_per_kvhead == 0) {
        return 1;
    }
    var s: u32 = 1;
    while (window.left < 0 and
        2 * s <= info.max_qhead_splits and
        qhead_per_kvhead % (2 * s) == 0 and
        qhead_per_kvhead / (2 * s) >= info.min_qhead_per_split and
        (info.qhead_split_bounded_only == 0 or window.right >= 0))
    {
        s *= 2;
    }
    if (s == 1 and info.qhead_split_by_waves != 0 and dev.sm_count > 0) {
        const eff1 = fillRatio(ctas, dev.sm_count);
        if (eff1 < wave_split_trigger_efficiency) {
            var best_c: u32 = 1;
            var best_eff: f64 = eff1;
            var c: u32 = 1;
            while (c <= info.max_qhead_splits) : (c *= 2) {
                if (qhead_per_kvhead % c != 0) continue;
                if (c > 1 and qhead_per_kvhead / c < info.min_qhead_per_split) continue;
                const eff_c = fillRatio(ctas * c, dev.sm_count);
                if (eff_c >= wave_split_target_efficiency) return c;
                if (eff_c > best_eff) {
                    best_eff = eff_c;
                    best_c = c;
                }
            }
            return best_c;
        }
    }
    return s;
}

pub fn sectionHeads(
    dev: DeviceInfo,
    num_head: u32,
    num_head_kv: u32,
    head_dim: u32,
    total_k: u32,
) u32 {
    if (num_head_kv == 0) return num_head;
    const kv_head_bytes: u64 = @as(u64, 2) * total_k * head_dim * 2;
    const budget: u64 = @as(u64, dev.l2_cache_bytes) / 2;
    const fitting: u64 = @max(@as(u64, 1), budget / @max(@as(u64, 1), kv_head_bytes));
    var kv_heads: u32 = 1;
    var d: u32 = 1;
    while (d <= num_head_kv) : (d += 1) {
        if (num_head_kv % d == 0 and d <= fitting) kv_heads = d;
    }
    return kv_heads * (num_head / num_head_kv);
}

pub fn conservativeBlocksPerSm(dev: DeviceInfo, info: AttnLaunch) u32 {
    const smem = @max(@as(u32, 1), info.shared_bytes);
    return @max(@as(u32, 1), dev.max_shared_mem_per_sm / smem);
}

pub fn selectAttnFwd(
    dev: DeviceInfo,
    facts: ShapeFacts,
    window: Window,
    blocks_per_sm_override: ?u32,
    max_workspace_bytes: u64,
) !u16 {
    const arch = stdArch(dev) orelse return error.UnsupportedArch;
    const source = fwdSourceForArch(arch) orelse return error.UnsupportedArch;
    var fallback: ?u16 = null;
    for (dt.attn_modules, 0..) |m, i| {
        if (m.source != source or m.head_dim != facts.head_dim) continue;
        if (m.variant_name.len == 0) fallback = @intCast(i);
        if (!serves(m.launch, facts)) continue;
        if (!accepts(dev, m.launch, facts, window)) continue;
        const bps = if (m.launch.split_kv != 0)
            blocks_per_sm_override orelse conservativeBlocksPerSm(dev, m.launch)
        else
            1;
        const ws = try computeFwdWorkspace(dev, m.launch, facts, window, bps, max_workspace_bytes);
        if (m.launch.split_kv != 0 and !ws.has_split_kv) continue;
        if (ws.total_bytes > max_workspace_bytes) continue;
        return @intCast(i);
    }
    const fb = fallback orelse return error.UnsupportedHeadDim;
    const fb_ws = try computeFwdWorkspace(dev, dt.attn_modules[fb].launch, facts, window, 1, max_workspace_bytes);
    if (fb_ws.total_bytes > max_workspace_bytes) {
        return if (max_workspace_bytes == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
    }
    return fb;
}

pub fn selectAttnBwd(
    dev: DeviceInfo,
    facts: ShapeFacts,
    window: Window,
    max_workspace_bytes: u64,
) !u16 {
    const arch = stdArch(dev) orelse return error.UnsupportedArch;
    const source = bwdSourceForArch(arch) orelse return error.UnsupportedArch;

    // 2-CTA override: check unrestricted "" first (e.g. flash_bwd_sm100_hd128).
    const regular_idx = dt.findAttnModule(source, facts.head_dim, "") orelse
        return error.UnsupportedHeadDim;
    const regular_info = dt.attn_modules[regular_idx].launch;
    if (regular_info.head_split != 0 and regular_info.cluster_ctas != 0 and
        headSplitPays(dev, regular_info, facts, window))
    {
        const regular_ws = try computeBwdWorkspace(dev, regular_info, facts, window, max_workspace_bytes);
        if (regular_ws.total_bytes <= max_workspace_bytes) return regular_idx;
    }

    for (dt.attn_modules, 0..) |m, i| {
        if (m.source != source or m.head_dim != facts.head_dim) continue;
        if (!serves(m.launch, facts)) continue;
        if (!accepts(dev, m.launch, facts, Window.unbounded)) continue;
        if (m.launch.head_split != 0 and !headSplitPays(dev, m.launch, facts, window)) continue;
        const ws = try computeBwdWorkspace(dev, m.launch, facts, window, max_workspace_bytes);
        if (ws.total_bytes > max_workspace_bytes) continue;
        if (max_workspace_bytes < std.math.maxInt(u64) and
            m.launch.head_split != 0 and m.launch.cluster_ctas <= 1 and !ws.use_dkv_accum)
        {
            continue;
        }
        return @intCast(i);
    }
    const regular_ws = try computeBwdWorkspace(dev, regular_info, facts, window, max_workspace_bytes);
    if (regular_ws.total_bytes > max_workspace_bytes) {
        return if (max_workspace_bytes == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
    }
    return regular_idx;
}

pub const InterSeqFwdChoice = struct {
    mod_idx: u16,
    table_mod_idx: u16,
    persistent: bool,
    packing: u32,
};

pub fn selectInterSeqFwd(
    dev: DeviceInfo,
    head_dim: u32,
    qhead_per_kvhead: u32,
) !InterSeqFwdChoice {
    const ps = persistentSources(dev);
    const wants_pack = qhead_per_kvhead > 1;

    for (ps.slice()) |src| {
        const unpacked_idx = dt.findAttnModule(src, head_dim, "") orelse continue;
        if (wants_pack) {
            if (dt.findAttnModule(src, head_dim, "_gqa")) |packed_idx| {
                const info = dt.attn_modules[packed_idx].launch;
                const rows = if (info.q_box_rows != 0) info.q_box_rows else info.block_m;
                if (info.box_columns == 0 or (rows % qhead_per_kvhead == 0)) {
                    return .{
                        .mod_idx = packed_idx,
                        .table_mod_idx = unpacked_idx,
                        .persistent = true,
                        .packing = qhead_per_kvhead,
                    };
                }
            }
        }
        return .{
            .mod_idx = unpacked_idx,
            .table_mod_idx = unpacked_idx,
            .persistent = true,
            .packing = 1,
        };
    }

    // Fallback to single-tile inter-sequence (SM80/SM120 hd256).
    const is_arch = interSeqArch(dev) orelse return error.UnsupportedArch;
    const fwd_src = fwdSourceForArch(is_arch) orelse return error.UnsupportedArch;
    if (wants_pack) {
        if (dt.findAttnModule(fwd_src, head_dim, "_varlen_gqa_inter_sequence")) |idx| {
            return .{
                .mod_idx = idx,
                .table_mod_idx = idx,
                .persistent = false,
                .packing = qhead_per_kvhead,
            };
        }
    }
    if (dt.findAttnModule(fwd_src, head_dim, "_varlen_inter_sequence")) |idx| {
        return .{
            .mod_idx = idx,
            .table_mod_idx = idx,
            .persistent = false,
            .packing = 1,
        };
    }
    return error.UnsupportedHeadDim;
}

pub fn selectInterSeqBwd(dev: DeviceInfo, head_dim: u32) !u16 {
    const is_arch = interSeqArch(dev) orelse return error.UnsupportedArch;
    const bwd_src = bwdSourceForArch(is_arch) orelse return error.UnsupportedArch;
    return dt.findAttnModule(bwd_src, head_dim, "_varlen_inter_sequence") orelse
        error.UnsupportedHeadDim;
}

pub fn selectInterSeqMetaModule(dev: DeviceInfo) !u16 {
    const ps = persistentSources(dev);
    for (ps.slice()) |src| {
        if (dt.findAttnModule(src, 64, "")) |idx| return idx;
    }
    const is_arch = interSeqArch(dev) orelse return error.UnsupportedArch;
    const fwd_src = fwdSourceForArch(is_arch) orelse return error.UnsupportedArch;
    for ([_]u32{ 256, 128, 64 }) |hd| {
        if (dt.findAttnModule(fwd_src, hd, "_varlen_inter_sequence")) |idx| return idx;
    }
    return error.UnsupportedArch;
}

pub const FwdWorkspaceLayout = struct {
    has_semaphore: bool,
    semaphore_off: u64,
    has_sched_meta: bool,
    sched_meta_off: u64,
    sched_meta_entries: u32,
    has_split_kv: bool,
    split_kv_off: u64,
    split_plan: SplitKvPlan,
    total_bytes: u64,
};

pub fn computeFwdWorkspace(
    dev: DeviceInfo,
    info: AttnLaunch,
    facts: ShapeFacts,
    window: Window,
    blocks_per_sm: u32,
    max_workspace_bytes: u64,
) !FwdWorkspaceLayout {
    var cursor: u64 = 0;
    const batch = facts.batch_size orelse 1;
    const cbm = clusterBlockM(info);

    const has_sem = info.scheduling_mode == .dynamic;
    var sem_off: u64 = 0;
    if (has_sem) {
        sem_off = cursor;
        cursor = try checkedAlignUpU64(try checkedAddU64(cursor, 4), workspace_align);
    }

    const has_sched = info.scheduler_metadata != 0 and facts.varlen;
    var sched_off: u64 = 0;
    var sched_entries: u32 = 0;
    if (has_sched) {
        sched_entries = schedulerMetadataEntries(facts.row_axis_len_q, batch, cbm);
        sched_off = cursor;
        cursor = try checkedAlignUpU64(try checkedAddU64(cursor, try checkedMulU64(sched_entries, 8)), workspace_align);
    }

    const split_budget: u64 = if (max_workspace_bytes > cursor) max_workspace_bytes - cursor else 0;
    const plan = if (info.split_kv != 0)
        splitKvPlan(dev, info, facts, window, blocks_per_sm, split_budget)
    else
        SplitKvPlan{};
    const has_split = info.split_kv != 0 and plan.splits > 1;
    var split_off: u64 = 0;
    if (has_split) {
        const split_bytes = try checkedMulU64(plan.words, 4);
        std.debug.assert(split_bytes <= split_budget);
        split_off = cursor;
        cursor = try checkedAlignUpU64(try checkedAddU64(cursor, split_bytes), workspace_align);
    }
    std.debug.assert(cursor % workspace_align == 0);

    return .{
        .has_semaphore = has_sem,
        .semaphore_off = sem_off,
        .has_sched_meta = has_sched,
        .sched_meta_off = sched_off,
        .sched_meta_entries = sched_entries,
        .has_split_kv = has_split,
        .split_kv_off = split_off,
        .split_plan = plan,
        .total_bytes = cursor,
    };
}

pub const BwdWorkspaceLayout = struct {
    lse_log2_off: u64,
    dpsum_off: u64,
    pivot_sum_off: u64,
    pivot_key_off: u64,
    dq_accum_off: u64,
    dkv_or_dk_fix_off: u64,
    dk_states_off: u64,
    sched_meta_off: u64,
    total_bytes: u64,
    lse_elements: u64,
    pivot_stride: u64,
    accum_rows_q: u64,
    accum_rows_k: u64,
    dk_half_elems: u64,
    dk_state_chunks: u64,
    head_splits: u32,
    use_dkv_accum: bool,
    use_dk_fix: bool,
    has_sched_meta: bool,
    sched_meta_entries: u32,
};

pub fn computeBwdWorkspace(
    dev: DeviceInfo,
    info: AttnLaunch,
    facts: ShapeFacts,
    window: Window,
    max_workspace_bytes: u64,
) !BwdWorkspaceLayout {
    const batch = facts.batch_size orelse 1;
    const rows_q_total: u64 = if (facts.varlen) facts.row_axis_len_q else @as(u64, batch) * facts.row_axis_len_q;
    const rows_k_total: u64 = if (facts.varlen) facts.row_axis_len_k else @as(u64, batch) * facts.row_axis_len_k;

    const lse_pad: u64 = @max(info.block_m, info.dq_block_m);
    const accum_pad: u64 = try checkedAddU64(
        @max(@as(u32, 128), info.block_m),
        if (facts.varlen and info.arch == 80) @as(u64, sm80_sequence_row_alignment) * batch else 0,
    );

    const lse_elems: u64 = try checkedAddU64(try checkedMulU64(facts.num_head_q, rows_q_total), lse_pad);
    const pivot_stride: u64 = try checkedAlignUpU64(lse_elems, 4);
    const accum_rows_q: u64 = try checkedAddU64(rows_q_total, accum_pad);
    const accum_rows_k: u64 = try checkedAddU64(rows_k_total, accum_pad);
    const dq_accum_elems: u64 = try checkedMulU64(try checkedMulU64(facts.num_head_q, accum_rows_q), facts.head_dim);

    var head_splits: u32 = if (info.head_split != 0 and headSplitPays(dev, info, facts, window)) blk: {
        if (info.cluster_ctas > 1) break :blk twoCtaHeadSplits(dev, info, facts, window);
        break :blk head_splits_default;
    } else 1;

    const kv_rows: u64 = try checkedMulU64(facts.num_head_kv, accum_rows_k);
    const dk_half_elems: u64 = try checkedMulU64(kv_rows, facts.head_dim);
    const state_chunks: u64 = try dkStateChunks(kv_rows, facts.head_dim);

    const lse_bytes: u64 = try checkedMulU64(lse_elems, 4);
    const pivot_bytes: u64 = try checkedMulU64(pivot_stride, 4);
    const dq_bytes: u64 = try checkedMulU64(dq_accum_elems, 4);
    const dk_half_bytes: u64 = try checkedMulU64(dk_half_elems, 4);
    const dk_accum_bytes: u64 = try checkedMulU64(dk_half_bytes, 2);
    const state_bytes: u64 = try checkedMulU64(state_chunks, 16);

    var cursor: u64 = 0;
    const lse_log2_off = cursor;
    cursor = try checkedAlignUpU64(try checkedAddU64(cursor, lse_bytes), workspace_align);

    const dpsum_off = cursor;
    cursor = try checkedAlignUpU64(try checkedAddU64(cursor, lse_bytes), workspace_align);

    const pivot_sum_off = cursor;
    const pivot_key_off = try checkedAddU64(pivot_sum_off, pivot_bytes);
    cursor = try checkedAlignUpU64(try checkedAddU64(pivot_key_off, pivot_bytes), workspace_align);

    const dq_accum_off = cursor;
    cursor = try checkedAlignUpU64(try checkedAddU64(cursor, dq_bytes), workspace_align);

    const has_sched = info.scheduler_metadata != 0 and facts.varlen;
    const sched_entries: u32 = if (has_sched)
        schedulerMetadataEntries(facts.row_axis_len_k, batch, @max(info.cluster_ctas, 1) * info.block_n)
    else
        0;
    const sched_bytes: u64 = if (has_sched) try checkedAlignUpU64(try checkedMulU64(sched_entries, 8), workspace_align) else 0;

    if (info.dq_block_m == 0 and head_splits > 1 and (info.head_split == 0 or info.cluster_ctas > 1)) {
        const dkv_accum_total = try checkedAddU64(try checkedAlignUpU64(try checkedAddU64(cursor, dk_accum_bytes), workspace_align), sched_bytes);
        if (dkv_accum_total > max_workspace_bytes) {
            head_splits = 1;
        }
    }
    const use_dkv_accum = info.dq_block_m == 0 and head_splits > 1;
    const use_dk_fix = info.dq_block_m == 0 and !use_dkv_accum;

    var dkv_or_dk_fix_off: u64 = 0;
    var dk_states_off: u64 = 0;
    if (use_dkv_accum) {
        _ = std.math.cast(u32, dk_half_elems / 2) orelse return error.ShapeOverflow;
        dkv_or_dk_fix_off = cursor;
        cursor = try checkedAlignUpU64(try checkedAddU64(cursor, dk_accum_bytes), workspace_align);
    } else if (use_dk_fix) {
        _ = std.math.cast(u32, accum_rows_k) orelse return error.ShapeOverflow;
        _ = std.math.cast(u32, kv_rows) orelse return error.ShapeOverflow;
        _ = std.math.cast(u32, state_chunks) orelse return error.ShapeOverflow;
        dkv_or_dk_fix_off = cursor;
        dk_states_off = try checkedAddU64(dkv_or_dk_fix_off, dk_half_bytes);
        cursor = try checkedAlignUpU64(try checkedAddU64(dk_states_off, state_bytes), workspace_align);
    }

    var sched_off: u64 = 0;
    if (has_sched) {
        sched_off = cursor;
        cursor = try checkedAlignUpU64(try checkedAddU64(cursor, try checkedMulU64(sched_entries, 8)), workspace_align);
    }

    return .{
        .lse_log2_off = lse_log2_off,
        .dpsum_off = dpsum_off,
        .pivot_sum_off = pivot_sum_off,
        .pivot_key_off = pivot_key_off,
        .dq_accum_off = dq_accum_off,
        .dkv_or_dk_fix_off = dkv_or_dk_fix_off,
        .dk_states_off = dk_states_off,
        .sched_meta_off = sched_off,
        .total_bytes = cursor,
        .lse_elements = lse_elems,
        .pivot_stride = pivot_stride,
        .accum_rows_q = accum_rows_q,
        .accum_rows_k = accum_rows_k,
        .dk_half_elems = dk_half_elems,
        .dk_state_chunks = state_chunks,
        .head_splits = head_splits,
        .use_dkv_accum = use_dkv_accum,
        .use_dk_fix = use_dk_fix,
        .has_sched_meta = has_sched,
        .sched_meta_entries = sched_entries,
    };
}

pub const InterSeqFwdWorkspaceLayout = struct {
    block_table_m64_off: u64,
    block_table_m128_off: u64,
    block_table_m192_off: u64,
    block_table_m256_off: u64,
    order_off: u64,
    sequence_records_off: u64,
    o_accum_off: u64,
    split_counters_off: u64,
    block_table_bytes: u64,
    capacity: u32,
    o_accum_splits: u32,
    total_bytes: u64,
};

pub fn computeInterSeqFwdWorkspace(
    dev: DeviceInfo,
    info: AttnLaunch,
    persistent: bool,
    packing: u32,
    num_seq: u32,
    total_q: u32,
    head_dim: u32,
    resident_ctas: u32,
    max_workspace_bytes: u64,
) !InterSeqFwdWorkspaceLayout {
    const packed_q: u32 = std.math.mul(u32, total_q, packing) catch return error.ShapeOverflow;
    const capacity = schedulerMetadataEntries(packed_q, num_seq, 64);
    const bt_bytes: u64 = try checkedAddU64(16, try checkedMulU64(32, capacity));
    const bt0: u64 = 0;
    const bt1: u64 = bt_bytes;
    const bt2: u64 = try checkedMulU64(2, bt_bytes);
    const bt3: u64 = try checkedMulU64(3, bt_bytes);
    const order_off: u64 = try checkedMulU64(4, bt_bytes);
    const records_off: u64 = try checkedAlignUpU64(try checkedAddU64(order_off, try checkedMulU64(4, num_seq)), 64);
    const records_end: u64 = try checkedAddU64(records_off, try checkedMulU64(64, num_seq));

    const use_splits = persistent and resident_ctas <= dev.sm_count and info.arch != 100 and resident_ctas > 0;
    if (use_splits) {
        const o_accum_off = try checkedAlignUpU64(records_end, workspace_align);
        const splits: u32 = std.math.mul(u32, inter_seq_splits_per_cta, resident_ctas) catch return error.ShapeOverflow;
        const split_bytes: u64 = try checkedMulU64(try checkedMulU64(@min(head_dim, 256) / 8 + 1, info.threads), 16);
        const split_counters_off = try checkedAddU64(o_accum_off, try checkedMulU64(splits, split_bytes));
        const total = try checkedAddU64(split_counters_off, try checkedMulU64(4, splits));
        if (total <= max_workspace_bytes) {
            return .{
                .block_table_m64_off = bt0,
                .block_table_m128_off = bt1,
                .block_table_m192_off = bt2,
                .block_table_m256_off = bt3,
                .order_off = order_off,
                .sequence_records_off = records_off,
                .o_accum_off = o_accum_off,
                .split_counters_off = split_counters_off,
                .block_table_bytes = bt_bytes,
                .capacity = capacity,
                .o_accum_splits = splits,
                .total_bytes = total,
            };
        }
    }
    return .{
        .block_table_m64_off = bt0,
        .block_table_m128_off = bt1,
        .block_table_m192_off = bt2,
        .block_table_m256_off = bt3,
        .order_off = order_off,
        .sequence_records_off = records_off,
        .o_accum_off = records_end,
        .split_counters_off = records_end,
        .block_table_bytes = bt_bytes,
        .capacity = capacity,
        .o_accum_splits = 0,
        .total_bytes = records_end,
    };
}

pub const InterSeqBwdWorkspaceLayout = struct {
    lse_log2_off: u64,
    dpsum_off: u64,
    pivot_sum_off: u64,
    pivot_key_off: u64,
    dq_accum_off: u64,
    dk_accum_off: u64,
    dk_states_off: u64,
    sched_meta_off: u64,
    total_bytes: u64,
    lse_elements: u64,
    pivot_stride: u64,
    accum_rows_q: u64,
    accum_rows_k: u64,
    dk_half_elems: u64,
    dk_state_chunks: u64,
    has_sched_meta: bool,
    sched_meta_entries: u32,
};

pub fn computeInterSeqBwdWorkspace(
    info: AttnLaunch,
    num_seq: u32,
    total_q: u32,
    total_k: u32,
    num_head_q: u32,
    num_head_kv: u32,
    head_dim: u32,
) !InterSeqBwdWorkspaceLayout {
    const padding: u64 = try checkedAddU64(@max(@as(u32, 128), info.block_m), try checkedMulU64(sm80_sequence_row_alignment, num_seq));
    const lse_elems: u64 = try checkedAddU64(try checkedMulU64(num_head_q, total_q), info.block_m);
    const pivot_stride: u64 = try checkedAlignUpU64(lse_elems, 4);
    const accum_rows_q: u64 = try checkedAddU64(total_q, padding);
    const accum_rows_k: u64 = try checkedAddU64(total_k, padding);
    const dq_accum_elems: u64 = try checkedMulU64(try checkedMulU64(num_head_q, accum_rows_q), head_dim);
    const kv_rows: u64 = try checkedMulU64(num_head_kv, accum_rows_k);
    const dk_half_elems: u64 = try checkedMulU64(kv_rows, head_dim);
    const state_chunks: u64 = try dkStateChunks(kv_rows, head_dim);
    _ = std.math.cast(u32, accum_rows_k) orelse return error.ShapeOverflow;
    _ = std.math.cast(u32, kv_rows) orelse return error.ShapeOverflow;
    _ = std.math.cast(u32, state_chunks) orelse return error.ShapeOverflow;

    const lse_bytes: u64 = try checkedMulU64(lse_elems, 4);
    const pivot_bytes: u64 = try checkedMulU64(pivot_stride, 4);
    const dq_bytes: u64 = try checkedMulU64(dq_accum_elems, 4);
    const dk_half_bytes: u64 = try checkedMulU64(dk_half_elems, 4);
    const state_bytes: u64 = try checkedMulU64(state_chunks, 16);

    var cursor: u64 = 0;
    const lse_log2_off = cursor;
    cursor = try checkedAlignUpU64(try checkedAddU64(cursor, lse_bytes), workspace_align);

    const dpsum_off = cursor;
    cursor = try checkedAlignUpU64(try checkedAddU64(cursor, lse_bytes), workspace_align);

    const pivot_sum_off = cursor;
    const pivot_key_off = try checkedAddU64(pivot_sum_off, pivot_bytes);
    cursor = try checkedAlignUpU64(try checkedAddU64(pivot_key_off, pivot_bytes), workspace_align);

    const dq_accum_off = cursor;
    cursor = try checkedAlignUpU64(try checkedAddU64(cursor, dq_bytes), workspace_align);

    const dk_accum_off = cursor;
    const dk_states_off = try checkedAddU64(dk_accum_off, dk_half_bytes);
    cursor = try checkedAlignUpU64(try checkedAddU64(dk_states_off, state_bytes), workspace_align);

    const has_sched = info.scheduler_metadata != 0;
    var sched_off: u64 = 0;
    var sched_entries: u32 = 0;
    if (has_sched) {
        sched_entries = schedulerMetadataEntries(total_k, num_seq, info.block_n);
        sched_off = cursor;
        cursor = try checkedAlignUpU64(try checkedAddU64(cursor, try checkedMulU64(sched_entries, 8)), workspace_align);
    }

    return .{
        .lse_log2_off = lse_log2_off,
        .dpsum_off = dpsum_off,
        .pivot_sum_off = pivot_sum_off,
        .pivot_key_off = pivot_key_off,
        .dq_accum_off = dq_accum_off,
        .dk_accum_off = dk_accum_off,
        .dk_states_off = dk_states_off,
        .sched_meta_off = sched_off,
        .total_bytes = cursor,
        .lse_elements = lse_elems,
        .pivot_stride = pivot_stride,
        .accum_rows_q = accum_rows_q,
        .accum_rows_k = accum_rows_k,
        .dk_half_elems = dk_half_elems,
        .dk_state_chunks = state_chunks,
        .has_sched_meta = has_sched,
        .sched_meta_entries = sched_entries,
    };
}

test "persistentSources and selectInterSeqFwd prefer native hd64/128 and fall back to sm80 for hd512 on SM90/SM100" {
    const dev75 = DeviceInfo.synthetic(75, 68);
    try std.testing.expectEqual(@as(usize, 0), persistentSources(dev75).slice().len);
    try std.testing.expectError(error.UnsupportedArch, selectInterSeqFwd(dev75, 512, 1));

    const dev90 = DeviceInfo.synthetic(90, 132);
    const dev100 = DeviceInfo.synthetic(100, 148);
    try std.testing.expectEqualSlices(Source, &.{ .flash_fwd_persistent_sm90, .flash_fwd_persistent_sm80 }, persistentSources(dev90).slice());
    try std.testing.expectEqualSlices(Source, &.{ .flash_fwd_persistent_sm100, .flash_fwd_persistent_sm80 }, persistentSources(dev100).slice());

    const arch_cases = [_]struct { dev: DeviceInfo, native: Source }{
        .{ .dev = dev90, .native = .flash_fwd_persistent_sm90 },
        .{ .dev = dev100, .native = .flash_fwd_persistent_sm100 },
    };
    for (arch_cases) |ac| {
        for ([_]u32{ 64, 128 }) |hd| {
            for ([_]u32{ 1, 4 }) |qpk| {
                const choice = try selectInterSeqFwd(ac.dev, hd, qpk);
                try std.testing.expect(choice.persistent);
                try std.testing.expectEqual(ac.native, dt.attn_modules[choice.mod_idx].source);
                try std.testing.expectEqual(ac.native, dt.attn_modules[choice.table_mod_idx].source);
            }
        }

        // hd=512 (MHA 1:1 and Gemma-4-style GQA 16:1) must fall back to .flash_fwd_persistent_sm80.
        for ([_]u32{ 1, 16 }) |qpk| {
            const choice = try selectInterSeqFwd(ac.dev, 512, qpk);
            const entry = dt.attn_modules[choice.mod_idx];
            const table_entry = dt.attn_modules[choice.table_mod_idx];
            try std.testing.expect(choice.persistent);
            try std.testing.expectEqual(Source.flash_fwd_persistent_sm80, entry.source);
            try std.testing.expectEqual(Source.flash_fwd_persistent_sm80, table_entry.source);
            try std.testing.expectEqual(@as(u32, 512), entry.head_dim);
            try std.testing.expectEqual(@as(u32, 512), table_entry.head_dim);
            try std.testing.expectEqual(qpk, choice.packing);
            try std.testing.expectEqual(@as(u32, @intFromBool(qpk > 1)), entry.launch.pack_gqa);
            try std.testing.expectEqual(@as(u32, 0), table_entry.launch.pack_gqa);

            const ws = try computeInterSeqFwdWorkspace(
                ac.dev,
                entry.launch,
                choice.persistent,
                choice.packing,
                4,
                256,
                512,
                ac.dev.sm_count,
                std.math.maxInt(u64),
            );
            try std.testing.expect(ws.total_bytes > 0);
            try std.testing.expect(ws.o_accum_splits > 0);
        }
    }
}

test "negative window bounds below -1 behave identically to -1 across mask classification and forward selection" {
    const negs = [_]i32{ -1, -2, -17, std.math.minInt(i32) };
    for (negs) |neg| {
        try std.testing.expectEqual(maskBit(Window.unbounded), maskBit(.{ .left = neg, .right = neg }));
        try std.testing.expectEqual(maskBit(.{ .left = -1, .right = 0 }), maskBit(.{ .left = neg, .right = 0 }));
        try std.testing.expectEqual(maskBit(.{ .left = -1, .right = 16 }), maskBit(.{ .left = neg, .right = 16 }));
        try std.testing.expectEqual(maskBit(.{ .left = 16, .right = -1 }), maskBit(.{ .left = 16, .right = neg }));
    }

    const facts = ShapeFacts.init(false, 2, 512, 512, 16, 4, 128, 512, 512);
    for ([_]u32{ 80, 90, 100, 120 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 132);
        const ref_dense = try selectAttnFwd(dev, facts, Window.unbounded, null, std.math.maxInt(u64));
        const ref_causal = try selectAttnFwd(dev, facts, .{ .left = -1, .right = 0 }, null, std.math.maxInt(u64));
        for (negs) |neg| {
            try std.testing.expectEqual(ref_dense, try selectAttnFwd(dev, facts, .{ .left = neg, .right = neg }, null, std.math.maxInt(u64)));
            try std.testing.expectEqual(ref_causal, try selectAttnFwd(dev, facts, .{ .left = neg, .right = 0 }, null, std.math.maxInt(u64)));
        }
    }
}
