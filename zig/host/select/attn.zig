//! Pure CPU FlashAttention kernel selection, launch planning, and workspace sizing.
//! Zero CUDA driver dependencies; all sizing uses exact 256-byte aligned flat buffers.

const std = @import("std");
const types = @import("types.zig");

pub const DeviceInfo = types.DeviceInfo;
pub const Source = types.Source;
pub const AttnLaunch = types.AttnLaunch;
pub const ceilDiv = types.ceilDiv;
pub const alignUp = types.alignUp;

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

fn fillRatio(rows: u32, tile: u32) f64 {
    if (rows == 0 or tile == 0) return 1.0;
    const tiles = ceilDiv(rows, tile);
    return @as(f64, @floatFromInt(rows)) / @as(f64, @floatFromInt(tiles * tile));
}

pub fn clusterBlockM(info: AttnLaunch) u32 {
    return @max(info.cluster_ctas, 1) * info.block_m;
}

pub fn varlenBlocks(rows: u32, batch: u32, blk: u32) u32 {
    if (rows == 0 or blk == 0) return 0;
    const num: u64 = @as(u64, rows) + @as(u64, batch) * (blk - 1);
    return @intCast(num / blk);
}

pub fn schedulerMetadataEntries(rows: u32, batch: u32, blk: u32) u32 {
    if (rows == 0) return 0;
    if (batch == 0) return rows;
    return @min(varlenBlocks(rows, batch, blk), rows);
}

pub fn dkStateChunks(rows_total: u64, head_dim: u32) u64 {
    return ceilDiv(rows_total * (head_dim / 8), 4);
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
    items: [2]Source = undefined,
    len: usize = 0,

    pub fn slice(self: *const PersistentSourceList) []const Source {
        return self.items[0..self.len];
    }
};

pub fn persistentSources(dev: DeviceInfo) PersistentSourceList {
    var list: PersistentSourceList = .{};
    const std_a = stdArch(dev) orelse return list;
    const is_a = interSeqArch(dev) orelse return list;

    if (std_a != 90 or dev.isSm90a()) {
        if (persistentSourceForArch(std_a)) |s| {
            list.items[list.len] = s;
            list.len += 1;
        }
    }
    if (is_a != 90 or dev.isSm90a()) {
        if (persistentSourceForArch(is_a)) |s| {
            if (list.len == 0 or list.items[0] != s) {
                list.items[list.len] = s;
                list.len += 1;
            }
        }
    }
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
    const cbm = clusterBlockM(info);
    const unpacked: u64 = @as(u64, batch) * facts.num_head_kv * facts.qhead_per_kvhead * ceilDiv(rows, cbm);
    const packed_tiles: u64 = @as(u64, batch) * facts.num_head_kv * ceilDiv(rows * facts.qhead_per_kvhead, cbm);
    return ceilDiv(packed_tiles, dev.sm_count) < ceilDiv(unpacked, dev.sm_count);
}

pub fn packPays(dev: DeviceInfo, info: AttnLaunch, facts: ShapeFacts, arch: u32) bool {
    if (!packDivides(info, facts)) return false;
    const rows = @min(facts.mean_seqlen_q, facts.hint_q orelse facts.mean_seqlen_q);
    if (packByWaves(arch) and fewerWaves(dev, info, facts, rows)) return true;
    const cbm = clusterBlockM(info);
    if (rows > packMaxTiles(arch) * cbm) return false;
    return fillRatio(rows, cbm) < pack_efficiency * fillRatio(rows * facts.qhead_per_kvhead, cbm);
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
    const rows = seqlen_q * packing;
    const tiles = batch * (facts.num_head_q / packing) * ceilDiv(rows, info.block_m);
    const keys: u32 = if (window.left < 0)
        seqlen_k
    else
        @min(seqlen_k, @as(u32, @intCast(window.left)) + seqlen_q + @as(u32, @intCast(@max(window.right, 0))));

    const resident = dev.sm_count * @max(blocks_per_sm, 1);
    var splits: u32 = 1;
    if (tiles > 0 and keys >= split_kv_keys_per_query * seqlen_q) {
        const cap_res = resident / tiles;
        const cap_keys = keys / info.block_n / split_kv_min_blocks;
        splits = @max(1, @min(@min(cap_res, cap_keys), split_kv_max_splits));
    }

    const warps = info.threads / 32;
    const warp_rows = @max(1, info.block_m / warps);
    const o_accum_warps = @min(warps, ceilDiv(@min(rows, info.block_m), warp_rows));
    const partial_bytes: u64 = @as(u64, warp_rows / 16) * (facts.head_dim / 8 + 1) * 32 * 16;
    const counter_words = alignUp(tiles, 4);

    if (splits > 1) {
        const usable: u64 = (max_workspace_bytes / workspace_align) * workspace_align;
        const counter_bytes: u64 = @as(u64, counter_words) * 4;
        const per_split_bytes: u64 = @as(u64, tiles) * o_accum_warps * partial_bytes;
        if (usable <= counter_bytes or per_split_bytes == 0) {
            splits = 1;
        } else {
            const fit: u64 = (usable - counter_bytes) / per_split_bytes;
            const capped: u32 = @intCast(@min(fit, split_kv_max_splits));
            splits = if (capped >= 2) @min(splits, capped) else 1;
        }
    }

    const words: u64 = if (splits > 1)
        @as(u64, counter_words) + @as(u64, tiles) * splits * o_accum_warps * (partial_bytes / 4)
    else
        0;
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
    const clusters = batch * facts.num_head_kv * ceilDiv(facts.row_axis_len_k, c_ctas * info.block_n);
    const slots = dev.sm_count / c_ctas;
    if (slots == 0) return 1;
    var best_s: u32 = 1;
    var best_eff: f64 = fillRatio(clusters, slots);
    if (best_eff >= wave_split_target_efficiency) return 1;
    var s: u32 = 2;
    while (facts.qhead_per_kvhead % s == 0) : (s *= 2) {
        const eff = fillRatio(clusters * s, slots);
        if (eff >= wave_split_target_efficiency) return s;
        if (eff > best_eff) {
            best_eff = eff;
            best_s = s;
        }
    }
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
    return @as(f64, @floatFromInt(total_work)) / @as(f64, @floatFromInt(slots)) / @as(f64, @floatFromInt(max_finish));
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
    for (types.attn_modules, 0..) |m, i| {
        if (m.source != source or m.head_dim != facts.head_dim) continue;
        if (m.variant_name.len == 0) fallback = @intCast(i);
        if (!serves(m.launch, facts)) continue;
        if (!accepts(dev, m.launch, facts, window)) continue;
        const bps = if (m.launch.split_kv != 0)
            blocks_per_sm_override orelse conservativeBlocksPerSm(dev, m.launch)
        else
            1;
        const ws = computeFwdWorkspace(dev, m.launch, facts, window, bps, max_workspace_bytes);
        if (m.launch.split_kv != 0 and !ws.has_split_kv) continue;
        if (ws.total_bytes > max_workspace_bytes) continue;
        return @intCast(i);
    }
    const fb = fallback orelse return error.UnsupportedHeadDim;
    const fb_ws = computeFwdWorkspace(dev, types.attn_modules[fb].launch, facts, window, 1, max_workspace_bytes);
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
    const regular_idx = types.findAttnModule(source, facts.head_dim, "") orelse
        return error.UnsupportedHeadDim;
    const regular_info = types.attn_modules[regular_idx].launch;
    if (regular_info.head_split != 0 and regular_info.cluster_ctas != 0 and
        headSplitPays(dev, regular_info, facts, window))
    {
        return regular_idx;
    }

    for (types.attn_modules, 0..) |m, i| {
        if (m.source != source or m.head_dim != facts.head_dim) continue;
        if (!serves(m.launch, facts)) continue;
        if (!accepts(dev, m.launch, facts, Window.unbounded)) continue;
        if (m.launch.head_split != 0 and !headSplitPays(dev, m.launch, facts, window)) continue;
        if (max_workspace_bytes < std.math.maxInt(u64) and (m.launch.scheduler_metadata != 0 or m.launch.head_split != 0)) {
            if (computeBwdWorkspace(dev, m.launch, facts, window, max_workspace_bytes).total_bytes > max_workspace_bytes) continue;
        }
        return @intCast(i);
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
        const unpacked_idx = types.findAttnModule(src, head_dim, "") orelse continue;
        if (wants_pack) {
            if (types.findAttnModule(src, head_dim, "_gqa")) |packed_idx| {
                const info = types.attn_modules[packed_idx].launch;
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
        if (types.findAttnModule(fwd_src, head_dim, "_varlen_gqa_inter_sequence")) |idx| {
            return .{
                .mod_idx = idx,
                .table_mod_idx = idx,
                .persistent = false,
                .packing = qhead_per_kvhead,
            };
        }
    }
    if (types.findAttnModule(fwd_src, head_dim, "_varlen_inter_sequence")) |idx| {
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
    return types.findAttnModule(bwd_src, head_dim, "_varlen_inter_sequence") orelse
        error.UnsupportedHeadDim;
}

pub fn selectInterSeqMetaModule(dev: DeviceInfo) !u16 {
    const ps = persistentSources(dev);
    for (ps.slice()) |src| {
        if (types.findAttnModule(src, 64, "")) |idx| return idx;
    }
    const is_arch = interSeqArch(dev) orelse return error.UnsupportedArch;
    const fwd_src = fwdSourceForArch(is_arch) orelse return error.UnsupportedArch;
    for ([_]u32{ 256, 128, 64 }) |hd| {
        if (types.findAttnModule(fwd_src, hd, "_varlen_inter_sequence")) |idx| return idx;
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
) FwdWorkspaceLayout {
    var cursor: u64 = 0;
    const batch = facts.batch_size orelse 1;
    const cbm = clusterBlockM(info);

    const has_sem = info.scheduling_mode == .dynamic;
    var sem_off: u64 = 0;
    if (has_sem) {
        sem_off = cursor;
        cursor = alignUp(cursor + 4, workspace_align);
    }

    const has_sched = info.scheduler_metadata != 0 and facts.varlen;
    var sched_off: u64 = 0;
    var sched_entries: u32 = 0;
    if (has_sched) {
        sched_entries = schedulerMetadataEntries(facts.row_axis_len_q, batch, cbm);
        sched_off = cursor;
        cursor = alignUp(cursor + @as(u64, sched_entries) * 8, workspace_align);
    }

    const split_budget: u64 = if (max_workspace_bytes > cursor) max_workspace_bytes - cursor else 0;
    const plan = if (info.split_kv != 0)
        splitKvPlan(dev, info, facts, window, blocks_per_sm, split_budget)
    else
        SplitKvPlan{};
    const has_split = info.split_kv != 0 and plan.splits > 1;
    var split_off: u64 = 0;
    if (has_split) {
        split_off = cursor;
        cursor = alignUp(cursor + plan.words * 4, workspace_align);
    }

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
) BwdWorkspaceLayout {
    const batch = facts.batch_size orelse 1;
    const rows_q_total: u64 = if (facts.varlen) facts.row_axis_len_q else @as(u64, batch) * facts.row_axis_len_q;
    const rows_k_total: u64 = if (facts.varlen) facts.row_axis_len_k else @as(u64, batch) * facts.row_axis_len_k;

    const lse_pad: u64 = @max(info.block_m, info.dq_block_m);
    const accum_pad: u64 = @max(@as(u32, 128), info.block_m) +
        (if (facts.varlen and info.arch == 80) @as(u64, sm80_sequence_row_alignment) * batch else 0);

    const lse_elems: u64 = @as(u64, facts.num_head_q) * rows_q_total + lse_pad;
    const pivot_stride: u64 = alignUp(lse_elems, 4);
    const accum_rows_q: u64 = rows_q_total + accum_pad;
    const accum_rows_k: u64 = rows_k_total + accum_pad;
    const dq_accum_elems: u64 = @as(u64, facts.num_head_q) * accum_rows_q * facts.head_dim;

    var head_splits: u32 = if (info.head_split != 0 and headSplitPays(dev, info, facts, window)) blk: {
        if (info.cluster_ctas > 1) break :blk twoCtaHeadSplits(dev, info, facts, window);
        break :blk head_splits_default;
    } else 1;

    const dk_half_elems: u64 = @as(u64, facts.num_head_kv) * accum_rows_k * facts.head_dim;
    const state_chunks: u64 = dkStateChunks(@as(u64, facts.num_head_kv) * accum_rows_k, facts.head_dim);

    var cursor: u64 = 0;
    const lse_log2_off = cursor;
    cursor = alignUp(cursor + lse_elems * 4, workspace_align);

    const dpsum_off = cursor;
    cursor = alignUp(cursor + lse_elems * 4, workspace_align);

    const pivot_sum_off = cursor;
    const pivot_key_off = pivot_sum_off + pivot_stride * 4;
    cursor = alignUp(cursor + 2 * pivot_stride * 4, workspace_align);

    const dq_accum_off = cursor;
    cursor = alignUp(cursor + dq_accum_elems * 4, workspace_align);

    const has_sched = info.scheduler_metadata != 0 and facts.varlen;
    const sched_entries: u32 = if (has_sched)
        schedulerMetadataEntries(facts.row_axis_len_k, batch, @max(info.cluster_ctas, 1) * info.block_n)
    else
        0;
    const sched_bytes: u64 = if (has_sched) alignUp(@as(u64, sched_entries) * 8, workspace_align) else 0;

    if (info.dq_block_m == 0 and head_splits > 1) {
        const dkv_accum_total = alignUp(cursor + 2 * dk_half_elems * 4, workspace_align) + sched_bytes;
        if (dkv_accum_total > max_workspace_bytes) {
            head_splits = 1;
        }
    }
    const use_dkv_accum = info.dq_block_m == 0 and head_splits > 1;
    const use_dk_fix = info.dq_block_m == 0 and !use_dkv_accum;

    var dkv_or_dk_fix_off: u64 = 0;
    var dk_states_off: u64 = 0;
    if (use_dkv_accum) {
        dkv_or_dk_fix_off = cursor;
        cursor = alignUp(cursor + 2 * dk_half_elems * 4, workspace_align);
    } else if (use_dk_fix) {
        dkv_or_dk_fix_off = cursor;
        dk_states_off = dkv_or_dk_fix_off + dk_half_elems * 4;
        cursor = alignUp(cursor + dk_half_elems * 4 + state_chunks * 16, workspace_align);
    }

    var sched_off: u64 = 0;
    if (has_sched) {
        sched_off = cursor;
        cursor = alignUp(cursor + @as(u64, sched_entries) * 8, workspace_align);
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
) InterSeqFwdWorkspaceLayout {
    const capacity = schedulerMetadataEntries(total_q * packing, num_seq, 64);
    const bt_bytes: u64 = 16 + @as(u64, 32) * capacity;
    const bt0: u64 = 0;
    const bt1: u64 = bt_bytes;
    const bt2: u64 = 2 * bt_bytes;
    const bt3: u64 = 3 * bt_bytes;
    const order_off: u64 = 4 * bt_bytes;
    const records_off: u64 = alignUp(order_off + @as(u64, 4) * num_seq, 64);
    const records_end: u64 = records_off + @as(u64, 64) * num_seq;

    const use_splits = persistent and resident_ctas <= dev.sm_count and info.arch != 100 and resident_ctas > 0;
    if (use_splits) {
        const o_accum_off = alignUp(records_end, workspace_align);
        const splits: u32 = inter_seq_splits_per_cta * resident_ctas;
        const split_bytes: u64 = @as(u64, @min(head_dim, 256) / 8 + 1) * info.threads * 16;
        const split_counters_off = o_accum_off + @as(u64, splits) * split_bytes;
        const total = split_counters_off + @as(u64, 4) * splits;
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
) InterSeqBwdWorkspaceLayout {
    const padding: u64 = @max(@as(u32, 128), info.block_m) + @as(u64, sm80_sequence_row_alignment) * num_seq;
    const lse_elems: u64 = @as(u64, num_head_q) * total_q + info.block_m;
    const pivot_stride: u64 = alignUp(lse_elems, 4);
    const accum_rows_q: u64 = total_q + padding;
    const accum_rows_k: u64 = total_k + padding;
    const dq_accum_elems: u64 = @as(u64, num_head_q) * accum_rows_q * head_dim;
    const dk_half_elems: u64 = @as(u64, num_head_kv) * accum_rows_k * head_dim;
    const state_chunks: u64 = dkStateChunks(@as(u64, num_head_kv) * accum_rows_k, head_dim);

    var cursor: u64 = 0;
    const lse_log2_off = cursor;
    cursor = alignUp(cursor + lse_elems * 4, workspace_align);

    const dpsum_off = cursor;
    cursor = alignUp(cursor + lse_elems * 4, workspace_align);

    const pivot_sum_off = cursor;
    const pivot_key_off = pivot_sum_off + pivot_stride * 4;
    cursor = alignUp(cursor + 2 * pivot_stride * 4, workspace_align);

    const dq_accum_off = cursor;
    cursor = alignUp(cursor + dq_accum_elems * 4, workspace_align);

    const dk_accum_off = cursor;
    const dk_states_off = dk_accum_off + dk_half_elems * 4;
    cursor = alignUp(cursor + dk_half_elems * 4 + state_chunks * 16, workspace_align);

    const has_sched = info.scheduler_metadata != 0;
    var sched_off: u64 = 0;
    var sched_entries: u32 = 0;
    if (has_sched) {
        sched_entries = schedulerMetadataEntries(total_k, num_seq, info.block_n);
        sched_off = cursor;
        cursor = alignUp(cursor + @as(u64, sched_entries) * 8, workspace_align);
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

pub fn attnFwdWorkspaceBytes(
    dev: DeviceInfo,
    b: u32,
    sq: u32,
    sk: u32,
    hq: u32,
    hkv: u32,
    d: u32,
    varlen: bool,
    max_sq: u32,
    max_sk: u32,
    wl: i32,
    wr: i32,
) u64 {
    const facts = ShapeFacts.init(varlen, b, sq, sk, hq, hkv, d, max_sq, max_sk);
    const window: Window = .{ .left = wl, .right = wr };
    const mod_idx = selectAttnFwd(dev, facts, window, null, std.math.maxInt(u64)) catch return 0;
    const info = types.attn_modules[mod_idx].launch;
    const bps = conservativeBlocksPerSm(dev, info);
    return computeFwdWorkspace(dev, info, facts, window, bps, std.math.maxInt(u64)).total_bytes;
}

pub fn attnBwdWorkspaceBytes(
    dev: DeviceInfo,
    b: u32,
    sq: u32,
    sk: u32,
    hq: u32,
    hkv: u32,
    d: u32,
    varlen: bool,
    max_sq: u32,
    max_sk: u32,
    wl: i32,
    wr: i32,
) u64 {
    const facts = ShapeFacts.init(varlen, b, sq, sk, hq, hkv, d, max_sq, max_sk);
    const window: Window = .{ .left = wl, .right = wr };
    const mod_idx = selectAttnBwd(dev, facts, window, std.math.maxInt(u64)) catch return 0;
    const info = types.attn_modules[mod_idx].launch;
    return computeBwdWorkspace(dev, info, facts, window, std.math.maxInt(u64)).total_bytes;
}

pub fn interSeqFwdWorkspaceBytes(
    dev: DeviceInfo,
    num_seq: u32,
    total_q: u32,
    total_k: u32,
    hq: u32,
    hkv: u32,
    d: u32,
) u64 {
    _ = total_k;
    const qhead_per_kvhead = if (hkv > 0) hq / hkv else 1;
    const choice = selectInterSeqFwd(dev, d, qhead_per_kvhead) catch return 0;
    const info = types.attn_modules[choice.mod_idx].launch;
    // Use conservative resident_ctas = sm_count (since splits only enabled when resident_ctas <= sm_count).
    return computeInterSeqFwdWorkspace(dev, info, choice.persistent, choice.packing, num_seq, total_q, d, dev.sm_count, std.math.maxInt(u64)).total_bytes;
}

pub fn interSeqBwdWorkspaceBytes(
    dev: DeviceInfo,
    num_seq: u32,
    total_q: u32,
    total_k: u32,
    hq: u32,
    hkv: u32,
    d: u32,
) u64 {
    const mod_idx = selectInterSeqBwd(dev, d) catch return 0;
    const info = types.attn_modules[mod_idx].launch;
    return computeInterSeqBwdWorkspace(info, num_seq, total_q, total_k, hq, hkv, d).total_bytes;
}
