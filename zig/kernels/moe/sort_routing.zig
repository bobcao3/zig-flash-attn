const std = @import("std");
const nv = std.nvptx;
const hw = @import("hw_base");
const cfg = @import("configs").ops.router;
const threads = cfg.tile;
const max_e = cfg.max_experts;
const Out = [*]addrspace(.global) u32;
const In = [*]addrspace(.global) const u32;
const invalid = std.math.maxInt(u32);

inline fn prefix(value: u32, lane: u32) u32 {
    var v = value;
    inline for (.{ 1, 2, 4, 8, 16 }) |delta| {
        const prev = nv.shflSync(.up, u32, v, delta, comptime nv.ShuffleClamp.fromWidth(.up, 32), .all);
        if (lane >= delta) v += prev;
    }
    return v;
}

inline fn fill(order: Out, inverse: Out, begin: u32, end: u32, index: u32, stride: u32) void {
    const Vec = @Vector(4, u32);
    if ((@intFromPtr(order) | @intFromPtr(inverse)) & 15 == 0) {
        const a: [*]addrspace(.global) Vec = @ptrCast(@alignCast(order));
        const b: [*]addrspace(.global) Vec = @ptrCast(@alignCast(inverse));
        var i = begin / 4 + index;
        while (i < end / 4) : (i += stride) {
            a[i] = @splat(invalid);
            b[i] = @splat(invalid);
        }
        if (index < end % 4) {
            order[end - end % 4 + index] = invalid;
            inverse[end - end % 4 + index] = invalid;
        }
    } else {
        var i = begin + index;
        while (i < end) : (i += stride) {
            order[i] = invalid;
            inverse[i] = invalid;
        }
    }
}

inline fn localExpert(raw_bits: u32, start: i32, experts: u32) u32 {
    const raw: i32 = @bitCast(raw_bits);
    if (raw < start) return invalid;
    const diff: u32 = @intCast(raw - start);
    return if (diff < experts) diff else invalid;
}

pub fn Sort(comptime stage: cfg.Stage) type {
    return struct {
        const small = stage == .small_cta;
        const chunks = if (small) 2 else 1;
        var used: u32 addrspace(.shared) = undefined;
        var hist: [max_e]u32 addrspace(.shared) = undefined;
        var warp_counts: [chunks * 2 * max_e]u32 addrspace(.shared) = undefined;
        var padded: [max_e]u32 addrspace(.shared) = undefined;
        var plain: [max_e]u32 addrspace(.shared) = undefined;
        var warp_sums: [2][8]u32 addrspace(.shared) = undefined;

        inline fn scanWarps(comptime component: usize, value: u32, tid: u32) u32 {
            const lane = tid & 31;
            const total = prefix(value, lane);
            if (lane == 31) warp_sums[component][tid >> 5] = total;
            nv.barrierSyncAligned(.work_group, null);
            const w = if (lane < 8) warp_sums[component][lane] else 0;
            const before = prefix(w, lane) - w;
            return total - value + hw.warp.shuffleIdx(before, tid >> 5);
        }

        // Each CTA reconstructs both expert bases from the global totals.
        // This lets the preceding scan run independently for each expert.
        inline fn bases(tid: u32, experts: u32, alignment: u32, counts: Out, offsets: Out, save: bool) void {
            const width = (experts + threads - 1) / threads;
            const first = tid * width;
            var sum: u32 = 0;
            var pad: u32 = 0;
            var values: [4]u32 = @splat(0);
            inline for (0..4) |j| {
                const e = first + j;
                if (j < width and e < experts) {
                    const v = if (comptime small) hist[e] else counts[e];
                    if (comptime small) counts[e] = v;
                    values[j] = v;
                    sum += v;
                    pad += (v + alignment - 1) & (0 -% alignment);
                }
            }
            var a = scanWarps(0, sum, tid);
            var b = scanWarps(1, pad, tid);
            inline for (0..4) |j| {
                const e = first + j;
                if (j < width and e < experts) {
                    plain[e] = a;
                    padded[e] = b;
                    if (save) offsets[e] = b;
                    a += values[j];
                    b += (values[j] + alignment - 1) & (0 -% alignment);
                    if (e + 1 == experts) {
                        if (save) offsets[experts] = b;
                        used = a;
                    }
                }
            }
        }

        pub fn run(args_wire: anytype) void {
            const ids = args_wire.expert_ids;
            const weights = args_wire.combine_weights;
            const bias_rows: ?In = if (@intFromPtr(args_wire.bias_rows) == 0) null else @ptrFromInt(@intFromPtr(args_wire.bias_rows));
            const order = args_wire.padded_order;
            const offsets = args_wire.padded_offsets;
            const gather = args_wire.gather_index;
            const inverse = args_wire.padded_to_src;
            const sorted = args_wire.combine_sorted;
            const counts = args_wire.counts;
            const row_counts: ?Out = if (@intFromPtr(args_wire.row_counts) == 0) null else @ptrFromInt(@intFromPtr(args_wire.row_counts));
            const workspace: ?Out = if (@intFromPtr(args_wire.workspace) == 0) null else @ptrFromInt(@intFromPtr(args_wire.workspace));
            const pairs = args_wire.pairs;
            const experts = args_wire.experts;
            const k = args_wire.k;
            const rows = args_wire.rows;
            const alignment = args_wire.alignment;
            const start = args_wire.start;
            const capacity = args_wire.capacity;
            const tiles = args_wire.tiles;

            const block: u32 = @intCast(@workGroupId(0));
            const tid: u32 = @intCast(@workItemId(0));
            const lane = tid & 31;
            const index = block * threads + tid;
            if (comptime hw.arch.has_pdl) nv.griddepcontrol(.wait);
            if (comptime stage == .scan) {
                const e = index >> 5;
                if (e >= experts) return;
                const bins = workspace.? + @as(u64, e) * tiles;
                var carry: u32 = 0;
                var i: u32 = 0;
                while (i < tiles) : (i += 128) {
                    var values: [4]u32 = @splat(0);
                    inline for (0..4) |j| {
                        const col = i + lane + @as(u32, j * 32);
                        if (col < tiles) values[j] = bins[col];
                    }
                    inline for (0..4) |j| {
                        const col = i + lane + @as(u32, j * 32);
                        if (i + j * 32 < tiles) {
                            const sum = prefix(values[j], lane);
                            if (col < tiles) bins[col] = carry + sum - values[j];
                            carry += hw.warp.shuffleIdx(sum, 31);
                        }
                    }
                }
                if (comptime hw.arch.has_pdl) nv.griddepcontrol(.launch_dependents);
                if (lane == 0) counts[e] = carry;
                return;
            }

            if (comptime stage == .count_tiles or small) {
                if (comptime small) {
                    // No valid destination can reach alignment * pairs.
                    // Separate CTAs clear the unused capacity concurrently.
                    if (block != 0) {
                        if (comptime hw.arch.has_pdl) nv.griddepcontrol(.launch_dependents);
                        const begin = pairs * alignment + (block - 1) * threads * 4;
                        fill(order, inverse, begin, @min(begin + threads * 4, capacity), tid, threads);
                        return;
                    }
                    fill(order, inverse, 0, @min(pairs * alignment, capacity), tid, threads);
                } else {
                    fill(order, inverse, 0, capacity, index, tiles * threads);
                }
                var e = tid;
                while (e < experts) : (e += threads) hist[e] = 0;
                var r = index;
                while (r < rows * experts) : (r += if (comptime small) threads else tiles * threads) row_counts.?[r] = 0;
            }
            if (comptime stage == .count_tiles) {
                const e = if (index < pairs) localExpert(ids[index], start, experts) else invalid;
                nv.barrierSyncAligned(.work_group, null);
                if (e < experts) nv.red(.cta, .monotonic, .add, &hist[e], 1);
                nv.barrierSyncAligned(.work_group, null);
                if (comptime hw.arch.has_pdl) nv.griddepcontrol(.launch_dependents);
                var col = tid;
                while (col < experts) : (col += threads) workspace.?[@as(u64, col) * tiles + block] = hist[col];
                return;
            }

            var bin = tid;
            while (bin < chunks * 2 * experts) : (bin += threads) warp_counts[bin] = 0;
            var expert: [chunks]u32 = undefined;
            var rank: [chunks]u32 = undefined;
            var weight: [chunks]u32 = undefined;
            nv.barrierSyncAligned(.work_group, null);
            inline for (0..chunks) |j| {
                const s = index + @as(u32, j * threads);
                const e = if (s < pairs) localExpert(ids[s], start, experts) else invalid;
                expert[j] = e;
                weight[j] = if (s < pairs) weights[s] else 0;
                // PTX ISA 9.7.15.11. Tail lanes participate in match.any
                // with a sentinel, then one live peer adds each warp population.
                const peers = nv.matchAnySync(u32, e, .all);
                const lower = (@as(u32, 1) << @truncate(lane)) - 1;
                rank[j] = @popCount(peers & lower);
                if (e < experts and rank[j] == 0) {
                    const n = @popCount(peers);
                    const shift: u5 = @truncate((tid >> 5) * 8);
                    nv.red(.cta, .monotonic, .add, &warp_counts[(j * 2 + (tid >> 7)) * experts + e], @as(u32, n) << shift);
                    if (comptime small) nv.red(.cta, .monotonic, .add, &hist[e], n);
                }
            }
            if (comptime !small) {
                if (expert[0] < experts) rank[0] += workspace.?[@as(u64, expert[0]) * tiles + block];
            }
            if (comptime small) nv.barrierSyncAligned(.work_group, null);
            bases(tid, experts, alignment, counts, offsets, block == 0);
            nv.barrierSyncAligned(.work_group, null);
            if (comptime hw.arch.has_pdl) nv.griddepcontrol(.launch_dependents);
            inline for (0..chunks) |j| {
                const s = index + @as(u32, j * threads);
                const e = expert[j];
                if (s < pairs and s >= used) sorted[s] = 0;
                if (e < experts) {
                    var r = rank[j];
                    // Each byte holds a warp population (0..32).
                    // The sum below the current warp fits in one byte.
                    inline for (0..2) |h| {
                        const v = warp_counts[(j * 2 + h) * experts + e];
                        const shift: u5 = @truncate((tid >> 5) * 8);
                        const mask = (@as(u32, 1) << shift) - 1;
                        const earlier = if (tid >> 7 == h) v & mask else if (tid >> 7 > h) v else 0;
                        r += (earlier *% 0x01010101) >> 24;
                    }
                    if (comptime j == 1) {
                        inline for (0..2) |h| r += (warp_counts[h * experts + e] *% 0x01010101) >> 24;
                    }
                    const dest = padded[e] + r;
                    const src = plain[e] + r;
                    order[dest] = s;
                    inverse[dest] = src;
                    sorted[src] = weight[j];
                    gather[s] = dest;
                } else if (s < pairs) gather[s] = invalid;
                if (rows != 0) {
                    const row = if (e < experts) bias_rows.?[s / k] else rows;
                    const rkey: u32 = if (e < experts and row < rows) (row << 12) | e else invalid;
                    // Warp-aggregate (row, expert) counts to avoid global atomic contention under skew.
                    const rpeers = nv.matchAnySync(u32, rkey, .all);
                    const lower = (@as(u32, 1) << @truncate(lane)) - 1;
                    if (rkey != invalid and @popCount(rpeers & lower) == 0) {
                        nv.red(.gpu, .monotonic, .add, &row_counts.?[row * experts + e], @popCount(rpeers));
                    }
                }
            }
        }
    };
}
