const std = @import("std");
const nv = std.nvptx;
const hw = @import("hw_base");
const warp = hw.warp;
const cfg = @import("configs").ops.router;
const threads = cfg.select_threads;
const warps = threads / 32;
const stripes = cfg.max_experts / threads;
const neg_inf = -std.math.inf(f32);
const F = [*]addrspace(.global) const f32;
const I = [*]addrspace(.global) const u32;

// Order the two halves of (twiddle_in(score), ~id) lexicographically,
// canonicalizing -0.0 to +0.0 so zero ties break toward lower IDs.
// PTX ISA 9.7.15.13 supports 32-bit integer redux.sync on every target.
inline fn key(score: f32, id: u32) u64 {
    const bits: u32 = @bitCast(score + 0.0);
    const hi = bits ^ (if (bits >> 31 != 0) @as(u32, 0xffffffff) else @as(u32, 0x80000000));
    return (@as(u64, hi) << 32) | ~id;
}

inline fn winner(local: u64) u64 {
    const hi: u32 = @truncate(local >> 32);
    const score = nv.reduxSync(.max, u32, hi, .all);
    const lo: u32 = @truncate(local);
    const id = nv.reduxSync(.max, u32, if (hi == score) lo else 0, .all);
    return (@as(u64, score) << 32) | id;
}

inline fn activate(comptime mode: cfg.ScoreMode, x: f32) f32 {
    if (comptime mode == .sigmoid_renorm) return hw.cuda_math.sigmoid(x);
    if (comptime mode == .sqrtsoftplus_renorm) {
        if (x > 20.0) return nv.math.sqrtF32(.nearest_even, false, x);
        if (x <= -87.0) {
            const half_e = hw.cuda_math.expf(x * 0.5);
            return nv.math.sqrtF32(.nearest_even, false, half_e * half_e);
        }
        const y = hw.cuda_math.expf(x);
        // Near one, 1 + y loses mantissa bits before lg2.approx (PTX ISA 9.7.3).
        // Use the odd-power log1p series in r = y / (2 + y) up to y = 0.375.
        const log = if (y <= 0.375) blk: {
            const d = 2.0 + y;
            const r0 = nv.math.rcpApproxF32(true, d);
            const inv_d = nv.math.fmaF32(.nearest_even, .{}, r0, nv.math.fmaF32(.nearest_even, .{}, -d, r0, 1.0), r0);
            const r = y * inv_d;
            const s = r * r;
            var p: f32 = 1.0 / 9.0;
            p = nv.math.fmaF32(.nearest_even, .{}, p, s, 1.0 / 7.0);
            p = nv.math.fmaF32(.nearest_even, .{}, p, s, 1.0 / 5.0);
            p = nv.math.fmaF32(.nearest_even, .{}, p, s, 1.0 / 3.0);
            p = nv.math.fmaF32(.nearest_even, .{}, p, s, 1.0);
            break :blk (2.0 * r) * p;
        } else nv.lg2Approx(1.0 + y) * std.math.ln2;
        return nv.math.sqrtF32(.nearest_even, false, log);
    }
    return hw.cuda_math.expf(x);
}

pub fn Select(comptime policy: cfg.Policy) type {
    return struct {
        const soft = policy.mode == .softmax or policy.mode == .softmax_renorm;
        var partial: [warps]f32 addrspace(.shared) = undefined;
        var acts: [cfg.max_experts]f32 addrspace(.shared) = undefined;
        var selected: [32]u32 addrspace(.shared) = undefined;
        var scores: [cfg.max_experts]f32 addrspace(.shared) = undefined;
        var group_scores: [32]f32 addrspace(.shared) = undefined;
        var candidates: [threads]u64 addrspace(.shared) = undefined;

        inline fn reduce(comptime maximum: bool, x: f32, tid: u32) f32 {
            const val = if (comptime maximum) warp.max(x) else warp.sum(x);
            if ((tid & 31) == 0) partial[tid >> 5] = val;
            nv.barrierSyncAligned(.work_group, null);
            var acc = partial[0];
            inline for (1..warps) |i| acc = if (comptime maximum) @max(acc, partial[i]) else acc + partial[i];
            nv.barrierSyncAligned(.work_group, null);
            return acc;
        }

        inline fn groupMask(tid: u32, groups: u32, width: u32, keep: u32) u32 {
            const lane = tid & 31;
            nv.barrierSyncAligned(.work_group, null);
            var g = tid >> 5;
            while (g < groups) : (g += warps) {
                var a: f32 = neg_inf;
                var b: f32 = neg_inf;
                var j = lane;
                while (j < width) : (j += 32) {
                    const v = scores[g * width + j];
                    b = @max(b, @min(a, v));
                    a = @max(a, v);
                }
                inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
                    const other = warp.shuffleXor(a, mask);
                    b = @max(@max(b, warp.shuffleXor(b, mask)), @min(a, other));
                    a = @max(a, other);
                }
                if (lane == 0) group_scores[g] = a + b;
            }
            nv.barrierSyncAligned(.work_group, null);
            var v = if (lane < groups) key(group_scores[lane], lane) else 0;
            var i: u32 = 0;
            while (i < keep) : (i += 1) {
                const best = winner(v);
                if (best == v) v = 0;
            }
            return nv.voteBallotSync(v == 0, .all);
        }

        pub fn run(args_wire: anytype) void {
            const logits = args_wire.logits;
            const bias: ?F = if (@intFromPtr(args_wire.bias) == 0) null else @ptrFromInt(@intFromPtr(args_wire.bias));
            const bias_rows: ?I = if (@intFromPtr(args_wire.bias_rows) == 0) null else @ptrFromInt(@intFromPtr(args_wire.bias_rows));
            const scale: ?F = if (@intFromPtr(args_wire.expert_scale) == 0) null else @ptrFromInt(@intFromPtr(args_wire.expert_scale));
            const ids = args_wire.expert_ids;
            const weights = args_wire.combine_weights;
            const tokens = args_wire.tokens;
            const experts = args_wire.experts;
            const k = args_wire.k;
            const groups = args_wire.groups;
            const keep = args_wire.keep;
            const rows = args_wire.rows;
            const route_scale = args_wire.route_scale;
            const eps = args_wire.eps;

            const tid: u32 = @intCast(@workItemId(0));
            const lane = tid & 31;
            const small = if (comptime policy.grouped) false else experts <= 32;
            const token = if (small) @workGroupId(0) * warps + (tid >> 5) else @workGroupId(0);
            if (token >= tokens) return;
            const base = @as(u64, token) * experts;
            if (comptime hw.arch.has_pdl) nv.griddepcontrol(.wait);
            const row = if (bias_rows) |r| @min(r[token], rows - 1) else 0;
            const offset = @as(u64, row) * experts;
            var id: u32 = 0;
            var act: f32 = 0;
            if (small) {
                const x = if (lane < experts) logits[base + lane] else neg_inf;
                const a = activate(policy.mode, if (comptime soft) x - warp.max(x) else x);
                const prob = if (comptime soft) a / warp.sum(a) else a;
                const b = if (bias != null and lane < experts) bias.?[offset + lane] else 0;
                var v = if (lane < experts) key(prob + b, lane) else 0;
                var i: u32 = 0;
                while (i < k) : (i += 1) {
                    const best = winner(v);
                    if (best == v) v = 0;
                    if (lane == i) id = @truncate(~best);
                }
                const chosen = warp.shuffleIdx(if (comptime policy.mode == .softmax) prob else a, id);
                if (lane < k) act = chosen;
            } else {
                var x: [stripes]f32 = undefined;
                var max_x = neg_inf;
                inline for (0..stripes) |j| {
                    const e = tid + @as(u32, j * threads);
                    x[j] = if (e < experts) logits[base + e] else neg_inf;
                    if (comptime soft) max_x = @max(max_x, x[j]);
                }
                var biases: [stripes]f32 = @splat(0);
                if (bias) |b| {
                    inline for (0..stripes) |j| {
                        const e = tid + @as(u32, j * threads);
                        if (e < experts) biases[j] = b[offset + e];
                    }
                }
                if (comptime soft) max_x = reduce(true, max_x, tid);
                var sum: f32 = 0;
                inline for (0..stripes) |j| {
                    if (tid + @as(u32, j * threads) < experts) {
                        x[j] = activate(policy.mode, if (comptime soft) x[j] - max_x else x[j]);
                        if (comptime soft) sum += x[j];
                    }
                }
                if (comptime soft) sum = reduce(false, sum, tid);
                var keys: [stripes]u32 = @splat(0);
                inline for (0..stripes) |j| {
                    const e = tid + @as(u32, j * threads);
                    if (e < experts) {
                        const prob = if (comptime soft) x[j] / sum else x[j];
                        acts[e] = if (comptime policy.mode == .softmax) prob else x[j];
                        const s = prob + biases[j];
                        if (comptime policy.grouped) scores[e] = s;
                        keys[j] = @truncate(key(s, e) >> 32);
                    }
                }
                if (comptime policy.grouped) {
                    const width = experts / groups;
                    const mask = groupMask(tid, groups, width, keep);
                    inline for (0..stripes) |j| {
                        const g = (tid + @as(u32, j * threads)) / width;
                        if (mask & (@as(u32, 1) << @truncate(g)) == 0) keys[j] = 0;
                    }
                }

                // Each warp contributes at most K items. Find the high word
                // first so the register array only needs one word per expert.
                var mine: u64 = 0;
                var i: u32 = 0;
                while (i < k) : (i += 1) {
                    var high = keys[0];
                    inline for (1..stripes) |j| high = @max(high, keys[j]);
                    high = nv.reduxSync(.max, u32, high, .all);
                    var low: u32 = 0;
                    inline for (0..stripes) |j| {
                        const idx = tid + @as(u32, (stripes - 1 - j) * threads);
                        if (keys[stripes - 1 - j] == high) low = ~idx;
                    }
                    low = nv.reduxSync(.max, u32, low, .all);
                    if (i == lane) mine = (@as(u64, high) << 32) | low;
                    inline for (0..stripes) |j| {
                        if (tid + @as(u32, j * threads) == ~low) keys[j] = 0;
                    }
                }
                candidates[tid] = mine;
                nv.barrierSyncAligned(.work_group, null);
                // Rank each local winner by binary search in the other
                // descending lists. No cross-warp barrier per winner.
                if (lane < k) {
                    var rank = lane;
                    inline for (1..warps) |w| {
                        const start = ((tid + w * 32) & (threads - 1)) & ~@as(u32, 31);
                        var n: u32 = 0;
                        inline for (.{ 16, 8, 4, 2, 1 }) |step| {
                            if (candidates[start + n + step - 1] > mine) n += step;
                        }
                        // Five probes count up to 31. A full list may
                        // exclude even the first winner from another warp.
                        rank += n + @as(u32, @intFromBool(candidates[start + 31] > mine));
                    }
                    if (rank < k and mine >> 32 != 0) selected[rank] = @truncate(~mine);
                }
                nv.barrierSyncAligned(.work_group, null);
                if (tid >= 32) {
                    if (comptime hw.arch.has_pdl) nv.griddepcontrol(.launch_dependents);
                    return;
                }
                if (lane < k) {
                    id = selected[lane];
                    act = acts[id];
                }
            }
            const normalized = if (comptime policy.mode == .softmax) act else act / (warp.sum(act) + eps);
            const gain = if (scale != null and lane < k) scale.?[id] else 1;
            if (comptime hw.arch.has_pdl) nv.griddepcontrol(.launch_dependents);
            if (lane < k) {
                const pos = @as(u64, token) * k + lane;
                ids[pos] = id;
                weights[pos] = normalized * route_scale * gain;
            }
        }
    };
}
