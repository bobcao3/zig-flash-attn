//! The kernels turn `Z = [q | k | v]` `[M, 3·H·D]` into `Q` `[M, H·D]` and `KV = [k | v]` by
//! RMSNorm and interleaved-pair RoPE of each q and k head. `D / 8` lanes own a head, 8 values each.
//! A lane sums its 8 squares from the lowest column up, and a butterfly over the lane masks 1, 2,
//! 4 and so on adds the lane sums, which gives every lane of the head the same sum.

const std = @import("std");
const nvptx = std.nvptx;
const math = nvptx.math;
const configs = @import("configs");
const hw_base = @import("hw_base");
const arch = hw_base.arch;
const bf16 = hw_base.bf16;
const pair = hw_base.pair;
const vec256 = hw_base.vec256;
const warp = hw_base.warp;
const configurations = configs.ops.qk_rms_norm_rope;

const Words = bf16.Chunk;
const F32x4 = @Vector(4, f32);
const chunk_values = 8;
const threads = configurations.threads;
const kernel_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = threads },
} };

/// Rotate a BF16 pair without contracting multiply-adds.
inline fn rotate(word: u32, cosine: f32, sine: f32) u32 {
    const x = bf16.unpack(word);
    const a = pair.mul(@splat(x[0]), .{ cosine, sine });
    const b = pair.mul(@splat(x[1]), .{ sine, cosine });
    const r = pair.add(a, .{ -b[0], b[1] });
    return bf16.pack(r[0], r[1]);
}

/// Scale and round before rotating. A partial RoPE may end inside any chunk.
/// Set `pin_rope` in standalone kernels to pin shared RoPE tables in L2 (`evict_last`);
/// fused GEMM epilogues pass `false` to avoid adding a live 64-bit policy register.
pub inline fn applyRopeChunk(
    comptime pin_rope: bool,
    chunk: Words,
    coeff: f32,
    rope_addr: u64,
    row: u64,
    first: u32,
    rope_width: u32,
) Words {
    var out: Words = undefined;
    inline for (0..4) |p| {
        const scaled = pair.mul(bf16.unpack(chunk[p]), @splat(coeff));
        out[p] = bf16.pack(scaled[0], scaled[1]);
    }
    if (first >= rope_width) return out;
    const addr = rope_addr + (row * rope_width + first) * @sizeOf(f32);
    if (first + chunk_values <= rope_width and addr % 16 == 0) {
        const raw = if (pin_rope) blk: {
            const evict_last = nvptx.cache.createpolicy(.evict_last, null, 1.0);
            break :blk vec256.loadNonCoherentWithPolicy(
                .{ .l1_eviction_priority = .evict_last },
                @ptrFromInt(addr),
                evict_last,
                addr % 32 == 0,
            );
        } else vec256.loadNonCoherent(.cache_all_levels, @ptrFromInt(addr), addr % 32 == 0);
        const lo: F32x4 = @bitCast(raw[0]);
        const hi: F32x4 = @bitCast(raw[1]);
        return .{
            rotate(out[0], lo[0], lo[1]),
            rotate(out[1], lo[2], lo[3]),
            rotate(out[2], hi[0], hi[1]),
            rotate(out[3], hi[2], hi[3]),
        };
    }
    const rope: [*]addrspace(.global) const f32 = @ptrFromInt(addr);
    inline for (0..4) |p| {
        if (first + 2 * p + 1 < rope_width) out[p] = rotate(out[p], rope[2 * p], rope[2 * p + 1]);
    }
    return out;
}

/// Sum BF16-rounded squares in column order before reducing across lanes.
pub inline fn sumOfSquaresChunk(comptime lanes: u32, chunk: Words) f32 {
    var sum: f32 = 0;
    inline for (0..4) |i| {
        const w: nvptx.Bf16x2 = @fromBackingInt(chunk[i]);
        const rounded = nvptx.Bf16x2.toF32(w.mul(w));
        sum = math.addF32(.nearest_even, .{}, sum, rounded[0]);
        sum = math.addF32(.nearest_even, .{}, sum, rounded[1]);
    }
    comptime var mask = 1;
    inline while (mask < lanes) : (mask *= 2) {
        sum = math.addF32(.nearest_even, .{}, sum, warp.shuffleXor(sum, mask));
    }
    return sum;
}

pub fn QkRmsNormRope(comptime head_dim: u32) type {
    return struct {
        const lanes = head_dim / chunk_values;
        const inverse_head_dim: f32 = 1.0 / @as(f32, @floatFromInt(head_dim));

        /// Row `r` of `rope` holds the cosine and sine of pair `p` at `2p` and `2p + 1`.
        pub fn kernel(
            z: [*]addrspace(.global) const Words,
            q: [*]addrspace(.global) Words,
            kv: [*]addrspace(.global) Words,
            qk_scales: [*]addrspace(.global) const f32,
            scales_bf16: u32,
            rope: [*]addrspace(.global) const f32,
            rows: u32,
            attn_dim: u32,
            rope_width: u32,
            eps: f32,
        ) callconv(kernel_convention) void {
            const chunks_per_plane = attn_dim / chunk_values;
            const i = @workGroupId(0) * threads + @workItemId(0);
            const row = i / (3 * chunks_per_plane);
            const valid = row < rows;
            const chunk = if (valid) i % (3 * chunks_per_plane) else 0;
            const plane = chunk / chunks_per_plane;
            const column = (chunk % chunks_per_plane) * chunk_values;
            const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);
            const row_words = @as(u64, row) * chunks_per_plane;
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
            const words: Words = if (valid)
                nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &z[i], evict_first)
            else
                @splat(0);
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            // Keep all lanes in the warp converged across `shfl.sync(.all)` (PTX ISA 9.7.14.4)
            // even when a warp spans Q/K and V planes or trails past `rows`.
            const sum = sumOfSquaresChunk(lanes, words);
            if (!valid) return;
            if (plane == 2) {
                nvptx.cache.store(.{ .operator = .cache_streaming }, &kv[2 * row_words + chunks_per_plane + column / chunk_values], words);
                return;
            }
            const mean = math.mulF32(.nearest_even, .{}, sum, inverse_head_dim);
            const root = math.rsqrtApproxF32(true, math.addF32(.nearest_even, .{}, mean, eps));
            const head = column / head_dim;
            const bf16_scales: [*]addrspace(.global) const u16 = @ptrCast(qk_scales);
            const scale = if (scales_bf16 != 0)
                bf16.toF32(nvptx.cache.loadNonCoherent(.cache_all_levels, &bf16_scales[head]))
            else
                nvptx.cache.loadNonCoherent(.cache_all_levels, &qk_scales[head]);
            const coefficient = bf16.round(math.mulF32(.nearest_even, .{}, scale, root));
            const out = applyRopeChunk(true, words, coefficient, @intFromPtr(rope), row, column % head_dim, rope_width);
            if (plane == 0) {
                nvptx.cache.store(.{ .operator = .cache_streaming }, &q[row_words + column / chunk_values], out);
            } else {
                nvptx.cache.store(.{ .operator = .cache_streaming }, &kv[2 * row_words + column / chunk_values], out);
            }
        }
    };
}
