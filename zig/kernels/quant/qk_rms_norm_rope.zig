//! The kernels turn `Z = [q | k | v]` `[M, 3·H·D]` into `Q` `[M, H·D]` and `KV = [k | v]` by
//! RMSNorm and interleaved-pair RoPE of each q and k head. `D / 8` lanes own a head, 8 values each.
//! A lane sums its 8 squares from the lowest column up, and a butterfly over the lane masks 1, 2,
//! 4 and so on adds the lane sums, which gives every lane of the head the same sum.

const std = @import("std");
const nvptx = std.nvptx;
const math = nvptx.math;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const configurations = configs.ops.qk_rms_norm_rope;

const Words = bf16.Chunk;
const F32x4 = @Vector(4, f32);
const chunk_values = 8;
const threads = configurations.threads;
const kernel_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = threads },
} };

inline fn loadWordsCs(ptr: [*]addrspace(.global) const Words, index: u64) Words {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    asm volatile ("ld.global.cs.v4.u32 {%[r0], %[r1], %[r2], %[r3]}, [%[p]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [p] "l" (ptr + index),
        : .{ .memory = true });
    return .{ r0, r1, r2, r3 };
}

inline fn shuffleXor(x: f32, mask: u32) f32 {
    const clamp: nvptx.ShuffleClamp = .{ .clamp = 31, .segment_mask = 0 };
    return nvptx.shflSync(.bfly, f32, x, mask, clamp, .all);
}

inline fn sumOfSquares(comptime lanes: u32, x: [chunk_values]f32) f32 {
    var sum: f32 = 0;
    inline for (x) |value| {
        const square = bf16.round(math.mulF32(.nearest_even, .{}, value, value));
        sum = math.addF32(.nearest_even, .{}, sum, square);
    }
    comptime var mask = 1;
    inline while (mask < lanes) : (mask *= 2) {
        sum = math.addF32(.nearest_even, .{}, sum, shuffleXor(sum, mask));
    }
    return sum;
}

inline fn applyRopePair(y0: f32, y1: f32, cos_v: f32, sin_v: f32) [2]f32 {
    return .{
        bf16.round(math.subF32(
            .nearest_even,
            .{},
            math.mulF32(.nearest_even, .{}, y0, cos_v),
            math.mulF32(.nearest_even, .{}, y1, sin_v),
        )),
        bf16.round(math.addF32(
            .nearest_even,
            .{},
            math.mulF32(.nearest_even, .{}, y0, sin_v),
            math.mulF32(.nearest_even, .{}, y1, cos_v),
        )),
    };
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
            rope: [*]addrspace(.global) const @Vector(2, f32),
            rows: u32,
            attn_dim: u32,
            rope_width: u32,
            eps: f32,
        ) callconv(kernel_convention) void {
            const chunks_per_plane = attn_dim / chunk_values;
            const i = @workGroupId(0) * threads + @workItemId(0);
            const row = i / (3 * chunks_per_plane);
            if (row >= rows) return;
            const chunk = i % (3 * chunks_per_plane);
            const plane = chunk / chunks_per_plane;
            const column = (chunk % chunks_per_plane) * chunk_values;
            const words = loadWordsCs(z, i);
            const row_words = @as(u64, row) * chunks_per_plane;
            if (plane == 2) {
                kv[2 * row_words + chunks_per_plane + column / chunk_values] = words;
                return;
            }
            const x = bf16.unpackChunk(words);
            const sum = sumOfSquares(lanes, x);
            const mean = math.mulF32(.nearest_even, .{}, sum, inverse_head_dim);
            const root = math.rsqrtApproxF32(true, math.addF32(.nearest_even, .{}, mean, eps));
            const head = column / head_dim;
            const bf16_scales: [*]addrspace(.global) const u16 = @ptrCast(qk_scales);
            const scale = if (scales_bf16 != 0) bf16.toF32(bf16_scales[head]) else qk_scales[head];
            const coefficient = bf16.round(math.mulF32(.nearest_even, .{}, scale, root));
            var y: [chunk_values]f32 = undefined;
            inline for (&y, x) |*value, input| {
                value.* = bf16.round(math.mulF32(.nearest_even, .{}, input, coefficient));
            }
            const first = column % head_dim;
            if (first + chunk_values <= rope_width and (rope_width % 4 == 0)) {
                const rope_v4: [*]addrspace(.global) const F32x4 = @ptrCast(@alignCast(rope));
                const rbase = (@as(u64, row) * rope_width + first) / 4;
                const r0 = rope_v4[rbase];
                const r1 = rope_v4[rbase + 1];
                const p0 = applyRopePair(y[0], y[1], r0[0], r0[1]);
                const p1 = applyRopePair(y[2], y[3], r0[2], r0[3]);
                const p2 = applyRopePair(y[4], y[5], r1[0], r1[1]);
                const p3 = applyRopePair(y[6], y[7], r1[2], r1[3]);
                y = .{ p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1] };
            } else {
                inline for (0..chunk_values / 2) |p| {
                    if (first + 2 * p + 1 < rope_width) {
                        const turn = rope[(@as(u64, row) * rope_width + first) / 2 + p];
                        const rotated = applyRopePair(y[2 * p], y[2 * p + 1], turn[0], turn[1]);
                        y[2 * p] = rotated[0];
                        y[2 * p + 1] = rotated[1];
                    }
                }
            }
            const out = bf16.packChunk(y);
            if (plane == 0) {
                q[row_words + column / chunk_values] = out;
            } else {
                kv[2 * row_words + column / chunk_values] = out;
            }
        }
    };
}
