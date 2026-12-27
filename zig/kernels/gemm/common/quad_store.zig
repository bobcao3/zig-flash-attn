//! Shared MMA quad-transpose and coalesced `.cs` store helpers for `m16n8k32` / `wgmma`
//! 4-lane quad accumulator fragments across SM89, SM90, and SM120.

const nvptx = @import("std").nvptx;
const qk_rope = @import("norm").qk_rms_norm_rope;
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const fp8 = hw_base.fp8;
const warp = hw_base.warp;
const cache = hw_base.cache;

/// Transposes four packed BF16x2 words across a 4-lane quad: lane `q` receives word `q` from
/// each lane `0..3` of the quad, forming one contiguous 16-byte `bf16.Chunk` of 8 columns.
pub inline fn transposeQuad(words: [4]u32, quad: u32) bf16.Chunk {
    const upper = quad >= 2;
    var pairs = words;
    inline for (0..2) |word| {
        const sent = if (upper) words[word] else words[word + 2];
        const got = warp.shuffleXor(sent, 2);
        if (upper) pairs[word] = got else pairs[word + 2] = got;
    }
    const odd = (quad & 1) != 0;
    inline for (0..2) |pair_idx| {
        const base = 2 * pair_idx;
        const sent = if (odd) pairs[base] else pairs[base + 1];
        const got = warp.shuffleXor(sent, 1);
        if (odd) pairs[base] = got else pairs[base + 1] = got;
    }
    return pairs;
}

pub inline fn storeChunkCs(base: [*]addrspace(.global) bf16.Chunk, index: u64, value: bf16.Chunk) void {
    cache.storeWordsCs(base, index, value);
}

pub inline fn storeChunkCsAddr(address: u64, value: bf16.Chunk) void {
    cache.storeWordsCsAddr(address, value);
}

pub inline fn storeCodesCsAddr(address: u64, value: fp8.Codes) void {
    cache.storeCodesCsAddr(address, value);
}

pub inline fn biasPair(bias: [*]addrspace(.global) const u32, column: usize) @Vector(2, f32) {
    return bf16.unpack(bias[column / 2]);
}

const Scratch = enum { dedicated, pipeline };

/// Two groups of four fragments form the two 32-column quarters of a half head.
inline fn packHeadRow(
    fragments: [8]@Vector(4, f32),
    comptime h: u32,
    quad: u32,
    comptime scratch: Scratch,
) [2]bf16.Chunk {
    var chunks: [2]bf16.Chunk = undefined;
    inline for (&chunks, 0..) |*chunk, group| {
        var words: [4]u32 = undefined;
        inline for (&words, group * 4..) |*word, j| {
            const lo = fragments[j][2 * h];
            const hi = fragments[j][2 * h + 1];
            // Match the zero bias added by SM89's regular GEMM store.
            word.* = if (scratch == .dedicated) bf16.pack(lo + 0.0, hi + 0.0) else bf16.pack(lo, hi);
        }
        chunk.* = transposeQuad(words, quad);
    }
    return chunks;
}

/// Adjacent warps hold the two halves of a 128-column head. Exchange all rows
/// at once. SM120 reuses its drained pipeline, while SM89 still has asynchronous
/// copies in flight and reuses a dedicated buffer on the next persistent tile.
pub inline fn storeQkv(
    comptime scratch: Scratch,
    comptime m_tiles: u32,
    p: anytype,
    partials: [*]addrspace(.shared) f32,
    row0: u32,
    column0: u32,
    warp_id: u32,
    lane: u32,
    sums: *const [m_tiles][8]@Vector(4, f32),
) void {
    const math = nvptx.math;
    const quad = lane % 4;
    const warp_m = m_tiles * 16;
    const plane = column0 / p.attn_dim;
    const stride: u64 = p.attn_dim / 8;
    const column = column0 % p.attn_dim + quad * 8;
    const kv: [*]addrspace(.global) bf16.Chunk = @ptrFromInt(p.kv);
    if (plane == 2) {
        inline for (0..m_tiles * 2) |r| {
            const pair = packHeadRow(sums[r / 2], r % 2, quad, scratch);
            const row = row0 + @as(u32, r) * 8 + lane / 4;
            if (row < p.m) {
                if (p.z != 0) {
                    const z_base = @as(u64, row) * (3 * stride) + column0 / 8 + quad;
                    inline for (0..2) |g| storeChunkCs(@ptrFromInt(p.z), z_base + g * 4, pair[g]);
                }
                const v_base = @as(u64, row) * (2 * stride) + stride + column / 8;
                inline for (0..2) |g| storeChunkCs(kv, v_base + g * 4, pair[g]);
            }
        }
        return;
    }

    var chunks: [m_tiles * 2][2]bf16.Chunk = undefined;
    var halves: [m_tiles * 2]f32 = undefined;
    inline for (&chunks, 0..) |*pair, r| {
        pair.* = packHeadRow(sums[r / 2], r % 2, quad, scratch);
        const row = row0 + @as(u32, r) * 8 + lane / 4;
        if (row < p.m and p.z != 0) {
            const z_base = @as(u64, row) * (3 * stride) + column0 / 8 + quad;
            inline for (0..2) |g| storeChunkCs(@ptrFromInt(p.z), z_base + g * 4, pair[g]);
        }
        const lo = qk_rope.sumOfSquaresChunk(4, pair[0]);
        const hi = qk_rope.sumOfSquaresChunk(4, pair[1]);
        halves[r] = math.addF32(.nearest_even, .{}, lo, hi);
    }
    if (scratch == .pipeline) nvptx.barrierSyncAligned(.work_group, null);
    if (quad == 0) {
        inline for (halves, 0..) |sum, r| partials[warp_id * warp_m + @as(u32, r) * 8 + lane / 4] = sum;
    }
    nvptx.barrierSyncAligned(.work_group, null);

    const head = column / 128;
    const scale = if (p.scales_bf16)
        bf16.toF32(@as([*]addrspace(.global) const u16, @ptrFromInt(p.qk_scales))[head])
    else
        @as([*]addrspace(.global) const f32, @ptrFromInt(p.qk_scales))[head];
    const first_warp = warp_id & ~@as(u32, 1);
    const out = if (plane == 0) @as([*]addrspace(.global) bf16.Chunk, @ptrFromInt(p.q)) else kv;
    const row_stride = if (plane == 0) stride else 2 * stride;
    inline for (chunks, 0..) |pair, r| {
        const slot = first_warp * warp_m + @as(u32, r) * 8 + lane / 4;
        const row = row0 + @as(u32, r) * 8 + lane / 4;
        if (row < p.m) {
            const sum = math.addF32(.nearest_even, .{}, partials[slot], partials[slot + warp_m]);
            const mean = math.mulF32(.nearest_even, .{}, sum, 1.0 / 128.0);
            const root = math.rsqrtApproxF32(true, math.addF32(.nearest_even, .{}, mean, p.eps));
            const coeff = bf16.round(math.mulF32(.nearest_even, .{}, scale, root));
            inline for (pair, 0..) |chunk, g| {
                const col = column + @as(u32, g) * 32;
                const result = qk_rope.applyRopeChunk(chunk, coeff, p.rope, row, col % 128, p.rope_width);
                storeChunkCs(out, @as(u64, row) * row_stride + col / 8, result);
            }
        }
    }
    if (scratch == .dedicated) nvptx.barrierSyncAligned(.work_group, null);
}
