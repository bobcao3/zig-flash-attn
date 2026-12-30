//! Shared MMA quad-transpose helper for `m16n8k32` / `wgmma` 4-lane quad accumulator fragments
//! across SM89, SM90, and SM120.

const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const warp = hw_base.warp;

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
