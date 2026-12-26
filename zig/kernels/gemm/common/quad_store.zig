//! Shared MMA quad-transpose and coalesced `.cs` store helpers for `m16n8k32` / `wgmma`
//! 4-lane quad accumulator fragments across SM89, SM90, and SM120.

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
