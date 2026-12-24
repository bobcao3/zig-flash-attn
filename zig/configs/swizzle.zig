const std = @import("std");

pub const warps_per_warp_group = 4;
pub const registers_per_cta = 65536;
pub const head_dims = [_]u32{ 64, 72, 96, 128, 256 };

pub const chunk_bytes = 16;
pub const chunk_elements = 8;
pub const element_bytes = chunk_bytes / chunk_elements;

pub fn maxRegistersPerThread(thread_count: u32) u32 {
    return registers_per_cta / thread_count / 8 * 8;
}

/// Returns the XOR swizzle of a shared memory row layout that `cp.async` fills. Rows of 4 chunks
/// stay unswizzled and get padded instead.
pub fn rowSwizzleBytes(row_chunks: u32) u32 {
    return if (row_chunks % 8 == 0) 128 else if (row_chunks % 4 == 0 and row_chunks > 4) 64 else 0;
}

pub fn pitchChunks(row_chunks: u32) u32 {
    return if (rowSwizzleBytes(row_chunks) != 0 or row_chunks % 2 == 1) row_chunks else row_chunks +
        1;
}

pub fn swizzleBytes(row_chunks: u32) u32 {
    return if (row_chunks % 8 == 0) 128 else if (row_chunks % 4 == 0) 64 else 0;
}

pub fn wgmmaSwizzleBytes(columns: u32) u32 {
    return if (columns % 64 == 0) 128 else if (columns % 32 == 0) 64 else 32;
}

pub fn boxChunks(row_chunks: u32, swizzle_bytes: u32) u32 {
    return if (swizzle_bytes == 0) row_chunks else swizzle_bytes / chunk_bytes;
}

pub fn alignedHeadDim(tiling: anytype) u32 {
    return std.mem.alignForward(u32, tiling.head_dim, tiling.hdim_multiple_of);
}

pub fn paddedRowChunks(tiling: anytype) u32 {
    return tiling.headDimPadded() / chunk_elements;
}

pub fn paddedSwizzleBytes(tiling: anytype) u32 {
    return wgmmaSwizzleBytes(tiling.headDimPadded());
}

pub fn paddedBoxColumns(tiling: anytype) u32 {
    return tiling.swizzleBytes() / element_bytes;
}

pub fn paddedTileBytes(tiling: anytype, rows: u32) u32 {
    return rows * tiling.headDimPadded() * element_bytes;
}
