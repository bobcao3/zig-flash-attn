const std = @import("std");
const smem_layout = @import("../smem_layout.zig");

pub const warps_per_warp_group = 4;
pub const registers_per_cta = 65536;
pub const head_dims = [_]u32{ 64, 72, 96, 128, 256 };
pub const persistent_sm80_head_dims = [_]u32{ 64, 128, 512 };
pub const persistent_tma_head_dims = [_]u32{ 64, 128 };

pub fn maxRegistersPerThread(thread_count: u32) u32 {
    return registers_per_cta / thread_count / 8 * 8;
}

pub fn alignedHeadDim(tiling: anytype) u32 {
    return std.mem.alignForward(u32, tiling.head_dim, tiling.hdim_multiple_of);
}

pub fn paddedRowChunks(tiling: anytype) u32 {
    return tiling.headDimPadded() / smem_layout.chunk_elements;
}

pub fn paddedSwizzleBytes(tiling: anytype) u32 {
    return smem_layout.wgmmaSwizzleBytes(tiling.headDimPadded());
}

pub fn paddedBoxColumns(tiling: anytype) u32 {
    return tiling.swizzleBytes() / smem_layout.element_bytes;
}

pub fn paddedTileBytes(tiling: anytype, rows: u32) u32 {
    return rows * tiling.headDimPadded() * smem_layout.element_bytes;
}
