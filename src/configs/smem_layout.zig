//! Shared-memory chunk geometry and XOR swizzle formulas shared across families and `hw_*`.

pub const chunk_bytes = 16;
pub const chunk_elements = 8;
pub const element_bytes = chunk_bytes / chunk_elements;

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
