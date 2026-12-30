//! Stack CUtensorMap encoders for 2D/3D operator tensors and 4D/5D FlashAttention tensors.

const std = @import("std");
const driver = @import("driver.zig");

pub const CUtensorMap = driver.CUtensorMap;

/// Pure CUDA TMA descriptor constants (safe for planning/host without driver access).
pub const Constants = struct {
    // CUtensorMapDataType (cuda.h)
    pub const DATA_TYPE_UINT8: i32 = 0;
    pub const DATA_TYPE_FLOAT32: i32 = 7;
    pub const DATA_TYPE_BFLOAT16: i32 = 9;

    // CUtensorMapInterleave
    pub const INTERLEAVE_NONE: i32 = 0;

    // CUtensorMapSwizzle
    pub const SWIZZLE_NONE: i32 = 0;
    pub const SWIZZLE_32B: i32 = 1;
    pub const SWIZZLE_64B: i32 = 2;
    pub const SWIZZLE_128B: i32 = 3;

    // CUtensorMapL2promotion
    pub const L2_PROMOTION_256B: i32 = 3;

    // CUtensorMapFloatOOBfill
    pub const OOB_FILL_NONE: i32 = 0;

    /// Hardware TMA global stride limit (`cuTensorMapEncodeTiled`: 40-bit byte stride, 16-byte aligned).
    pub const max_global_stride_bytes: u64 = (@as(u64, 1) << 40) - 16;

    pub fn swizzleFromBytes(bytes: u32) i32 {
        std.debug.assert(bytes == 0 or bytes == 32 or bytes == 64 or bytes == 128);
        return switch (bytes) {
            0 => SWIZZLE_NONE,
            32 => SWIZZLE_32B,
            64 => SWIZZLE_64B,
            128 => SWIZZLE_128B,
            else => unreachable,
        };
    }
};

fn encodeTiled(
    data_type: i32,
    rank: u32,
    global_addr: u64,
    global_dim: [*]const u64,
    global_strides: [*]const u64,
    box_dim: [*]const u32,
    swizzle: i32,
) !CUtensorMap {
    std.debug.assert(rank >= 1);
    std.debug.assert(rank <= 5);
    std.debug.assert(global_addr != 0);
    std.debug.assert(global_addr % 16 == 0);
    const drv = try driver.get();
    const enc = drv.cuTensorMapEncodeTiled orelse return error.TmaUnavailable;
    var map: CUtensorMap = .{};
    const elem_strides = [5]u32{ 1, 1, 1, 1, 1 };
    const rc = enc(
        &map,
        data_type,
        rank,
        @ptrFromInt(global_addr),
        global_dim,
        global_strides,
        box_dim,
        &elem_strides,
        Constants.INTERLEAVE_NONE,
        swizzle,
        Constants.L2_PROMOTION_256B,
        Constants.OOB_FILL_NONE,
    );
    if (rc != driver.CUDA_SUCCESS) return error.TmaEncodeFailed;
    return map;
}

/// 2D row-major matrix [rows, cols] with row stride in bytes, box [box_rows, box_cols].
pub fn encode2D(
    data_type: i32,
    global_addr: u64,
    rows: u64,
    cols: u64,
    row_stride_bytes: u64,
    box_rows: u32,
    box_cols: u32,
    swizzle: i32,
) !CUtensorMap {
    const gdim = [2]u64{ cols, rows };
    const gstr = [1]u64{row_stride_bytes};
    const bdim = [2]u32{ box_cols, box_rows };
    return encodeTiled(data_type, 2, global_addr, &gdim, &gstr, &bdim, swizzle);
}

/// 3D contiguous [d0, d1, d2] with byte strides [s0, s1, elem], box [b0, b1, b2].
pub fn encode3D(
    data_type: i32,
    global_addr: u64,
    d0: u64,
    d1: u64,
    d2: u64,
    s0_bytes: u64,
    s1_bytes: u64,
    b0: u32,
    b1: u32,
    b2: u32,
    swizzle: i32,
) !CUtensorMap {
    const gdim = [3]u64{ d2, d1, d0 };
    const gstr = [2]u64{ s1_bytes, s0_bytes };
    const bdim = [3]u32{ b2, b1, b0 };
    return encodeTiled(data_type, 3, global_addr, &gdim, &gstr, &bdim, swizzle);
}

/// 2D scale-atom map for SM100 tcgen05: views [num_atoms, 512] u8 as [num_atoms, 128] f32, box (1, 128), swizzle NONE.
pub fn encodeScaleAtoms(global_addr: u64, num_atoms: u64) !CUtensorMap {
    return encode2D(Constants.DATA_TYPE_FLOAT32, global_addr, num_atoms, 128, 512, 1, 128, Constants.SWIZZLE_NONE);
}

/// 4D BF16 attention operand (B, S, H, D) with element strides (sB, sS, sH, 1).
pub fn encodeAttn4D(
    global_addr: u64,
    b: u64,
    s: u64,
    h: u64,
    d: u64,
    sb_elems: u64,
    ss_elems: u64,
    sh_elems: u64,
    box_cols: u32,
    box_heads: u32,
    box_rows: u32,
    swizzle_bytes: u32,
) !CUtensorMap {
    const sh_bytes = std.math.mul(u64, sh_elems, 2) catch return error.InvalidStride;
    const ss_bytes = std.math.mul(u64, ss_elems, 2) catch return error.InvalidStride;
    const sb_bytes = std.math.mul(u64, sb_elems, 2) catch return error.InvalidStride;
    if (sh_bytes % 16 != 0 or ss_bytes % 16 != 0 or sb_bytes % 16 != 0 or
        sh_bytes > Constants.max_global_stride_bytes or
        ss_bytes > Constants.max_global_stride_bytes or
        sb_bytes > Constants.max_global_stride_bytes)
    {
        return error.InvalidStride;
    }
    const gdim = [4]u64{ d, h, s, b };
    const gstr = [3]u64{ sh_bytes, ss_bytes, sb_bytes };
    const bdim = [4]u32{ box_cols, box_heads, box_rows, 1 };
    return encodeTiled(Constants.DATA_TYPE_BFLOAT16, 4, global_addr, &gdim, &gstr, &bdim, Constants.swizzleFromBytes(swizzle_bytes));
}

/// 4D FP32 dq_accum TMA reduce map for SM120 / SM100: (1, accum_rows, H, D).
pub fn encodeDqAccum4D(
    global_addr: u64,
    h: u64,
    accum_rows: u64,
    d: u64,
    box_cols: u32,
    box_rows: u32,
) !CUtensorMap {
    const gdim = [4]u64{ d, h, accum_rows, 1 };
    const gstr = [3]u64{ accum_rows * d * 4, d * 4, h * accum_rows * d * 4 };
    const bdim = [4]u32{ box_cols, 1, box_rows, 1 };
    return encodeTiled(Constants.DATA_TYPE_FLOAT32, 4, global_addr, &gdim, &gstr, &bdim, Constants.swizzleFromBytes(box_cols * 4));
}

/// 5D FP32 interleaved dq_accum TMA reduce map for SM90.
pub fn encodeDqAccum5D(
    global_addr: u64,
    h: u64,
    accum_rows: u64,
    d: u64,
    block_m: u32,
    box_cols: u32,
) !CUtensorMap {
    std.debug.assert(block_m >= 8);
    std.debug.assert(block_m % 8 == 0);
    const groups: u32 = block_m / 8;
    const gdim = [5]u64{ d, 2, accum_rows, groups, h };
    const gstr = [4]u64{ 4 * d * 4, d * 4, 8 * d * 4, accum_rows * d * 4 };
    const bdim = [5]u32{ box_cols, 2, 4, groups, 1 };
    return encodeTiled(Constants.DATA_TYPE_FLOAT32, 5, global_addr, &gdim, &gstr, &bdim, Constants.swizzleFromBytes(box_cols * 4));
}
