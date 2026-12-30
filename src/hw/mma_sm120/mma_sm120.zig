//! The FP8 `mma.sync` forms of compute capability 12.x (PTX ISA 9.7.16.5.14, target notes).

const std = @import("std");
const nvptx = std.nvptx;

pub const A = @Vector(4, u32);
pub const B = @Vector(2, u32);
pub const Accumulator = @Vector(4, f32);
pub const BlockScaleOptions = nvptx.matrix.BlockScaleOptions;

const e4m3: nvptx.matrix.MmaOptions = .{
    .shape = .m16n8k32,
    .accumulator = .f32,
    .element = .e4m3,
};

/// `options` selects the lanes and E8M0 bytes that scale A and B (PTX ISA 9.7.16.3).
pub inline fn mmaBlockScaled(
    comptime options: BlockScaleOptions,
    a: A,
    b: B,
    c: Accumulator,
    scale_a: u32,
    scale_b: u32,
) Accumulator {
    return nvptx.matrix.mmaSyncBlockScale(e4m3, options, a, b, c, scale_a, scale_b);
}

/// QMMA.SF has twice the FP32-accumulate throughput of plain QMMA on SM120.
/// Unit E8M0 factors preserve the product for external FP32 scaling.
pub inline fn mmaUnitScaled(a: A, b: B, c: Accumulator) Accumulator {
    const unit = 0x7f7f_7f7f;
    const selectors: BlockScaleOptions = .{ .a_byte = 0, .a_thread = 0, .b_byte = 0, .b_thread = 0 };
    return mmaBlockScaled(selectors, a, b, c, unit, unit);
}

/// Each K32 step XORs two 16-byte chunks into the lane's swizzled offset.
/// An x4 load supplies either one M16 fragment or a pair of N8 fragments.
pub inline fn loadA(stage: [*]addrspace(.shared) A, lane_offset: u32, comptime step: u32, comptime tile: u32) A {
    return nvptx.ldmatrix(.x4, false, &stage[(lane_offset ^ (step * 2)) + tile * 16 * 8]);
}

pub inline fn loadB(
    stage: [*]addrspace(.shared) A,
    lane_offset: u32,
    comptime step: u32,
    comptime count: u32,
) [count]B {
    comptime std.debug.assert(count % 2 == 0);
    var fragments: [count]B = undefined;
    inline for (0..count / 2) |pair| {
        const words = loadA(stage, lane_offset, step, pair);
        fragments[pair * 2] = .{ words[0], words[1] };
        fragments[pair * 2 + 1] = .{ words[2], words[3] };
    }
    return fragments;
}
