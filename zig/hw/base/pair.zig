//! Pairs of FP32 values. On `sm_100` and up each operation is one `f32x2` instruction, which
//! ptxas turns into one packed instruction on `sm_100` and `sm_103` (PTX ISA 9.7.3.1).

const std = @import("std");
const nvptx = std.nvptx;
const arch = @import("arch.zig");

pub const Pair = @Vector(2, f32);

const packed_instructions = arch.has_f32x2;

pub inline fn add(a: Pair, b: Pair) Pair {
    if (packed_instructions) return nvptx.math.addF32x2(.nearest_even, false, a, b);
    return .{
        nvptx.math.addF32(.nearest_even, .{}, a[0], b[0]),
        nvptx.math.addF32(.nearest_even, .{}, a[1], b[1]),
    };
}

/// Returns `a - b` in IEEE-754 RNE (exact sign flip + `add.rn.f32x2` on SM100).
pub inline fn sub(a: Pair, b: Pair) Pair {
    if (packed_instructions) return nvptx.math.addF32x2(.nearest_even, false, a, .{ -b[0], -b[1] });
    return .{
        nvptx.math.subF32(.nearest_even, .{}, a[0], b[0]),
        nvptx.math.subF32(.nearest_even, .{}, a[1], b[1]),
    };
}

pub inline fn mul(a: Pair, b: Pair) Pair {
    if (packed_instructions) return nvptx.math.mulF32x2(.nearest_even, false, a, b);
    return .{
        nvptx.math.mulF32(.nearest_even, .{}, a[0], b[0]),
        nvptx.math.mulF32(.nearest_even, .{}, a[1], b[1]),
    };
}

/// Returns `a * b + c`, rounded once with `rounding`.
pub inline fn fma(comptime rounding: nvptx.math.Rounding, a: Pair, b: Pair, c: Pair) Pair {
    if (packed_instructions) return nvptx.math.fmaF32x2(rounding, false, a, b, c);
    return .{
        nvptx.math.fmaF32(rounding, .{}, a[0], b[0], c[0]),
        nvptx.math.fmaF32(rounding, .{}, a[1], b[1], c[1]),
    };
}

pub inline fn addFtz(a: Pair, b: Pair) Pair {
    if (packed_instructions) return nvptx.math.addF32x2(.nearest_even, true, a, b);
    return .{
        nvptx.math.addF32(.nearest_even, .{ .ftz = true }, a[0], b[0]),
        nvptx.math.addF32(.nearest_even, .{ .ftz = true }, a[1], b[1]),
    };
}

pub inline fn subFtz(a: Pair, b: Pair) Pair {
    if (packed_instructions) return nvptx.math.addF32x2(.nearest_even, true, a, .{ -b[0], -b[1] });
    return .{
        nvptx.math.subF32(.nearest_even, .{ .ftz = true }, a[0], b[0]),
        nvptx.math.subF32(.nearest_even, .{ .ftz = true }, a[1], b[1]),
    };
}

pub inline fn mulFtz(a: Pair, b: Pair) Pair {
    if (packed_instructions) return nvptx.math.mulF32x2(.nearest_even, true, a, b);
    return .{
        nvptx.math.mulF32(.nearest_even, .{ .ftz = true }, a[0], b[0]),
        nvptx.math.mulF32(.nearest_even, .{ .ftz = true }, a[1], b[1]),
    };
}

pub inline fn fmaFtz(comptime rounding: nvptx.math.Rounding, a: Pair, b: Pair, c: Pair) Pair {
    if (packed_instructions) return nvptx.math.fmaF32x2(rounding, true, a, b, c);
    return .{
        nvptx.math.fmaF32(rounding, .{ .ftz = true }, a[0], b[0], c[0]),
        nvptx.math.fmaF32(rounding, .{ .ftz = true }, a[1], b[1], c[1]),
    };
}
