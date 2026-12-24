//! Shared FP8 pack quantization helpers used across pack quantizers and fused GEMM/GLU kernels.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const bf16 = @import("bf16.zig");
const fp8 = @import("fp8.zig");
const pair = @import("pair.zig");

pub const ScaleFormat = configs.ops.ScaleFormat;
pub const Element = configs.ops.fp8_pack.Element;
pub const chunk_values = configs.ops.fp8_pack.chunk_values;
pub const Words = @Vector(4, u32);
pub const Values = [chunk_values]f32;

const e8m0_one = 127;
const e8m0_max = 254;
const inv_448: f32 = @bitCast(@as(u32, 0x3b12_4925));
const min_group_scale: f32 = @bitCast(@as(u32, 0x0da2_4260));

/// `cvt.rn.satfinite.e4m3x2.f32` clamps magnitudes above 448 to 448 (PTX ISA 9.7.10.24).
pub inline fn codesOf(quotients: Values) Words {
    var codes: Words = undefined;
    inline for (0..4) |word| {
        const four = quotients[word * 4 ..][0..4];
        codes[word] = @backingInt(nvptx.E4m3x4.fromF32(four[0], four[1], four[2], four[3]));
    }
    return codes;
}

pub inline fn scaledCodes(values: Values, factor: f32) Words {
    var quotients: Values = undefined;
    inline for (&quotients, values) |*quotient, value| {
        quotient.* = nvptx.math.mulF32(.nearest_even, .{}, value, factor);
    }
    return codesOf(quotients);
}

/// Returns `packs.e8m0_ceil(amax * fp32(1 / 448))`, or 127 for a zero `amax`.
pub inline fn e8m0Of(amax: f32) u8 {
    const bits: u32 = @bitCast(nvptx.math.mulF32(.nearest_even, .{}, amax, inv_448));
    const exponent = (bits >> 23) & 0xff;
    const byte = @min(exponent + @intFromBool(bits & 0x7f_ffff != 0), e8m0_max);
    return if (amax == 0) e8m0_one else @intCast(byte);
}

pub fn Scaling(comptime format: ScaleFormat) type {
    return struct {
        scale: fp8.Scale(format),
        factor: f32,

        pub inline fn init(amax: f32) @This() {
            switch (format) {
                .e8m0 => {
                    const byte = e8m0Of(amax);
                    return .{ .scale = byte, .factor = fp8.e8m0ToF32(e8m0_max - byte) };
                },
                .f32 => {
                    const product = nvptx.math.mulF32(.nearest_even, .{}, amax, inv_448);
                    const scale = fp8.maxNan(product, min_group_scale);
                    return .{
                        .scale = scale,
                        .factor = nvptx.math.rcpF32(.nearest_even, false, scale),
                    };
                },
            }
        }
    };
}

/// Returns the scale `round(max(amax, round(1e-12)) * fp32(1 / 448))` of a row, where `round`
/// rounds to the element type.
pub inline fn rowScale(comptime element: Element, amax: f32) f32 {
    const amax_min: f32 = @bitCast(@as(u32, switch (element) {
        .bf16 => 0x2b8d_0000,
        .f32 => 0x2b8c_bccc,
    }));
    const scale = nvptx.math.mulF32(.nearest_even, .{}, fp8.maxNan(amax, amax_min), inv_448);
    return if (element == .bf16) bf16.toF32(@truncate(bf16.pack(scale, scale))) else scale;
}

/// Divides each value by the scale of `divisor` with correct rounding.
pub inline fn dividedCodes(divisor: fp8.Divisor, values: Values) Words {
    var pairs: [chunk_values / 2]pair.Pair = undefined;
    inline for (&pairs, 0..) |*p, index| p.* = .{ values[2 * index], values[2 * index + 1] };
    const quotients = divisor.divideAllUnbounded(chunk_values / 2, pairs);
    var flat: Values = undefined;
    inline for (quotients, 0..) |q, index| {
        flat[2 * index] = q[0];
        flat[2 * index + 1] = q[1];
    }
    return codesOf(flat);
}
