const std = @import("std");
const ops = @import("root.zig");

pub const Dtype = enum(u8) {
    f32 = 0,
    bf16 = 1,
    f16 = 2,
    fp8_e4m3 = 3,
    fp8_e5m2 = 4,
};

pub const threads: u32 = 256;
pub const quads_per_thread: u32 = 1;

pub fn quadsPerThread(dtype: Dtype) u32 {
    return switch (dtype) {
        .f32 => 1,
        .bf16, .f16 => 2,
        .fp8_e4m3, .fp8_e5m2 => 4,
    };
}

pub fn kernelName(comptime dtype: Dtype) []const u8 {
    return "randn_" ++ @tagName(dtype);
}

pub const modules: []const ops.Module = &.{.{
    .name = "randn_sm80",
    .source = "randn",
    .export_path = "zig/kernels/exports/sm80/randn.zig",
    .family = .elementwise,
    .arch = 80,
    .kernels = &.{
        .{ .name = kernelName(.f32), .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.f32) } },
        .{ .name = kernelName(.bf16), .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.bf16) } },
        .{ .name = kernelName(.f16), .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.f16) } },
        .{ .name = kernelName(.fp8_e4m3), .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.fp8_e4m3) } },
        .{ .name = kernelName(.fp8_e5m2), .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.fp8_e5m2) } },
    },
}};

pub const Seed = struct {
    k0: u32,
    k1: u32,
    n0: u32,
    n1: u32,
};

fn splitmix64(x: u64) u64 {
    var z = x +% 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

/// Derives an independent 128-bit Philox key and stream nonce from `(key, dims)`.
/// Dtype is intentionally excluded so identical `(key, dims)` round the same `f32` samples.
pub fn deriveSeed(key: u64, dims: []const i64) Seed {
    var h: u64 = splitmix64(key);
    h = splitmix64(h ^ @as(u64, dims.len));
    for (dims, 0..) |d, i| {
        const d_bits: u64 = @bitCast(d);
        h = splitmix64(h ^ splitmix64(d_bits +% @as(u64, i) *% 0xD6E8_FEB8_6659_FD93));
    }
    const lo = splitmix64(h ^ 0xA076_1D64_78BD_642F);
    const hi = splitmix64(h ^ 0xE703_7ED1_A0B4_28DB);
    return .{
        .k0 = @truncate(lo),
        .k1 = @truncate(lo >> 32),
        .n0 = @truncate(hi),
        .n1 = @truncate(hi >> 32),
    };
}

const philox_m0: u32 = 0xD251_1F53;
const philox_m1: u32 = 0xCD9E_8D57;
const philox_w0: u32 = 0x9E37_79B9;
const philox_w1: u32 = 0xBB67_AE85;

inline fn mulHiLo(a: u32, b: u32) struct { hi: u32, lo: u32 } {
    const p: u64 = @as(u64, a) * @as(u64, b);
    return .{ .hi = @truncate(p >> 32), .lo = @truncate(p) };
}

/// Standard Salmon et al. (SC11) 10-round Philox4x32-10 bijection.
pub inline fn philox4x32(counter: [4]u32, key: [2]u32) [4]u32 {
    var ctr = counter;
    var k = key;
    inline for (0..10) |round| {
        const p0 = mulHiLo(philox_m0, ctr[0]);
        const p1 = mulHiLo(philox_m1, ctr[2]);
        ctr = .{
            p1.hi ^ ctr[1] ^ k[0],
            p1.lo,
            p0.hi ^ ctr[3] ^ k[1],
            p0.lo,
        };
        if (round < 9) {
            k[0] +%= philox_w0;
            k[1] +%= philox_w1;
        }
    }
    return ctr;
}

/// Exact IEEE-754 round-to-nearest-even non-FTZ `f32` Box-Muller generator parameterized by `Math`.
/// `Math` must supply `add`, `sub`, `mul`, `fma`, `div`, and `sqrt` with exact RNE non-FTZ semantics
/// so CPU and every NVIDIA SM produce bit-identical `f32` outputs.
pub fn Gaussian(comptime Math: type) type {
    const ln2_hi: f32 = 0x1.62e400p-1;
    const ln2_lo: f32 = 0x1.7f7d1cp-20;
    const angle_step: f32 = std.math.pi * 0x1p-25;

    return struct {
        inline fn logUnit(u: f32) f32 {
            const bits: u32 = @bitCast(u);
            var e: i32 = @as(i32, @intCast(bits >> 23)) - 127;
            var m_bits: u32 = (bits & 0x007F_FFFF) | 0x3F80_0000;
            if (m_bits >= 0x3FB5_04F3) {
                m_bits -= 0x0080_0000;
                e += 1;
            }
            const m: f32 = @bitCast(m_bits);
            const s = Math.div(Math.sub(m, 1.0), Math.add(m, 1.0));
            const s2 = Math.mul(s, s);
            var p: f32 = 1.0 / 9.0;
            p = Math.fma(s2, p, 1.0 / 7.0);
            p = Math.fma(s2, p, 1.0 / 5.0);
            p = Math.fma(s2, p, 1.0 / 3.0);
            p = Math.fma(s2, p, 1.0);
            const ln_m = Math.mul(Math.mul(2.0, s), p);
            const ef: f32 = @floatFromInt(e);
            return Math.fma(ef, ln2_hi, Math.fma(ef, ln2_lo, ln_m));
        }

        pub inline fn pair(r0: u32, r1: u32, mean: f32, std_dev: f32) [2]f32 {
            const u_int: u32 = (r0 >> 8) + 1;
            const u_rad = Math.mul(@as(f32, @floatFromInt(u_int)), 0x1p-24);
            const neg_two_ln = Math.mul(-2.0, logUnit(u_rad));
            const clamped = if (neg_two_ln <= 0.0) @as(f32, 0.0) else neg_two_ln;
            const radius = Math.sqrt(clamped);

            const low: u32 = r1 & 0x3FFF_FFFF;
            const mirror = low >= 0x2000_0000;
            const m: u32 = if (mirror) 0x4000_0000 - low else low;
            const t = Math.mul(@as(f32, @floatFromInt(m >> 6)), angle_step);
            const t2 = Math.mul(t, t);

            var sp: f32 = 1.0 / 362880.0;
            sp = Math.fma(t2, sp, -1.0 / 5040.0);
            sp = Math.fma(t2, sp, 1.0 / 120.0);
            sp = Math.fma(t2, sp, -1.0 / 6.0);
            sp = Math.fma(t2, sp, 1.0);
            const sin_t = Math.mul(t, sp);

            var cp: f32 = -1.0 / 3628800.0;
            cp = Math.fma(t2, cp, 1.0 / 40320.0);
            cp = Math.fma(t2, cp, -1.0 / 720.0);
            cp = Math.fma(t2, cp, 1.0 / 24.0);
            cp = Math.fma(t2, cp, -0.5);
            const cos_t = Math.fma(t2, cp, 1.0);

            // Bit 31: quadrant MSB (sin sign); bit 30: quadrant LSB; bit 29: mirror.
            // Swap sin/cos when (quadrant_lsb ^ mirror) != 0; flip cos sign when (msb ^ lsb) != 0.
            const r1_xor = r1 ^ (r1 << 1);
            const swap = (r1_xor & 0x4000_0000) != 0;
            const c0 = if (swap) sin_t else cos_t;
            const s0 = if (swap) cos_t else sin_t;
            const cos_v: f32 = @bitCast(@as(u32, @bitCast(c0)) ^ (r1_xor & 0x8000_0000));
            const sin_v: f32 = @bitCast(@as(u32, @bitCast(s0)) ^ (r1 & 0x8000_0000));

            return .{
                Math.fma(Math.mul(radius, cos_v), std_dev, mean),
                Math.fma(Math.mul(radius, sin_v), std_dev, mean),
            };
        }

        pub inline fn quad(r: [4]u32, mean: f32, std_dev: f32) [4]f32 {
            const p0 = pair(r[0], r[1], mean, std_dev);
            const p1 = pair(r[2], r[3], mean, std_dev);
            return .{ p0[0], p0[1], p1[0], p1[1] };
        }
    };
}

/// Exact IEEE-754 RNE `f32 -> bf16` bit conversion (matching `cvt.rn.bf16.f32`).
pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return 0x7FC0;
    const rounding_bias: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @intCast((bits +% rounding_bias) >> 16);
}

/// Exact IEEE-754 RNE `f32 -> f16` bit conversion (matching `cvt.rn.f16.f32`).
pub inline fn f32ToF16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const sign: u16 = @intCast((bits >> 16) & 0x8000);
    const exp: i32 = @intCast((bits >> 23) & 0xFF);
    const mant: u32 = bits & 0x007F_FFFF;

    if (exp == 255) {
        return if (mant != 0) sign | 0x7E00 else sign | 0x7C00;
    }
    const new_exp: i32 = exp - 112;
    if (new_exp >= 31) return sign | 0x7C00;
    if (new_exp >= 1) {
        const out_exp_mant: u32 = (@as(u32, @intCast(new_exp)) << 10) | (mant >> 13);
        const rem: u32 = mant & 0x1FFF;
        const inc: u32 = @intFromBool(rem > 0x1000 or (rem == 0x1000 and (out_exp_mant & 1) != 0));
        return sign | @as(u16, @intCast(out_exp_mant + inc));
    }
    if (new_exp < -10) return sign;
    const shift: u5 = @intCast(14 - new_exp);
    const sig: u32 = mant | 0x0080_0000;
    const sub: u32 = sig >> shift;
    const rem_mask: u32 = (@as(u32, 1) << shift) - 1;
    const half: u32 = @as(u32, 1) << (shift - 1);
    const rem: u32 = sig & rem_mask;
    const inc: u32 = @intFromBool(rem > half or (rem == half and (sub & 1) != 0));
    return sign | @as(u16, @intCast(sub + inc));
}

/// Exact OCP E4M3FN RNE with `satfinite` clamping (matching `cvt.rn.satfinite.e4m3x2.f32`).
pub inline fn f32ToFp8E4m3(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const exp: i32 = @intCast((bits >> 23) & 0xFF);
    const mant: u32 = bits & 0x007F_FFFF;

    if (exp == 255) {
        return if (mant != 0) sign | 0x7F else sign | 0x7E;
    }
    const new_exp: i32 = exp - 120;
    if (new_exp > 15) return sign | 0x7E;
    if (new_exp >= 1) {
        const out_exp_mant: u32 = (@as(u32, @intCast(new_exp)) << 3) | (mant >> 20);
        const rem: u32 = mant & 0x000F_FFFF;
        const inc: u32 = @intFromBool(rem > 0x0008_0000 or (rem == 0x0008_0000 and (out_exp_mant & 1) != 0));
        return sign | @as(u8, @intCast(@min(out_exp_mant + inc, 0x7E)));
    }
    if (new_exp < -3) return sign;
    const shift: u5 = @intCast(21 - new_exp);
    const sig: u32 = mant | 0x0080_0000;
    const sub: u32 = sig >> shift;
    const rem_mask: u32 = (@as(u32, 1) << shift) - 1;
    const half: u32 = @as(u32, 1) << (shift - 1);
    const rem: u32 = sig & rem_mask;
    const inc: u32 = @intFromBool(rem > half or (rem == half and (sub & 1) != 0));
    return sign | @as(u8, @intCast(sub + inc));
}

/// Exact OCP E5M2 RNE with `satfinite` clamping (matching `cvt.rn.satfinite.e5m2x2.f32`).
pub inline fn f32ToFp8E5m2(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const exp: i32 = @intCast((bits >> 23) & 0xFF);
    const mant: u32 = bits & 0x007F_FFFF;

    if (exp == 255) {
        return if (mant != 0) sign | 0x7F else sign | 0x7B;
    }
    const new_exp: i32 = exp - 112;
    if (new_exp >= 31) return sign | 0x7B;
    if (new_exp >= 1) {
        const out_exp_mant: u32 = (@as(u32, @intCast(new_exp)) << 2) | (mant >> 21);
        const rem: u32 = mant & 0x001F_FFFF;
        const inc: u32 = @intFromBool(rem > 0x0010_0000 or (rem == 0x0010_0000 and (out_exp_mant & 1) != 0));
        return sign | @as(u8, @intCast(@min(out_exp_mant + inc, 0x7B)));
    }
    if (new_exp < -2) return sign;
    const shift: u5 = @intCast(22 - new_exp);
    const sig: u32 = mant | 0x0080_0000;
    const sub: u32 = sig >> shift;
    const rem_mask: u32 = (@as(u32, 1) << shift) - 1;
    const half: u32 = @as(u32, 1) << (shift - 1);
    const rem: u32 = sig & rem_mask;
    const inc: u32 = @intFromBool(rem > half or (rem == half and (sub & 1) != 0));
    return sign | @as(u8, @intCast(sub + inc));
}
