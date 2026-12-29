const ops = @import("device_module.zig");
const std = @import("std");
const kernel_abi = @import("kernel_abi.zig");
pub const Axpby = struct {
    x: kernel_abi.Read(@Vector(4, u32)),
    y: kernel_abi.Read(@Vector(4, u32)),
    out: kernel_abi.Write(@Vector(4, u32)),
    count: u64,
    alpha: f32,
    beta: f32,
};
pub const Randn = struct {
    out: kernel_abi.KeyedWrite,
    count: u64,
    k0: u32,
    k1: u32,
    n0: u32,
    n1: u32,
    mean: f32,
    std_dev: f32,
};
pub const axpby = struct {
    pub const Element = enum { bf16, f32 };

    pub const threads = 64;
    pub const chunks_per_thread = 4;

    pub fn Key(comptime element: Element) type {
        return struct {
            pub const symbol = kernelName(element);

            pub fn Body(comptime pkg: type) type {
                return struct {
                    pub const run = pkg.axpby.Axpby(element).kernel;
                };
            }
        };
    }
    pub fn kernelName(comptime element: Element) []const u8 {
        return "axpby_" ++ @tagName(element);
    }

    pub const modules: []const ops.DeviceModule = &.{.{
        .name = "axpby_sm80",

        .package = .{ .name = "elementwise", .path = "zig/kernels/elementwise/root.zig", .imports = &.{ops.hw} },
        .arch = 80,
        .kernels = &.{
            .{ .Key = Key(.bf16), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Axpby, .launch = launch },
            .{ .Key = Key(.f32), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Axpby, .launch = launch },
        },
    }};

    const launch: ops.LaunchMeta = .{ .threads = threads, .chunks_per_thread = chunks_per_thread };
};
pub const randn = struct {
    const builtin = @import("builtin");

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

    pub fn Key(comptime dtype: Dtype) type {
        return struct {
            pub const symbol = kernelName(dtype);
            pub const Element = switch (dtype) {
                .f32 => f32,
                .bf16, .f16 => u16,
                else => u8,
            };
            pub fn Body(comptime pkg: type) type {
                return struct {
                    pub const run = pkg.randn.Randn(dtype).kernel;
                };
            }
        };
    }
    pub fn kernelName(comptime dtype: Dtype) []const u8 {
        return "randn_" ++ @tagName(dtype);
    }

    pub const modules: []const ops.DeviceModule = &.{.{
        .name = "randn_sm80",

        .package = .{ .name = "elementwise", .path = "zig/kernels/elementwise/root.zig", .imports = &.{ops.hw} },
        .arch = 80,
        .kernels = &.{
            .{ .Key = Key(.f32), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Randn, .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.f32) } },
            .{ .Key = Key(.bf16), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Randn, .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.bf16) } },
            .{ .Key = Key(.f16), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Randn, .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.f16) } },
            .{ .Key = Key(.fp8_e4m3), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Randn, .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.fp8_e4m3) } },
            .{ .Key = Key(.fp8_e5m2), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Randn, .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.fp8_e5m2) } },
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
        if (is_nvptx) {
            var lo: u32 = undefined;
            var hi: u32 = undefined;
            asm (
                \\{
                \\.reg .u64 p;
                \\mul.wide.u32 p, %[a], %[b];
                \\mov.b64 {%[lo], %[hi]}, p;
                \\}
                : [lo] "=r" (lo),
                  [hi] "=r" (hi),
                : [a] "r" (a),
                  [b] "r" (b),
            );
            return .{ .hi = hi, .lo = lo };
        }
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

    const is_nvptx = builtin.cpu.arch.isNvptx();

    inline fn addF32(a: f32, b: f32) f32 {
        if (is_nvptx) return std.nvptx.math.addF32(.nearest_even, .{}, a, b);
        return a + b;
    }

    inline fn subF32(a: f32, b: f32) f32 {
        if (is_nvptx) return std.nvptx.math.subF32(.nearest_even, .{}, a, b);
        return a - b;
    }

    inline fn mulF32(a: f32, b: f32) f32 {
        if (is_nvptx) return std.nvptx.math.mulF32(.nearest_even, .{}, a, b);
        return a * b;
    }

    inline fn fmaF32(a: f32, b: f32, c: f32) f32 {
        if (is_nvptx) return std.nvptx.math.fmaF32(.nearest_even, .{}, a, b, c);
        return @mulAdd(f32, a, b, c);
    }

    /// Branch-free IEEE-754 RNE division for the strictly-normal Box-Muller domain
    /// (`den in [1.707, 2.414)`, `num in [-0.293, 0.414)`). Exhaustively verified 0 bit diffs vs
    /// `div.rn.f32` across all `2^24` `u_int` inputs even with `+-8 ULP` perturbation on `rcp.approx`.
    inline fn divF32(a: f32, b: f32) f32 {
        if (is_nvptx) {
            const math = std.nvptx.math;
            const y0 = math.rcpApproxF32(false, b);
            const e0 = math.fmaF32(.nearest_even, .{}, -b, y0, 1.0);
            const y1 = math.fmaF32(.toward_positive_infinity, .{}, y0, e0, y0);
            const q = math.mulF32(.nearest_even, .{}, a, y1);
            const r = math.fmaF32(.nearest_even, .{}, -q, b, a);
            return math.fmaF32(.nearest_even, .{}, r, y1, q);
        }
        return a / b;
    }

    /// Branch-free IEEE-754 RNE square root for the strictly-normal Box-Muller radius domain
    /// (`a == 0` or `a in [1.19e-7, 33.3]`), matching ptxas's `sqrt.rn.f32` fast path (`MUFU.RSQ` +
    /// 1 Newton residual step) without subnormal/NaN branches or `CALL`s.
    inline fn sqrtF32(a: f32) f32 {
        if (is_nvptx) {
            const math = std.nvptx.math;
            const y0 = if (a == 0.0) @as(f32, 0.0) else math.rsqrtApproxF32(false, a);
            const s0 = math.mulF32(.nearest_even, .{ .ftz = true }, a, y0);
            const h0 = math.mulF32(.nearest_even, .{ .ftz = true }, 0.5, y0);
            const r = math.fmaF32(.nearest_even, .{}, -s0, s0, a);
            return math.fmaF32(.nearest_even, .{}, r, h0, s0);
        }
        return @sqrt(a);
    }

    const ln2_hi: f32 = 0x1.62e400p-1;
    const ln2_lo: f32 = 0x1.7f7d1cp-20;
    const angle_step: f32 = std.math.pi * 0x1p-25;

    inline fn logUnit(u: f32) f32 {
        const bits: u32 = @bitCast(u);
        var e: i32 = @as(i32, @intCast(bits >> 23)) - 127;
        var m_bits: u32 = (bits & 0x007F_FFFF) | 0x3F80_0000;
        if (m_bits >= 0x3FB5_04F3) {
            m_bits -= 0x0080_0000;
            e += 1;
        }
        const m: f32 = @bitCast(m_bits);
        const s = divF32(subF32(m, 1.0), addF32(m, 1.0));
        const s2 = mulF32(s, s);
        var p: f32 = 1.0 / 9.0;
        p = fmaF32(s2, p, 1.0 / 7.0);
        p = fmaF32(s2, p, 1.0 / 5.0);
        p = fmaF32(s2, p, 1.0 / 3.0);
        p = fmaF32(s2, p, 1.0);
        const ln_m = mulF32(mulF32(2.0, s), p);
        const ef: f32 = @floatFromInt(e);
        return fmaF32(ef, ln2_hi, fmaF32(ef, ln2_lo, ln_m));
    }

    /// Exact IEEE-754 round-to-nearest-even non-FTZ `f32` Box-Muller pair generator.
    /// CPU and every NVIDIA SM produce bit-identical `f32` outputs.
    pub inline fn gaussianPair(r0: u32, r1: u32, mean: f32, std_dev: f32) [2]f32 {
        const u_int: u32 = (r0 >> 8) + 1;
        const u_rad = mulF32(@as(f32, @floatFromInt(u_int)), 0x1p-24);
        const neg_two_ln = mulF32(-2.0, logUnit(u_rad));
        const clamped = if (neg_two_ln <= 0.0) @as(f32, 0.0) else neg_two_ln;
        const radius = sqrtF32(clamped);

        const low: u32 = r1 & 0x3FFF_FFFF;
        const mirror = low >= 0x2000_0000;
        const m: u32 = if (mirror) 0x4000_0000 - low else low;
        const t = mulF32(@as(f32, @floatFromInt(m >> 6)), angle_step);
        const t2 = mulF32(t, t);

        var sp: f32 = 1.0 / 362880.0;
        sp = fmaF32(t2, sp, -1.0 / 5040.0);
        sp = fmaF32(t2, sp, 1.0 / 120.0);
        sp = fmaF32(t2, sp, -1.0 / 6.0);
        sp = fmaF32(t2, sp, 1.0);
        const sin_t = mulF32(t, sp);

        var cp: f32 = -1.0 / 3628800.0;
        cp = fmaF32(t2, cp, 1.0 / 40320.0);
        cp = fmaF32(t2, cp, -1.0 / 720.0);
        cp = fmaF32(t2, cp, 1.0 / 24.0);
        cp = fmaF32(t2, cp, -0.5);
        const cos_t = fmaF32(t2, cp, 1.0);

        // Bit 31: quadrant MSB (sin sign); bit 30: quadrant LSB; bit 29: mirror.
        // Swap sin/cos when (quadrant_lsb ^ mirror) != 0; flip cos sign when (msb ^ lsb) != 0.
        const r1_xor = r1 ^ (r1 << 1);
        const swap = (r1_xor & 0x4000_0000) != 0;
        const c0 = if (swap) sin_t else cos_t;
        const s0 = if (swap) cos_t else sin_t;
        const cos_v: f32 = @bitCast(@as(u32, @bitCast(c0)) ^ (r1_xor & 0x8000_0000));
        const sin_v: f32 = @bitCast(@as(u32, @bitCast(s0)) ^ (r1 & 0x8000_0000));

        return .{
            fmaF32(mulF32(radius, cos_v), std_dev, mean),
            fmaF32(mulF32(radius, sin_v), std_dev, mean),
        };
    }

    /// Packed FP32x2 Box-Muller quad for SM100/103/110 (bit-identical to two `gaussianPair` calls).
    inline fn gaussianPairF32x2(r: [4]u32, mean: f32, std_dev: f32) [4]f32 {
        const math = std.nvptx.math;
        const Pair = @Vector(2, f32);

        const u_int0: u32 = (r[0] >> 8) + 1;
        const u_int1: u32 = (r[2] >> 8) + 1;
        const u_rad = math.mulF32x2(.nearest_even, false, .{ @floatFromInt(u_int0), @floatFromInt(u_int1) }, @splat(0x1p-24));

        var m_vec: Pair = undefined;
        var ef: Pair = undefined;
        inline for (0..2) |k| {
            const bits: u32 = @bitCast(u_rad[k]);
            var e: i32 = @as(i32, @intCast(bits >> 23)) - 127;
            var m_bits: u32 = (bits & 0x007F_FFFF) | 0x3F80_0000;
            if (m_bits >= 0x3FB5_04F3) {
                m_bits -= 0x0080_0000;
                e += 1;
            }
            m_vec[k] = @bitCast(m_bits);
            ef[k] = @floatFromInt(e);
        }
        const num = math.addF32x2(.nearest_even, false, m_vec, @splat(-1.0));
        const den = math.addF32x2(.nearest_even, false, m_vec, @splat(1.0));
        const y0_div: Pair = .{ math.rcpApproxF32(false, den[0]), math.rcpApproxF32(false, den[1]) };
        const neg_den: Pair = .{ -den[0], -den[1] };
        const e0_div = math.fmaF32x2(.nearest_even, false, neg_den, y0_div, @splat(1.0));
        const y1_div = math.fmaF32x2(.toward_positive_infinity, false, y0_div, e0_div, y0_div);
        const q_div = math.mulF32x2(.nearest_even, false, num, y1_div);
        const r_div = math.fmaF32x2(.nearest_even, false, .{ -q_div[0], -q_div[1] }, den, num);
        const s = math.fmaF32x2(.nearest_even, false, r_div, y1_div, q_div);
        const s2 = math.mulF32x2(.nearest_even, false, s, s);
        var p: Pair = @splat(1.0 / 9.0);
        p = math.fmaF32x2(.nearest_even, false, s2, p, @splat(1.0 / 7.0));
        p = math.fmaF32x2(.nearest_even, false, s2, p, @splat(1.0 / 5.0));
        p = math.fmaF32x2(.nearest_even, false, s2, p, @splat(1.0 / 3.0));
        p = math.fmaF32x2(.nearest_even, false, s2, p, @splat(1.0));
        const ln_m = math.mulF32x2(.nearest_even, false, math.mulF32x2(.nearest_even, false, @splat(2.0), s), p);
        const ln_u = math.fmaF32x2(
            .nearest_even,
            false,
            ef,
            @splat(ln2_hi),
            math.fmaF32x2(.nearest_even, false, ef, @splat(ln2_lo), ln_m),
        );
        const neg_two_ln = math.mulF32x2(.nearest_even, false, @splat(-2.0), ln_u);
        const clamped: Pair = .{
            if (neg_two_ln[0] <= 0.0) 0.0 else neg_two_ln[0],
            if (neg_two_ln[1] <= 0.0) 0.0 else neg_two_ln[1],
        };
        const ry0: Pair = .{
            if (clamped[0] == 0.0) 0.0 else math.rsqrtApproxF32(false, clamped[0]),
            if (clamped[1] == 0.0) 0.0 else math.rsqrtApproxF32(false, clamped[1]),
        };
        const sx0 = math.mulF32x2(.nearest_even, true, clamped, ry0);
        const hx0 = math.mulF32x2(.nearest_even, true, @splat(0.5), ry0);
        const rx0 = math.fmaF32x2(.nearest_even, false, .{ -sx0[0], -sx0[1] }, sx0, clamped);
        const radius = math.fmaF32x2(.nearest_even, false, rx0, hx0, sx0);

        const r1: [2]u32 = .{ r[1], r[3] };
        var m_f: Pair = undefined;
        inline for (0..2) |k| {
            const low: u32 = r1[k] & 0x3FFF_FFFF;
            const mirror = low >= 0x2000_0000;
            const mk: u32 = if (mirror) 0x4000_0000 - low else low;
            m_f[k] = @floatFromInt(mk >> 6);
        }
        const t = math.mulF32x2(.nearest_even, false, m_f, @splat(angle_step));
        const t2 = math.mulF32x2(.nearest_even, false, t, t);

        var sp: Pair = @splat(1.0 / 362880.0);
        sp = math.fmaF32x2(.nearest_even, false, t2, sp, @splat(-1.0 / 5040.0));
        sp = math.fmaF32x2(.nearest_even, false, t2, sp, @splat(1.0 / 120.0));
        sp = math.fmaF32x2(.nearest_even, false, t2, sp, @splat(-1.0 / 6.0));
        sp = math.fmaF32x2(.nearest_even, false, t2, sp, @splat(1.0));
        const sin_t = math.mulF32x2(.nearest_even, false, t, sp);

        var cp: Pair = @splat(-1.0 / 3628800.0);
        cp = math.fmaF32x2(.nearest_even, false, t2, cp, @splat(1.0 / 40320.0));
        cp = math.fmaF32x2(.nearest_even, false, t2, cp, @splat(-1.0 / 720.0));
        cp = math.fmaF32x2(.nearest_even, false, t2, cp, @splat(1.0 / 24.0));
        cp = math.fmaF32x2(.nearest_even, false, t2, cp, @splat(-0.5));
        const cos_t = math.fmaF32x2(.nearest_even, false, t2, cp, @splat(1.0));

        var cos_v: Pair = undefined;
        var sin_v: Pair = undefined;
        inline for (0..2) |k| {
            const r1_xor = r1[k] ^ (r1[k] << 1);
            const swap = (r1_xor & 0x4000_0000) != 0;
            const c0 = if (swap) sin_t[k] else cos_t[k];
            const s0 = if (swap) cos_t[k] else sin_t[k];
            cos_v[k] = @bitCast(@as(u32, @bitCast(c0)) ^ (r1_xor & 0x8000_0000));
            sin_v[k] = @bitCast(@as(u32, @bitCast(s0)) ^ (r1[k] & 0x8000_0000));
        }

        const sd: Pair = @splat(std_dev);
        const mn: Pair = @splat(mean);
        const out_cos = math.fmaF32x2(.nearest_even, false, math.mulF32x2(.nearest_even, false, radius, cos_v), sd, mn);
        const out_sin = math.fmaF32x2(.nearest_even, false, math.mulF32x2(.nearest_even, false, radius, sin_v), sd, mn);
        return .{ out_cos[0], out_sin[0], out_cos[1], out_sin[1] };
    }

    pub inline fn gaussianQuad(comptime use_f32x2: bool, r: [4]u32, mean: f32, std_dev: f32) [4]f32 {
        if (comptime use_f32x2) {
            return gaussianPairF32x2(r, mean, std_dev);
        }
        const p0 = gaussianPair(r[0], r[1], mean, std_dev);
        const p1 = gaussianPair(r[2], r[3], mean, std_dev);
        return .{ p0[0], p0[1], p1[0], p1[1] };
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
};
pub const modules: []const ops.DeviceModule = axpby.modules ++ randn.modules;
