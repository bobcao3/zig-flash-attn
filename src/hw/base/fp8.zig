//! The FP8 kernels divide the amax of the values that share a scale by 448 to derive the scale.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const warp = @import("warp.zig");
const bf16 = @import("bf16.zig");
const pair = @import("pair.zig");

pub const e4m3_max = 448;

pub const ScaleFormat = configs.device_spec.ScaleFormat;

pub const Codes = @Vector(2, u32);

const mantissa_bits = 23;
const mantissa_mask: u32 = (1 << mantissa_bits) - 1;
const sign_mask: u32 = 1 << 31;
const infinity_bits: u32 = 0x7f80_0000;
const smallest_e8m0_bits: u32 = 1 << (mantissa_bits - 1);
const e8m0_one = 127;
const e8m0_max = 254;
const e8m0_nan = 255;

pub fn Scale(comptime format: ScaleFormat) type {
    return switch (format) {
        .f32 => f32,
        .e8m0 => u8,
    };
}

/// Unlike `@max`, returns NaN for a NaN operand, as `torch.amax` does (PTX ISA 9.7.3.12).
pub inline fn maxNan(a: f32, b: f32) f32 {
    return asm ("max.NaN.f32 %[d], %[a], %[b];"
        : [d] "=f" (-> f32),
        : [a] "f" (a),
          [b] "f" (b),
    );
}

/// Unlike `@min`, returns NaN for a NaN operand (PTX ISA 9.7.3.11).
pub inline fn minNan(a: f32, b: f32) f32 {
    return asm ("min.NaN.f32 %[d], %[a], %[b];"
        : [d] "=f" (-> f32),
        : [a] "f" (a),
          [b] "f" (b),
    );
}

pub inline fn maxNanOverLanes(x: f32, comptime lanes: u32) f32 {
    var result = x;
    comptime var mask = lanes / 2;
    inline while (mask > 0) : (mask /= 2) result = maxNan(result, warp.shuffleXor(result, mask));
    return result;
}

pub inline fn amaxOf(values: anytype) f32 {
    var amax: f32 = 0;
    inline for (values) |value| amax = maxNan(amax, @abs(value));
    return amax;
}

pub inline fn scaleOf(comptime format: ScaleFormat, amax: f32) Scale(format) {
    const quotient = nvptx.math.divF32(.nearest_even, false, amax, e4m3_max);
    return switch (format) {
        .f32 => if (quotient == 0) 1 else quotient,
        .e8m0 => e8m0Of(quotient),
    };
}

/// Returns the byte of the least E8M0 value at or above a positive finite `quotient`, at most 254.
pub inline fn e8m0Of(quotient: f32) u8 {
    const magnitude = @as(u32, @bitCast(quotient)) & ~sign_mask;
    const exponent_rounded_up = @min((magnitude + mantissa_mask) >> mantissa_bits, e8m0_max);
    var byte: u32 = if (magnitude <= smallest_e8m0_bits) 0 else exponent_rounded_up;
    byte = if (magnitude == 0) e8m0_one else byte;
    byte = if (magnitude >= infinity_bits) e8m0_nan else byte;
    return @intCast(byte);
}

/// Returns `e8m0Of(amax / 448)` for an `amax` with a BF16 value, without the division. With
/// `amax = M * 2^(E - 127)`, the quotient is `(M / 1.75) * 2^(E - 135)`, so the least power of two at
/// or above it is `2^(E - 135)` when `M <= 1.75` and `2^(E - 134)` otherwise. No BF16 significand
/// lies close enough to 1.75 for the rounding of the quotient to change that. A comparison with
/// `e8m0Of` of the FP32 quotient over every BF16 value found no difference.
pub inline fn e8m0OfBf16Amax(amax: f32) u8 {
    const magnitude = @as(u32, @bitCast(amax)) & ~sign_mask;
    const exponent = magnitude >> mantissa_bits;
    const rounded = exponent + @intFromBool(magnitude & mantissa_mask > 0x60_0000);
    var byte: u32 = if (rounded > 8) rounded - 8 else 0;
    byte = if (magnitude == 0) e8m0_one else byte;
    byte = if (magnitude >= infinity_bits) e8m0_nan else byte;
    return @intCast(byte);
}

/// The same bit sets 2^-127 for zero and the quiet NaN bit for 255.
/// Select in u32 so each decode in a tensor-core inner loop is branchless.
inline fn e8m0Bits(byte: u8, comptime shift: u5) u32 {
    const b: u32 = byte;
    const bits = b << shift;
    return if (b -% 1 >= e8m0_max) bits | (@as(u32, 1) << (shift - 1)) else bits;
}

pub inline fn e8m0ToF32Fast(byte: u8) f32 {
    return @bitCast(e8m0Bits(byte, mantissa_bits));
}

pub inline fn e8m0ToBf16Fast(byte: u8) u16 {
    return @truncate(e8m0Bits(byte, 7));
}

/// The BF16 bits of `2^(127 - byte)`: the power-of-two factor that divides by E8M0 scale `byte`,
/// matching `e8m0ToF32Fast(if (byte == e8m0_nan) e8m0_nan else e8m0_max - byte)`.
pub inline fn e8m0Bf16Factor(byte: u8) u16 {
    const exponent = @as(u32, e8m0_max) -% byte;
    var bits: u32 = if (exponent == 0) 0x0040 else exponent << 7;
    bits = if (byte == e8m0_nan) 0x7fff else bits;
    return @truncate(bits);
}

/// The product `x * 2^(127 - byte)` rounds the exact quotient `x / 2^(byte - 127)`, and
/// `cvt.rn.satfinite.e4m3x2.f32` clamps magnitudes above 448 to 448 (PTX ISA 9.7.10.24).
pub inline fn quantize(comptime format: ScaleFormat, values: [8]f32, scale: Scale(format)) Codes {
    switch (format) {
        .f32 => {
            var quotients: [8]f32 = undefined;
            inline for (&quotients, values) |*quotient, value| {
                quotient.* = nvptx.math.divF32(.nearest_even, false, value, scale);
            }
            var codes: Codes = undefined;
            inline for (0..2) |word| {
                const four = quotients[word * 4 ..][0..4];
                codes[word] = @backingInt(nvptx.E4m3x4.fromF32(four[0], four[1], four[2], four[3]));
            }
            return codes;
        },
        .e8m0 => {
            const factor = e8m0ToF32Fast(if (scale == e8m0_nan) e8m0_nan else e8m0_max - scale);
            return swizzled.scaledCodes8(values, factor);
        },
    }
}

/// Returns the largest magnitude of the BF16 values in the words of `words`, or NaN when one of
/// them is NaN. `max.NaN.xorsign.abs.bf16x2` returns the larger magnitude of each pair of halves
/// with the XOR of their signs, or a canonical NaN (PTX ISA 9.7.4.8), so only the sign of the
/// result needs clearing.
/// Returns the larger magnitudes of the BF16 halves of `word` over groups of `lanes` lanes, with
/// garbage sign bits, or canonical NaN halves.
pub inline fn maxMagnitudesOverLanes(word: u32, comptime lanes: u32) u32 {
    var result = word;
    comptime var mask = lanes / 2;
    inline while (mask > 0) : (mask /= 2) {
        result = maxMagnitudes(result, warp.shuffleXor(result, mask));
    }
    return result;
}

/// Reduces 4 rows per warp (lanes `c, c+8, c+16, c+24`) in registers across packed BF16 pairs.
pub inline fn warpReduceCol4Bf16(chunk: bf16.Chunk) bf16.Chunk {
    var out: bf16.Chunk = undefined;
    inline for (0..4) |w| {
        var v = chunk[w];
        v = maxMagnitudes(v, warp.shuffleXor(v, 16));
        v = maxMagnitudes(v, warp.shuffleXor(v, 8));
        out[w] = v;
    }
    return out;
}

pub inline fn amaxOfBf16(words: anytype) f32 {
    const count = @typeInfo(@TypeOf(words)).vector.len;
    var amax: u32 = words[0];
    inline for (1..count) |index| amax = maxMagnitudes(amax, words[index]);
    amax = maxMagnitudes(amax, (amax >> 16) | (amax << 16));
    return @bitCast(amax & 0x7fff_0000);
}

pub inline fn amaxOfTwoBf16Chunks(w0: bf16.Chunk, w1: bf16.Chunk) f32 {
    const m0 = maxMagnitudes(maxMagnitudes(w0[0], w0[1]), maxMagnitudes(w0[2], w0[3]));
    const m1 = maxMagnitudes(maxMagnitudes(w1[0], w1[1]), maxMagnitudes(w1[2], w1[3]));
    var m = maxMagnitudes(m0, m1);
    m = maxMagnitudes(m, (m >> 16) | (m << 16));
    return @bitCast(m & 0x7fff_0000);
}

pub inline fn maxMagnitudes(a: u32, b: u32) u32 {
    nvptx.require("max.NaN.xorsign.abs.bf16x2", .{ .ptx = 72, .sm = .{ .base = 86 }, .threads = .thread });
    return asm ("max.NaN.xorsign.abs.bf16x2 %[d], %[a], %[b];"
        : [d] "=r" (-> u32),
        : [a] "r" (a),
          [b] "r" (b),
    );
}

/// Divides by a scale with the result of `div.rn.f32`. For a normal finite scale, the quotient
/// `q` of the correctly rounded reciprocal and the remainder `x - q * scale`, which one fma
/// computes exactly, give the correctly rounded quotient in one more fma (Markstein's theorem,
/// Handbook of Floating-Point Arithmetic, section 4.7). The remainder rounds toward negative
/// infinity, which changes no exact result but makes an exact cancellation -0, so that the
/// quotient of a zero keeps its sign. A remainder near the subnormal range can be inexact, so a
/// scale below 2^-64 and `x` are both multiplied by 2^100 first, which changes neither the quotient
/// nor its rounding. With `|x| <= 448 * scale`, only a subnormal `x` then yields an inexact
/// remainder, and its quotient below 2^-62 converts to an FP8 zero of the sign of `x` either way.
/// For an infinite or NaN scale, `x` times the reciprocal (0 or NaN) is the quotient.
pub const Divisor = struct {
    negative_scale: f32,
    reciprocal: f32,
    prescale: f32,
    finite: bool,

    const tiny = 0x1p-64;
    const lift = 0x1p100;

    pub inline fn init(scale: f32) Divisor {
        return withReciprocal(scale, reciprocalOf(scale));
    }

    /// Returns the reciprocal that `init(scale)` computes.
    pub inline fn reciprocalOf(scale: f32) f32 {
        const prescale: f32 = if (scale < tiny) lift else 1;
        return nvptx.math.rcpF32(.nearest_even, false, scale * prescale);
    }

    /// Returns `init(scale)` for the reciprocal `reciprocalOf(scale)` computed elsewhere.
    pub inline fn withReciprocal(scale: f32, reciprocal: f32) Divisor {
        const prescale: f32 = if (scale < tiny) lift else 1;
        return .{
            .negative_scale = -(scale * prescale),
            .reciprocal = reciprocal,
            .prescale = prescale,
            .finite = scale <= std.math.floatMax(f32),
        };
    }

    /// Returns the quotients of the pairs of `x`, choosing the method once for all of them.
    pub inline fn divideAll(divisor: Divisor, comptime count: usize, x: [count]pair.Pair) [count]pair.Pair {
        var quotients: [count]pair.Pair = undefined;
        const reciprocal: pair.Pair = @splat(divisor.reciprocal);
        if (!divisor.finite) {
            inline for (&quotients, x) |*quotient, values| quotient.* = pair.mul(values, reciprocal);
        } else if (divisor.prescale != 1) {
            const prescale: pair.Pair = @splat(divisor.prescale);
            inline for (&quotients, x) |*quotient, values| {
                quotient.* = divisor.correctedQuotient(pair.mul(values, prescale));
            }
        } else {
            inline for (&quotients, x) |*quotient, values| quotient.* = divisor.correctedQuotient(values);
        }
        return quotients;
    }

    /// Returns the quotients of the pairs of `x` for any `x`, also when a quotient exceeds the FP32
    /// range: where the uncorrected quotient is infinite, the correction would give NaN, so the
    /// infinite quotient stays, which `cvt.rn.satfinite` clamps to 448 as it clamps the infinite
    /// result of `div.rn.f32`.
    pub inline fn divideAllUnbounded(divisor: Divisor, comptime count: usize, x: [count]pair.Pair) [count]pair.Pair {
        if (!divisor.finite) return divisor.divideAll(count, x);
        const prescale: pair.Pair = @splat(divisor.prescale);
        const reciprocal: pair.Pair = @splat(divisor.reciprocal);
        var quotients: [count]pair.Pair = undefined;
        inline for (&quotients, x) |*quotient, values| {
            const lifted = pair.mul(values, prescale);
            const corrected = divisor.correctedQuotient(lifted);
            const first = pair.mul(lifted, reciprocal);
            inline for (0..2) |lane| {
                quotient[lane] = if (@abs(first[lane]) == std.math.inf(f32)) first[lane] else corrected[lane];
            }
        }
        return quotients;
    }

    /// Whether `divideAll` divides by this divisor with `correctedQuotient` alone.
    inline fn isPlain(divisor: Divisor) bool {
        return divisor.finite and divisor.prescale == 1;
    }

    /// Returns the codes of the quotients of the BF16 values of `words` for a divisor that
    /// `isPlain` accepts.
    inline fn plainCodes(divisor: Divisor, words: bf16.Chunk) Codes {
        var quotients: [4]pair.Pair = undefined;
        inline for (&quotients, 0..) |*quotient, word| {
            quotient.* = divisor.correctedQuotient(bf16.unpack(words[word]));
        }
        return packCodes(quotients);
    }

    inline fn correctedQuotient(divisor: Divisor, x: pair.Pair) pair.Pair {
        const reciprocal: pair.Pair = @splat(divisor.reciprocal);
        const quotient = pair.mul(x, reciprocal);
        const negative_scale: pair.Pair = @splat(divisor.negative_scale);
        const remainder = pair.fma(.toward_negative_infinity, quotient, negative_scale, x);
        return pair.fma(.nearest_even, remainder, reciprocal, quotient);
    }
};

/// Quantizes eight BF16 values with a tensorwise scale, which bounds no quotient, as `quantize`
/// quantizes their FP32 values.
pub const TensorwiseQuantizer = struct {
    divisor: Divisor,

    pub inline fn init(scale: f32) TensorwiseQuantizer {
        return .{ .divisor = .init(scale) };
    }

    /// Whether `plainCodes` gives the codes of values of at most the magnitude `amax`. With
    /// `amax` times the reciprocal finite, every uncorrected quotient is finite, so the correction
    /// gives no NaN, and a corrected quotient that rounds to infinity converts to 448 as every
    /// quotient above 448 does.
    pub inline fn isPlainUpTo(quantizer: TensorwiseQuantizer, amax: f32) bool {
        const divisor = quantizer.divisor;
        return divisor.isPlain() and amax * divisor.reciprocal <= std.math.floatMax(f32);
    }

    /// Returns `codes(words)` for values that `isPlainUpTo` accepts.
    pub inline fn plainCodes(quantizer: TensorwiseQuantizer, words: bf16.Chunk) Codes {
        return quantizer.divisor.plainCodes(words);
    }

    pub inline fn codes(quantizer: TensorwiseQuantizer, words: bf16.Chunk) Codes {
        var values: [4]pair.Pair = undefined;
        inline for (&values, 0..) |*value, word| value.* = bf16.unpack(words[word]);
        return packCodes(quantizer.divisor.divideAllUnbounded(4, values));
    }
};

/// Quantizes eight BF16 values with one scale, as `quantize` quantizes their FP32 values.
pub fn Quantizer(comptime format: ScaleFormat) type {
    return struct {
        divisor: if (format == .f32) Divisor else void,
        /// The FP32 factor, or with `bf16.mixed_fma` the BF16 factor in both halves of a word.
        factor: if (format == .e8m0) u32 else void,

        const Self = @This();

        /// The part of a quantizer that a work item computes from the scale and that other work
        /// items of the scale group can take with a shuffle: the reciprocal of an FP32 scale or the
        /// factor of an E8M0 scale.
        pub inline fn sharedPart(scale: Scale(format)) u32 {
            return switch (format) {
                .f32 => @bitCast(Divisor.reciprocalOf(scale)),
                .e8m0 => init(scale).factor,
            };
        }

        /// Returns `init(scale)` from the result of `sharedPart(scale)`.
        pub inline fn fromShared(scale: Scale(format), shared: u32) Self {
            return switch (format) {
                .f32 => .{ .divisor = .withReciprocal(scale, @bitCast(shared)), .factor = {} },
                .e8m0 => .{ .divisor = {}, .factor = shared },
            };
        }

        pub inline fn init(scale: Scale(format)) Self {
            return switch (format) {
                .f32 => .{ .divisor = .init(scale), .factor = {} },
                .e8m0 => .{ .divisor = {}, .factor = if (bf16.mixed_fma) bf16FactorOf(scale) else @bitCast(
                    e8m0ToF32Fast(if (scale == e8m0_nan) e8m0_nan else e8m0_max - scale),
                ) },
            };
        }

        /// Whether `plainCodes` gives the codes of this quantizer.
        pub inline fn isPlain(quantizer: Self) bool {
            return switch (format) {
                .f32 => quantizer.divisor.isPlain(),
                .e8m0 => true,
            };
        }

        /// Returns `codes(words)` for a quantizer that `isPlain` accepts, without the branches that
        /// choose the division method.
        pub inline fn plainCodes(quantizer: Self, words: bf16.Chunk) Codes {
            return switch (format) {
                .f32 => quantizer.divisor.plainCodes(words),
                .e8m0 => quantizer.codes(words),
            };
        }

        pub inline fn codes(quantizer: Self, words: bf16.Chunk) Codes {
            if (format == .e8m0 and bf16.mixed_fma) {
                return swizzled.quantizeBf16ChunkPerLane(words, @splat(quantizer.factor));
            }
            var values: [4]pair.Pair = undefined;
            inline for (&values, 0..) |*value, word| value.* = bf16.unpack(words[word]);
            var quotients: [4]pair.Pair = undefined;
            switch (format) {
                .f32 => quotients = quantizer.divisor.divideAll(4, values),
                .e8m0 => inline for (&quotients, values) |*quotient, value| {
                    quotient.* = pair.mul(value, @splat(@bitCast(quantizer.factor)));
                },
            }
            return packCodes(quotients);
        }

        /// The BF16 bits of `2^(127 - byte)` in both halves of a word: the factor that divides by the
        /// E8M0 scale `byte`, as `e8m0ToF32Fast` gives it in FP32.
        inline fn bf16FactorOf(byte: u8) u32 {
            return @as(u32, e8m0Bf16Factor(byte)) * 0x0001_0001;
        }
    };
}

pub inline fn packCodes(quotients: [4]pair.Pair) Codes {
    var result: Codes = undefined;
    inline for (0..2) |half| {
        const low = quotients[2 * half];
        const high = quotients[2 * half + 1];
        result[half] = @backingInt(nvptx.E4m3x4.fromF32(low[0], low[1], high[0], high[1]));
    }
    return result;
}

/// Bit-parallel 4-byte E4M3FN exponent decrement by `d` (`0..8`), dividing each finite E4M3 lane
/// by `2^d` without cross-byte borrows. Each byte is `[s:1 | exp:4 | man:3]` (bias 7):
/// - `exp > d` (normal stays normal): exact `exp' = exp - d`, sign and mantissa preserved.
/// - `exp == d` (normal becomes subnormal): `exp' = 0`, sign and mantissa preserved (`<= 0.5 * 2^-6` error).
/// - `exp < d` (includes `0` and subnormals): clamped cleanly to `0x00`.
/// For `d == 8` (MSB of the 4-bit exponent), `exp >= 8` iff bit 6 (`0x40`) is set and subtracting
/// 8 simply clears bit 6, requiring only 4 integer ops (`SHF`, `LOP3`, `IMAD`, `LOP3`).
/// Expects finite E4M3 codes (quantized inputs are always finite; NaN `0x7F`/`0xFF` is not preserved).
pub inline fn preshiftE4m3x4(x: u32, comptime d: u4) u32 {
    if (d == 0) return x;
    if (d == 8) {
        const keep = (x >> 6) & 0x0101_0101;
        // 0xBF preserves sign (bit 7), low exponent bits (5..3), and mantissa (2..0) while clearing bit 6.
        return x & (keep *% 0xBF);
    }
    comptime std.debug.assert(d <= 8);
    const d_rep: u32 = (@as(u32, d) << 3) * 0x0101_0101;
    // Bit 7 guard prevents borrows across byte lanes; `d_rep` has zero low 3 bits so mantissas pass through.
    const guarded = x | 0x8080_8080;
    const shifted = guarded -% d_rep;
    // Bit 7 of each byte in `shifted` is 1 iff `exp >= d`.
    const keep_bits = shifted & 0x8080_8080;
    // Expand per-byte bit 7 (0x80 or 0x00) into 7-bit magnitude mask (0x7F or 0x00).
    const mask_lo7 = keep_bits -% (keep_bits >> 7);
    return (x & keep_bits) | (shifted & mask_lo7);
}

/// Shared FP8/MXFP8 quantization helpers for `swizzled_128x4` scale-atom layouts
/// (used by standalone quantizers, GLU quantizers, and fused GEMM/GLU epilogues).
pub const swizzled = struct {
    pub const Element = configs.device_spec.SwizzledFp8Element;
    pub const chunk_values = configs.device_spec.swizzled_chunk_values;
    pub const Words = @Vector(4, u32);
    pub const Values = [chunk_values]f32;
    pub const atom_rows = 128;
    pub const atom_blocks = 4;
    pub const atom_bytes = 512;
    pub const e8m0_pad_word: u32 = @bitCast([4]u8{ e8m0_one, e8m0_one, e8m0_one, e8m0_one });

    const inv_448: f32 = @bitCast(@as(u32, 0x3b12_4925));

    pub inline fn storeE8m0PadQuad(
        scales: [*]allowzero addrspace(.global) u8,
        row: u32,
        atom_col: u32,
        atoms_per_row: u32,
    ) void {
        const dst: [*]allowzero addrspace(.global) u32 = @ptrCast(@alignCast(scales));
        const word_index = atomIndex(row, atom_col * atom_blocks, atoms_per_row) / atom_blocks;
        nvptx.cache.store(.{ .operator = .cache_streaming }, &dst[word_index], e8m0_pad_word);
    }

    /// A standalone quantizer treats padded blocks as all-zero input.
    pub inline fn paddingScale(comptime format: ScaleFormat) Scale(format) {
        return switch (format) {
            .e8m0 => e8m0_one,
            .f32 => @bitCast(@as(u32, 0x0da2_4260)),
        };
    }

    /// Byte/element index of `(row, block)` in a `swizzled_128x4` scale tensor whose 128-row
    /// bands hold `atoms_per_row` 512-element atoms (32x16 layout).
    pub inline fn atomIndex(row: u32, block: u32, atoms_per_row: u32) u64 {
        const atom = @as(u64, row / atom_rows) * atoms_per_row + block / atom_blocks;
        return atomOffset(atom, row, block);
    }

    pub inline fn atomOffset(atom: u64, row: u32, block_index: u32) u64 {
        return atom * atom_bytes + (row % 32) * 16 + (row % atom_rows) / 32 * atom_blocks +
            block_index % atom_blocks;
    }

    /// GEMM+GLU uses zero padding. The final active block owns the rest of its atom.
    pub inline fn writeBlock128ScaleAndPad(
        comptime format: ScaleFormat,
        scales: [*]addrspace(.global) Scale(format),
        row: u32,
        m: u32,
        block: u32,
        hidden_blocks: u32,
        atoms_per_row: u32,
        quad: u32,
        scale: Scale(format),
    ) void {
        if (block >= hidden_blocks) return;
        if (quad == 0) {
            nvptx.cache.store(
                .{ .operator = .cache_streaming },
                &scales[atomIndex(row, block, atoms_per_row)],
                if (row < m) scale else 0,
            );
        } else if (block + 1 == hidden_blocks and block % atom_blocks + quad < atom_blocks) {
            nvptx.cache.store(
                .{ .operator = .cache_streaming },
                &scales[atomIndex(row, block + quad, atoms_per_row)],
                0,
            );
        }
    }

    /// A full scale atom is covered by `atom_blocks * lanes` lanes (8 for MXFP8, 32 for block128).
    /// Gather its four scales across lanes into one aligned streaming store (`STG.E.EF.32` for
    /// E8M0, `STG.E.EF.128` for FP32).
    pub inline fn storeScale(
        comptime format: ScaleFormat,
        comptime lanes: u32,
        scales: [*]addrspace(.global) Scale(format),
        i: u32,
        index: u64,
        scale: Scale(format),
    ) void {
        if (format == .e8m0) {
            const bytes = packE8m0Quad(scale, lanes);
            if (i % (atom_blocks * lanes) != 0) return;
            const words: [*]addrspace(.global) u32 = @ptrCast(@alignCast(scales));
            nvptx.cache.store(.{ .operator = .cache_streaming }, &words[index / 4], bytes);
        } else {
            const s1 = warp.shuffleXor(scale, lanes);
            const s2 = warp.shuffleXor(scale, 2 * lanes);
            const s3 = warp.shuffleXor(s1, 2 * lanes);
            if (i % (atom_blocks * lanes) != 0) return;
            const quads: [*]addrspace(.global) @Vector(4, f32) = @ptrCast(@alignCast(scales));
            nvptx.cache.store(.{ .operator = .cache_streaming }, &quads[index / 4], .{ scale, s1, s2, s3 });
        }
    }

    /// Gathers four E8M0 scale bytes held at stride `lane_stride` across a warp into one `u32`
    /// for coalesced 4-byte writes into a `swizzled_128x4` atom.
    pub inline fn packE8m0Quad(byte: u8, comptime lane_stride: u32) u32 {
        const b: u32 = byte;
        const s01 = b | (warp.shuffleXor(b, lane_stride) << 8);
        return s01 | (warp.shuffleXor(s01, 2 * lane_stride) << 16);
    }

    /// Repacks two 8-byte code passes (32 lanes x 8 B each) into one coalesced 16-byte word per lane.
    pub inline fn repack2x8To16(lane: u32, c0: Codes, c1: Codes) Words {
        const src = (lane & 15) * 2;
        const a0 = warp.shuffleIdx(c0[0], src);
        const a1 = warp.shuffleIdx(c0[1], src);
        const a2 = warp.shuffleIdx(c0[0], src + 1);
        const a3 = warp.shuffleIdx(c0[1], src + 1);
        const b0 = warp.shuffleIdx(c1[0], src);
        const b1 = warp.shuffleIdx(c1[1], src);
        const b2 = warp.shuffleIdx(c1[0], src + 1);
        const b3 = warp.shuffleIdx(c1[1], src + 1);
        return if (lane < 16) .{ a0, a1, a2, a3 } else .{ b0, b1, b2, b3 };
    }

    /// `cvt.rn.satfinite.e4m3x2.f32` clamps magnitudes above 448 to 448 (PTX ISA 9.7.10.24).
    inline fn codesOf(quotients: Values) Words {
        var codes: Words = undefined;
        inline for (0..4) |word| {
            const four = quotients[word * 4 ..][0..4];
            codes[word] = @backingInt(nvptx.E4m3x4.fromF32(four[0], four[1], four[2], four[3]));
        }
        return codes;
    }

    pub inline fn scaledCodes(values: Values, factor: f32) Words {
        const f: pair.Pair = @splat(factor);
        var quotients: Values = undefined;
        inline for (0..chunk_values / 2) |i| {
            const q = pair.mul(.{ values[2 * i], values[2 * i + 1] }, f);
            quotients[2 * i] = q[0];
            quotients[2 * i + 1] = q[1];
        }
        return codesOf(quotients);
    }

    /// Quantizes 4 FP32 values into 1 `u32` (4 E4M3 codes) using packed `pair.mul`.
    pub inline fn scaledCodes4(values: [4]f32, factor: f32) u32 {
        const f: pair.Pair = @splat(factor);
        const q0 = pair.mul(.{ values[0], values[1] }, f);
        const q1 = pair.mul(.{ values[2], values[3] }, f);
        return @backingInt(nvptx.E4m3x4.fromF32(q0[0], q0[1], q1[0], q1[1]));
    }

    /// Quantizes 8 FP32 values into 2 `u32` words (8 E4M3 codes) using packed `pair.mul`.
    pub inline fn scaledCodes8(values: [8]f32, factor: f32) Codes {
        const f: pair.Pair = @splat(factor);
        var quotients: [4]pair.Pair = undefined;
        inline for (&quotients, 0..) |*q, i| {
            q.* = pair.mul(.{ values[2 * i], values[2 * i + 1] }, f);
        }
        return packCodes(quotients);
    }

    /// Quantizes 8 FP32 values with per-lane factors using packed `pair.mul`.
    pub inline fn scaledCodesPerLane8(
        values: [8]f32,
        f_lo: @Vector(4, f32),
        f_hi: @Vector(4, f32),
    ) Codes {
        return packCodes(.{
            pair.mul(.{ values[0], values[1] }, .{ f_lo[0], f_lo[1] }),
            pair.mul(.{ values[2], values[3] }, .{ f_lo[2], f_lo[3] }),
            pair.mul(.{ values[4], values[5] }, .{ f_hi[0], f_hi[1] }),
            pair.mul(.{ values[6], values[7] }, .{ f_hi[2], f_hi[3] }),
        });
    }

    /// Quantizes 8 packed BF16 values with 8 per-lane packed BF16 E8M0 factors using `fma.rn.f32.bf16`.
    /// Requires `bf16.mixed_fma` (`sm_100+`).
    pub inline fn quantizeBf16ChunkPerLane(chunk: bf16.Chunk, factors_bf16: bf16.Chunk) Codes {
        var quotients: [4]pair.Pair = undefined;
        inline for (&quotients, 0..) |*quotient, word| {
            quotient.* = .{
                bf16.fmaHalves(0, chunk[word], factors_bf16[word], -0.0),
                bf16.fmaHalves(1, chunk[word], factors_bf16[word], -0.0),
            };
        }
        return packCodes(quotients);
    }

    /// Quantizes 8 packed BF16 values with a `Scaling(format)`. Uses mixed-precision
    /// `fma.rn.f32.bf16` on SM100+ for `.e8m0`, and packed `pair.mul` (`FMUL2` on SM100) otherwise.
    pub inline fn quantizeBf16Chunk(
        comptime format: ScaleFormat,
        chunk: bf16.Chunk,
        scaling: Scaling(format),
    ) Codes {
        if (format == .e8m0 and bf16.mixed_fma) {
            return Quantizer(.e8m0).init(scaling.scale).codes(chunk);
        }
        return scaledCodes8(bf16.unpackChunk(chunk), scaling.factor);
    }

    /// Returns `e8m0_ceil(amax * fp32(1 / 448))`, or 127 for a zero `amax`.
    pub inline fn e8m0Of(amax: f32) u8 {
        const bits: u32 = @bitCast(nvptx.math.mulF32(.nearest_even, .{}, amax, inv_448));
        const exponent = (bits >> 23) & 0xff;
        const byte = @min(exponent + @intFromBool(bits & 0x7f_ffff != 0), e8m0_max);
        return if (amax == 0) paddingScale(.e8m0) else @intCast(byte);
    }

    pub fn Scaling(comptime format: ScaleFormat) type {
        return struct {
            scale: Scale(format),
            factor: f32,

            pub inline fn init(amax: f32) @This() {
                switch (format) {
                    .e8m0 => {
                        const byte = swizzled.e8m0Of(amax);
                        return .{ .scale = byte, .factor = e8m0ToF32Fast(e8m0_max - byte) };
                    },
                    .f32 => {
                        const product = nvptx.math.mulF32(.nearest_even, .{}, amax, inv_448);
                        const scale = maxNan(product, paddingScale(.f32));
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
        const scale = nvptx.math.mulF32(.nearest_even, .{}, maxNan(amax, amax_min), inv_448);
        return if (element == .bf16) bf16.round(scale) else scale;
    }

    /// Divides values whose magnitudes are bounded by `448 * scale` with exact rounding, avoiding
    /// the per-element unbounded overflow check.
    pub inline fn dividedCodesBounded(divisor: Divisor, values: Values) Words {
        var pairs: [chunk_values / 2]pair.Pair = undefined;
        inline for (&pairs, 0..) |*p, index| p.* = .{ values[2 * index], values[2 * index + 1] };
        const quotients = divisor.divideAll(chunk_values / 2, pairs);
        var flat: Values = undefined;
        inline for (quotients, 0..) |q, index| {
            flat[2 * index] = q[0];
            flat[2 * index + 1] = q[1];
        }
        return codesOf(flat);
    }
};
