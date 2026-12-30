//! Fast-approximate GLU activations matching standalone `glu_quantize` and all fused
//! `gemm_glu_quantize` epilogues bit-for-bit (1 BF16 ULP rounding).
//!
//! Kept strictly separate from PyTorch-exact `hw_base.cuda_math` and `activations/pointwise.zig`.

const std = @import("std");
const nvptx = std.nvptx;
const math = nvptx.math;
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const cuda_math = hw_base.cuda_math;
const pair = hw_base.pair;

pub const negative_log2e: f32 = @bitCast(@as(u32, 0xbfb8_aa3b));
pub const gelu_linear: f32 = @bitCast(@as(u32, 0x4013_5761));
pub const gelu_cubic: f32 = @bitCast(@as(u32, 0x3dd2_d3e8));

/// Packed FP32x2 SwiGLU with NaN-propagating clamps (`min.NaN.f32` / `max.NaN.f32`, PTX ISA
/// 9.7.3.11-12) and `rcp.approx.ftz(1 + ex2.approx.ftz(-log2(e) * g))` sigmoid (PTX ISA 9.7.3.13,
/// 9.7.3.21), returning packed BF16x2 (`FMUL2`/`FADD2` on SM100).
pub inline fn swiglu2(up: pair.Pair, gate: pair.Pair, limit: f32) u32 {
    const g: pair.Pair = .{ cuda_math.minNan(gate[0], limit), cuda_math.minNan(gate[1], limit) };
    const u: pair.Pair = .{
        cuda_math.maxNan(cuda_math.minNan(up[0], limit), -limit),
        cuda_math.maxNan(cuda_math.minNan(up[1], limit), -limit),
    };
    const exponent = pair.mulFtz(g, @splat(negative_log2e));
    const power: pair.Pair = .{ math.ex2ApproxF32(true, exponent[0]), math.ex2ApproxF32(true, exponent[1]) };
    const denom = pair.addFtz(power, @splat(1.0));
    const sigmoid: pair.Pair = .{ math.rcpApproxF32(true, denom[0]), math.rcpApproxF32(true, denom[1]) };
    const gs = pair.mul(g, sigmoid);
    const silu = bf16.unpack(bf16.pack(gs[0], gs[1]));
    const prod = pair.mul(u, silu);
    return bf16.pack(prod[0], prod[1]);
}

/// Packed FP32x2 tanh-approx GEGLU computing `tanh(|t|) = 1 - 2 / (2^(2 * log2(e) * |t|) + 1)`
/// with `t = sqrt(2/pi) * (gate + 0.044715 * gate^3)`, returning packed BF16x2
/// (`FFMA2`/`FMUL2`/`FADD2` on SM100).
pub inline fn gegluTanh2(up: pair.Pair, gate: pair.Pair) u32 {
    const square = pair.mul(gate, gate);
    const inner = pair.fma(.nearest_even, @splat(gelu_cubic), square, @splat(gelu_linear));
    const exponent = pair.mul(.{ @abs(gate[0]), @abs(gate[1]) }, inner);
    const power: pair.Pair = .{ math.ex2ApproxF32(true, exponent[0]), math.ex2ApproxF32(true, exponent[1]) };
    const denom = pair.add(power, @splat(1.0));
    const reciprocal: pair.Pair = .{ math.rcpApproxF32(true, denom[0]), math.rcpApproxF32(true, denom[1]) };
    const magnitude = pair.fma(.nearest_even, reciprocal, @splat(-2.0), @splat(1.0));
    const sign: pair.Pair = .{ if (gate[0] < 0) -0.5 else 0.5, if (gate[1] < 0) -0.5 else 0.5 };
    const half = pair.fma(.nearest_even, sign, magnitude, @splat(0.5));
    const gh = pair.mul(gate, half);
    const gelu = bf16.unpack(bf16.pack(gh[0], gh[1]));
    const prod = pair.mul(gelu, up);
    return bf16.pack(prod[0], prod[1]);
}
