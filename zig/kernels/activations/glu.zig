//! Fast-approximate GLU activations matching standalone `glu_quantize` and all fused
//! `gemm_glu_quantize` epilogues bit-for-bit (1 BF16 ULP rounding).
//!
//! Kept strictly separate from PyTorch-exact `hw_base.cuda_math` and `activations/pointwise.zig`.

const std = @import("std");
const nvptx = std.nvptx;
const math = nvptx.math;
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const fp8 = hw_base.fp8;

pub const negative_log2e: f32 = @bitCast(@as(u32, 0xbfb8_aa3b));
pub const gelu_linear: f32 = @bitCast(@as(u32, 0x4013_5761));
pub const gelu_cubic: f32 = @bitCast(@as(u32, 0x3dd2_d3e8));

/// SwiGLU with NaN-propagating clamps (`min.NaN.f32` / `max.NaN.f32`, PTX ISA 9.7.3.11-12) and
/// `rcp.approx.ftz(1 + ex2.approx.ftz(-log2(e) * g))` sigmoid (PTX ISA 9.7.3.13, 9.7.3.21).
pub inline fn swiglu(up: f32, gate: f32, limit: f32) f32 {
    const g = fp8.minNan(gate, limit);
    const u = fp8.maxNan(fp8.minNan(up, limit), -limit);
    const exponent = math.mulF32(.nearest_even, .{ .ftz = true }, g, negative_log2e);
    const power = math.ex2ApproxF32(true, exponent);
    const sigmoid = math.rcpApproxF32(true, math.addF32(.nearest_even, .{ .ftz = true }, power, 1));
    const silu = bf16.round(math.mulF32(.nearest_even, .{}, g, sigmoid));
    return bf16.round(math.mulF32(.nearest_even, .{}, u, silu));
}

/// Tanh-approx GEGLU computing `tanh(|t|) = 1 - 2 / (2^(2 * log2(e) * |t|) + 1)` with
/// `t = sqrt(2/pi) * (gate + 0.044715 * gate^3)`.
pub inline fn gegluTanh(up: f32, gate: f32) f32 {
    const square = math.mulF32(.nearest_even, .{}, gate, gate);
    const inner = math.fmaF32(.nearest_even, .{}, gelu_cubic, square, gelu_linear);
    const power = math.ex2ApproxF32(true, math.mulF32(.nearest_even, .{}, @abs(gate), inner));
    const reciprocal = math.rcpApproxF32(true, math.addF32(.nearest_even, .{}, power, 1));
    const magnitude = math.fmaF32(.nearest_even, .{}, reciprocal, -2, 1);
    const sign: f32 = if (gate < 0) -0.5 else 0.5;
    const half = math.fmaF32(.nearest_even, .{}, sign, magnitude, 0.5);
    const gelu = bf16.round(math.mulF32(.nearest_even, .{}, gate, half));
    return bf16.round(math.mulF32(.nearest_even, .{}, gelu, up));
}
