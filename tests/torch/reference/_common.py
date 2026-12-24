"""Shared pure-PyTorch reference helpers (FP8/MXFP8 dequantization, activations, GLU)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

_E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", None)


def is_e8m0_tensor(t: Tensor) -> bool:
    return t.dtype == torch.uint8 or (_E8M0_DTYPE is not None and t.dtype == _E8M0_DTYPE)


def scale_to_f32(scale: Tensor) -> Tensor:
    """Decode E8M0 (uint8 or float8_e8m0fnu) or fp32 scales into fp32 multipliers."""
    if is_e8m0_tensor(scale):
        raw = scale.view(torch.uint8).to(torch.int32)
        # IEEE 754 float32 exponent bits: exp_bits << 23; 0xff -> NaN, 0x00 -> 2^-127
        f32_bits = torch.where(raw == 255, torch.tensor(0x7FC00000, dtype=torch.int32, device=scale.device), raw << 23)
        # Note: raw == 0 gives 0 in raw<<23, whereas E8M0 0x00 is 2^-127; handle 0 explicitly.
        out = f32_bits.view(torch.float32)
        return torch.where(raw == 0, torch.tensor(math.ldexp(1.0, -127), dtype=torch.float32, device=scale.device), out)
    return scale.to(torch.float32)


def unswizzle_128x4_atoms(scales: Tensor, rows: int, blocks: int) -> Tensor:
    """Undo NVIDIA 128x4 (32x4x4 = 32x16 bytes) tcgen05/sm89 scale atom swizzling.

    Input shape: (ceil(rows/128), ceil(blocks/4), 32, 16) -> output shape: (rows, blocks).
    Atom layout inside each (32, 16) block: row r = (r_group * 32) + r_in, where r_in in 0..31,
    and within each 16-byte row of the atom: bytes [r_group * 4 + c_in] store (r_group in 0..3, c_in in 0..3).
    """
    rm, kb, _, _ = scales.shape
    s = scale_to_f32(scales).reshape(rm, kb, 32, 4, 4)
    # s[rm_i, kb_i, r_in, r_group, c_in] -> (rm_i, r_group, r_in, kb_i, c_in)
    s = s.permute(0, 3, 2, 1, 4).contiguous().reshape(rm * 128, kb * 4)
    return s[:rows, :blocks]


def dequant_fp8_input(x: Tensor, scale: Tensor) -> Tensor:
    """Dequantize FP8 activation `x` (*batch, k) into fp32 using tensorwise/rowwise/block128/mxfp8 scale."""
    orig_shape = x.shape
    k = orig_shape[-1]
    x_2d = x.reshape(-1, k).to(torch.float32)
    rows = x_2d.shape[0]

    if scale.numel() == 1:
        out = x_2d * scale_to_f32(scale).reshape(1, 1)
        return out.reshape(orig_shape)

    if scale.ndim == 4 and scale.shape[2] == 32 and scale.shape[3] == 16:
        blocks_per_row = scale.shape[1] * 4
        if is_e8m0_tensor(scale) and blocks_per_row == (k + 31) // 32:
            # MXFP8 1x32 blocks
            sc = unswizzle_128x4_atoms(scale, rows, blocks_per_row)
            sc = sc.repeat_interleave(32, dim=1)[:, :k]
            return (x_2d * sc).reshape(orig_shape)
        # FP8 block128 swizzled
        b128 = (k + 127) // 128
        sc = unswizzle_128x4_atoms(scale, rows, b128)
        sc = sc.repeat_interleave(128, dim=1)[:, :k]
        return (x_2d * sc).reshape(orig_shape)

    if scale.ndim == 2 and scale.shape[1] == (k + 127) // 128 and k >= 128:
        sc = scale_to_f32(scale).repeat_interleave(128, dim=1)[:, :k]
        return (x_2d * sc).reshape(orig_shape)

    # Rowwise
    sc = scale_to_f32(scale).reshape(rows, 1)
    return (x_2d * sc).reshape(orig_shape)


def dequant_fp8_weight(w: Tensor, scale: Tensor) -> Tensor:
    """Dequantize FP8 weight `w` (n, k) into fp32 using tensorwise/rowwise/tile128/mxfp8 scale."""
    n, k = w.shape
    w_f32 = w.to(torch.float32)

    if scale.numel() == 1:
        return w_f32 * scale_to_f32(scale).reshape(1, 1)

    if scale.ndim == 4 and scale.shape[2] == 32 and scale.shape[3] == 16:
        blocks_per_row = scale.shape[1] * 4
        if is_e8m0_tensor(scale) and blocks_per_row == (k + 31) // 32:
            sc = unswizzle_128x4_atoms(scale, n, blocks_per_row)
            return w_f32 * sc.repeat_interleave(32, dim=1)[:, :k]
        b128 = (k + 127) // 128
        sc = unswizzle_128x4_atoms(scale, n, b128)
        return w_f32 * sc.repeat_interleave(128, dim=1)[:, :k]

    if scale.ndim == 2 and scale.shape[0] == (n + 127) // 128 and scale.shape[1] >= (k + 127) // 128 and k >= 128:
        b128 = (k + 127) // 128
        sc = scale_to_f32(scale)[:, :b128]
        sc = sc.repeat_interleave(128, dim=0)[:n, :].repeat_interleave(128, dim=1)[:, :k]
        return w_f32 * sc

    # Rowwise (per output channel)
    sc = scale_to_f32(scale).reshape(n, 1)
    return w_f32 * sc


def apply_activation(x: Tensor, activation: int) -> Tensor:
    """Apply elementwise epilogue activation (0=none, 1=silu, 2=gelu_tanh, 3=gelu)."""
    if activation == 0:
        return x
    if activation == 1:
        return F.silu(x)
    if activation == 2:
        return F.gelu(x, approximate="tanh")
    if activation == 3:
        return F.gelu(x, approximate="none")
    raise ValueError(f"Unsupported activation id: {activation}")


def apply_glu(z: Tensor, activation: int, gate_first: bool, clamp_limit: float, hidden: int) -> Tensor:
    """Apply SwiGLU (0) or GeGLU-tanh (1) on bf16/f32 `z` (rows, 2*padded) -> f32 (rows, hidden)."""
    z_f32 = z.to(torch.float32)
    padded = z_f32.shape[1] // 2
    first = z_f32[:, :hidden]
    second = z_f32[:, padded : padded + hidden]
    gate, up = (first, second) if gate_first else (second, first)
    if math.isfinite(clamp_limit):
        gate = gate.clamp(min=-clamp_limit, max=clamp_limit)
        up = up.clamp(min=-clamp_limit, max=clamp_limit)
    if activation == 0:
        return F.silu(gate) * up
    if activation == 1:
        return F.gelu(gate, approximate="tanh") * up
    raise ValueError(f"Unsupported GLU activation id: {activation}")
