"""Pure-PyTorch reference implementations for `rms_norm` and `rms_norm_residual`."""

from __future__ import annotations

import math

import torch
from torch import Tensor

_E4M3_MAX = 448.0


def _e8m0_of_amax(amax: Tensor) -> Tensor:
    """Match `hw/base/fp8.zig:e8m0Of(amax / 448.0)` returning `torch.uint8`."""
    quotient = amax / _E4M3_MAX
    is_zero = quotient == 0
    is_nonfinite = ~torch.isfinite(quotient)
    safe_q = torch.where(is_zero | is_nonfinite, torch.ones_like(quotient), quotient.abs())
    exp_ceil = torch.ceil(torch.log2(safe_q)).to(torch.int32) + 127
    byte = exp_ceil.clamp(min=0, max=254)
    byte = torch.where(safe_q <= math.ldexp(1.0, -127), torch.zeros_like(byte), byte)
    byte = torch.where(is_zero, torch.full_like(byte, 127), byte)
    byte = torch.where(is_nonfinite, torch.full_like(byte, 255), byte)
    return byte.to(torch.uint8)


def _e8m0_inv_factor_f32(scale_u8: Tensor) -> Tensor:
    """Compute `2^(127 - byte)` (or NaN for 255) matching `fp8.zig:Quantizer(.e8m0)`."""
    raw = scale_u8.to(torch.int32)
    is_nan = raw == 255
    inv_byte = torch.where(is_nan, raw, 254 - raw)
    # inv_byte == 0 represents 2^-127 in E8M0; otherwise exp = inv_byte - 127
    exp = torch.where(inv_byte == 0, torch.full_like(inv_byte, -127), inv_byte - 127)
    factor = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    return torch.where(is_nan, torch.full_like(factor, float("nan")), factor)


def _f32_scale_of_amax(amax: Tensor) -> Tensor:
    quotient = amax / _E4M3_MAX
    return torch.where(quotient == 0, torch.ones_like(quotient), quotient)


def _to_e4m3(val_f32: Tensor) -> Tensor:
    return val_f32.clamp(min=-_E4M3_MAX, max=_E4M3_MAX).to(torch.float8_e4m3fn)


def _rms_norm_core(
    x: Tensor,
    residual: Tensor | None,
    weight: Tensor | None,
    fp8_scale_in: Tensor | None,
    a: float,
    eps: float,
    fp8_scaling: int,
) -> dict[str, Tensor]:
    x_f32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(torch.mean(x_f32 * x_f32, dim=-1, keepdim=True) + float(eps))
    normed = x_f32 * inv_rms
    if weight is not None:
        scale = float(a) + weight.to(torch.float32)
        y_f32 = normed * scale
    else:
        y_f32 = normed * float(a)
    if residual is not None:
        y_f32 = y_f32 + residual.to(torch.float32)

    if fp8_scaling == 0:
        return {"out": y_f32.to(x.dtype)}

    # FP8 kernels round the RMS-norm result to BF16 before amax and quantization.
    y_bf16_f32 = y_f32.to(torch.bfloat16).to(torch.float32)
    orig_shape = x.shape
    width = orig_shape[-1]

    if fp8_scaling == 1:
        if fp8_scale_in is None:
            raise ValueError("fp8_scale_in is required for tensorwise FP8 rms_norm")
        sc = fp8_scale_in.to(torch.float32).reshape(1)
        out_fp8 = _to_e4m3(y_bf16_f32 / sc)
        return {"out": out_fp8}

    if fp8_scaling == 2:
        amax = y_bf16_f32.abs().amax(dim=-1, keepdim=True)
        scales = _f32_scale_of_amax(amax).to(torch.float32)
        out_fp8 = _to_e4m3(y_bf16_f32 / scales)
        return {"out": out_fp8, "scales_out": scales}

    if fp8_scaling in (3, 4):
        if width % 128 != 0:
            raise ValueError(f"block128 FP8 rms_norm requires width % 128 == 0, got {width}")
        y_2d = y_bf16_f32.reshape(-1, width)
        rows = y_2d.shape[0]
        num_groups = width // 128
        y_groups = y_2d.reshape(rows, num_groups, 128)
        amax = y_groups.abs().amax(dim=-1)

        if fp8_scaling == 3:
            sc_row_major = _f32_scale_of_amax(amax).to(torch.float32)
            out_2d = _to_e4m3(y_groups / sc_row_major.unsqueeze(-1)).reshape(rows, width)
            # Column-major (rows, num_groups) with stride (1, rows)
            scales_cm = sc_row_major.t().contiguous().t()
            return {"out": out_2d.reshape(orig_shape), "scales_out": scales_cm}

        sc_u8_rm = _e8m0_of_amax(amax)
        inv_factor = _e8m0_inv_factor_f32(sc_u8_rm)
        out_2d = _to_e4m3(y_groups * inv_factor.unsqueeze(-1)).reshape(rows, width)
        # Column-major (rows, num_groups) with stride (1, rows)
        scales_cm = sc_u8_rm.t().contiguous().t()
        return {"out": out_2d.reshape(orig_shape), "scales_out": scales_cm}

    raise ValueError(f"Unsupported fp8_scaling value: {fp8_scaling}")


def ref_rms_norm(
    x: Tensor,
    weight: Tensor | None,
    fp8_scale_in: Tensor | None,
    a: float,
    eps: float,
    fp8_scaling: int,
) -> dict[str, Tensor]:
    """Reference for `rms_norm`: `Y = rms_norm(X) * (a + W)` with optional FP8 quantization."""
    return _rms_norm_core(x, None, weight, fp8_scale_in, a, eps, fp8_scaling)


def ref_rms_norm_residual(
    x: Tensor,
    residual: Tensor,
    weight: Tensor | None,
    fp8_scale_in: Tensor | None,
    a: float,
    eps: float,
    fp8_scaling: int,
) -> dict[str, Tensor]:
    """Reference for `rms_norm_residual`: `Y = rms_norm(X) * (a + W) + R` with optional FP8 quantization."""
    return _rms_norm_core(x, residual, weight, fp8_scale_in, a, eps, fp8_scaling)
