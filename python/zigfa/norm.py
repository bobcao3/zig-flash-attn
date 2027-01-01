"""RMSNorm and QK-RMSNorm-RoPE wrappers with fixed return arity."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from . import _ops  # noqa: F401
from ._output_allocators import (
    allocate_qk_rms_norm_rope_outputs,
    allocate_rms_norm_outputs,
    allocate_rms_norm_varlen_outputs,
    allocate_rms_norm_residual_outputs,
)

_E8M0 = getattr(torch, "float8_e8m0fnu", torch.uint8)


def _inference(*tensors):
    if any(t is not None and t.requires_grad for t in tensors):
        raise RuntimeError("RMSNorm inference does not support gradients")


def _check_scale(x, code, static, out):
    if code == 1:
        if static is None or out is not None:
            raise ValueError("Tensorwise scaling requires static_scale and no scale_out")
        return
    if static is not None:
        raise ValueError("static_scale requires tensorwise scaling")
    if out is None:
        return
    dtypes = (torch.uint8, _E8M0) if code in (4, 6) else (torch.float32,)
    if out.dtype not in dtypes or out.device != x.device:
        raise ValueError("Invalid scale_out dtype or device")
    rows = math.prod(x.shape[:-1])
    if code in (2, 6):
        if x.ndim == 2 and out.ndim == 1:
            valid = out.shape == (rows,) and (rows <= 1 or out.stride(0) > 0)
        elif out.ndim == 2:
            valid = out.shape == (rows, 1) and (rows <= 1 or out.stride(0) > 0)
        else:
            valid = out.shape == (*x.shape[:-1], 1) and out.is_contiguous()
    else:
        groups = x.shape[-1] // 128
        valid = (
            out.ndim == 2
            and out.shape == (rows, groups)
            and (rows <= 1 or out.stride(0) == 1)
            and (groups <= 1 or out.stride(1) >= rows)
        )
    if not valid:
        raise ValueError("Invalid scale_out shape or strides")


def _fp8_code(granularity: str, scale_dtype: torch.dtype, *, allow_tensorwise: bool = True) -> int:
    if scale_dtype not in (torch.float32, torch.uint8, _E8M0):
        raise ValueError("Unsupported FP8 scale dtype")
    if granularity == "tensorwise":
        if not allow_tensorwise:
            raise ValueError("Unsupported FP8 granularity for rms_norm_varlen: 'tensorwise'")
        if scale_dtype != torch.float32:
            raise ValueError("Tensorwise scaling requires FP32")
        return 1
    if granularity == "rowwise":
        return 2 if scale_dtype == torch.float32 else 6
    if granularity == "block128":
        return 4 if scale_dtype in (torch.uint8, _E8M0) else 3
    raise ValueError(f"Unsupported FP8 granularity for rms_norm: {granularity!r}")


def rms_norm(
    x: Tensor,
    weight: Tensor | None = None,
    *,
    a: float | None = None,
    eps: float = 1e-6,
    out: Tensor | None = None,
) -> Tensor:
    _inference(x, weight, out)
    eff_a = (1.0 if weight is None else 0.0) if a is None else float(a)
    out, _ = allocate_rms_norm_outputs(x, weight=weight, fp8_scaling=0, out=out)
    torch.ops.zfa.zfa_rms_norm.default(x, weight, None, eff_a, float(eps), 0, out, None)
    return out


def rms_norm_residual(
    x: Tensor,
    residual: Tensor,
    weight: Tensor | None = None,
    *,
    a: float | None = None,
    eps: float = 1e-6,
    out: Tensor | None = None,
) -> Tensor:
    _inference(x, residual, weight, out)
    eff_a = (1.0 if weight is None else 0.0) if a is None else float(a)
    out, _ = allocate_rms_norm_residual_outputs(x, residual, weight=weight, fp8_scaling=0, out=out)
    torch.ops.zfa.zfa_rms_norm_residual.default(x, residual, weight, None, eff_a, float(eps), 0, out, None)
    return out


def rms_norm_quantize_fp8(
    x: Tensor,
    weight: Tensor | None = None,
    *,
    a: float | None = None,
    granularity: str = "rowwise",
    scale_dtype: torch.dtype = torch.float32,
    static_scale: Tensor | None = None,
    eps: float = 1e-6,
    out: Tensor | None = None,
    scale_out: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    _inference(x, weight, static_scale, out, scale_out)
    eff_a = (1.0 if weight is None else 0.0) if a is None else float(a)
    fp8_code = _fp8_code(granularity, scale_dtype)
    _check_scale(x, fp8_code, static_scale, scale_out)
    out, dyn_scale = allocate_rms_norm_outputs(
        x,
        weight=weight,
        fp8_scale_in=static_scale,
        fp8_scaling=fp8_code,
        out=out,
        scales_out=scale_out,
    )
    torch.ops.zfa.zfa_rms_norm.default(x, weight, static_scale, eff_a, float(eps), fp8_code, out, dyn_scale)
    return out, (static_scale if fp8_code == 1 else dyn_scale)


def rms_norm_residual_quantize_fp8(
    x: Tensor,
    residual: Tensor,
    weight: Tensor | None = None,
    *,
    a: float | None = None,
    granularity: str = "rowwise",
    scale_dtype: torch.dtype = torch.float32,
    static_scale: Tensor | None = None,
    eps: float = 1e-6,
    out: Tensor | None = None,
    scale_out: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    _inference(x, residual, weight, static_scale, out, scale_out)
    eff_a = (1.0 if weight is None else 0.0) if a is None else float(a)
    fp8_code = _fp8_code(granularity, scale_dtype)
    _check_scale(x, fp8_code, static_scale, scale_out)
    if fp8_code == 6:
        raise ValueError("Residual RMSNorm does not support rowwise E8M0")
    out, dyn_scale = allocate_rms_norm_residual_outputs(
        x,
        residual,
        weight=weight,
        fp8_scale_in=static_scale,
        fp8_scaling=fp8_code,
        out=out,
        scales_out=scale_out,
    )
    torch.ops.zfa.zfa_rms_norm_residual.default(
        x, residual, weight, static_scale, eff_a, float(eps), fp8_code, out, dyn_scale,
    )
    return out, (static_scale if fp8_code == 1 else dyn_scale)


def rms_norm_quantize_mxfp8(x, weight=None, *, a=None, eps=1e-6):
    _inference(x, weight)
    gain = float(weight is None) if a is None else float(a)
    outputs = allocate_rms_norm_outputs(x, weight=weight, fp8_scaling=5)
    torch.ops.zfa.zfa_rms_norm.default(x, weight, None, gain, float(eps), 5, *outputs)
    return outputs


def _varlen(x, weight, cu_seqlens, a, eps, code, out=None, scale_out=None):
    _inference(x, weight, cu_seqlens, out, scale_out)
    gain = 0.0 if a is None else float(a)
    outputs = allocate_rms_norm_varlen_outputs(x, weight, cu_seqlens, fp8_scaling=code, out=out, scales_out=scale_out)
    torch.ops.zfa.zfa_rms_norm_varlen.default(x, weight, cu_seqlens, gain, float(eps), code, *outputs)
    return outputs


def rms_norm_varlen(x, weight, cu_seqlens, *, a=None, eps=1e-6, out=None):
    return _varlen(x, weight, cu_seqlens, a, eps, 0, out)[0]


def rms_norm_varlen_quantize_fp8(x, weight, cu_seqlens, *, a=None, granularity="rowwise",
                                 scale_dtype=torch.float32, eps=1e-6, out=None, scale_out=None):
    code = _fp8_code(granularity, scale_dtype, allow_tensorwise=False)
    _check_scale(x, code, None, scale_out)
    return _varlen(x, weight, cu_seqlens, a, eps, code, out, scale_out)


def rms_norm_varlen_quantize_mxfp8(x, weight, cu_seqlens, *, a=None, eps=1e-6):
    return _varlen(x, weight, cu_seqlens, a, eps, 5)


def qk_rms_norm_rope(
    z: Tensor,
    qk_scales: Tensor,
    rope: Tensor,
    *,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    z, qk_scales, rope = z.contiguous(), qk_scales.contiguous(), rope.contiguous()
    q_out, kv_out = allocate_qk_rms_norm_rope_outputs(z, qk_scales, rope, head_dim=int(head_dim))
    torch.ops.zfa.zfa_qk_rms_norm_rope.default(z, qk_scales, rope, float(eps), int(head_dim), q_out, kv_out)
    return q_out, kv_out
