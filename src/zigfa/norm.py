"""RMSNorm and QK-RMSNorm-RoPE wrappers with fixed return arity."""

from __future__ import annotations

import torch
from torch import Tensor

from . import _ops  # noqa: F401
from ._output_allocators import (
    allocate_qk_rms_norm_rope_outputs,
    allocate_rms_norm_outputs,
    allocate_rms_norm_residual_outputs,
)

_E8M0 = getattr(torch, "float8_e8m0fnu", torch.uint8)


def _fp8_code(granularity: str, scale_dtype: torch.dtype) -> int:
    if granularity == "tensorwise":
        return 1
    if granularity == "rowwise":
        return 2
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
    eff_a = (1.0 if weight is None else 0.0) if a is None else float(a)
    fp8_code = _fp8_code(granularity, scale_dtype)
    if fp8_code == 1:
        assert static_scale is not None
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
    eff_a = (1.0 if weight is None else 0.0) if a is None else float(a)
    fp8_code = _fp8_code(granularity, scale_dtype)
    if fp8_code == 1:
        assert static_scale is not None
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
