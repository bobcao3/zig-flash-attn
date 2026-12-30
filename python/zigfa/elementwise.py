"""Elementwise operators."""

from __future__ import annotations

import torch

from . import _ops
from ._output_allocators import allocate_axpby_outputs, allocate_randn_outputs


def _to_i64(key: int) -> int:
    u = int(key) & 0xFFFF_FFFF_FFFF_FFFF
    return u - 0x1_0000_0000_0000_0000 if u >= 0x8000_0000_0000_0000 else u


def axpby(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    (out,) = allocate_axpby_outputs(x, y, out=out)
    torch.ops.zfa.zfa_axpby.default(x, y, float(alpha), float(beta), out)
    return out


def randn(
    shape: tuple[int, ...] | list[int] | torch.Size,
    *,
    key: int = 0,
    mean: float = 0.0,
    std: float = 1.0,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    key_i64 = _to_i64(key)
    (out,) = allocate_randn_outputs(shape, dtype=dtype, device=device, out=out, key=key_i64)
    if out.device.type == "cuda":
        torch.ops.zfa.zfa_randn.default(out, key_i64, float(mean), float(std))
    elif out.device.type == "cpu":
        _ops.randn_cpu(out, key, mean, std)
    else:
        raise ValueError(f"unsupported device for randn: {out.device}")
    return out
