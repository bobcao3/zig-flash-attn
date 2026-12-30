"""FP8 and MXFP8 quantization wrappers using plain tensors."""

from __future__ import annotations

import torch
from torch import Tensor

from . import _ops  # noqa: F401
from ._output_allocators import (
    allocate_quantize_fp8_outputs,
    allocate_quantize_mxfp8_outputs,
)

_GRANULARITY = {"tensorwise": 0, "rowwise": 1, "block128": 2, "tile128": 3}
_SCALE_LAYOUT = {"linear": 0, "swizzled_128x4": 1}


def quantize_fp8(
    x: Tensor,
    *,
    granularity: str = "rowwise",
    scale_dtype: torch.dtype = torch.float32,
    scale_layout: str = "linear",
    scale: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    g = _GRANULARITY[granularity]
    sl = _SCALE_LAYOUT[scale_layout]
    if g == 1 or (g in (2, 3) and sl == 1):
        x = x.contiguous()
    eff_sl = sl if g in (2, 3) else 0
    eff_static = scale if g == 0 else None
    q, s, amax = allocate_quantize_fp8_outputs(
        x,
        granularity=g,
        scale_layout=eff_sl,
        static_scale=eff_static,
        scale_out_dtype=scale_dtype,
    )
    torch.ops.zfa.zfa_quantize_fp8.default(x, g, eff_sl, eff_static, q, s, amax)
    return q, (eff_static if eff_static is not None else s)


def quantize_mxfp8(x: Tensor) -> tuple[Tensor, Tensor]:
    x = x.contiguous()
    q, s, _, _ = allocate_quantize_mxfp8_outputs(x, axis_mode=0)
    torch.ops.zfa.zfa_quantize_mxfp8.default(x, 0, q, s, None, None)
    return q, s


def quantize_mxfp8_col(x: Tensor) -> tuple[Tensor, Tensor]:
    x = x.contiguous()
    q, s, _, _ = allocate_quantize_mxfp8_outputs(x, axis_mode=1)
    torch.ops.zfa.zfa_quantize_mxfp8.default(x, 1, q, s, None, None)
    return q, s


def quantize_mxfp8_dual(x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    x = x.contiguous()
    qr, sr, qc, sc = allocate_quantize_mxfp8_outputs(x, axis_mode=2)
    torch.ops.zfa.zfa_quantize_mxfp8.default(x, 2, qr, sr, qc, sc)
    return qr, sr, qc, sc
