"""GLU activation/quantization and backward wrappers using plain tensors."""

from __future__ import annotations

import torch
from torch import Tensor

from . import _ops  # noqa: F401
from ._output_allocators import (
    allocate_glu_bwd_outputs,
    allocate_glu_quantize_mxfp8_bwd_outputs,
    allocate_glu_quantize_outputs,
)

_E8M0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
_GLU_ACT = {"swiglu": 0, "geglu_tanh": 1}


def _is_e8m0(dtype: torch.dtype) -> bool:
    return dtype in (torch.uint8, _E8M0)


def glu_quantize_fp8(
    z: Tensor,
    *,
    activation: str = "swiglu",
    granularity: str = "rowwise",
    scale_dtype: torch.dtype = torch.float32,
    gate_first: bool = True,
    clamp_limit: float = float("inf"),
    hidden: int | None = None,
) -> tuple[Tensor, Tensor]:
    z = z.contiguous()
    h_dim = z.shape[1] // 2 if hidden is None else hidden
    act_id = _GLU_ACT[activation]
    if granularity == "rowwise":
        fmt = 3
    elif granularity == "block128":
        fmt = 1 if _is_e8m0(scale_dtype) else 2
    else:
        raise ValueError(f"Unsupported FP8 granularity for glu_quantize_fp8: {granularity!r}")
    h_out, s_out, ws = allocate_glu_quantize_outputs(
        z, format=fmt, activation=act_id, gate_first=gate_first, hidden=h_dim,
    )
    torch.ops.zfa.zfa_glu_quantize.default(z, fmt, act_id, gate_first, float(clamp_limit), h_dim, h_out, s_out, ws)
    return h_out, s_out


def glu_quantize_mxfp8(
    z: Tensor,
    *,
    activation: str = "swiglu",
    gate_first: bool = True,
    clamp_limit: float = float("inf"),
    hidden: int | None = None,
) -> tuple[Tensor, Tensor]:
    z = z.contiguous()
    h_dim = z.shape[1] // 2 if hidden is None else hidden
    act_id = _GLU_ACT[activation]
    h_out, s_out, ws = allocate_glu_quantize_outputs(
        z, format=0, activation=act_id, gate_first=gate_first, hidden=h_dim,
    )
    torch.ops.zfa.zfa_glu_quantize.default(z, 0, act_id, gate_first, float(clamp_limit), h_dim, h_out, s_out, ws)
    return h_out, s_out


def glu_bwd(
    dh: Tensor,
    z: Tensor,
    *,
    activation: str = "swiglu",
    gate_first: bool = True,
    clamp_limit: float = float("inf"),
    out_dz_fp8: Tensor | None = None,
    out_dz_scale: Tensor | None = None,
    out_h: Tensor | None = None,
) -> Tensor:
    dh, z = dh.contiguous(), z.contiguous()
    act_id = _GLU_ACT[activation]
    dz, dz_fp8, dz_scale, h_out = allocate_glu_bwd_outputs(
        dh,
        z,
        activation=act_id,
        gate_first=gate_first,
        out_dz_fp8=out_dz_fp8,
        out_dz_scale=out_dz_scale,
        out_h=out_h,
    )
    torch.ops.zfa.zfa_glu_bwd.default(dh, z, act_id, gate_first, float(clamp_limit), dz, dz_fp8, dz_scale, h_out)
    return dz


def glu_quantize_mxfp8_bwd(
    dh: Tensor,
    z: Tensor,
    *,
    activation: str = "swiglu",
    gate_first: bool = True,
    clamp_limit: float = float("inf"),
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    dh, z = dh.contiguous(), z.contiguous()
    act_id = _GLU_ACT[activation]
    dz_row, s_row, dz_col, s_col, h_col, s_h = allocate_glu_quantize_mxfp8_bwd_outputs(
        dh, z, activation=act_id, gate_first=gate_first,
    )
    torch.ops.zfa.zfa_glu_quantize_mxfp8_bwd.default(
        dh, z, act_id, gate_first, float(clamp_limit),
        dz_row, s_row, dz_col, s_col, h_col, s_h,
    )
    return dz_row, s_row, dz_col, s_col, h_col, s_h
