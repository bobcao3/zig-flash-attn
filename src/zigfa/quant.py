"""FP8/MXFP8 quantization and GLU activation/backward wrappers using plain tensors."""

from __future__ import annotations

import torch
from torch import Tensor

from . import _ops  # noqa: F401
from ._output_allocators import (
    allocate_glu_bwd_outputs,
    allocate_glu_quantize_mxfp8_bwd_outputs,
    allocate_glu_quantize_outputs,
    allocate_quantize_fp8_outputs,
    allocate_quantize_mxfp8_outputs,
)

_E8M0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
_GRANULARITY = {"tensorwise": 0, "rowwise": 1, "block128": 2, "tile128": 3}
_SCALE_LAYOUT = {"linear": 0, "swizzled_128x4": 1}
_GLU_ACT = {"swiglu": 0, "geglu_tanh": 1}


def _is_e8m0(dtype: torch.dtype) -> bool:
    return dtype in (torch.uint8, _E8M0)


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
