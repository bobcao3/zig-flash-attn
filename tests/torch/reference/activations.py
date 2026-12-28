"""Pure-PyTorch references for GLU ops (`glu_quantize`, `glu_bwd`, `glu_quantize_mxfp8_bwd`)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    from .quantize import (
        _quantize_fp8_block128_swizzled,
        _quantize_mxfp8_col,
        _quantize_mxfp8_row,
        ref_quantize_fp8,
    )
except ImportError:
    from quantize import (
        _quantize_fp8_block128_swizzled,
        _quantize_mxfp8_col,
        _quantize_mxfp8_row,
        ref_quantize_fp8,
    )


def _glu_forward_bf16(z: Tensor, activation: int, gate_first: bool, clamp_limit: float, hidden: int) -> Tensor:
    z_f32 = z.to(torch.float32)
    padded = z_f32.shape[1] // 2
    lo = z_f32[:, :hidden]
    hi = z_f32[:, padded : padded + hidden]
    gate, up = (lo, hi) if gate_first else (hi, lo)
    if math.isfinite(clamp_limit):
        gate = torch.clamp(gate, max=float(clamp_limit))
        up = torch.clamp(up, min=-float(clamp_limit), max=float(clamp_limit))
    if activation == 0:
        act = F.silu(gate).to(torch.bfloat16).to(torch.float32)
    elif activation == 1:
        act = F.gelu(gate, approximate="tanh").to(torch.bfloat16).to(torch.float32)
    else:
        raise ValueError(f"Unsupported GLU activation: {activation}")
    return (act * up).to(torch.bfloat16)


def ref_glu_quantize(
    z: Tensor,
    format: int,
    activation: int,
    gate_first: bool,
    clamp_limit: float,
    hidden: int,
) -> dict[str, Tensor]:
    """Reference for `glu_quantize` (0=mxfp8, 1=fp8_block128_e8m0, 2=fp8_block128_f32, 3=fp8_rowwise)."""
    h_bf16 = _glu_forward_bf16(z, activation, gate_first, clamp_limit, hidden)
    if format == 0:
        q, s = _quantize_mxfp8_row(h_bf16)
        return {"h_out": q, "h_scale_out": s}
    if format == 1:
        q, s = _quantize_fp8_block128_swizzled(h_bf16, is_e8m0=True)
        return {"h_out": q, "h_scale_out": s}
    if format == 2:
        q, s = _quantize_fp8_block128_swizzled(h_bf16, is_e8m0=False)
        return {"h_out": q, "h_scale_out": s}
    if format == 3:
        out = ref_quantize_fp8(h_bf16, granularity=1, scale_layout=0, static_scale=None)
        return {"h_out": out["q_out"], "h_scale_out": out["scale_out"]}
    raise ValueError(f"Unsupported GLU format: {format}")


def _glu_backward_f32(
    dh: Tensor,
    z: Tensor,
    activation: int,
    gate_first: bool,
    clamp_limit: float,
) -> tuple[Tensor, Tensor]:
    dh_f32 = dh.to(torch.float32)
    z_f32 = z.to(torch.float32)
    hidden = dh_f32.shape[1]
    lo = z_f32[:, :hidden]
    hi = z_f32[:, hidden:]
    gate_raw, up_raw = (lo, hi) if gate_first else (hi, lo)

    if activation == 0:
        if math.isfinite(clamp_limit):
            gate = torch.clamp(gate_raw, max=float(clamp_limit))
            up = torch.clamp(up_raw, min=-float(clamp_limit), max=float(clamp_limit))
        else:
            gate, up = gate_raw, up_raw
        sig = torch.sigmoid(gate)
        silu = gate * sig
        slope = silu * (1.0 - sig) + sig
        d_up = (dh_f32 * silu).to(torch.bfloat16)
        d_gate = (dh_f32 * up * slope).to(torch.bfloat16)
        d_up = torch.where(up == up_raw, d_up, torch.zeros_like(d_up))
        d_gate = torch.where(gate == gate_raw, d_gate, torch.zeros_like(d_gate))
        h = (up * silu).to(torch.bfloat16)
    elif activation == 1:
        k_lin = math.sqrt(2.0 / math.pi)
        t = k_lin * (gate_raw + 0.044715 * gate_raw * gate_raw * gate_raw)
        th = torch.tanh(t)
        half = 0.5 * (1.0 + th)
        dt_dg = k_lin * (1.0 + 3.0 * 0.044715 * gate_raw * gate_raw)
        slope = half + gate_raw * (1.0 - th * th) * 0.5 * dt_dg
        gelu = (gate_raw * half).to(torch.bfloat16).to(torch.float32)
        d_up = (dh_f32 * gelu).to(torch.bfloat16)
        d_gate = (slope * (dh_f32 * up_raw).to(torch.bfloat16).to(torch.float32)).to(torch.bfloat16)
        h = (up_raw * gelu).to(torch.bfloat16)
    else:
        raise ValueError(f"Unsupported GLU activation: {activation}")

    dz = torch.cat([d_gate, d_up], dim=-1) if gate_first else torch.cat([d_up, d_gate], dim=-1)
    return dz, h


def ref_glu_bwd(
    dh: Tensor,
    z: Tensor,
    activation: int,
    gate_first: bool,
    clamp_limit: float,
    *,
    out_specs: dict[str, dict] | None = None,
) -> dict[str, Tensor]:
    """Reference for `glu_bwd`."""
    dz, h = _glu_backward_f32(dh, z, activation, gate_first, clamp_limit)
    out: dict[str, Tensor] = {"dz": dz}
    if out_specs:
        req_fp8 = (out_specs.get("out_dz_fp8") or {}).get("presence") == "requested"
        req_scale = (out_specs.get("out_dz_scale") or {}).get("presence") == "requested"
        req_h = (out_specs.get("out_h") or {}).get("presence") == "requested"
        if req_fp8 or req_scale:
            dz_q, dz_s = _quantize_mxfp8_row(dz)
            if req_fp8:
                out["out_dz_fp8"] = dz_q
            if req_scale:
                out["out_dz_scale"] = dz_s
        if req_h:
            out["out_h"] = h
    return out


def ref_glu_quantize_mxfp8_bwd(
    dh: Tensor,
    z: Tensor,
    activation: int,
    gate_first: bool,
    clamp_limit: float,
) -> dict[str, Tensor]:
    """Reference for `glu_quantize_mxfp8_bwd`."""
    dz, h = _glu_backward_f32(dh, z, activation, gate_first, clamp_limit)
    dz_row, dz_row_scale = _quantize_mxfp8_row(dz)
    dz_col, dz_col_scale = _quantize_mxfp8_col(dz)
    h_col, h_col_scale = _quantize_mxfp8_col(h)
    return {
        "dz_row": dz_row,
        "dz_row_scale": dz_row_scale,
        "dz_col": dz_col,
        "dz_col_scale": dz_col_scale,
        "h_col": h_col,
        "h_col_scale": h_col_scale,
    }
