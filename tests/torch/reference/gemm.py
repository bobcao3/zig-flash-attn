"""Pure-PyTorch references for BF16, FP8, MXFP8, fused-GLU, and fused-QK-RMSNorm-RoPE GEMM ops."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    from ._common import apply_activation, dequant_fp8_input, dequant_fp8_weight, scale_to_f32
    from .activations import _glu_forward_bf16
    from .norm import ref_qk_rms_norm_rope
    from .quantize import (
        _E4M3,
        _MIN_GROUP_SCALE_F32,
        _cdiv,
        _e8m0_ceil_from_amax,
        _e8m0_factor_f32,
        _quantize_mxfp8_row,
        ref_quantize_fp8,
    )
except ImportError:
    from _common import apply_activation, dequant_fp8_input, dequant_fp8_weight, scale_to_f32
    from activations import _glu_forward_bf16
    from norm import ref_qk_rms_norm_rope
    from quantize import (
        _E4M3,
        _MIN_GROUP_SCALE_F32,
        _cdiv,
        _e8m0_ceil_from_amax,
        _e8m0_factor_f32,
        _quantize_mxfp8_row,
        ref_quantize_fp8,
    )


def _dequant_mxfp8_col(x: Tensor, scale: Tensor) -> Tensor:
    """Dequantize columnwise MXFP8 `(k, cols)` with 4D swizzled scales `(ceil(k/128), ceil(cols/128), 32, 16)`."""
    k, cols = x.shape
    k_atoms, col_atoms, _, _ = scale.shape
    s = scale_to_f32(scale).reshape(k_atoms, col_atoms, 32, 4, 4)
    # Atom indices: (k_atom, col_atom, col%32, (col%128)//32, k_blk%4)
    # -> (k_atom, k_blk%4, col_atom, (col%128)//32, col%32) -> (k_blocks, cols_padded)
    s = s.permute(0, 4, 1, 3, 2).contiguous().reshape(k_atoms * 4, col_atoms * 128)
    s = s.repeat_interleave(32, dim=0)[:k, :cols]
    return x.to(torch.float32) * s


def _quantize_glu_block128_swizzled(h_bf16: Tensor, is_e8m0: bool) -> tuple[Tensor, Tensor]:
    """Match `glu_quantize.zig::BlockGlu(..., fill_padding=true)` and `gemm_fp8_sm120.zig::storeGlu`."""
    rows, cols = h_bf16.shape
    x_f32 = h_bf16.to(torch.float32)
    b128 = cols // 128
    x_blk = x_f32.reshape(rows, b128, 128)
    amax = x_blk.abs().amax(dim=-1)
    rm = _cdiv(rows, 128)
    kb = _cdiv(b128, 4)

    if is_e8m0:
        scales = _e8m0_ceil_from_amax(amax)
        factor = _e8m0_factor_f32(scales).unsqueeze(-1)
        q = (x_blk * factor).to(_E4M3).reshape(rows, cols)
        padded_s = torch.zeros((rm * 128, kb * 4), dtype=torch.uint8, device=h_bf16.device)
        padded_s[:rows, :b128] = scales
        s_swz = padded_s.reshape(rm, 4, 32, kb, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(rm, kb, 32, 16)
        return q, s_swz

    inv_448 = torch.tensor(0x3B124925, dtype=torch.int32).view(torch.float32).to(h_bf16.device)
    min_s = _MIN_GROUP_SCALE_F32.to(h_bf16.device)
    scales = torch.maximum(amax * inv_448, min_s)
    q = (x_blk / scales.unsqueeze(-1)).to(_E4M3).reshape(rows, cols)
    padded_s = torch.zeros((rm * 128, kb * 4), dtype=torch.float32, device=h_bf16.device)
    padded_s[:rows, :b128] = scales
    s_swz = padded_s.reshape(rm, 4, 32, kb, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(rm, kb, 32, 16)
    return q, s_swz


def ref_gemm_bf16(
    a: Tensor,
    b: Tensor,
    b_up: Tensor | None,
    bias: Tensor | None,
    bias_up: Tensor | None,
    residual: Tensor | None,
    activation: int,
    *,
    out_specs: dict[str, dict] | None = None,
) -> dict[str, Tensor]:
    """Reference for `gemm_bf16` (store_bf16, store_f32, and gated variants)."""
    orig_shape = a.shape
    k = orig_shape[-1]
    n = b.shape[0]
    a_2d = a.reshape(-1, k).to(torch.float32)
    b_f32 = b.to(torch.float32)
    bias_f32 = bias.to(torch.float32) if bias is not None else None

    if b_up is not None:
        g = F.linear(a_2d, b_f32, bias_f32)
        bias_up_f32 = bias_up.to(torch.float32) if bias_up is not None else None
        u = F.linear(a_2d, b_up.to(torch.float32), bias_up_f32)
        out = apply_activation(g, int(activation)) * u
    else:
        out = F.linear(a_2d, b_f32, bias_f32)
        out = apply_activation(out, int(activation))

    if residual is not None:
        out = out + residual.reshape(-1, n).to(torch.float32)

    out_et = "bf16"
    if out_specs and "out" in out_specs and out_specs["out"].get("element_type"):
        out_et = out_specs["out"]["element_type"]
    out_dtype = torch.float32 if out_et == "f32" else torch.bfloat16
    return {"out": out.reshape(*orig_shape[:-1], n).to(out_dtype)}


def ref_gemm_fp8(
    a: Tensor,
    b: Tensor,
    b_up: Tensor | None,
    a_scale: Tensor,
    b_scale: Tensor,
    up_scale: Tensor | None,
    bias: Tensor | None,
    bias_up: Tensor | None,
    residual: Tensor | None,
    activation: int,
    fast_accum: bool,
    *,
    out_specs: dict[str, dict] | None = None,
) -> dict[str, Tensor]:
    """Reference for `gemm_fp8` (tensorwise, rowwise, block128, gated, unpadded `n`)."""
    del fast_accum
    orig_shape = a.shape
    k = orig_shape[-1]
    padded_n = b.shape[0]
    n = padded_n
    if out_specs and "out" in out_specs:
        out_spec = out_specs["out"]
        if out_spec.get("last_extent") is not None:
            n = int(out_spec["last_extent"])
        elif out_spec.get("shape"):
            n = int(out_spec["shape"][-1])

    a_deq = dequant_fp8_input(a, a_scale).reshape(-1, k)
    b_deq = dequant_fp8_weight(b, b_scale)[:n]

    if b_up is not None:
        if up_scale is None:
            raise ValueError("up_scale is required for gated gemm_fp8")
        up_deq = dequant_fp8_weight(b_up, up_scale)[:n]
        g = F.linear(a_deq, b_deq)
        if bias is not None:
            g = g + bias.to(torch.float32)[:n]
        u = F.linear(a_deq, up_deq)
        if bias_up is not None:
            u = u + bias_up.to(torch.float32)[:n]
        out = apply_activation(g, int(activation)) * u
    else:
        out = F.linear(a_deq, b_deq)
        if bias is not None:
            out = out + bias.to(torch.float32)[:n]
        out = apply_activation(out, int(activation))

    if residual is not None:
        out = out + residual.reshape(-1, n).to(torch.float32)

    return {"out": out.reshape(*orig_shape[:-1], n).to(torch.bfloat16)}


def ref_gemm_mxfp8(
    a: Tensor,
    b: Tensor,
    a_scale: Tensor,
    b_scale: Tensor,
    bias: Tensor | None,
    residual: Tensor | None,
    low: Tensor | None,
    up: Tensor | None,
    transpose_a: bool,
    fast_accum: bool = False,
    *,
    out_specs: dict[str, dict] | None = None,
) -> dict[str, Tensor]:
    """Reference for `gemm_mxfp8` (AB^T with optional bias/residual/low-rank, and A^T B)."""
    del fast_accum
    if transpose_a:
        a_deq = _dequant_mxfp8_col(a, a_scale)
        b_deq = _dequant_mxfp8_col(b, b_scale)
        out = a_deq.transpose(0, 1) @ b_deq
        return {"out": out.to(torch.bfloat16)}

    orig_shape = a.shape
    k = orig_shape[-1]
    padded_n = b.shape[0]
    n = padded_n
    if out_specs and "out" in out_specs:
        out_spec = out_specs["out"]
        if out_spec.get("last_extent") is not None:
            n = int(out_spec["last_extent"])
        elif out_spec.get("shape"):
            n = int(out_spec["shape"][-1])

    a_deq = dequant_fp8_input(a, a_scale).reshape(-1, k)
    b_deq = dequant_fp8_weight(b, b_scale)[:n]
    out = F.linear(a_deq, b_deq)

    if low is not None and up is not None:
        low_2d = low.reshape(-1, low.shape[-1]).to(torch.float32)
        up_f32 = up.to(torch.float32)[:n]
        out = out + F.linear(low_2d, up_f32)
    if bias is not None:
        out = out + bias.to(torch.float32)[:n]
    if residual is not None:
        out = out + residual.reshape(-1, n).to(torch.float32)

    return {"out": out.reshape(*orig_shape[:-1], n).to(torch.bfloat16)}


def ref_gemm_glu_quantize(
    a: Tensor,
    w1: Tensor,
    a_scale: Tensor,
    w1_scale: Tensor,
    format: int,
    activation: int,
    gate_first: bool,
    clamp_limit: float,
    hidden: int,
    fast_accum: bool = False,
    *,
    out_specs: dict[str, dict] | None = None,
) -> dict[str, Tensor]:
    """Reference for `gemm_glu_quantize` across all 4 FP8/MXFP8 recipes."""
    del fast_accum
    a_deq = dequant_fp8_input(a, a_scale)
    w1_deq = dequant_fp8_weight(w1, w1_scale)
    z = F.linear(a_deq, w1_deq).to(torch.bfloat16)
    h_bf16 = _glu_forward_bf16(z, int(activation), bool(gate_first), float(clamp_limit), int(hidden))

    fmt = int(format)
    if fmt == 0:
        h_out, h_scale_out = _quantize_mxfp8_row(h_bf16)
    elif fmt == 1:
        h_out, h_scale_out = _quantize_glu_block128_swizzled(h_bf16, is_e8m0=True)
    elif fmt == 2:
        h_out, h_scale_out = _quantize_glu_block128_swizzled(h_bf16, is_e8m0=False)
    elif fmt == 3:
        q_res = ref_quantize_fp8(h_bf16, granularity=1, scale_layout=0, static_scale=None)
        h_out, h_scale_out = q_res["q_out"], q_res["scale_out"]
    else:
        raise ValueError(f"Unsupported GLU format: {format}")

    res: dict[str, Tensor] = {"h_out": h_out, "h_scale_out": h_scale_out}
    if out_specs and (out_specs.get("z_out") or {}).get("presence") == "requested":
        res["z_out"] = z
    return res


def ref_gemm_mxfp8_qk_rms_norm_rope(
    a: Tensor,
    b: Tensor,
    a_scale: Tensor,
    b_scale: Tensor,
    qk_scales: Tensor,
    rope: Tensor,
    eps: float,
    head_dim: int,
    fast_accum: bool = False,
    *,
    out_specs: dict[str, dict] | None = None,
) -> dict[str, Tensor]:
    """Reference for `gemm_mxfp8_qk_rms_norm_rope`."""
    del fast_accum
    a_deq = dequant_fp8_input(a, a_scale)
    b_deq = dequant_fp8_weight(b, b_scale)
    z = F.linear(a_deq, b_deq).to(torch.bfloat16)
    res = ref_qk_rms_norm_rope(z, qk_scales, rope, float(eps), int(head_dim))
    if out_specs and (out_specs.get("z_out") or {}).get("presence") == "requested":
        res["z_out"] = z
    return res
