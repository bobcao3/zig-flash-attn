"""BF16, FP8, and MXFP8 GEMM and fused epilogue wrappers using plain tensors."""

from __future__ import annotations

import torch
from torch import Tensor

from . import _ops  # noqa: F401
from ._output_allocators import (
    allocate_gemm_bf16_outputs,
    allocate_gemm_fp8_outputs,
    allocate_gemm_glu_quantize_outputs,
    allocate_gemm_glu_quantize_views_outputs,
    allocate_gemm_mxfp8_outputs,
    allocate_gemm_mxfp8_qk_rms_norm_rope_outputs,
)

_ACT = {"none": 0, "silu": 1, "gelu_tanh": 2, "gelu": 3}
_GLU_ACT = {"swiglu": 0, "geglu_tanh": 1}
_E8M0 = getattr(torch, "float8_e8m0fnu", torch.uint8)


def _is_e8m0(dtype: torch.dtype) -> bool:
    return dtype in (torch.uint8, _E8M0)


def gemm_bf16(
    a: Tensor,
    b: Tensor,
    *,
    bias: Tensor | None = None,
    residual: Tensor | None = None,
    activation: str = "none",
    out_dtype: torch.dtype = torch.bfloat16,
    out: Tensor | None = None,
) -> Tensor:
    act_id = _ACT[activation]
    out, ws = allocate_gemm_bf16_outputs(
        a, b, bias=bias, residual=residual, activation=act_id, out=out, out_dtype=out_dtype,
    )
    torch.ops.zfa.zfa_gemm_bf16.default(a, b, None, bias, None, residual, act_id, out, ws)
    return out


def gemm_bf16_gated(
    a: Tensor,
    w_gate: Tensor,
    w_up: Tensor,
    *,
    bias_gate: Tensor | None = None,
    bias_up: Tensor | None = None,
    residual: Tensor | None = None,
    activation: str = "silu",
    out: Tensor | None = None,
) -> Tensor:
    act_id = _ACT[activation]
    out, ws = allocate_gemm_bf16_outputs(
        a, w_gate, b_up=w_up, bias=bias_gate, bias_up=bias_up, residual=residual, activation=act_id, out=out,
    )
    torch.ops.zfa.zfa_gemm_bf16.default(a, w_gate, w_up, bias_gate, bias_up, residual, act_id, out, ws)
    return out


def gemm_fp8(
    a: Tensor,
    b: Tensor,
    a_scale: Tensor,
    b_scale: Tensor,
    *,
    bias: Tensor | None = None,
    residual: Tensor | None = None,
    activation: str = "none",
    fast_accum: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    act_id = _ACT[activation]
    out, ws = allocate_gemm_fp8_outputs(
        a,
        b,
        a_scale,
        b_scale,
        bias=bias,
        residual=residual,
        activation=act_id,
        fast_accum=fast_accum,
        out=out,
    )
    torch.ops.zfa.zfa_gemm_fp8.default(
        a, b, None, a_scale, b_scale, None, bias, None, residual, act_id, fast_accum, out, ws,
    )
    return out


def gemm_fp8_fast_accum(
    a: Tensor,
    b: Tensor,
    a_scale: Tensor,
    b_scale: Tensor,
    *,
    bias: Tensor | None = None,
    residual: Tensor | None = None,
    activation: str = "none",
    out: Tensor | None = None,
) -> Tensor:
    return gemm_fp8(
        a,
        b,
        a_scale,
        b_scale,
        bias=bias,
        residual=residual,
        activation=activation,
        fast_accum=True,
        out=out,
    )


def gemm_fp8_gated(
    a: Tensor,
    w_gate: Tensor,
    w_up: Tensor,
    a_scale: Tensor,
    gate_scale: Tensor,
    up_scale: Tensor,
    *,
    bias_gate: Tensor | None = None,
    bias_up: Tensor | None = None,
    residual: Tensor | None = None,
    activation: str = "silu",
    fast_accum: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    act_id = _ACT[activation]
    out, ws = allocate_gemm_fp8_outputs(
        a,
        w_gate,
        a_scale,
        gate_scale,
        b_up=w_up,
        up_scale=up_scale,
        bias=bias_gate,
        bias_up=bias_up,
        residual=residual,
        activation=act_id,
        fast_accum=fast_accum,
        out=out,
    )
    torch.ops.zfa.zfa_gemm_fp8.default(
        a, w_gate, w_up, a_scale, gate_scale, up_scale, bias_gate, bias_up, residual, act_id, fast_accum, out, ws,
    )
    return out


def gemm_fp8_gated_fast_accum(
    a: Tensor,
    w_gate: Tensor,
    w_up: Tensor,
    a_scale: Tensor,
    gate_scale: Tensor,
    up_scale: Tensor,
    *,
    bias_gate: Tensor | None = None,
    bias_up: Tensor | None = None,
    residual: Tensor | None = None,
    activation: str = "silu",
    out: Tensor | None = None,
) -> Tensor:
    return gemm_fp8_gated(
        a,
        w_gate,
        w_up,
        a_scale,
        gate_scale,
        up_scale,
        bias_gate=bias_gate,
        bias_up=bias_up,
        residual=residual,
        activation=activation,
        fast_accum=True,
        out=out,
    )


def _gemm_mxfp8(
    a: Tensor,
    b: Tensor,
    a_scale: Tensor,
    b_scale: Tensor,
    *,
    bias: Tensor | None = None,
    residual: Tensor | None = None,
    low: Tensor | None = None,
    up: Tensor | None = None,
    fast_accum: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    out, ws = allocate_gemm_mxfp8_outputs(
        a,
        b,
        a_scale,
        b_scale,
        bias=bias,
        residual=residual,
        low=low,
        up=up,
        transpose_a=False,
        fast_accum=fast_accum,
        out=out,
    )
    torch.ops.zfa.zfa_gemm_mxfp8.default(
        a, b, a_scale, b_scale, bias, residual, low, up, False, fast_accum, out, ws,
    )
    return out


def gemm_mxfp8(
    a: Tensor,
    b: Tensor,
    a_scale: Tensor,
    b_scale: Tensor,
    *,
    bias: Tensor | None = None,
    residual: Tensor | None = None,
    low: Tensor | None = None,
    up: Tensor | None = None,
    out: Tensor | None = None,
) -> Tensor:
    return _gemm_mxfp8(
        a, b, a_scale, b_scale, bias=bias, residual=residual, low=low, up=up, fast_accum=False, out=out,
    )


def gemm_mxfp8_fast_accum(
    a: Tensor,
    b: Tensor,
    a_scale: Tensor,
    b_scale: Tensor,
    *,
    bias: Tensor | None = None,
    residual: Tensor | None = None,
    low: Tensor | None = None,
    up: Tensor | None = None,
    out: Tensor | None = None,
) -> Tensor:
    return _gemm_mxfp8(
        a, b, a_scale, b_scale, bias=bias, residual=residual, low=low, up=up, fast_accum=True, out=out,
    )


def gemm_mxfp8_tn(
    a: Tensor,
    b: Tensor,
    a_scale: Tensor,
    b_scale: Tensor,
    *,
    out: Tensor | None = None,
) -> Tensor:
    out, ws = allocate_gemm_mxfp8_outputs(a, b, a_scale, b_scale, transpose_a=True, fast_accum=False, out=out)
    torch.ops.zfa.zfa_gemm_mxfp8.default(a, b, a_scale, b_scale, None, None, None, None, True, False, out, ws)
    return out


def _unpack_glu_operands(
    operands: tuple[Tensor, ...],
    *,
    w1: Tensor | None,
    w1_scale: Tensor | None,
    w_gate: Tensor | None,
    w_up: Tensor | None,
    a_scale: Tensor | None,
    gate_scale: Tensor | None,
    up_scale: Tensor | None,
):
    if len(operands) == 3:
        if any(
            x is not None
            for x in (w1, w1_scale, w_gate, w_up, a_scale, gate_scale, up_scale)
        ):
            raise TypeError("Duplicate packed GLU operands")
        pos_w1, pos_a_scale, pos_w1_scale = operands
        return True, (pos_w1, pos_a_scale, pos_w1_scale)
    if len(operands) == 5:
        if any(
            x is not None
            for x in (w1, w1_scale, w_gate, w_up, a_scale, gate_scale, up_scale)
        ):
            raise TypeError("Duplicate two-view GLU operands")
        return False, operands
    if len(operands) != 0:
        raise TypeError("Expected 3 packed or 5 two-view positional tensor operands")

    has_packed = w1 is not None or w1_scale is not None
    has_views = any(x is not None for x in (w_gate, w_up, gate_scale, up_scale))
    if has_packed and has_views:
        raise ValueError("Cannot mix packed w1/w1_scale with w_gate/w_up")
    if has_packed:
        if w1 is None or a_scale is None or w1_scale is None:
            raise ValueError("Expected packed w1, a_scale, and w1_scale")
        return True, (w1, a_scale, w1_scale)
    if any(x is None for x in (w_gate, w_up, a_scale, gate_scale, up_scale)):
        raise ValueError("Expected w_gate, w_up, a_scale, gate_scale, and up_scale")
    return False, (w_gate, w_up, a_scale, gate_scale, up_scale)


def _glu_projection(
    mx: bool,
    fast_accum: bool,
    a: Tensor,
    operands: tuple[Tensor, ...],
    *,
    activation: str,
    clamp_limit: float,
    hidden: int | None,
    out_z: Tensor | None,
    gate_first: bool,
    w1: Tensor | None,
    w1_scale: Tensor | None,
    w_gate: Tensor | None,
    w_up: Tensor | None,
    a_scale: Tensor | None,
    gate_scale: Tensor | None,
    up_scale: Tensor | None,
):
    packed, parsed = _unpack_glu_operands(
        operands,
        w1=w1,
        w1_scale=w1_scale,
        w_gate=w_gate,
        w_up=w_up,
        a_scale=a_scale,
        gate_scale=gate_scale,
        up_scale=up_scale,
    )
    if packed:
        weight_packed, x_scale, weight_scale = parsed
        scales = (x_scale, weight_scale)
        width = weight_packed.shape[0] // 2
        args = (a, weight_packed, x_scale, weight_scale)
        allocate = allocate_gemm_glu_quantize_outputs
        op = torch.ops.zfa.zfa_gemm_glu_quantize.default
    else:
        if not gate_first:
            raise ValueError("Two-view GLU quantize requires gate_first=True")
        if out_z is not None:
            raise ValueError("Two-view GLU quantize does not support caller out_z")
        wg, wu, x_scale, gs, us = parsed
        scales = (x_scale, gs, us)
        width = wg.shape[0]
        args = (a, wg, wu, x_scale, gs, us)
        allocate = allocate_gemm_glu_quantize_views_outputs
        op = torch.ops.zfa.zfa_gemm_glu_quantize_views.default

    act = _GLU_ACT[activation]
    fmt = (
        0
        if mx
        else (1 if _is_e8m0(x_scale.dtype) else 2)
        if x_scale.ndim == 4
        else 3
    )
    if fmt == 3 and any(s.dtype != torch.float32 for s in scales):
        raise ValueError("Rowwise FP8 GLU requires float32 scales")
    hid = width if hidden is None else hidden
    buffers = allocate(
        *args,
        format=fmt,
        activation=act,
        gate_first=gate_first,
        hidden=hid,
        fast_accum=fast_accum,
        z_out=out_z,
    )
    op(*args, fmt, act, gate_first, float(clamp_limit), hid, fast_accum, *buffers)
    return buffers[0], buffers[1]


def gemm_fp8_glu_quantize(
    a: Tensor,
    *operands: Tensor,
    activation: str = "swiglu",
    clamp_limit: float = float("inf"),
    hidden: int | None = None,
    out_z: Tensor | None = None,
    gate_first: bool = True,
    w1: Tensor | None = None,
    w1_scale: Tensor | None = None,
    w_gate: Tensor | None = None,
    w_up: Tensor | None = None,
    a_scale: Tensor | None = None,
    gate_scale: Tensor | None = None,
    up_scale: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    return _glu_projection(
        False,
        False,
        a,
        operands,
        activation=activation,
        clamp_limit=clamp_limit,
        hidden=hidden,
        out_z=out_z,
        gate_first=gate_first,
        w1=w1,
        w1_scale=w1_scale,
        w_gate=w_gate,
        w_up=w_up,
        a_scale=a_scale,
        gate_scale=gate_scale,
        up_scale=up_scale,
    )


def gemm_fp8_glu_quantize_fast_accum(
    a: Tensor,
    *operands: Tensor,
    activation: str = "swiglu",
    clamp_limit: float = float("inf"),
    hidden: int | None = None,
    out_z: Tensor | None = None,
    gate_first: bool = True,
    w1: Tensor | None = None,
    w1_scale: Tensor | None = None,
    w_gate: Tensor | None = None,
    w_up: Tensor | None = None,
    a_scale: Tensor | None = None,
    gate_scale: Tensor | None = None,
    up_scale: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    return _glu_projection(
        False,
        True,
        a,
        operands,
        activation=activation,
        clamp_limit=clamp_limit,
        hidden=hidden,
        out_z=out_z,
        gate_first=gate_first,
        w1=w1,
        w1_scale=w1_scale,
        w_gate=w_gate,
        w_up=w_up,
        a_scale=a_scale,
        gate_scale=gate_scale,
        up_scale=up_scale,
    )


def gemm_mxfp8_glu_quantize(
    a: Tensor,
    *operands: Tensor,
    activation: str = "swiglu",
    clamp_limit: float = float("inf"),
    hidden: int | None = None,
    out_z: Tensor | None = None,
    gate_first: bool = True,
    w1: Tensor | None = None,
    w1_scale: Tensor | None = None,
    w_gate: Tensor | None = None,
    w_up: Tensor | None = None,
    a_scale: Tensor | None = None,
    gate_scale: Tensor | None = None,
    up_scale: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    return _glu_projection(
        True,
        False,
        a,
        operands,
        activation=activation,
        clamp_limit=clamp_limit,
        hidden=hidden,
        out_z=out_z,
        gate_first=gate_first,
        w1=w1,
        w1_scale=w1_scale,
        w_gate=w_gate,
        w_up=w_up,
        a_scale=a_scale,
        gate_scale=gate_scale,
        up_scale=up_scale,
    )


def gemm_mxfp8_glu_quantize_fast_accum(
    a: Tensor,
    *operands: Tensor,
    activation: str = "swiglu",
    clamp_limit: float = float("inf"),
    hidden: int | None = None,
    out_z: Tensor | None = None,
    gate_first: bool = True,
    w1: Tensor | None = None,
    w1_scale: Tensor | None = None,
    w_gate: Tensor | None = None,
    w_up: Tensor | None = None,
    a_scale: Tensor | None = None,
    gate_scale: Tensor | None = None,
    up_scale: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    return _glu_projection(
        True,
        True,
        a,
        operands,
        activation=activation,
        clamp_limit=clamp_limit,
        hidden=hidden,
        out_z=out_z,
        gate_first=gate_first,
        w1=w1,
        w1_scale=w1_scale,
        w_gate=w_gate,
        w_up=w_up,
        a_scale=a_scale,
        gate_scale=gate_scale,
        up_scale=up_scale,
    )


def _gemm_mxfp8_qk_rms_norm_rope(
    a: Tensor,
    b: Tensor,
    a_scale: Tensor,
    b_scale: Tensor,
    qk_scales: Tensor,
    rope: Tensor,
    *,
    head_dim: int,
    eps: float = 1e-6,
    fast_accum: bool = False,
    out_z: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    q_out, kv_out, out_z, ws = allocate_gemm_mxfp8_qk_rms_norm_rope_outputs(
        a, b, a_scale, b_scale, qk_scales, rope, head_dim=int(head_dim), fast_accum=fast_accum, z_out=out_z,
    )
    torch.ops.zfa.zfa_gemm_mxfp8_qk_rms_norm_rope.default(
        a, b, a_scale, b_scale, qk_scales, rope, float(eps), int(head_dim), fast_accum, q_out, kv_out, out_z, ws,
    )
    return q_out, kv_out


def gemm_mxfp8_qk_rms_norm_rope(
    a: Tensor,
    b: Tensor,
    a_scale: Tensor,
    b_scale: Tensor,
    qk_scales: Tensor,
    rope: Tensor,
    *,
    head_dim: int,
    eps: float = 1e-6,
    out_z: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    return _gemm_mxfp8_qk_rms_norm_rope(
        a, b, a_scale, b_scale, qk_scales, rope, head_dim=head_dim, eps=eps, fast_accum=False, out_z=out_z,
    )


def gemm_mxfp8_qk_rms_norm_rope_fast_accum(
    a: Tensor,
    b: Tensor,
    a_scale: Tensor,
    b_scale: Tensor,
    qk_scales: Tensor,
    rope: Tensor,
    *,
    head_dim: int,
    eps: float = 1e-6,
    out_z: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    return _gemm_mxfp8_qk_rms_norm_rope(
        a, b, a_scale, b_scale, qk_scales, rope, head_dim=head_dim, eps=eps, fast_accum=True, out_z=out_z,
    )
