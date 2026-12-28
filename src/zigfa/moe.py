"""Forward-only, single-device experts with on-device routing."""

import math

import torch

from . import _output_allocators as alloc
from .gemm import gemm_bf16, gemm_mxfp8, gemm_mxfp8_glu_quantize
from .quantize import quantize_mxfp8


def _inference(*args):
    for arg in args:
        if isinstance(arg, (list, tuple)):
            _inference(*arg)
        elif isinstance(arg, torch.Tensor) and arg.requires_grad:
            raise RuntimeError("Expert inference does not support gradients")


def _activation(activation, clamp_limit, mx=False):
    choices = ("swiglu", "geglu_tanh") if mx else ("silu", "gelu_tanh")
    if activation not in choices or not clamp_limit > 0:
        raise ValueError("Invalid activation or clamp limit")
    if activation == choices[1] and math.isfinite(clamp_limit):
        raise ValueError("Only SiLU supports a finite clamp limit")
    return int(activation == choices[1])


def grouped_gemm_bf16(a, b, offsets, *, out=None):
    _inference(a, b, offsets, out)
    (out,) = alloc.allocate_grouped_gemm_bf16_outputs(a, b, offsets, out=out)
    torch.ops.zfa.zfa_grouped_gemm_bf16.default(a, b, offsets, out)
    return out


def grouped_gemm_bf16_gated(
    a, w_gate, w_up, offsets, *, activation="silu", clamp_limit=math.inf, out=None
):
    _inference(a, w_gate, w_up, offsets, out)
    act = _activation(activation, clamp_limit)
    (out,) = alloc.allocate_grouped_gemm_bf16_gated_outputs(
        a, w_gate, w_up, offsets, activation=act, out=out
    )
    torch.ops.zfa.zfa_grouped_gemm_bf16_gated.default(
        a, w_gate, w_up, offsets, act, float(clamp_limit), out
    )
    return out


def grouped_gemm_mxfp8(a, b, a_scale, b_scale, offsets, *, n=None, out=None):
    _inference(a, b, a_scale, b_scale, offsets, out)
    if n is not None and out is not None and out.shape[-1] != n:
        raise ValueError("Output width differs from n")
    (out,) = alloc.allocate_grouped_gemm_mxfp8_outputs(
        a, b, a_scale, b_scale, offsets, n=n, out=out
    )
    torch.ops.zfa.zfa_grouped_gemm_mxfp8.default(a, b, a_scale, b_scale, offsets, out)
    return out


def grouped_gemm_mxfp8_glu_quantize(
    a,
    w_gate,
    w_up,
    a_scale,
    gate_scale,
    up_scale,
    offsets,
    *,
    activation="swiglu",
    clamp_limit=math.inf,
    hidden=None,
):
    args = (a, w_gate, w_up, a_scale, gate_scale, up_scale, offsets)
    _inference(*args)
    act = _activation(activation, clamp_limit, True)
    h = w_gate.shape[1] if hidden is None else hidden
    outputs = alloc.allocate_grouped_gemm_mxfp8_glu_quantize_outputs(
        *args, activation=act, hidden=h
    )
    torch.ops.zfa.zfa_grouped_gemm_mxfp8_glu_quantize.default(
        *args, act, float(clamp_limit), h, *outputs
    )
    return outputs


def dispatch_tokens_bf16(x, padded_order, padded_offsets, *, top_k, out=None):
    _inference(x, padded_order, padded_offsets, out)
    (out,) = alloc.allocate_dispatch_tokens_bf16_outputs(
        x, padded_order, padded_offsets, top_k=top_k, out=out
    )
    torch.ops.zfa.zfa_dispatch_tokens_bf16.default(
        x, padded_order, padded_offsets, top_k, out
    )
    return out


def dispatch_tokens_mxfp8(x, x_scale, padded_order, padded_offsets, *, top_k):
    args = (x, x_scale, padded_order, padded_offsets)
    _inference(*args)
    outputs = alloc.allocate_dispatch_tokens_mxfp8_outputs(*args, top_k=top_k)
    torch.ops.zfa.zfa_dispatch_tokens_mxfp8.default(*args, top_k, *outputs)
    return outputs


def combine_tokens_bf16(
    y, gather_index, padded_to_src, combine_sorted, *, top_k, out=None
):
    args = (y, gather_index, padded_to_src, combine_sorted)
    _inference(*args, out)
    if top_k <= 0 or gather_index.shape[0] % top_k:
        raise ValueError("Expected a whole number of tokens and positive top_k")
    (out,) = alloc.allocate_combine_tokens_bf16_outputs(*args, top_k=top_k, out=out)
    torch.ops.zfa.zfa_combine_tokens_bf16.default(*args, top_k, out)
    return out


def grouped_mlp_bf16(
    a, w_gate, w_up, w_down, offsets, *, activation="silu", clamp_limit=math.inf, out=None
):
    _inference(a, w_gate, w_up, w_down, offsets, out)
    h = grouped_gemm_bf16_gated(
        a, w_gate, w_up, offsets, activation=activation, clamp_limit=clamp_limit
    )
    return grouped_gemm_bf16(h, w_down, offsets, out=out)


def grouped_mlp_mxfp8(
    a,
    w_gate,
    w_up,
    w_down,
    a_scale,
    gate_scale,
    up_scale,
    down_scale,
    offsets,
    *,
    activation="swiglu",
    clamp_limit=math.inf,
    hidden=None,
    n=None,
    out=None,
):
    _inference(
        a, w_gate, w_up, w_down, a_scale, gate_scale, up_scale, down_scale, offsets, out
    )
    h, hs = grouped_gemm_mxfp8_glu_quantize(
        a,
        w_gate,
        w_up,
        a_scale,
        gate_scale,
        up_scale,
        offsets,
        activation=activation,
        clamp_limit=clamp_limit,
        hidden=hidden,
    )
    return grouped_gemm_mxfp8(h, w_down, hs, down_scale, offsets, n=n, out=out)


def routed_mlp_bf16(
    x,
    w_gate,
    w_up,
    w_down,
    padded_order,
    padded_offsets,
    gather_index,
    padded_to_src,
    combine_sorted,
    *,
    top_k,
    activation="silu",
    clamp_limit=math.inf,
    shared=None,
    out=None,
):
    _inference(
        x,
        w_gate,
        w_up,
        w_down,
        padded_order,
        padded_offsets,
        gather_index,
        padded_to_src,
        combine_sorted,
        shared,
        out,
    )
    if x.shape[0] == 0:
        if out is not None:
            return out
        return torch.empty((0, w_down.shape[1]), dtype=torch.bfloat16, device=x.device)
    a = dispatch_tokens_bf16(x, padded_order, padded_offsets, top_k=top_k)
    y = grouped_mlp_bf16(
        a,
        w_gate,
        w_up,
        w_down,
        padded_offsets,
        activation=activation,
        clamp_limit=clamp_limit,
    )
    routed = combine_tokens_bf16(
        y,
        gather_index,
        padded_to_src,
        combine_sorted,
        top_k=top_k,
        out=None if shared is not None else out,
    )
    if shared is None:
        return routed
    gate, up, down = shared
    offsets = torch.arange(2, device=x.device, dtype=torch.int32) * x.shape[0]
    h = grouped_gemm_bf16_gated(
        x, gate[None], up[None], offsets, activation=activation, clamp_limit=clamp_limit
    )
    return gemm_bf16(h, down, residual=routed, out=out)


def routed_mlp_mxfp8(
    x,
    w_gate,
    w_up,
    w_down,
    gate_scale,
    up_scale,
    down_scale,
    padded_order,
    padded_offsets,
    gather_index,
    padded_to_src,
    combine_sorted,
    *,
    top_k,
    activation="swiglu",
    clamp_limit=math.inf,
    hidden=None,
    shared=None,
    shared_scales=None,
    shared_hidden=None,
    x_scale=None,
    out=None,
):
    _inference(
        x,
        x_scale,
        w_gate,
        w_up,
        w_down,
        gate_scale,
        up_scale,
        down_scale,
        padded_order,
        padded_offsets,
        gather_index,
        padded_to_src,
        combine_sorted,
        shared,
        shared_scales,
        out,
    )
    if (shared is None) != (shared_scales is None):
        raise ValueError("Pass shared expert weights and scales together")
    d_out = x.shape[-1] if out is None else out.shape[-1]
    if x.shape[0] == 0:
        if out is not None:
            return out
        return torch.empty((0, d_out), dtype=torch.bfloat16, device=x.device)
    q, s = quantize_mxfp8(x) if x_scale is None else (x, x_scale)
    a, scales = dispatch_tokens_mxfp8(q, s, padded_order, padded_offsets, top_k=top_k)
    y = grouped_mlp_mxfp8(
        a,
        w_gate,
        w_up,
        w_down,
        scales,
        gate_scale,
        up_scale,
        down_scale,
        padded_offsets,
        activation=activation,
        clamp_limit=clamp_limit,
        hidden=hidden,
        n=d_out,
    )
    routed = combine_tokens_bf16(
        y,
        gather_index,
        padded_to_src,
        combine_sorted,
        top_k=top_k,
        out=None if shared is not None else out,
    )
    if shared is None:
        return routed
    gate, up, down = shared
    gs, us, ds = shared_scales
    h, hs = gemm_mxfp8_glu_quantize(
        q,
        gate,
        up,
        s,
        gs,
        us,
        activation=activation,
        clamp_limit=clamp_limit,
        hidden=shared_hidden,
    )
    return gemm_mxfp8(
        h,
        down,
        hs,
        ds,
        residual=routed,
        out=torch.empty_like(routed) if out is None else out,
    )


def select_experts(
    logits,
    *,
    top_k,
    bias=None,
    bias_rows=None,
    expert_scale=None,
    score_mode="sigmoid_renorm",
    n_group=1,
    topk_group=1,
    route_scale=1.0,
    eps=1e-20,
):
    """Select experts from FP32 logits. Bias affects ranking only."""
    _inference(logits, bias, bias_rows, expert_scale)
    modes = ("softmax", "softmax_renorm", "sigmoid_renorm", "sqrtsoftplus_renorm")
    if score_mode not in modes:
        raise ValueError("Unknown router score mode")
    if not 1 <= top_k <= 32:
        raise ValueError("Invalid top_k")
    outputs = alloc.allocate_select_experts_outputs(logits, top_k=top_k)
    torch.ops.zfa.zfa_select_experts.default(
        logits,
        bias,
        bias_rows,
        expert_scale,
        top_k,
        modes.index(score_mode),
        n_group,
        topk_group,
        float(route_scale),
        float(eps),
        *outputs,
    )
    return outputs


def _sort_routing(
    expert_ids,
    combine_weights,
    bias_rows,
    num_experts,
    pad_align,
    expert_start,
    num_bias_rows,
):
    _inference(expert_ids, combine_weights, bias_rows)
    if not 1 <= num_experts <= 1024 or not 0 <= num_bias_rows <= 8:
        raise ValueError("Invalid number of experts or bias rows")
    if expert_ids.ndim != 2:
        raise ValueError("Expected a matrix of expert IDs")
    outputs = alloc.allocate_sort_routing_outputs(
        expert_ids,
        combine_weights,
        bias_rows=bias_rows,
        num_experts=num_experts,
        pad_align=pad_align,
        expert_start=expert_start,
        num_bias_rows=num_bias_rows,
    )
    torch.ops.zfa.zfa_sort_routing.default(
        expert_ids,
        combine_weights,
        bias_rows,
        num_experts,
        pad_align,
        expert_start,
        num_bias_rows,
        *outputs,
    )
    return outputs


def sort_routing(
    expert_ids,
    combine_weights,
    *,
    num_experts,
    pad_align=128,
    expert_start=-1,
):
    """Build stable expert-major maps, leaving filtered gather slots at -1."""
    return _sort_routing(
        expert_ids, combine_weights, None, num_experts, pad_align, expert_start, 0
    )[:6]


def sort_routing_with_row_counts(
    expert_ids,
    combine_weights,
    bias_rows,
    *,
    num_experts,
    num_bias_rows,
    pad_align=128,
    expert_start=-1,
):
    """Also count routed pairs per bias row and expert."""
    if bias_rows is None or num_bias_rows == 0:
        raise ValueError("Expected bias row indices and a positive row count")
    return _sort_routing(
        expert_ids,
        combine_weights,
        bias_rows,
        num_experts,
        pad_align,
        expert_start,
        num_bias_rows,
    )[:7]


def route_tokens(
    logits,
    *,
    top_k,
    bias=None,
    bias_rows=None,
    expert_scale=None,
    score_mode="sigmoid_renorm",
    n_group=1,
    topk_group=1,
    route_scale=1.0,
    eps=1e-20,
    pad_align=128,
    expert_start=-1,
):
    """Select and sort routes. Pass the first five maps to routed_mlp_*."""
    pairs = select_experts(
        logits,
        top_k=top_k,
        bias=bias,
        bias_rows=bias_rows,
        expert_scale=expert_scale,
        score_mode=score_mode,
        n_group=n_group,
        topk_group=topk_group,
        route_scale=route_scale,
        eps=eps,
    )
    return sort_routing(
        *pairs,
        num_experts=logits.shape[1],
        pad_align=pad_align,
        expert_start=expert_start,
    )


def route_tokens_with_row_counts(
    logits,
    bias,
    bias_rows,
    *,
    top_k,
    expert_scale=None,
    score_mode="sigmoid_renorm",
    n_group=1,
    topk_group=1,
    route_scale=1.0,
    eps=1e-20,
    pad_align=128,
    expert_start=-1,
):
    """Select and sort with a multi-row bias, returning row counts as well."""
    pairs = select_experts(
        logits,
        top_k=top_k,
        bias=bias,
        bias_rows=bias_rows,
        expert_scale=expert_scale,
        score_mode=score_mode,
        n_group=n_group,
        topk_group=topk_group,
        route_scale=route_scale,
        eps=eps,
    )
    return sort_routing_with_row_counts(
        *pairs,
        bias_rows,
        num_experts=logits.shape[1],
        num_bias_rows=bias.shape[0],
        pad_align=pad_align,
        expert_start=expert_start,
    )
