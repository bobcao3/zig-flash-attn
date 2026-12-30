"""FlashAttention public API and autograd wrappers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from . import _ops  # noqa: F401
from ._output_allocators import (
    allocate_attn_bwd_outputs,
    allocate_attn_fwd_outputs,
    allocate_inter_seq_attn_bwd_outputs,
    allocate_inter_seq_attn_fwd_outputs,
    allocate_prepare_inter_seq_meta_outputs,
)


@dataclass(frozen=True)
class InterSequenceMetadata:
    _tensors: tuple[Tensor, Tensor, Tensor]


def _ready(t: Tensor) -> Tensor:
    ok = (
        t.shape[-1] % 8 == 0
        and t.stride(-1) == 1
        and all(s % 8 == 0 for s in t.stride()[:-1])
        and (torch.compiler.is_compiling() or t.data_ptr() % 16 == 0)
    )
    return t if ok else t.contiguous()


def _window(window_size: tuple[int, int], causal: bool) -> tuple[int, int]:
    wl, wr = int(window_size[0]), int(window_size[1])
    if wl < -1 or wr < -1:
        raise ValueError(f"window_size entries must be >= -1, got {window_size}")
    return (wl, 0 if causal else wr)


def _scale(q: Tensor, softmax_scale: float | None) -> float:
    return (q.shape[-1] ** -0.5) if softmax_scale is None else float(softmax_scale)


class _AttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, max_sq, max_sk, scale, window):
        q, k, v = _ready(q), _ready(k), _ready(v)
        out, lse, ws = allocate_attn_fwd_outputs(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_sq,
            max_seqlen_k=max_sk,
            window_left=window[0],
            window_right=window[1],
        )
        torch.ops.zfa.zfa_attn_fwd.default(q, k, v, cu_q, cu_k, max_sq, max_sk, scale, window[0], window[1], out, lse, ws)
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k)
        ctx.meta = (max_sq, max_sk, scale, window)
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, dout, _dlse):
        q, k, v, out, lse, cu_q, cu_k = ctx.saved_tensors
        max_sq, max_sk, scale, window = ctx.meta
        dout = _ready(dout.contiguous())
        lse = lse.contiguous()
        dq, dk, dv, ws = allocate_attn_bwd_outputs(
            q,
            k,
            v,
            out,
            dout,
            lse,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_sq,
            max_seqlen_k=max_sk,
            window_left=window[0],
            window_right=window[1],
        )
        torch.ops.zfa.zfa_attn_bwd.default(
            q, k, v, out, dout, lse, cu_q, cu_k, max_sq, max_sk, scale, window[0], window[1], dq, dk, dv, ws,
        )
        return dq, dk, dv, None, None, None, None, None, None


class _InterSeqAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, vis, vis_t, cvk, cvq, win_s, scale, window):
        q, k, v = _ready(q), _ready(k), _ready(v)
        cu_q, cu_k, vis, cvk = cu_q.contiguous(), cu_k.contiguous(), vis.contiguous(), cvk.contiguous()
        win_s = win_s.contiguous() if win_s is not None else None
        out, lse, ws = allocate_inter_seq_attn_fwd_outputs(
            q,
            k,
            v,
            cu_q,
            cu_k,
            vis,
            cvk,
            window_sizes=win_s,
            window_left=window[0],
            window_right=window[1],
        )
        torch.ops.zfa.zfa_inter_seq_attn_fwd.default(
            q, k, v, cu_q, cu_k, vis, cvk, win_s, scale, window[0], window[1], out, lse, ws,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k, vis_t, cvq, win_s)
        ctx.meta = (scale, window)
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, dout, _dlse):
        q, k, v, out, lse, cu_q, cu_k, vis_t, cvq, win_s = ctx.saved_tensors
        scale, window = ctx.meta
        dout = _ready(dout.contiguous())
        lse, vis_t, cvq = lse.contiguous(), vis_t.contiguous(), cvq.contiguous()
        dq, dk, dv, ws = allocate_inter_seq_attn_bwd_outputs(
            q,
            k,
            v,
            out,
            dout,
            lse,
            cu_q,
            cu_k,
            vis_t,
            cvq,
            window_sizes=win_s,
            window_left=window[0],
            window_right=window[1],
        )
        torch.ops.zfa.zfa_inter_seq_attn_bwd.default(
            q, k, v, out, dout, lse, cu_q, cu_k, vis_t, cvq, win_s, scale, window[0], window[1], dq, dk, dv, ws,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None


def prepare_inter_sequence_metadata(
    cu_seqlens_q: Tensor, cu_seqlens_k: Tensor, visibility_bits: Tensor,
) -> InterSequenceMetadata:
    cu_q, cu_k, vis = cu_seqlens_q.contiguous(), cu_seqlens_k.contiguous(), visibility_bits.contiguous()
    vis_t, cvk, cvq = allocate_prepare_inter_seq_meta_outputs(cu_q, cu_k, vis)
    torch.ops.zfa.zfa_prepare_inter_seq_meta.default(cu_q, cu_k, vis, vis_t, cvk, cvq)
    return InterSequenceMetadata((vis_t, cvk, cvq))


def flash_attn_func(
    q: Tensor, k: Tensor, v: Tensor,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    return_attn_probs: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    out, lse = _AttnFn.apply(q, k, v, None, None, 0, 0, _scale(q, softmax_scale), _window(window_size, causal))
    return (out, lse) if return_attn_probs else out


def flash_attn_varlen_func(
    q: Tensor, k: Tensor, v: Tensor,
    cu_seqlens_q: Tensor, cu_seqlens_k: Tensor,
    max_seqlen_q: int, max_seqlen_k: int,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    return_attn_probs: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    out, lse = _AttnFn.apply(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, _scale(q, softmax_scale), _window(window_size, causal))
    return (out, lse) if return_attn_probs else out


def flash_attn_qkvpacked_func(
    qkv: Tensor,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    num_heads_q: int | None = None,
    return_attn_probs: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    if qkv.ndim == 5:
        q, k, v = qkv.unbind(dim=-3)
    else:
        assert num_heads_q is not None
        hkv = (qkv.shape[-2] - num_heads_q) // 2
        q, k, v = qkv.split([num_heads_q, hkv, hkv], dim=-2)
    return flash_attn_func(q, k, v, softmax_scale=softmax_scale, causal=causal, window_size=window_size, return_attn_probs=return_attn_probs)


def flash_attn_kvpacked_func(
    q: Tensor, kv: Tensor,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    return_attn_probs: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    k, v = kv.unbind(dim=-3)
    return flash_attn_func(q, k, v, softmax_scale=softmax_scale, causal=causal, window_size=window_size, return_attn_probs=return_attn_probs)


def flash_attn_varlen_kvpacked_func(
    q: Tensor, kv: Tensor,
    cu_seqlens_q: Tensor, cu_seqlens_k: Tensor,
    max_seqlen_q: int, max_seqlen_k: int,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    return_attn_probs: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    k, v = kv.unbind(dim=-3)
    return flash_attn_varlen_func(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        softmax_scale=softmax_scale, causal=causal, window_size=window_size, return_attn_probs=return_attn_probs,
    )


def flash_attn_inter_sequence_func(
    q: Tensor, k: Tensor, v: Tensor,
    cu_seqlens_q: Tensor, cu_seqlens_k: Tensor,
    max_seqlen_q: int, max_seqlen_k: int,
    visibility_bits: Tensor,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    window_sizes: Tensor | None = None,
    metadata: InterSequenceMetadata | None = None,
    return_attn_probs: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    del max_seqlen_q, max_seqlen_k
    if window_sizes is not None and (causal or window_size != (-1, -1)):
        raise ValueError("window_sizes cannot be combined with causal or window_size")
    meta = prepare_inter_sequence_metadata(cu_seqlens_q, cu_seqlens_k, visibility_bits) if metadata is None else metadata
    vis_t, cvk, cvq = meta._tensors
    out, lse = _InterSeqAttnFn.apply(
        q, k, v, cu_seqlens_q, cu_seqlens_k, visibility_bits, vis_t, cvk, cvq, window_sizes,
        _scale(q, softmax_scale), _window(window_size, causal),
    )
    return (out, lse) if return_attn_probs else out


def flash_attn_inter_sequence_kvpacked_func(
    q: Tensor, kv: Tensor,
    cu_seqlens_q: Tensor, cu_seqlens_k: Tensor,
    max_seqlen_q: int, max_seqlen_k: int,
    visibility_bits: Tensor,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    window_sizes: Tensor | None = None,
    metadata: InterSequenceMetadata | None = None,
    return_attn_probs: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    k, v = kv.unbind(dim=-3)
    return flash_attn_inter_sequence_func(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, visibility_bits,
        softmax_scale=softmax_scale, causal=causal, window_size=window_size, window_sizes=window_sizes,
        metadata=metadata, return_attn_probs=return_attn_probs,
    )
