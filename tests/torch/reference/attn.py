"""Pure-PyTorch float32 reference implementations for FlashAttention ops."""

from __future__ import annotations

import torch
from torch import Tensor


def _build_window_mask(
    sq: int,
    sk: int,
    window_left: int,
    window_right: int,
    device: torch.device,
) -> Tensor:
    """Return boolean mask of shape (sq, sk) where True indicates valid (unmasked) pairs."""
    if window_left < 0 and window_right < 0:
        return torch.ones((sq, sk), dtype=torch.bool, device=device)
    rows = torch.arange(sq, device=device)[:, None]
    cols = torch.arange(sk, device=device)[None, :]
    diag = rows + (sk - sq)
    mask = torch.ones((sq, sk), dtype=torch.bool, device=device)
    if window_right >= 0:
        mask = mask & (cols <= diag + window_right)
    if window_left >= 0:
        mask = mask & (cols >= diag - window_left)
    return mask


def _expand_kv(x: Tensor, hq: int) -> Tensor:
    """Expand KV tensor of shape (hkv, sk, d) to (hq, sk, d) for GQA."""
    hkv = x.shape[0]
    if hq == hkv:
        return x
    return x.repeat_interleave(hq // hkv, dim=0)


def _reduce_kv_grad(grad: Tensor, hkv: int) -> Tensor:
    """Sum expanded KV gradient (hq, sk, d) back to (hkv, sk, d)."""
    hq, sk, d = grad.shape
    if hq == hkv:
        return grad
    return grad.reshape(hkv, hq // hkv, sk, d).sum(dim=1)


def _single_fwd_f32(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    softmax_scale: float,
    window_left: int,
    window_right: int,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Single-sequence fp32 attention fwd.

    q: (hq, sq, d), k: (hkv, sk, d), v: (hkv, sk, d)
    Returns (out: (hq, sq, d), lse: (hq, sq)).
    """
    hq, sq, d = q.shape
    sk = k.shape[1]
    if sq == 0:
        return (
            torch.zeros((hq, 0, d), dtype=torch.float32, device=q.device),
            torch.full((hq, 0), float("inf"), dtype=torch.float32, device=q.device),
        )
    if sk == 0:
        return (
            torch.zeros((hq, sq, d), dtype=torch.float32, device=q.device),
            torch.full((hq, sq), float("inf"), dtype=torch.float32, device=q.device),
        )

    k_exp = _expand_kv(k, hq)
    v_exp = _expand_kv(v, hq)
    scores = torch.matmul(q, k_exp.transpose(-2, -1)) * softmax_scale
    if mask is None:
        mask = _build_window_mask(sq, sk, window_left, window_right, q.device)
    scores = scores.masked_fill(~mask[None, :, :], float("-inf"))

    row_max = scores.amax(dim=-1, keepdim=True)
    valid_row = torch.isfinite(row_max)
    safe_max = torch.where(valid_row, row_max, torch.zeros_like(row_max))
    exp_s = torch.exp(scores - safe_max)
    exp_s = exp_s.masked_fill(~mask[None, :, :], 0.0)
    sum_exp = exp_s.sum(dim=-1, keepdim=True)
    safe_sum = torch.where(valid_row & (sum_exp > 0), sum_exp, torch.ones_like(sum_exp))
    probs = exp_s / safe_sum
    out = torch.matmul(probs, v_exp)
    out = torch.where(valid_row, out, torch.zeros_like(out))
    lse = torch.where(
        valid_row.squeeze(-1),
        (safe_max + torch.log(safe_sum)).squeeze(-1),
        torch.full((hq, sq), float("inf"), dtype=torch.float32, device=q.device),
    )
    return out, lse


def _single_bwd_f32(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    dout: Tensor,
    lse: Tensor,
    softmax_scale: float,
    window_left: int,
    window_right: int,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Explicit single-sequence fp32 attention backward using passed-in out and lse.

    q, out, dout: (hq, sq, d), k, v: (hkv, sk, d), lse: (hq, sq)
    Returns (dq: (hq, sq, d), dk: (hkv, sk, d), dv: (hkv, sk, d)).
    """
    hq, sq, d = q.shape
    hkv, sk, _ = k.shape
    if sq == 0 or sk == 0:
        return (
            torch.zeros((hq, sq, d), dtype=torch.float32, device=q.device),
            torch.zeros((hkv, sk, d), dtype=torch.float32, device=q.device),
            torch.zeros((hkv, sk, d), dtype=torch.float32, device=q.device),
        )

    k_exp = _expand_kv(k, hq)
    v_exp = _expand_kv(v, hq)
    if mask is None:
        mask = _build_window_mask(sq, sk, window_left, window_right, q.device)

    scores = torch.matmul(q, k_exp.transpose(-2, -1)) * softmax_scale
    lse_col = lse.unsqueeze(-1)
    valid_lse = torch.isfinite(lse_col)
    diff = torch.where(valid_lse & mask[None, :, :], scores - lse_col, torch.full_like(scores, float("-inf")))
    probs = torch.exp(diff)
    probs = probs.masked_fill(~mask[None, :, :], 0.0)

    delta = (out * dout).sum(dim=-1, keepdim=True)
    dv_exp = torch.matmul(probs.transpose(-2, -1), dout)
    dp = torch.matmul(dout, v_exp.transpose(-2, -1))
    ds = probs * (dp - delta)
    ds = ds.masked_fill(~mask[None, :, :], 0.0)

    dq = torch.matmul(ds, k_exp) * softmax_scale
    dk_exp = torch.matmul(ds.transpose(-2, -1), q) * softmax_scale
    return dq, _reduce_kv_grad(dk_exp, hkv), _reduce_kv_grad(dv_exp, hkv)


def _unpack_visibility(visibility_bits: Tensor, num_seq: int) -> Tensor:
    """Unpack (num_seq, ceil(num_seq / 32)) int32 bitmask into (num_seq, num_seq) bool."""
    bits = visibility_bits.to(torch.int64)
    col_idx = torch.arange(num_seq, device=visibility_bits.device, dtype=torch.int64)
    word_idx = col_idx // 32
    bit_pos = col_idx % 32
    selected = bits[:, word_idx]
    return ((selected >> bit_pos[None, :]) & 1) != 0


def _pack_visibility(vis: Tensor) -> Tensor:
    """Pack (num_seq, num_seq) bool matrix into (num_seq, ceil(num_seq / 32)) int32 bitmask."""
    num_seq = vis.shape[0]
    num_words = (num_seq + 31) // 32
    out = torch.zeros((num_seq, num_words), dtype=torch.int32, device=vis.device)
    for w in range(num_words):
        lo = w * 32
        hi = min(lo + 32, num_seq)
        chunk = vis[:, lo:hi].to(torch.int64)
        shifts = (1 << torch.arange(hi - lo, device=vis.device, dtype=torch.int64))[None, :]
        packed = (chunk * shifts).sum(dim=1)
        # Convert unsigned 32-bit pattern into signed int32 bit representation.
        packed = torch.where(packed >= (1 << 31), packed - (1 << 32), packed)
        out[:, w] = packed.to(torch.int32)
    return out


def ref_attn_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor | None,
    cu_seqlens_k: Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    window_left: int,
    window_right: int,
) -> dict[str, Tensor]:
    _ = (max_seqlen_q, max_seqlen_k)
    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    v_f = v.to(torch.float32)

    if cu_seqlens_q is None:
        b, sq, hq, d = q_f.shape
        out_list = []
        lse_list = []
        for bi in range(b):
            o_b, l_b = _single_fwd_f32(
                q_f[bi].transpose(0, 1),
                k_f[bi].transpose(0, 1),
                v_f[bi].transpose(0, 1),
                softmax_scale,
                window_left,
                window_right,
            )
            out_list.append(o_b.transpose(0, 1))
            lse_list.append(l_b)
        return {
            "out": torch.stack(out_list, dim=0).to(q.dtype),
            "lse": torch.stack(lse_list, dim=0),
        }

    tq, hq, d = q_f.shape
    out = torch.zeros((tq, hq, d), dtype=torch.float32, device=q.device)
    lse = torch.full((hq, tq), float("inf"), dtype=torch.float32, device=q.device)
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist() if cu_seqlens_k is not None else cu_q
    for i in range(len(cu_q) - 1):
        qs, qe = cu_q[i], cu_q[i + 1]
        ks, ke = cu_k[i], cu_k[i + 1]
        o_i, l_i = _single_fwd_f32(
            q_f[qs:qe].transpose(0, 1),
            k_f[ks:ke].transpose(0, 1),
            v_f[ks:ke].transpose(0, 1),
            softmax_scale,
            window_left,
            window_right,
        )
        out[qs:qe] = o_i.transpose(0, 1)
        lse[:, qs:qe] = l_i
    return {"out": out.to(q.dtype), "lse": lse}


def ref_attn_bwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    dout: Tensor,
    lse: Tensor,
    cu_seqlens_q: Tensor | None,
    cu_seqlens_k: Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    window_left: int,
    window_right: int,
) -> dict[str, Tensor]:
    _ = (max_seqlen_q, max_seqlen_k)
    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    v_f = v.to(torch.float32)
    o_f = out.to(torch.float32)
    do_f = dout.to(torch.float32)
    lse_f = lse.to(torch.float32)

    if cu_seqlens_q is None:
        b = q_f.shape[0]
        dq_list = []
        dk_list = []
        dv_list = []
        for bi in range(b):
            dq_b, dk_b, dv_b = _single_bwd_f32(
                q_f[bi].transpose(0, 1),
                k_f[bi].transpose(0, 1),
                v_f[bi].transpose(0, 1),
                o_f[bi].transpose(0, 1),
                do_f[bi].transpose(0, 1),
                lse_f[bi],
                softmax_scale,
                window_left,
                window_right,
            )
            dq_list.append(dq_b.transpose(0, 1))
            dk_list.append(dk_b.transpose(0, 1))
            dv_list.append(dv_b.transpose(0, 1))
        return {
            "dq": torch.stack(dq_list, dim=0).to(q.dtype),
            "dk": torch.stack(dk_list, dim=0).to(k.dtype),
            "dv": torch.stack(dv_list, dim=0).to(v.dtype),
        }

    dq = torch.zeros_like(q_f)
    dk = torch.zeros_like(k_f)
    dv = torch.zeros_like(v_f)
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist() if cu_seqlens_k is not None else cu_q
    for i in range(len(cu_q) - 1):
        qs, qe = cu_q[i], cu_q[i + 1]
        ks, ke = cu_k[i], cu_k[i + 1]
        dq_i, dk_i, dv_i = _single_bwd_f32(
            q_f[qs:qe].transpose(0, 1),
            k_f[ks:ke].transpose(0, 1),
            v_f[ks:ke].transpose(0, 1),
            o_f[qs:qe].transpose(0, 1),
            do_f[qs:qe].transpose(0, 1),
            lse_f[:, qs:qe],
            softmax_scale,
            window_left,
            window_right,
        )
        dq[qs:qe] = dq_i.transpose(0, 1)
        dk[ks:ke] = dk_i.transpose(0, 1)
        dv[ks:ke] = dv_i.transpose(0, 1)
    return {"dq": dq.to(q.dtype), "dk": dk.to(k.dtype), "dv": dv.to(v.dtype)}


def ref_prepare_inter_seq_meta(
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    visibility_bits: Tensor,
) -> dict[str, Tensor]:
    num_seq = cu_seqlens_q.shape[0] - 1
    vis = _unpack_visibility(visibility_bits, num_seq)
    vis_t = vis.transpose(0, 1).contiguous()
    visibility_bits_t = _pack_visibility(vis_t)

    len_q = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).to(torch.int64)
    len_k = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).to(torch.int64)
    vis_k = (vis.to(torch.int64) * len_k[None, :]).sum(dim=1).to(torch.int32)
    vis_q = (vis_t.to(torch.int64) * len_q[None, :]).sum(dim=1).to(torch.int32)

    zero = torch.zeros(1, dtype=torch.int32, device=cu_seqlens_q.device)
    cu_visible_k = torch.cat([zero, torch.cumsum(vis_k, dim=0, dtype=torch.int32)], dim=0)
    cu_visible_q = torch.cat([zero, torch.cumsum(vis_q, dim=0, dtype=torch.int32)], dim=0)
    return {
        "visibility_bits_t": visibility_bits_t,
        "cu_visible_k": cu_visible_k,
        "cu_visible_q": cu_visible_q,
    }


def _inter_seq_mask(
    seq_i: int,
    sq_i: int,
    vis_idx: list[int],
    cu_k: list[int],
    wl_i: int,
    wr_i: int,
    device: torch.device,
) -> Tensor:
    """Match `src/attn/inter_seq/table.zig::SequenceRuns`: window applies only to self-sequence `j == i`."""
    blocks: list[Tensor] = []
    for j in vis_idx:
        sk_j = cu_k[j + 1] - cu_k[j]
        if j == seq_i:
            blocks.append(_build_window_mask(sq_i, sk_j, wl_i, wr_i, device))
        else:
            blocks.append(torch.ones((sq_i, sk_j), dtype=torch.bool, device=device))
    return torch.cat(blocks, dim=1)


def ref_inter_seq_attn_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    visibility_bits: Tensor,
    cu_visible_k: Tensor,
    window_sizes: Tensor | None,
    softmax_scale: float,
    window_left: int,
    window_right: int,
) -> dict[str, Tensor]:
    _ = cu_visible_k
    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    v_f = v.to(torch.float32)
    tq, hq, d = q_f.shape
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    num_seq = len(cu_q) - 1
    vis = _unpack_visibility(visibility_bits, num_seq)
    win_flat = window_sizes.reshape(-1).tolist() if window_sizes is not None else None

    out = torch.zeros((tq, hq, d), dtype=torch.float32, device=q.device)
    lse = torch.full((hq, tq), float("inf"), dtype=torch.float32, device=q.device)
    for i in range(num_seq):
        qs, qe = cu_q[i], cu_q[i + 1]
        if qe == qs:
            continue
        vis_idx = torch.nonzero(vis[i], as_tuple=False).flatten().tolist()
        if not vis_idx:
            continue
        k_cat = torch.cat([k_f[cu_k[j] : cu_k[j + 1]] for j in vis_idx], dim=0)
        v_cat = torch.cat([v_f[cu_k[j] : cu_k[j + 1]] for j in vis_idx], dim=0)
        wl_i, wr_i = (
            (int(win_flat[i]), int(win_flat[num_seq + i]))
            if win_flat is not None
            else (window_left, window_right)
        )
        mask_i = _inter_seq_mask(i, qe - qs, vis_idx, cu_k, wl_i, wr_i, q.device)
        o_i, l_i = _single_fwd_f32(
            q_f[qs:qe].transpose(0, 1),
            k_cat.transpose(0, 1),
            v_cat.transpose(0, 1),
            softmax_scale,
            wl_i,
            wr_i,
            mask=mask_i,
        )
        out[qs:qe] = o_i.transpose(0, 1)
        lse[:, qs:qe] = l_i
    return {"out": out.to(q.dtype), "lse": lse}


def ref_inter_seq_attn_bwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    dout: Tensor,
    lse: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    visibility_bits_t: Tensor,
    cu_visible_q: Tensor,
    window_sizes: Tensor | None,
    softmax_scale: float,
    window_left: int,
    window_right: int,
) -> dict[str, Tensor]:
    _ = cu_visible_q
    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    v_f = v.to(torch.float32)
    o_f = out.to(torch.float32)
    do_f = dout.to(torch.float32)
    lse_f = lse.to(torch.float32)
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    num_seq = len(cu_q) - 1
    vis = _unpack_visibility(visibility_bits_t, num_seq).transpose(0, 1).contiguous()
    win_flat = window_sizes.reshape(-1).tolist() if window_sizes is not None else None

    dq = torch.zeros_like(q_f)
    dk = torch.zeros_like(k_f)
    dv = torch.zeros_like(v_f)
    for i in range(num_seq):
        qs, qe = cu_q[i], cu_q[i + 1]
        if qe == qs:
            continue
        vis_idx = torch.nonzero(vis[i], as_tuple=False).flatten().tolist()
        if not vis_idx:
            continue
        k_cat = torch.cat([k_f[cu_k[j] : cu_k[j + 1]] for j in vis_idx], dim=0)
        v_cat = torch.cat([v_f[cu_k[j] : cu_k[j + 1]] for j in vis_idx], dim=0)
        wl_i, wr_i = (
            (int(win_flat[i]), int(win_flat[num_seq + i]))
            if win_flat is not None
            else (window_left, window_right)
        )
        mask_i = _inter_seq_mask(i, qe - qs, vis_idx, cu_k, wl_i, wr_i, q.device)
        dq_i, dk_cat, dv_cat = _single_bwd_f32(
            q_f[qs:qe].transpose(0, 1),
            k_cat.transpose(0, 1),
            v_cat.transpose(0, 1),
            o_f[qs:qe].transpose(0, 1),
            do_f[qs:qe].transpose(0, 1),
            lse_f[:, qs:qe],
            softmax_scale,
            wl_i,
            wr_i,
            mask=mask_i,
        )
        dq[qs:qe] = dq_i.transpose(0, 1)
        dk_t = dk_cat.transpose(0, 1)
        dv_t = dv_cat.transpose(0, 1)
        offset = 0
        for j in vis_idx:
            ks, ke = cu_k[j], cu_k[j + 1]
            length = ke - ks
            dk[ks:ke] += dk_t[offset : offset + length]
            dv[ks:ke] += dv_t[offset : offset + length]
            offset += length
    return {"dq": dq.to(q.dtype), "dk": dk.to(k.dtype), "dv": dv.to(v.dtype)}
