import torch

from ._common import dequant_fp8_input
from .activations import _glu_forward_bf16
from .quantize import _quantize_mxfp8_row, _swizzle_128x4_atoms


def _slots(order, offsets, top_k):
    slots = order[: int(offsets[-1])].long()
    return slots.clamp_min(0) // top_k, slots < 0


def ref_dispatch_tokens_bf16(x, padded_order, padded_offsets, top_k):
    idx, pad = _slots(padded_order, padded_offsets, top_k)
    return {"out": x[idx].masked_fill(pad[:, None], 0)}


def ref_dispatch_tokens_mxfp8(x, x_scale, padded_order, padded_offsets, top_k):
    idx, pad = _slots(padded_order, padded_offsets, top_k)
    values = x.view(torch.uint8)[idx].masked_fill(pad[:, None], 0)
    m, k = x_scale.shape[:2]
    logical = (
        x_scale.reshape(m, k, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(m * 128, k * 4)
    )
    scales = logical[idx].masked_fill(pad[:, None], 127)
    return {
        "out": values.view(x.dtype),
        "scales_out": _swizzle_128x4_atoms(scales, idx.numel(), k * 4),
    }


def ref_combine_tokens_bf16(y, gather_index, padded_to_src, combine_sorted, top_k):
    rows = gather_index.long().reshape(-1, top_k)
    result = torch.zeros((rows.shape[0], y.shape[1]), device=y.device)
    for r in rows.unbind(1):
        weight = combine_sorted[padded_to_src[r].long()]
        result.addcmul_(y[r].float(), weight[:, None])
    return {"out": result.bfloat16()}


def _project(a, w, offsets, a_scale=None, w_scale=None, n=None):
    boundaries = offsets.tolist()
    used = boundaries[-1]
    out = a.new_empty((used, n or w.shape[1]), dtype=torch.bfloat16)
    if used == 0:
        return out
    a = a[:used]
    if a_scale is not None:
        a = dequant_fp8_input(a, a_scale[: used // 128])
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for e, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            if end == start:
                continue
            b = w[e].float() if w_scale is None else dequant_fp8_input(w[e], w_scale[e])
            out[start:end] = a[start:end].float() @ b[:n].T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return out


def ref_grouped_gemm_bf16(a, b, offsets):
    return {"out": _project(a, b, offsets)}


def ref_grouped_gemm_bf16_gated(a, w_gate, w_up, offsets, activation, clamp_limit):
    z = torch.cat([_project(a, w, offsets) for w in (w_gate, w_up)], dim=1)
    return {"out": _glu_forward_bf16(z, activation, True, clamp_limit, w_gate.shape[1])}


def ref_grouped_gemm_mxfp8(a, b, a_scale, b_scale, offsets, out_specs):
    return {
        "out": _project(
            a, b, offsets, a_scale, b_scale, out_specs["out"]["last_extent"]
        )
    }


def ref_grouped_gemm_mxfp8_glu_quantize(
    a,
    w_gate,
    w_up,
    a_scale,
    gate_scale,
    up_scale,
    offsets,
    activation,
    clamp_limit,
    hidden,
):
    gate = _project(a, w_gate, offsets, a_scale, gate_scale)
    up = _project(a, w_up, offsets, a_scale, up_scale)
    h = _glu_forward_bf16(
        torch.cat((gate, up), dim=1), activation, True, clamp_limit, hidden
    )
    codes, scales = _quantize_mxfp8_row(h)
    return {"out": codes, "scales_out": scales}


def ref_select_experts(
    logits,
    bias,
    bias_rows,
    expert_scale,
    top_k,
    score_mode,
    n_group,
    topk_group,
    route_scale,
    eps,
):
    if score_mode in (0, 1):
        a = (logits - logits.amax(1, keepdim=True)).exp()
        scores = a / a.sum(1, keepdim=True)
        if score_mode == 0:
            a = scores
    elif score_mode == 2:
        scores = a = logits.sigmoid()
    else:
        scores = a = torch.nn.functional.softplus(logits).sqrt()
    if bias is not None:
        scores = scores + (bias if bias_rows is None else bias[bias_rows.long()])
    if n_group > 1:
        grouped = scores.unflatten(1, (n_group, -1))
        sums = grouped.topk(2, dim=2).values.sum(2)
        best = sums.argsort(dim=1, descending=True, stable=True)[:, :topk_group]
        mask = torch.zeros_like(sums, dtype=torch.bool).scatter_(1, best, True)
        scores = grouped.masked_fill(~mask.unsqueeze(2), -torch.inf).flatten(1)
    ids = scores.argsort(dim=1, descending=True, stable=True)[:, :top_k].contiguous()
    w = a.gather(1, ids)
    if score_mode != 0:
        w = w / (w.sum(1, keepdim=True) + eps)
    w = w * route_scale
    if expert_scale is not None:
        w = w * expert_scale[ids]
    return {"expert_ids": ids.int(), "combine_weights": w}


def ref_sort_routing(
    expert_ids,
    combine_weights,
    bias_rows,
    num_experts,
    pad_align,
    expert_start,
    num_bias_rows,
):
    # One extra bin absorbs filtered slots without a data-dependent allocation.
    e = num_experts
    local = expert_ids.flatten().long() - max(0, expert_start)
    local = local.masked_fill((local < 0) | (local >= e), e)
    m = local.numel()
    capacity = m + (128 * e if pad_align == 128 else 0)
    ones = torch.ones_like(local, dtype=torch.int32)
    counts = ones.new_zeros(e + 1).scatter_add_(0, local, ones)[:e]
    padded = ((counts + pad_align - 1) // pad_align) * pad_align

    def scan(v):
        return torch.cat([v.new_zeros(1), v.cumsum(0, dtype=torch.int32)])

    offsets = scan(padded)
    slots = local.argsort(stable=True)
    bins = local[slots]
    src = torch.arange(m, device=local.device)
    dest = src + (offsets - scan(counts))[bins]
    valid = bins < e
    gather = ones.new_empty(m).scatter_(0, slots, dest.int().masked_fill(~valid, -1))
    weights = combine_weights.flatten()[slots].masked_fill(~valid, 0)
    result = {
        "padded_order": ones.new_full((capacity,), -1).scatter_(
            0, dest, slots.int().masked_fill(~valid, -1)
        ),
        "padded_offsets": offsets,
        "gather_index": gather,
        "padded_to_src": ones.new_full((capacity,), -1).scatter_(
            0, dest, src.int().masked_fill(~valid, -1)
        ),
        "combine_sorted": weights,
        "counts": counts,
    }
    if bias_rows is not None:
        rows = bias_rows[:, None].expand_as(expert_ids).flatten().long()
        totals = ones.new_zeros((num_bias_rows, e + 1))
        totals.view(-1).scatter_add_(0, rows * (e + 1) + local, ones)
        result["row_counts"] = totals[:, :e].contiguous()
    return result
