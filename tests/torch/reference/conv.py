"""PyTorch FP32 references for `pixel_shuffle_varlen`, `pixel_unshuffle_varlen`, `conv2d_varlen`, and `conv2d_varlen_bwd`."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

LAYOUT_ROWS = 0
LAYOUT_SPACE_TO_DEPTH = 1
LAYOUT_DEPTH_TO_SPACE = 2


def _layout_rows(pixels: int, layout: int, r: int) -> int:
    if layout == LAYOUT_SPACE_TO_DEPTH:
        return pixels // (r * r)
    if layout == LAYOUT_DEPTH_TO_SPACE:
        return pixels * r * r
    return pixels


def _unpack_image(flat: Tensor, base_row: int, h: int, w: int, layout: int, r: int) -> Tensor:
    """Unpack one image from packed ONNX DCR layout into `[1, C_seen, h, w]` FP32."""
    px = h * w
    rows = _layout_rows(px, layout, r)
    sl = flat[base_row : base_row + rows].float()
    if layout == LAYOUT_ROWS:
        return sl.reshape(h, w, -1).permute(2, 0, 1).unsqueeze(0)
    if layout == LAYOUT_SPACE_TO_DEPTH:
        c_seen = sl.shape[1] // (r * r)
        # Coarse rows store sub-pixel-major DCR `(i, j, c)`.
        return (
            sl.reshape(h // r, w // r, r, r, c_seen)
            .permute(4, 0, 2, 1, 3)
            .reshape(1, c_seen, h, w)
        )
    if layout == LAYOUT_DEPTH_TO_SPACE:
        c_fine = sl.shape[1]
        # Fine rows map into seen channels in sub-pixel-major DCR `(i, j, c_fine)`.
        return (
            sl.reshape(h, r, w, r, c_fine)
            .permute(1, 3, 4, 0, 2)
            .reshape(1, r * r * c_fine, h, w)
        )
    raise ValueError(f"Unsupported conv layout: {layout}")


def _pack_image(img_1chw: Tensor, layout: int, r: int) -> Tensor:
    """Pack `[1, C_seen, h, w]` back into packed ONNX DCR layout `[rows, cols]`."""
    _, c_seen, h, w = img_1chw.shape
    x = img_1chw[0]
    if layout == LAYOUT_ROWS:
        return x.permute(1, 2, 0).contiguous().reshape(h * w, c_seen)
    if layout == LAYOUT_SPACE_TO_DEPTH:
        return (
            x.reshape(c_seen, h // r, r, w // r, r)
            .permute(1, 3, 2, 4, 0)
            .contiguous()
            .reshape((h // r) * (w // r), r * r * c_seen)
        )
    if layout == LAYOUT_DEPTH_TO_SPACE:
        c_fine = c_seen // (r * r)
        return (
            x.reshape(r, r, c_fine, h, w)
            .permute(3, 0, 4, 1, 2)
            .contiguous()
            .reshape(h * r * w * r, c_fine)
        )
    raise ValueError(f"Unsupported conv layout: {layout}")


def ref_pixel_shuffle_varlen(
    a: Tensor,
    image_sizes: Tensor,
    block_size: int,
    uniform_width: int,
) -> dict[str, Tensor]:
    """Reference for `pixel_shuffle_varlen`: coarse `[M_coarse, r^2 * C_fine]` -> fine `[M_coarse * r^2, C_fine]`."""
    _ = uniform_width
    r = int(block_size)
    c_fine = a.shape[1] // (r * r)
    sizes = image_sizes.detach().cpu().tolist()
    parts: list[Tensor] = []
    c0 = 0
    for h, w in sizes:
        hi, wi = int(h), int(w)
        hw = hi * wi
        img = a[c0 : c0 + hw].reshape(hi, wi, r, r, c_fine)
        parts.append(img.permute(0, 2, 1, 3, 4).reshape(hw * r * r, c_fine))
        c0 += hw
    out = torch.cat(parts, dim=0) if parts else a.new_empty((0, c_fine))
    return {"out": out.contiguous()}


def ref_pixel_unshuffle_varlen(
    a: Tensor,
    image_sizes: Tensor,
    block_size: int,
    uniform_width: int,
) -> dict[str, Tensor]:
    """Reference for `pixel_unshuffle_varlen`: fine `[M_coarse * r^2, C_fine]` -> coarse `[M_coarse, r^2 * C_fine]`."""
    _ = uniform_width
    r = int(block_size)
    c_fine = a.shape[1]
    c_coarse = c_fine * r * r
    sizes = image_sizes.detach().cpu().tolist()
    parts: list[Tensor] = []
    f0 = 0
    for h, w in sizes:
        hi, wi = int(h), int(w)
        hw = hi * wi
        hw_fine = hw * r * r
        img = a[f0 : f0 + hw_fine].reshape(hi, r, wi, r, c_fine)
        parts.append(img.permute(0, 2, 1, 3, 4).reshape(hw, c_coarse))
        f0 += hw_fine
    out = torch.cat(parts, dim=0) if parts else a.new_empty((0, c_coarse))
    return {"out": out.contiguous()}


def ref_conv2d_varlen(
    a: Tensor,
    weight: Tensor,
    skip: Tensor | None,
    image_sizes: Tensor,
    kernel: int,
    a_layout: int,
    a_block_size: int,
    out_layout: int,
    out_block_size: int,
    activation: int,
    pixels: int,
    tile_count: int,
    uniform_h: int,
    uniform_w: int,
    out_specs: dict[str, Any],
) -> dict[str, Tensor]:
    """FP32 `F.conv2d` reference with exact DCR layout packing and BF16 rounding before SiLU."""
    del pixels, tile_count, uniform_h, uniform_w
    sizes = image_sizes.detach().cpu().tolist()
    w_f32 = weight.float()
    pad = int(kernel) // 2
    a_lay = int(a_layout)
    a_r = int(a_block_size)
    out_lay = int(out_layout)
    out_r = int(out_block_size)

    a_off = 0
    s_off = 0
    pre_chunks: list[Tensor] = []
    out_chunks: list[Tensor] = []

    for h, w in sizes:
        h_i, w_i = int(h), int(w)
        px = h_i * w_i
        img_a = _unpack_image(a, a_off, h_i, w_i, a_lay, a_r)
        a_off += _layout_rows(px, a_lay, a_r)
        if skip is not None:
            img_s = _unpack_image(skip, s_off, h_i, w_i, LAYOUT_ROWS, 1)
            s_off += px
            img_in = torch.cat([img_a, img_s], dim=1)
        else:
            img_in = img_a
        y_f32 = F.conv2d(img_in, w_f32, padding=pad)
        # Kernel converts FP32 accumulator to BF16 (`pre_act`), then applies FP32 SiLU -> BF16.
        y_pre_bf16 = y_f32.to(torch.bfloat16)
        packed_pre = _pack_image(y_pre_bf16, out_lay, out_r)
        pre_chunks.append(packed_pre)
        if int(activation) == 1:
            packed_out = F.silu(packed_pre.float()).to(torch.bfloat16)
        else:
            packed_out = packed_pre
        out_chunks.append(packed_out)

    out = torch.cat(out_chunks, dim=0)
    result: dict[str, Tensor] = {"out": out}
    if "pre_act" in out_specs:
        result["pre_act"] = torch.cat(pre_chunks, dim=0)
    return result


def ref_conv2d_varlen_bwd(
    grad_out: Tensor,
    a: Tensor,
    skip: Tensor | None,
    weight: Tensor,
    image_sizes: Tensor,
    kernel: int,
    a_layout: int,
    a_block_size: int,
    out_layout: int,
    out_block_size: int,
    pixels: int,
    tile_count: int,
    uniform_h: int,
    uniform_w: int,
    out_specs: dict[str, Any] | None = None,
) -> dict[str, Tensor]:
    """FP32 PyTorch autograd reference for `conv2d_varlen_bwd`."""
    del pixels, tile_count, uniform_h, uniform_w, out_specs
    k = int(kernel)
    a_lay = int(a_layout)
    a_r = int(a_block_size)
    out_lay = int(out_layout)
    out_r = int(out_block_size)
    pad = k // 2

    sizes = image_sizes.detach().cpu().tolist()
    c_out, c_in = weight.shape[0], weight.shape[1]
    c_b = 0 if skip is None else skip.shape[1]
    c_a_seen = c_in - c_b

    w_f32 = weight.detach().float()
    grad_w_acc = torch.zeros_like(w_f32)
    grad_a_parts: list[Tensor] = []
    grad_skip_parts: list[Tensor] = []

    row0 = 0
    a0 = 0
    out0 = 0
    with torch.enable_grad():
        for h, w in sizes:
            h_i, w_i = int(h), int(w)
            px = h_i * w_i
            x_a = _unpack_image(a, a0, h_i, w_i, a_lay, a_r)
            if skip is not None:
                x_b = _unpack_image(skip, row0, h_i, w_i, LAYOUT_ROWS, 1)
                x_in = torch.cat([x_a, x_b], dim=1)
            else:
                x_in = x_a
            dy = _unpack_image(grad_out, out0, h_i, w_i, out_lay, out_r)

            x_req = x_in.detach().requires_grad_(True)
            w_req = w_f32.detach().requires_grad_(True)
            y = F.conv2d(x_req, w_req, padding=pad)
            dx, dw = torch.autograd.grad(y, (x_req, w_req), dy)

            grad_w_acc.add_(dw)
            grad_a_parts.append(_pack_image(dx[:, :c_a_seen], a_lay, a_r))
            if skip is not None:
                grad_skip_parts.append(_pack_image(dx[:, c_a_seen:], LAYOUT_ROWS, 1))

            row0 += px
            a0 += _layout_rows(px, a_lay, a_r)
            out0 += _layout_rows(px, out_lay, out_r)

    grad_a = (
        torch.cat(grad_a_parts, dim=0).to(torch.bfloat16)
        if grad_a_parts
        else torch.empty_like(a)
    )
    grad_weight = grad_w_acc.to(torch.bfloat16)
    res: dict[str, Tensor] = {
        "grad_a": grad_a,
        "grad_weight": grad_weight,
    }
    if skip is not None:
        res["grad_skip"] = (
            torch.cat(grad_skip_parts, dim=0).to(torch.bfloat16)
            if grad_skip_parts
            else torch.empty_like(skip)
        )
    return res
