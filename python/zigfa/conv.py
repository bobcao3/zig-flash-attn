"""Variable-size packed 2D convolutions and DCR pixel shuffles with full autograd support."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Sequence

import torch
from torch import Tensor

from . import _ops  # noqa: F401
from . import _output_allocators as alloc

LAYOUT_ROWS = 0
LAYOUT_SPACE_TO_DEPTH = 1
LAYOUT_DEPTH_TO_SPACE = 2

_BLOCK_M = 128
_IMAGES_MAX = 16384
_CONV_ACT: dict[str, int] = {"none": 0, "silu": 1}


class ConvLayout(IntEnum):
    """Sub-pixel-major (ONNX DCR) layout relation between packed rows and the conv grid."""

    ROWS = LAYOUT_ROWS
    SPACE_TO_DEPTH = LAYOUT_SPACE_TO_DEPTH
    DEPTH_TO_SPACE = LAYOUT_DEPTH_TO_SPACE


@dataclass(frozen=True)
class PackedGrids:
    """Per-image conv-grid geometry for a packed batch of variable-size images.

    Holds both the CUDA `[N, 2]` `int32` device tensor read by kernels and the host list
    used to compute exact row counts and launch tile bounds without device syncs.
    """

    image_sizes_device: Tensor
    image_sizes_cpu: Sequence[tuple[int, int]]
    replayable: bool = False
    pixels: int = field(init=False)
    tile_count: int = field(init=False)
    uniform_h: int = field(init=False)
    uniform_w: int = field(init=False)
    uniform: tuple[int, int] = field(init=False)

    def __post_init__(self) -> None:
        count = len(self.image_sizes_cpu)
        if not (0 < count <= _IMAGES_MAX):
            raise ValueError(f"image count must be in 1..{_IMAGES_MAX}, got {count}")
        if self.image_sizes_device.shape != (count, 2):
            raise ValueError(
                f"image_sizes_device shape must be ({count}, 2), got {tuple(self.image_sizes_device.shape)}"
            )
        if self.image_sizes_device.dtype != torch.int32:
            raise TypeError(f"image_sizes_device must be int32, got {self.image_sizes_device.dtype}")
        pixels = 0
        tile_count = 0
        first = (int(self.image_sizes_cpu[0][0]), int(self.image_sizes_cpu[0][1]))
        is_uniform = True
        for h_raw, w_raw in self.image_sizes_cpu:
            h, w = int(h_raw), int(w_raw)
            if h <= 0 or w <= 0:
                raise ValueError(f"image height and width must be positive, got ({h}, {w})")
            px = h * w
            pixels += px
            tile_count += (px + _BLOCK_M - 1) // _BLOCK_M
            if (h, w) != first:
                is_uniform = False
        if self.replayable:
            tile_count = pixels // _BLOCK_M + count
            is_uniform = False
        uh, uw = first if is_uniform else (0, 0)
        object.__setattr__(self, "pixels", pixels)
        object.__setattr__(self, "tile_count", tile_count)
        object.__setattr__(self, "uniform_h", uh)
        object.__setattr__(self, "uniform_w", uw)
        object.__setattr__(self, "uniform", (uh, uw))

    def coarser(self, factor: int) -> PackedGrids:
        """Return grids coarsened by `factor` along both spatial dimensions."""
        f = int(factor)
        if f < 1:
            raise ValueError(f"factor must be >= 1, got {f}")
        coarse_cpu: list[tuple[int, int]] = []
        for h_raw, w_raw in self.image_sizes_cpu:
            h, w = int(h_raw), int(w_raw)
            if h % f != 0 or w % f != 0:
                raise ValueError(f"grid size ({h}, {w}) not divisible by factor {f}")
            coarse_cpu.append((h // f, w // f))
        return PackedGrids(
            torch.div(self.image_sizes_device, f, rounding_mode="trunc").to(torch.int32),
            coarse_cpu,
            replayable=self.replayable,
        )

    @classmethod
    def from_symbolic(
        cls,
        image_sizes_device: Tensor,
        pixels: int,
        tile_count: int = 0,
        uniform_h: int = 0,
        uniform_w: int = 0,
    ) -> PackedGrids:
        """Construct a `PackedGrids` container from symbolic extents for `torch.export`."""
        obj = object.__new__(cls)
        object.__setattr__(obj, "image_sizes_device", image_sizes_device)
        object.__setattr__(obj, "image_sizes_cpu", ())
        object.__setattr__(obj, "replayable", uniform_h == 0 and uniform_w == 0)
        object.__setattr__(obj, "pixels", pixels)
        object.__setattr__(obj, "tile_count", tile_count)
        object.__setattr__(obj, "uniform_h", uniform_h)
        object.__setattr__(obj, "uniform_w", uniform_w)
        object.__setattr__(obj, "uniform", (uniform_h, uniform_w))
        return obj


def _layout_pixels(pixels: int, layout: int, r: int) -> int:
    if layout not in (LAYOUT_ROWS, LAYOUT_SPACE_TO_DEPTH, LAYOUT_DEPTH_TO_SPACE):
        raise ValueError(f"invalid conv layout: {layout}")
    if r < 1:
        raise ValueError(f"block_size must be >= 1, got {r}")
    if layout == LAYOUT_SPACE_TO_DEPTH:
        if pixels % (r * r) != 0:
            raise ValueError(f"pixels ({pixels}) must be divisible by r^2 ({r * r})")
        return pixels // (r * r)
    if layout == LAYOUT_DEPTH_TO_SPACE:
        return pixels * r * r
    return pixels


def _validate_layout_grids(grids: PackedGrids, layout: int, r: int, name: str) -> int:
    rows = _layout_pixels(grids.pixels, layout, r)
    if layout == LAYOUT_SPACE_TO_DEPTH:
        if grids.image_sizes_cpu:
            for h_raw, w_raw in grids.image_sizes_cpu:
                h, w = int(h_raw), int(w_raw)
                if h % r != 0 or w % r != 0:
                    raise ValueError(
                        f"{name} space_to_depth requires every image (h, w) to be divisible by "
                        f"block_size ({r}), got ({h}, {w})"
                    )
        elif grids.uniform_h > 0 and grids.uniform_w > 0:
            if grids.uniform_h % r != 0 or grids.uniform_w % r != 0:
                raise ValueError(
                    f"{name} space_to_depth requires uniform (h, w) to be divisible by "
                    f"block_size ({r}), got ({grids.uniform_h}, {grids.uniform_w})"
                )
    return rows


def _run_pixel_shuffle(a: Tensor, image_sizes: Tensor, r: int, uniform_w: int) -> Tensor:
    a = a.contiguous()
    image_sizes = image_sizes.contiguous()
    (out,) = alloc.allocate_pixel_shuffle_varlen_outputs(
        a, image_sizes, block_size=r, uniform_width=uniform_w,
    )
    torch.ops.zfa.zfa_pixel_shuffle_varlen.default(a, image_sizes, r, uniform_w, out)
    return out


def _run_pixel_unshuffle(a: Tensor, image_sizes: Tensor, r: int, uniform_w: int) -> Tensor:
    a = a.contiguous()
    image_sizes = image_sizes.contiguous()
    (out,) = alloc.allocate_pixel_unshuffle_varlen_outputs(
        a, image_sizes, block_size=r, uniform_width=uniform_w,
    )
    torch.ops.zfa.zfa_pixel_unshuffle_varlen.default(a, image_sizes, r, uniform_w, out)
    return out


class _PixelShuffleVarlenFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: Tensor, image_sizes: Tensor, r: int, uniform_w: int) -> Tensor:
        out = _run_pixel_shuffle(a, image_sizes, r, uniform_w)
        ctx.save_for_backward(image_sizes)
        ctx.r = r
        ctx.uniform_w = uniform_w
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        if not torch.compiler.is_compiling() and grad_out.is_cuda:
            torch.cuda.set_device(grad_out.device)
        (image_sizes,) = ctx.saved_tensors
        grad_a = _run_pixel_unshuffle(grad_out, image_sizes, ctx.r, ctx.uniform_w)
        return grad_a, None, None, None


class _PixelUnshuffleVarlenFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: Tensor, image_sizes: Tensor, r: int, uniform_w: int) -> Tensor:
        out = _run_pixel_unshuffle(a, image_sizes, r, uniform_w)
        ctx.save_for_backward(image_sizes)
        ctx.r = r
        ctx.uniform_w = uniform_w
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        if not torch.compiler.is_compiling() and grad_out.is_cuda:
            torch.cuda.set_device(grad_out.device)
        (image_sizes,) = ctx.saved_tensors
        grad_a = _run_pixel_shuffle(grad_out, image_sizes, ctx.r, ctx.uniform_w)
        return grad_a, None, None, None


def pixel_shuffle_varlen(a: Tensor, grids: PackedGrids, r: int) -> Tensor:
    """DCR depth-to-space shuffle: `[sum(h * w), C]` -> `[sum(h * w) * r^2, C / r^2]`."""
    r_int = int(r)
    if r_int < 1:
        raise ValueError(f"r must be >= 1, got {r_int}")
    if not torch.compiler.is_compiling() and a.shape[0] != grids.pixels:
        raise ValueError(f"expected {grids.pixels} rows, got {a.shape[0]}")
    if torch.is_grad_enabled() and a.requires_grad:
        return _PixelShuffleVarlenFn.apply(a, grids.image_sizes_device, r_int, grids.uniform_w)
    return _run_pixel_shuffle(a, grids.image_sizes_device, r_int, grids.uniform_w)


def pixel_unshuffle_varlen(a: Tensor, grids: PackedGrids, r: int) -> Tensor:
    """DCR space-to-depth unshuffle: `[sum(h * w) * r^2, C]` -> `[sum(h * w), C * r^2]`."""
    r_int = int(r)
    if r_int < 1:
        raise ValueError(f"r must be >= 1, got {r_int}")
    if not torch.compiler.is_compiling():
        expected_rows = grids.pixels * r_int * r_int
        if a.shape[0] != expected_rows:
            raise ValueError(f"expected {expected_rows} rows, got {a.shape[0]}")
    if torch.is_grad_enabled() and a.requires_grad:
        return _PixelUnshuffleVarlenFn.apply(a, grids.image_sizes_device, r_int, grids.uniform_w)
    return _run_pixel_unshuffle(a, grids.image_sizes_device, r_int, grids.uniform_w)


class _Conv2dVarlenFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: Tensor,
        weight: Tensor,
        skip: Tensor | None,
        image_sizes: Tensor,
        kernel: int,
        a_layout: int,
        a_block_size: int,
        out_layout: int,
        out_block_size: int,
        act_id: int,
        pixels: int,
        tile_count: int,
        uniform_h: int,
        uniform_w: int,
        save_pre: bool,
    ) -> Tensor:
        a = a.contiguous()
        weight = weight.contiguous()
        skip_c = None if skip is None else skip.contiguous()
        image_sizes = image_sizes.contiguous()
        out, pre_act = alloc.allocate_conv2d_varlen_outputs(
            a,
            weight,
            image_sizes,
            skip=skip_c,
            kernel=kernel,
            a_layout=a_layout,
            a_block_size=a_block_size,
            out_layout=out_layout,
            out_block_size=out_block_size,
            activation=act_id,
            pixels=pixels,
            tile_count=tile_count,
            uniform_h=uniform_h,
            uniform_w=uniform_w,
            return_pre_act=save_pre,
        )
        torch.ops.zfa.zfa_conv2d_varlen.default(
            a,
            weight,
            skip_c,
            image_sizes,
            kernel,
            a_layout,
            a_block_size,
            out_layout,
            out_block_size,
            act_id,
            pixels,
            tile_count,
            uniform_h,
            uniform_w,
            out,
            pre_act,
        )
        ctx.save_for_backward(a, weight, skip_c, image_sizes, pre_act)
        ctx.meta = (
            kernel,
            a_layout,
            a_block_size,
            out_layout,
            out_block_size,
            act_id,
            pixels,
            tile_count,
            uniform_h,
            uniform_w,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        if not torch.compiler.is_compiling() and grad_out.is_cuda:
            torch.cuda.set_device(grad_out.device)
        a, weight, skip, image_sizes, pre_act = ctx.saved_tensors
        (
            kernel,
            a_layout,
            a_block_size,
            out_layout,
            out_block_size,
            act_id,
            pixels,
            tile_count,
            uniform_h,
            uniform_w,
        ) = ctx.meta
        grad_out = grad_out.contiguous()
        if act_id == 1:
            grad_out = torch.ops.aten.silu_backward(grad_out, pre_act).contiguous()
        grad_a, grad_skip, grad_weight, ws = alloc.allocate_conv2d_varlen_bwd_outputs(
            grad_out,
            a,
            weight,
            image_sizes,
            skip=skip,
            kernel=kernel,
            a_layout=a_layout,
            a_block_size=a_block_size,
            out_layout=out_layout,
            out_block_size=out_block_size,
            pixels=pixels,
            tile_count=tile_count,
            uniform_h=uniform_h,
            uniform_w=uniform_w,
        )
        torch.ops.zfa.zfa_conv2d_varlen_bwd.default(
            grad_out,
            a,
            skip,
            weight,
            image_sizes,
            kernel,
            a_layout,
            a_block_size,
            out_layout,
            out_block_size,
            pixels,
            tile_count,
            uniform_h,
            uniform_w,
            grad_a,
            grad_skip,
            grad_weight,
            ws,
        )
        return (grad_a, grad_weight, grad_skip) + (None,) * 12


def conv2d_varlen(
    a: Tensor,
    weight: Tensor,
    grids: PackedGrids,
    *,
    kernel: int,
    a_layout: int = LAYOUT_ROWS,
    a_block_size: int = 1,
    skip: Tensor | None = None,
    out_layout: int = LAYOUT_ROWS,
    out_block_size: int = 1,
    activation: str = "none",
    out: Tensor | None = None,
    pre_act: Tensor | None = None,
    return_pre_act: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Stride-1 `3x3` convolution over variable-size packed images in `grids`."""
    k = int(kernel)
    if k != 3:
        raise ValueError(f"kernel must be 3, got {k}")
    a_lay = int(a_layout)
    out_lay = int(out_layout)
    a_r = int(a_block_size)
    out_r = int(out_block_size)
    act_id = _CONV_ACT.get(activation)
    if act_id is None:
        raise ValueError(f"unsupported activation: {activation!r} (expected 'none' or 'silu')")

    if not torch.compiler.is_compiling():
        expected_a_rows = _validate_layout_grids(grids, a_lay, a_r, "a_layout")
        _validate_layout_grids(grids, out_lay, out_r, "out_layout")
        if a.shape[0] != expected_a_rows:
            raise ValueError(f"a row count mismatch: expected {expected_a_rows}, got {a.shape[0]}")
        if skip is not None and skip.shape[0] != grids.pixels:
            raise ValueError(f"skip row count mismatch: expected {grids.pixels}, got {skip.shape[0]}")

    recorded = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (a, weight, skip)
    )
    if out_lay == LAYOUT_DEPTH_TO_SPACE:
        if not torch.compiler.is_compiling() and weight.shape[0] % (out_r * out_r) != 0:
            raise ValueError(
                f"weight out channels ({weight.shape[0]}) must be divisible by out_block_size^2 ({out_r * out_r})"
            )
        if recorded and (weight.shape[0] // (out_r * out_r)) % 16 != 0:
            # Backward input gradients gather in 16-channel runs; decompose narrow D2S outputs
            # into rows conv + pixel shuffle so backward stays aligned and exact.
            rows_out = conv2d_varlen(
                a,
                weight,
                grids,
                kernel=k,
                a_layout=a_lay,
                a_block_size=a_r,
                skip=skip,
                out_layout=LAYOUT_ROWS,
                out_block_size=1,
                activation=activation,
            )
            return pixel_shuffle_varlen(rows_out, grids, out_r)

    if recorded:
        if out is not None or pre_act is not None or return_pre_act:
            raise ValueError("out/pre_act/return_pre_act are not supported under autograd")
        return _Conv2dVarlenFn.apply(
            a,
            weight,
            skip,
            grids.image_sizes_device,
            k,
            a_lay,
            a_r,
            out_lay,
            out_r,
            act_id,
            grids.pixels,
            grids.tile_count,
            grids.uniform_h,
            grids.uniform_w,
            act_id != 0,
        )

    a_c = a.contiguous()
    w_c = weight.contiguous()
    skip_c = None if skip is None else skip.contiguous()
    sizes_c = grids.image_sizes_device.contiguous()
    out_t, pre_t = alloc.allocate_conv2d_varlen_outputs(
        a_c,
        w_c,
        sizes_c,
        skip=skip_c,
        kernel=k,
        a_layout=a_lay,
        a_block_size=a_r,
        out_layout=out_lay,
        out_block_size=out_r,
        activation=act_id,
        pixels=grids.pixels,
        tile_count=grids.tile_count,
        uniform_h=grids.uniform_h,
        uniform_w=grids.uniform_w,
        out=out,
        pre_act=pre_act,
        return_pre_act=return_pre_act or pre_act is not None,
    )
    torch.ops.zfa.zfa_conv2d_varlen.default(
        a_c,
        w_c,
        skip_c,
        sizes_c,
        k,
        a_lay,
        a_r,
        out_lay,
        out_r,
        act_id,
        grids.pixels,
        grids.tile_count,
        grids.uniform_h,
        grids.uniform_w,
        out_t,
        pre_t,
    )
    if return_pre_act:
        assert pre_t is not None
        return out_t, pre_t
    return out_t
