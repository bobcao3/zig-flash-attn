"""Qwen-Image-2.1 Causal-MMDiT (`ZfaQwenImage21Transformer2DModel`) on zigfa kernels."""

from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import zigfa

from .quant import (
    AttnConfig,
    CheckpointReader,
    KeepDtypeModule,
    QuantConfig,
    TypedModuleList,
    ZfaLinear,
    ZfaRMSNorm,
    ZfaSwiGLU,
    dot_product_attention,
    load_json,
    load_linear,
    load_param,
    load_swiglu,
    module_memory_footprint,
)

_IMG_TOKENS_PER_SLOT = 4


@dataclass
class _TransformerOutput:
    sample: Tensor


class ZfaQwenImage21KVLayerCache:
    def __init__(self) -> None:
        self.k: Tensor | None = None
        self.v: Tensor | None = None

    def store(self, k: Tensor, v: Tensor) -> None:
        self.k, self.v = k, v

    def get(self) -> tuple[Tensor, Tensor]:
        if self.k is None or self.v is None:
            raise RuntimeError("KV cache has not been populated yet.")
        return self.k, self.v


class ZfaQwenImage21KVCache:
    """API-compatible with `diffusers.models.transformers.transformer_qwenimage21.QwenImage21KVCache`."""

    def __init__(self, num_layers: int) -> None:
        self.layer_caches = [ZfaQwenImage21KVLayerCache() for _ in range(num_layers)]

    def get_layer(self, layer_idx: int) -> ZfaQwenImage21KVLayerCache:
        return self.layer_caches[layer_idx]


def _apply_rope_real(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    xf = x.float().reshape(*x.shape[:-1], -1, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    fr, fi = cos.unsqueeze(1), sin.unsqueeze(1)
    return torch.stack((x0 * fr - x1 * fi, x0 * fi + x1 * fr), dim=-1).flatten(3).type_as(x)


def _select_mod(params: Tensor, target_mask: Tensor | None) -> Tensor:
    if target_mask is None:
        return params.unsqueeze(1)
    return torch.where(target_mask.view(1, -1, 1), params[:-1].unsqueeze(1), params[-1:].unsqueeze(0))


def _pack_visibility_bits(vis: Tensor) -> Tensor:
    n = vis.shape[0]
    words = (n + 31) // 32
    out = torch.zeros((n, words), dtype=torch.int32, device=vis.device)
    for w in range(words):
        lo, hi = w * 32, min((w + 1) * 32, n)
        shifts = (1 << torch.arange(hi - lo, device=vis.device, dtype=torch.int64))[None, :]
        packed = (vis[:, lo:hi].to(torch.int64) * shifts).sum(dim=1)
        out[:, w] = torch.where(packed >= (1 << 31), packed - (1 << 32), packed).to(torch.int32)
    return out


def _build_block_causal_attn(
    image_ids: Tensor, key_valid: Tensor | None, batch_size: int, device: torch.device
) -> AttnConfig:
    """Build single-pass inter-sequence block-causal attention metadata for prefill."""
    ids = image_ids.tolist()
    seq_len = len(ids)
    valid_rows = key_valid.bool().tolist() if key_valid is not None else [[True] * seq_len] * batch_size

    seg_lens: list[int] = []
    seg_batch: list[int] = []
    seg_is_text: list[bool] = []
    seg_valid: list[bool] = []
    for b, vrow in enumerate(valid_rows):
        start = 0
        for i in range(1, seq_len + 1):
            if i == seq_len or ids[i] != ids[start] or vrow[i] != vrow[start]:
                seg_lens.append(i - start)
                seg_batch.append(b)
                seg_is_text.append(ids[start] < 0)
                seg_valid.append(bool(vrow[start]))
                start = i

    num_seq = len(seg_lens)
    cu = torch.tensor([0] + seg_lens, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    vis = torch.zeros((num_seq, num_seq), dtype=torch.bool, device=device)
    for i in range(num_seq):
        for j in range(i + 1):
            if seg_batch[j] == seg_batch[i] and seg_valid[j]:
                vis[i, j] = True

    vis_bits = _pack_visibility_bits(vis)
    wr = [0 if (seg_is_text[i] and seg_valid[i]) else -1 for i in range(num_seq)]
    window_sizes = torch.tensor([[-1] * num_seq, wr], dtype=torch.int32, device=device)
    meta = zigfa.prepare_inter_sequence_metadata(cu, cu, vis_bits)
    return AttnConfig(
        cu_seqlens_q=cu,
        max_seqlen_q=max(seg_lens),
        visibility_bits=vis_bits,
        window_sizes=window_sizes,
        inter_seq_meta=meta._tensors,
    )


class ZfaQwenImage21Rope(nn.Module):
    """3-axis (frame, height, width) rotary embedding matching `QwenImage21Rope`."""

    def __init__(self, theta: int, axes_dim: tuple[int, ...] | list[int]) -> None:
        super().__init__()
        pos = torch.arange(8192)
        neg = torch.arange(1024).flip(0) * -1 - 1
        idx = torch.cat([pos, neg], dim=0)
        self.freqs: list[Tensor] = [
            torch.polar(
                torch.ones(idx.shape[0], d // 2, dtype=torch.float32),
                torch.outer(idx, 1.0 / torch.pow(theta, torch.arange(0, d, 2, dtype=torch.float32).div(d))),
            )
            for d in axes_dim
        ]

    def forward(self, img_shapes: list[tuple[int, int, int]], image_pad_mask: Tensor, device: torch.device) -> Tensor:
        if self.freqs[0].device != device:
            self.freqs = [f.to(device) for f in self.freqs]

        frame_idx: list[int] = []
        h_idx: list[int] = []
        w_idx: list[int] = []
        cursor = position = 0
        is_img = image_pad_mask.tolist()
        for _, h, w in img_shapes:
            start = is_img.index(True, cursor)
            frame_idx.extend(range(position, position + start - cursor))
            position += start - cursor
            cursor = start + h * w
            frame_idx.extend([position] * (h * w))
            position += max(h, w)
            h_idx.extend([r for r in range(-(h - h // 2), h // 2) for _ in range(w)])
            w_idx.extend([c for _ in range(h) for c in range(-(w - w // 2), w // 2)])
        if cursor < len(is_img):
            frame_idx.extend(range(position, position + len(is_img) - cursor))

        frame_t = torch.tensor(frame_idx, dtype=torch.long, device=device)
        h_t, w_t = frame_t.clone(), frame_t.clone()
        h_t[image_pad_mask] = torch.tensor(h_idx, dtype=torch.long, device=device)
        w_t[image_pad_mask] = torch.tensor(w_idx, dtype=torch.long, device=device)
        return torch.cat([self.freqs[0][frame_t], self.freqs[1][h_t], self.freqs[2][w_t]], dim=-1)


class ZfaQwenImage21TimestepEmbed(KeepDtypeModule):
    _keep_dtype_buffers = ("freqs",)

    def __init__(self, embedding_dim: int, timestep_dim: int = 256) -> None:
        super().__init__()
        half = timestep_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, dtype=torch.float32) / half)
        self.register_buffer("freqs", freqs, persistent=False)
        self.linear_1 = ZfaLinear(timestep_dim, embedding_dim)
        self.linear_2 = ZfaLinear(embedding_dim, embedding_dim)

    def forward(self, timestep: Tensor, hidden_states: Tensor) -> Tensor:
        args = (1000.0 * timestep.float())[:, None] * self.freqs[None].to(timestep.device)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(dtype=hidden_states.dtype)
        return self.linear_2(self.linear_1(emb, activation="silu"))


class ZfaQwenImage21TextProjection(nn.Module):
    def __init__(self, context_in_dim: int, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.text_norm = ZfaRMSNorm(context_in_dim, eps=eps, offset=1.0)
        self.in_layer = ZfaLinear(context_in_dim, hidden_size)
        self.out_layer = ZfaLinear(hidden_size, hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(self.in_layer(self.text_norm(x), activation="gelu_tanh"))


class ZfaQwenImage21Block(nn.Module):
    """Single-stream Causal-MMDiT block."""

    def __init__(self, dim: int, num_heads: int, head_dim: int, mlp_ratio: int = 3, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim, self.heads, self.head_dim, self.eps = dim, num_heads, head_dim, float(eps)
        inner = num_heads * head_dim
        self.qkv_proj = ZfaLinear(dim, 3 * inner)
        self.norm_q = ZfaRMSNorm(head_dim, eps=eps)
        self.norm_k = ZfaRMSNorm(head_dim, eps=eps)
        self.to_out = ZfaLinear(inner, dim)
        self.img_mlp = ZfaSwiGLU(dim, dim * mlp_ratio)

    def forward(
        self,
        x: Tensor,
        mod: Tensor,
        cos: Tensor,
        sin: Tensor,
        attn: AttnConfig,
        target_mask: Tensor | None = None,
        cached_kv: tuple[Tensor, Tensor] | None = None,
        cache_len: int = 0,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        bsz, seq_len, _ = x.shape
        scale1, gate1, scale2, gate2 = (_select_mod(p, target_mask) for p in mod.chunk(4, dim=-1))

        h = F.layer_norm(x, (self.dim,), eps=self.eps) * (1.0 + scale1)
        q, k, v = self.qkv_proj(h).chunk(3, dim=-1)
        q = _apply_rope_real(self.norm_q(q.contiguous().reshape(bsz, seq_len, self.heads, self.head_dim)).to(v.dtype), cos, sin)
        k = _apply_rope_real(self.norm_k(k.contiguous().reshape(bsz, seq_len, self.heads, self.head_dim)).to(v.dtype), cos, sin)
        v = v.reshape(bsz, seq_len, self.heads, self.head_dim)

        kv_to_cache = (k[:, :cache_len].clone(), v[:, :cache_len].clone()) if cache_len > 0 else None
        if cached_kv is not None:
            k, v = torch.cat([cached_kv[0], k], dim=1), torch.cat([cached_kv[1], v], dim=1)

        attn_out = dot_product_attention(q, k, v, attn).reshape(bsz, seq_len, -1)
        x = x + gate1.tanh() * self.to_out(attn_out)
        x = x + gate2.tanh() * self.img_mlp(F.layer_norm(x, (self.dim,), eps=self.eps) * (1.0 + scale2))
        return x, kv_to_cache


class ZfaQwenImage21Transformer2DModel(nn.Module):
    """Drop-in diffusers `QwenImage21Transformer2DModel` backed by zigfa."""

    _repeated_blocks = ["ZfaQwenImage21Block"]

    @dataclass(kw_only=True)
    class Config:
        patch_size: int = 1
        in_channels: int = 64
        out_channels: int = 64
        num_layers: int = 32
        attention_head_dim: int = 128
        num_attention_heads: int = 32
        context_in_dim: int = 4096
        mlp_ratio: int = 3
        axes_dims_rope: tuple[int, int, int] = (16, 56, 56)
        eps: float = 1e-6
        causal_condition: bool = True

        @classmethod
        def from_dict(cls, d: Mapping[str, Any]) -> ZfaQwenImage21Transformer2DModel.Config:
            valid = {f.name for f in fields(cls)}
            kw = {k: v for k, v in d.items() if k in valid and v is not None}
            if "axes_dims_rope" in kw:
                kw["axes_dims_rope"] = tuple(kw["axes_dims_rope"])
            return cls(**kw)

    def __init__(self, config: Config | None = None, **kwargs: Any) -> None:
        super().__init__()
        cfg = config if config is not None else self.Config.from_dict(kwargs)
        self.config = cfg
        self.out_channels = cfg.out_channels
        self.inner_dim = cfg.num_attention_heads * cfg.attention_head_dim
        self.eps = float(cfg.eps)

        self.pos_embed = ZfaQwenImage21Rope(10000, cfg.axes_dims_rope)
        self.time_text_embed = ZfaQwenImage21TimestepEmbed(self.inner_dim)
        self.txt_in = ZfaQwenImage21TextProjection(cfg.context_in_dim, self.inner_dim, eps=cfg.eps)
        self.img_in = ZfaLinear(cfg.in_channels * cfg.patch_size**2, self.inner_dim)
        self.modulation_linear = ZfaLinear(self.inner_dim, 4 * self.inner_dim)
        self.transformer_blocks = TypedModuleList(
            ZfaQwenImage21Block(self.inner_dim, cfg.num_attention_heads, cfg.attention_head_dim, cfg.mlp_ratio, cfg.eps)
            for _ in range(cfg.num_layers)
        )
        self.norm_out_linear = ZfaLinear(self.inner_dim, self.inner_dim)
        self.proj_out = ZfaLinear(self.inner_dim, cfg.patch_size**2 * cfg.out_channels)

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    @property
    def device(self) -> torch.device:
        return self.img_in.weight.device

    def get_memory_footprint(self, return_buffers: bool = True) -> int:
        return module_memory_footprint(self, return_buffers=return_buffers)

    def compile_repeated_blocks(self, *args, **kwargs) -> None:
        for blk in self.transformer_blocks:
            blk.compile(*args, **kwargs)

    @contextmanager
    def cache_context(self, *_args, **_kwargs):
        yield

    @staticmethod
    def build_token_metadata(image_pad_mask: Tensor, img_shapes: list[tuple[int, int, int]]) -> tuple[Tensor, Tensor]:
        positions = image_pad_mask.nonzero(as_tuple=True)[0]
        lengths = [math.prod(s) for s in img_shapes]
        if sum(lengths) != positions.numel():
            raise ValueError(f"img_shapes covers {sum(lengths)} tokens but image_pad_mask marks {positions.numel()}.")
        image_ids = torch.full_like(image_pad_mask, -1, dtype=torch.long)
        image_ids[positions] = torch.tensor(
            [blk for blk, n in enumerate(lengths) for _ in range(n)], device=image_pad_mask.device
        )
        target_mask = torch.zeros_like(image_pad_mask)
        target_mask[positions[-lengths[-1] :]] = True
        return image_ids, target_mask

    def _assemble_joint(
        self, hidden_states: Tensor, encoder_hidden_states: Tensor, img_shapes: list[tuple[int, int, int]], img_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        bsz = hidden_states.shape[0]
        repeats = torch.where(img_mask, _IMG_TOKENS_PER_SLOT, 1)[0]
        image_pad_mask = torch.repeat_interleave(img_mask[0], repeats)
        target_slots = math.prod(img_shapes[-1]) // _IMG_TOKENS_PER_SLOT
        joint = torch.cat(
            [encoder_hidden_states, encoder_hidden_states.new_zeros(bsz, target_slots, encoder_hidden_states.shape[2])],
            dim=1,
        ).repeat_interleave(repeats, dim=1)
        joint[:, image_pad_mask] = hidden_states
        image_ids, target_mask = self.build_token_metadata(image_pad_mask, img_shapes)
        return joint, image_pad_mask, image_ids, target_mask

    def _prepare_attention(
        self,
        image_ids: Tensor,
        key_valid: Tensor | None,
        batch_size: int,
        prefix_len: int,
        seq_len_q: int,
        cached: bool,
        device: torch.device,
    ) -> AttnConfig:
        if cached:
            if key_valid is None:
                return AttnConfig()
            mask = key_valid.bool()
            k_lens = mask.sum(dim=1, dtype=torch.int32)
            return AttnConfig(
                cu_seqlens_q=torch.arange(0, (batch_size + 1) * seq_len_q, seq_len_q, dtype=torch.int32, device=device),
                cu_seqlens_k=F.pad(k_lens.cumsum(0, dtype=torch.int32), (1, 0)),
                max_seqlen_q=seq_len_q,
                max_seqlen_k=int(k_lens.max().item()),
                valid_k_idx=mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1),
            )
        if prefix_len > 0 or key_valid is not None:
            return _build_block_causal_attn(image_ids, key_valid, batch_size, device)
        return AttnConfig()

    @staticmethod
    def _build_key_valid(
        enc_mask: Tensor | None, image_pad_mask: Tensor, img_mask: Tensor, bsz: int, device: torch.device
    ) -> Tensor | None:
        if enc_mask is None:
            return None
        key_valid = torch.ones(bsz, image_pad_mask.shape[0], dtype=torch.bool, device=device)
        text_pos = (~image_pad_mask).nonzero(as_tuple=True)[0]
        key_valid[:, text_pos] = enc_mask.bool()[:, ~img_mask[0][: enc_mask.shape[1]]]
        return None if bool(key_valid.all().item()) else key_valid

    @staticmethod
    def _wrap_output(output: Tensor, return_dict: bool):
        if not return_dict:
            return (output,)
        try:
            from diffusers.models.modeling_outputs import Transformer2DModelOutput

            return Transformer2DModelOutput(sample=output)
        except ImportError:
            return _TransformerOutput(sample=output)

    def forward(
        self,
        hidden_states: Tensor,
        encoder_hidden_states: Tensor,
        timestep: Tensor,
        img_shapes: list[list[tuple[int, int, int]]],
        img_mask: Tensor,
        encoder_hidden_states_mask: Tensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
        kv_cache: Any | None = None,
        kv_cache_mode: str | None = None,
        return_dict: bool = True,
    ):
        del attention_kwargs
        if kv_cache is not None and (not self.config.causal_condition or kv_cache_mode not in ("extract", "cached")):
            raise ValueError(f"Invalid kv_cache config: causal={self.config.causal_condition}, mode={kv_cache_mode!r}")
        if kv_cache is None and kv_cache_mode is not None:
            raise ValueError(f"kv_cache_mode={kv_cache_mode!r} requires kv_cache")

        bsz, device = hidden_states.shape[0], hidden_states.device
        x, image_pad_mask, image_ids, target_mask = self._assemble_joint(
            self.img_in(hidden_states), self.txt_in(encoder_hidden_states), img_shapes[0], img_mask
        )
        rope = self.pos_embed(img_shapes[0], image_pad_mask, device)

        t = timestep.to(x.dtype)
        mod_mask: Tensor | None = target_mask if self.config.causal_condition else None
        if self.config.causal_condition:
            t = torch.cat([t, t.new_zeros(1)], dim=0)
        temb = self.time_text_embed(t, x)
        mod = self.modulation_linear(F.silu(temb))

        key_valid = self._build_key_valid(encoder_hidden_states_mask, image_pad_mask, img_mask, bsz, device)
        prefix_len = int((~target_mask).sum().item())
        cached = kv_cache_mode == "cached"
        if cached:
            x, rope = x[:, prefix_len:], rope[prefix_len:]
            mod_mask = mod_mask[prefix_len:] if mod_mask is not None else None

        cache_len = prefix_len if (kv_cache is not None and kv_cache_mode == "extract") else 0
        attn = self._prepare_attention(image_ids, key_valid, bsz, prefix_len, x.shape[1], cached, device)
        cos, sin = rope.real.contiguous(), rope.imag.contiguous()

        for idx, blk in enumerate(self.transformer_blocks):
            layer_cache = kv_cache.get_layer(idx) if kv_cache is not None else None
            cached_kv = layer_cache.get() if (layer_cache is not None and cached) else None
            x, kv_new = blk(x, mod, cos, sin, attn, mod_mask, cached_kv, cache_len)
            if layer_cache is not None and kv_new is not None:
                layer_cache.store(*kv_new)

        out_scale = _select_mod(self.norm_out_linear(F.silu(temb).to(x.dtype)), mod_mask)
        output = self.proj_out(F.layer_norm(x, (self.inner_dim,), eps=self.eps) * (1.0 + out_scale))
        return self._wrap_output(output, return_dict)

    def load_weights(
        self,
        reader: CheckpointReader,
        quant_config: QuantConfig,
        *,
        quant_device: torch.device,
        target_device: torch.device | None = None,
    ) -> None:
        dst = target_device or quant_device
        b_cfg = QuantConfig(precision="bf16") if quant_config.keep_boundary_layers_bf16 else quant_config
        self.txt_in.text_norm.weight = load_param(reader, "txt_in.text_norm.weight", dst)
        for mod, prefix in (
            (self.time_text_embed.linear_1, "time_text_embed.timestep_embedder.linear_1"),
            (self.time_text_embed.linear_2, "time_text_embed.timestep_embedder.linear_2"),
            (self.txt_in.in_layer, "txt_in.in_layer"),
            (self.txt_in.out_layer, "txt_in.out_layer"),
            (self.img_in, "img_in"),
            (self.modulation_linear, "modulation.1"),
            (self.norm_out_linear, "norm_out.linear"),
            (self.proj_out, "proj_out"),
        ):
            load_linear(mod, reader, prefix, b_cfg, quant_device=quant_device, target_device=dst)

        n_layers = len(self.transformer_blocks)
        for i, blk in enumerate(self.transformer_blocks):
            bp, lcfg = f"transformer_blocks.{i}", quant_config.layer_config(i, n_layers)
            blk.norm_q.weight = load_param(reader, f"{bp}.attn.norm_q.weight", dst)
            blk.norm_k.weight = load_param(reader, f"{bp}.attn.norm_k.weight", dst)
            load_linear(blk.qkv_proj, reader, (f"{bp}.attn.to_q", f"{bp}.attn.to_k", f"{bp}.attn.to_v"), lcfg, quant_device=quant_device, target_device=dst)
            load_linear(blk.to_out, reader, f"{bp}.attn.to_out.0", lcfg, quant_device=quant_device, target_device=dst)
            load_swiglu(
                blk.img_mlp,
                reader,
                gate_prefix=f"{bp}.img_mlp.gate_layer",
                up_prefix=f"{bp}.img_mlp.proj",
                down_prefix=f"{bp}.img_mlp.out",
                quant_config=lcfg,
                quant_device=quant_device,
                target_device=dst,
            )

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path | Mapping[str, Tensor],
        *,
        config: Mapping[str, Any] | None = None,
        config_source: str | Path | None = None,
        subfolder: str | None = "transformer",
        filename: str | None = None,
        quant_config: QuantConfig = QuantConfig(),
        device: str | torch.device = "cuda",
        target_device: str | torch.device | None = None,
        revision: str | None = None,
    ) -> ZfaQwenImage21Transformer2DModel:
        if config is None:
            cfg_repo = config_source if config_source is not None else source
            cfg_sub = "transformer" if (config_source is not None and subfolder is None) else subfolder
            config = load_json(cfg_repo, "config.json", subfolder=cfg_sub, revision=revision)
        model = cls(cls.Config.from_dict(config))
        qdev = torch.device(device)
        dst = torch.device(target_device) if target_device is not None else qdev
        with CheckpointReader.from_source(source, subfolder=subfolder, filename=filename, revision=revision) as reader:
            model.load_weights(reader, quant_config, quant_device=qdev, target_device=dst)
        return model.eval()
