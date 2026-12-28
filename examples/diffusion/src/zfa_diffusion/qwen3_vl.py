"""Qwen3-VL ViT + LLM encoder (`ZfaQwen3VLForConditionalGeneration`) on zigfa kernels."""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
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
    Scheme,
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


@dataclass
class ZfaVisionOutput:
    last_hidden_state: Tensor
    pooler_output: Tensor | tuple[Tensor, ...]
    deepstack_features: list[Tensor] | list[tuple[Tensor, ...]]


@dataclass
class ZfaVLMOutput:
    last_hidden_state: Tensor
    hidden_states: tuple[Tensor, ...] | None = None
    logits: Tensor | None = None
    image_outputs: ZfaVisionOutput | None = None
    video_outputs: ZfaVisionOutput | None = None

    def __getitem__(self, idx: int):
        if idx == 0:
            return self.last_hidden_state
        raise IndexError(idx)


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor, *, fp32: bool = False) -> tuple[Tensor, Tensor]:
    c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
    if fp32:
        qf, kf, cf, sf = q.float(), k.float(), c.float(), s.float()
        return (qf * cf + _rotate_half(qf) * sf).to(q.dtype), (kf * cf + _rotate_half(kf) * sf).to(k.dtype)
    return q * c + _rotate_half(q) * s, k * c + _rotate_half(k) * s


def _norm_proj(x: Tensor, norm: ZfaRMSNorm, proj: ZfaLinear | ZfaSwiGLU, *, residual: Tensor | None = None) -> Tensor:
    """Apply RMSNorm followed by `proj`, fusing `rms_norm_quantize_fp8` on rowwise FP8."""
    if proj.mode == Scheme.FP8_ROWWISE:
        xq, xs = zigfa.rms_norm_quantize_fp8(
            x, norm.weight, granularity="rowwise", scale_dtype=torch.float32, eps=norm.variance_epsilon
        )
        return proj.forward_quantized(xq, xs, out_shape_prefix=tuple(x.shape[:-1]), residual=residual)
    return proj(norm(x), residual=residual)


def _bilinear_axis_taps(index: Tensor, size: Tensor, side: int) -> tuple[Tensor, Tensor]:
    src = index.to(torch.float32) * (side - 1) / torch.clamp(size - 1, min=1)
    floor = torch.floor(src)
    offsets = torch.arange(2, device=index.device)
    taps = (floor.long()[:, None] + offsets).clamp(0, side - 1)
    weights = (1.0 - (src[:, None] - floor[:, None] - offsets).abs()).clamp(min=0.0)
    return taps, weights


def _vision_interp_indices_weights(grid_thw: Tensor, side: int, merge: int) -> tuple[Tensor, Tensor]:
    counts = grid_thw.prod(-1)
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum().item()), device=grid_thw.device) - starts) % (heights * widths)

    blocks_w = widths // merge
    row = (within // (merge * merge * blocks_w)) * merge + (within // merge) % merge
    col = ((within // (merge * merge)) % blocks_w) * merge + within % merge

    h_taps, h_w = _bilinear_axis_taps(row, heights, side)
    w_taps, w_w = _bilinear_axis_taps(col, widths, side)
    return (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4), (h_w[:, :, None] * w_w[:, None, :]).reshape(-1, 4)


def _vision_position_ids(grid_thw: Tensor, merge: int) -> Tensor:
    dev = grid_thw.device
    out = []
    for t, h, w in grid_thw.tolist():
        hp, wp = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
        shape = (h // merge, merge, w // merge, merge)
        out.append(torch.stack([hp.reshape(shape).transpose(1, 2).flatten(), wp.reshape(shape).transpose(1, 2).flatten()], -1).repeat(t, 1))
    return torch.cat(out, dim=0)


class ZfaQwen3VLVisionPatchMerger(nn.Module):
    def __init__(self, hidden_size: int, merge: int, out_hidden_size: int, *, postshuffle: bool) -> None:
        super().__init__()
        self.merged_dim = hidden_size * merge**2
        self.postshuffle = postshuffle
        self.norm = nn.LayerNorm(self.merged_dim if postshuffle else hidden_size, eps=1e-6, dtype=torch.bfloat16)
        self.linear_fc1 = ZfaLinear(self.merged_dim, self.merged_dim, bias=True)
        self.linear_fc2 = ZfaLinear(self.merged_dim, out_hidden_size, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x.reshape(-1, self.merged_dim)) if self.postshuffle else self.norm(x).reshape(-1, self.merged_dim)
        return self.linear_fc2(self.linear_fc1(x, activation="gelu"))


class ZfaQwen3VLVisionBlock(nn.Module):
    """Qwen3-VL ViT block: LayerNorm + head_dim=72 varlen FlashAttention + GELU-tanh MLP."""

    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int) -> None:
        super().__init__()
        self.hidden_size, self.num_heads, self.head_dim = hidden_size, num_heads, hidden_size // num_heads
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6, dtype=torch.bfloat16)
        self.qkv = ZfaLinear(hidden_size, hidden_size * 3, bias=True)
        self.proj = ZfaLinear(hidden_size, hidden_size, bias=True)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6, dtype=torch.bfloat16)
        self.mlp_fc1 = ZfaLinear(hidden_size, intermediate_size, bias=True)
        self.mlp_fc2 = ZfaLinear(intermediate_size, hidden_size, bias=True)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, attn: AttnConfig) -> Tensor:
        q, k, v = self.qkv(self.norm1(x)).reshape(x.shape[0], 3, self.num_heads, self.head_dim).unbind(1)
        q, k = _apply_rope(q, k, cos, sin, fp32=True)
        attn_out = dot_product_attention(q, k, v, attn).reshape(x.shape[0], self.hidden_size)
        x = self.proj(attn_out, residual=x)
        return self.mlp_fc2(self.mlp_fc1(self.norm2(x), activation="gelu_tanh"), residual=x)


class ZfaQwen3VLVisionModel(KeepDtypeModule):
    """Qwen3-VL Vision Transformer (27 blocks, head_dim=72, DeepStack)."""

    _keep_dtype_buffers = ("inv_freq",)

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.spatial_merge_size = int(config.spatial_merge_size)
        self.num_grid_per_side = int(int(config.num_position_embeddings) ** 0.5)
        self.deepstack_visual_indexes = list(config.deepstack_visual_indexes)

        patch_in = int(config.in_channels) * int(config.temporal_patch_size) * int(config.patch_size) ** 2
        self.patch_proj = ZfaLinear(patch_in, self.hidden_size, bias=True)
        self.pos_embed = nn.Embedding(int(config.num_position_embeddings), self.hidden_size, dtype=torch.bfloat16)

        theta = float((getattr(config, "rope_parameters", None) or {}).get("rope_theta", 10000.0))
        spatial_dim = self.head_dim // 2
        self.register_buffer("inv_freq", 1.0 / (theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)), persistent=False)

        self.blocks = TypedModuleList(
            ZfaQwen3VLVisionBlock(self.hidden_size, self.num_heads, int(config.intermediate_size))
            for _ in range(int(config.depth))
        )
        out_dim = int(config.out_hidden_size)
        self.merger = ZfaQwen3VLVisionPatchMerger(self.hidden_size, self.spatial_merge_size, out_dim, postshuffle=False)
        self.deepstack_merger_list = TypedModuleList(
            ZfaQwen3VLVisionPatchMerger(self.hidden_size, self.spatial_merge_size, out_dim, postshuffle=True)
            for _ in self.deepstack_visual_indexes
        )

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    def forward(self, hidden_states: Tensor, grid_thw: Tensor, **_kwargs) -> ZfaVisionOutput:
        dev = self.pos_embed.weight.device
        grid_thw = grid_thw.to(device=dev)
        interp_idx, interp_w = _vision_interp_indices_weights(grid_thw, self.num_grid_per_side, self.spatial_merge_size)
        pos_ids = _vision_position_ids(grid_thw, self.spatial_merge_size)
        seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
        attn = AttnConfig(
            cu_seqlens_q=F.pad(seqlens.cumsum(0, dtype=torch.int32), (1, 0)),
            max_seqlen_q=int(seqlens.max().item()) if seqlens.numel() > 0 else 0,
        )

        x = self.patch_proj(hidden_states.to(device=dev, dtype=torch.bfloat16).reshape(-1, self.patch_proj.in_features))
        x = x + (self.pos_embed(interp_idx) * interp_w[:, :, None]).sum(dim=1).to(x.dtype)
        freqs = pos_ids[..., None].float() * self.inv_freq.to(device=dev, dtype=torch.float32)
        cos = torch.cat([freqs.cos().flatten(1)] * 2, dim=-1)
        sin = torch.cat([freqs.sin().flatten(1)] * 2, dim=-1)

        ds_map = {layer_idx: i for i, layer_idx in enumerate(self.deepstack_visual_indexes)}
        ds_feats: list[Tensor] = []
        for idx, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, attn)
            if (ds_i := ds_map.get(idx)) is not None:
                ds_feats.append(self.deepstack_merger_list[ds_i](x))
        return ZfaVisionOutput(last_hidden_state=x, pooler_output=self.merger(x), deepstack_features=ds_feats)

    def load_weights(
        self,
        reader: CheckpointReader,
        quant_config: QuantConfig,
        *,
        quant_device: torch.device,
        target_device: torch.device | None = None,
        prefix: str = "model.visual",
    ) -> None:
        dst = target_device or quant_device
        pb = reader.get_optional(f"{prefix}.patch_embed.proj.bias")
        self.patch_proj.set_weights(
            reader.get(f"{prefix}.patch_embed.proj.weight").reshape(self.hidden_size, -1).to(dst),
            bias=pb.to(dst) if pb is not None else None,
        )
        self.pos_embed.weight = load_param(reader, f"{prefix}.pos_embed.weight", dst)

        for i, blk in enumerate(self.blocks):
            bp = f"{prefix}.blocks.{i}"
            for n_name in ("norm1", "norm2"):
                norm = getattr(blk, n_name)
                norm.weight = load_param(reader, f"{bp}.{n_name}.weight", dst)
                norm.bias = load_param(reader, f"{bp}.{n_name}.bias", dst)
            for mod, suffix in ((blk.qkv, "attn.qkv"), (blk.proj, "attn.proj"), (blk.mlp_fc1, "mlp.linear_fc1"), (blk.mlp_fc2, "mlp.linear_fc2")):
                load_linear(mod, reader, f"{bp}.{suffix}", quant_config, quant_device=quant_device, target_device=dst, is_vit=True)

        mergers = [(self.merger, f"{prefix}.merger")] + [
            (dm, f"{prefix}.deepstack_merger_list.{i}") for i, dm in enumerate(self.deepstack_merger_list)
        ]
        for m, mp in mergers:
            m.norm.weight = load_param(reader, f"{mp}.norm.weight", dst)
            m.norm.bias = load_param(reader, f"{mp}.norm.bias", dst)
            load_linear(m.linear_fc1, reader, f"{mp}.linear_fc1", quant_config, quant_device=quant_device, target_device=dst, is_vit=True)
            load_linear(m.linear_fc2, reader, f"{mp}.linear_fc2", quant_config, quant_device=quant_device, target_device=dst, is_vit=True)


class ZfaQwen3VLTextDecoderLayer(nn.Module):
    """Qwen3-VL LLM decoder layer with fused QKV, QK-RMSNorm, GQA FlashAttention, and fused SwiGLU."""

    def __init__(
        self, hidden_size: int, intermediate_size: int, num_heads: int, num_kv_heads: int, head_dim: int, eps: float, attention_bias: bool = False
    ) -> None:
        super().__init__()
        self.num_heads, self.num_kv_heads, self.head_dim = num_heads, num_kv_heads, head_dim
        self.q_dim, self.kv_dim = num_heads * head_dim, num_kv_heads * head_dim
        self.input_layernorm = ZfaRMSNorm(hidden_size, eps=eps)
        self.qkv_proj = ZfaLinear(hidden_size, self.q_dim + 2 * self.kv_dim, bias=attention_bias)
        self.q_norm = ZfaRMSNorm(head_dim, eps=eps)
        self.k_norm = ZfaRMSNorm(head_dim, eps=eps)
        self.o_proj = ZfaLinear(self.q_dim, hidden_size, bias=attention_bias)
        self.post_attention_layernorm = ZfaRMSNorm(hidden_size, eps=eps)
        self.mlp = ZfaSwiGLU(hidden_size, intermediate_size)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, attn: AttnConfig) -> Tensor:
        bsz, seq_len, _ = x.shape
        q, k, v = _norm_proj(x, self.input_layernorm, self.qkv_proj).split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = self.q_norm(q.contiguous().reshape(bsz, seq_len, self.num_heads, self.head_dim))
        k = self.k_norm(k.contiguous().reshape(bsz, seq_len, self.num_kv_heads, self.head_dim))
        v = v.reshape(bsz, seq_len, self.num_kv_heads, self.head_dim)
        q, k = _apply_rope(q, k, cos, sin)

        attn_out = dot_product_attention(q, k, v, attn).reshape(bsz, seq_len, self.q_dim)
        x = self.o_proj(attn_out, residual=x)
        return _norm_proj(x, self.post_attention_layernorm, self.mlp, residual=x)


class ZfaQwen3VLTextModel(KeepDtypeModule):
    """Qwen3-VL Language Model backbone (36L 8B)."""

    _keep_dtype_buffers = ("inv_freq",)

    def __init__(self, config: Any, *, active_layers: int | None = None) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = int(config.hidden_size)
        self.num_hidden_layers = int(config.num_hidden_layers)
        self.active_layers = self.num_hidden_layers if active_layers is None else min(int(active_layers), self.num_hidden_layers)
        num_heads = int(config.num_attention_heads)
        head_dim = int(getattr(config, "head_dim", self.hidden_size // num_heads))
        eps = float(config.rms_norm_eps)

        rope_params = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        theta = float(rope_params.get("rope_theta", getattr(config, "rope_theta", 5000000.0)))
        self.mrope_section = list(rope_params.get("mrope_section", [24, 20, 20]))
        self.register_buffer("inv_freq", 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)), persistent=False)

        self.embed_tokens = nn.Embedding(int(config.vocab_size), self.hidden_size, dtype=torch.bfloat16)
        self.layers = TypedModuleList(
            ZfaQwen3VLTextDecoderLayer(
                self.hidden_size,
                int(config.intermediate_size),
                num_heads,
                int(config.num_key_value_heads),
                head_dim,
                eps,
                bool(getattr(config, "attention_bias", False)),
            )
            for _ in range(self.active_layers)
        )
        # Named `norm` so diffusers' `text_model.norm.register_forward_hook(...)` works identically.
        self.norm = ZfaRMSNorm(self.hidden_size, eps=eps)

    def _mrope_cos_sin(self, x: Tensor, pos_ids: Tensor) -> tuple[Tensor, Tensor]:
        freqs = pos_ids.expand(3, -1, -1)[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float32)

        def interleave(f: Tensor) -> Tensor:
            thw = f[0].clone()
            for dim_idx in (1, 2):
                idx = slice(dim_idx, self.mrope_section[dim_idx] * 3, 3)
                thw[..., idx] = f[dim_idx, ..., idx]
            return torch.cat((thw, thw), dim=-1).to(dtype=x.dtype)

        return interleave(freqs.cos()), interleave(freqs.sin())

    @staticmethod
    def _prepare_attn_and_pos(
        attention_mask: Tensor | None, position_ids: Tensor | None, bsz: int, seq_len: int, device: torch.device
    ) -> tuple[AttnConfig, Tensor]:
        attn = AttnConfig(causal=True)
        if attention_mask is not None and not bool(attention_mask.bool().all().item()):
            mask = attention_mask.bool()
            lengths = mask.sum(dim=1, dtype=torch.int32)
            attn = AttnConfig(
                causal=True,
                cu_seqlens_q=F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0)),
                max_seqlen_q=int(lengths.max().item()),
                valid_q_idx=mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1),
            )
        if position_ids is None:
            pos = (
                (attention_mask.long().cumsum(-1) - 1).masked_fill(attention_mask == 0, 0)
                if attn.valid_q_idx is not None
                else torch.arange(seq_len, device=device, dtype=torch.long).view(1, -1)
            )
            position_ids = pos.unsqueeze(0).expand(3, bsz, seq_len)
        elif position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, bsz, seq_len)
        elif position_ids.ndim == 3 and position_ids.shape[0] == 4:
            position_ids = position_ids[1:]
        return attn, position_ids

    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        visual_pos_masks: Tensor | None = None,
        deepstack_visual_embeds: list[Tensor] | None = None,
        output_hidden_states: bool = False,
        **_kwargs,
    ) -> ZfaVLMOutput:
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        attn, position_ids = self._prepare_attn_and_pos(attention_mask, position_ids, x.shape[0], x.shape[1], x.device)
        cos, sin = self._mrope_cos_sin(x, position_ids)
        all_states: list[Tensor] | None = [x] if output_hidden_states else None
        ds_embeds = deepstack_visual_embeds or []

        for idx, layer in enumerate(self.layers):
            x = layer(x, cos, sin, attn)
            if all_states is not None:
                all_states.append(x)
            if idx < len(ds_embeds):
                x = x.clone()
                x[visual_pos_masks.to(x.device), :] += ds_embeds[idx].to(device=x.device, dtype=x.dtype)

        x = self.norm(x)
        if all_states is not None and self.active_layers == self.num_hidden_layers:
            all_states[-1] = x
        return ZfaVLMOutput(last_hidden_state=x, hidden_states=tuple(all_states) if all_states is not None else None)

    def load_weights(
        self,
        reader: CheckpointReader,
        quant_config: QuantConfig,
        *,
        quant_device: torch.device,
        target_device: torch.device | None = None,
        prefix: str = "model.language_model",
    ) -> None:
        dst = target_device or quant_device
        self.embed_tokens.weight = load_param(reader, f"{prefix}.embed_tokens.weight", dst)
        for i, layer in enumerate(self.layers):
            lp, lcfg = f"{prefix}.layers.{i}", quant_config.layer_config(i, self.num_hidden_layers)
            layer.input_layernorm.weight = load_param(reader, f"{lp}.input_layernorm.weight", dst)
            layer.post_attention_layernorm.weight = load_param(reader, f"{lp}.post_attention_layernorm.weight", dst)
            layer.q_norm.weight = load_param(reader, f"{lp}.self_attn.q_norm.weight", dst)
            layer.k_norm.weight = load_param(reader, f"{lp}.self_attn.k_norm.weight", dst)
            load_linear(
                layer.qkv_proj,
                reader,
                (f"{lp}.self_attn.q_proj", f"{lp}.self_attn.k_proj", f"{lp}.self_attn.v_proj"),
                lcfg,
                quant_device=quant_device,
                target_device=dst,
            )
            load_linear(layer.o_proj, reader, f"{lp}.self_attn.o_proj", lcfg, quant_device=quant_device, target_device=dst)
            load_swiglu(
                layer.mlp,
                reader,
                gate_prefix=f"{lp}.mlp.gate_proj",
                up_prefix=f"{lp}.mlp.up_proj",
                down_prefix=f"{lp}.mlp.down_proj",
                quant_config=lcfg,
                quant_device=quant_device,
                target_device=dst,
            )
        if reader.has(f"{prefix}.norm.weight"):
            self.norm.weight = load_param(reader, f"{prefix}.norm.weight", dst)


class ZfaQwen3VLModel(nn.Module):
    """Combined Qwen3-VL multimodal model (`visual` ViT + `language_model` LLM)."""

    def __init__(self, config: Any, *, active_text_layers: int | None = None) -> None:
        super().__init__()
        self.config = config
        self.visual = ZfaQwen3VLVisionModel(config.vision_config)
        self.language_model = ZfaQwen3VLTextModel(config.text_config, active_layers=active_text_layers)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.language_model.embed_tokens

    def get_rope_index(
        self,
        input_ids: Tensor,
        mm_token_type_ids: Tensor,
        image_grid_thw: Tensor | None = None,
        video_grid_thw: Tensor | None = None,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        dev, merge = input_ids.device, self.visual.spatial_merge_size
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0).clone()
            video_grid_thw[:, 0] = 1
        grids = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }
        pos_ids = torch.zeros(3, *input_ids.shape, dtype=torch.long, device=dev)
        for b in range(input_ids.shape[0]):
            tt = mm_token_type_ids[b][attention_mask[b].bool()] if attention_mask is not None else mm_token_type_ids[b]
            cur, parts = 0, []
            for mod_type, grp in itertools.groupby(tt.tolist()):
                n = sum(1 for _ in grp)
                if mod_type == 0:
                    parts.append(torch.arange(n, device=dev).view(1, -1).expand(3, -1) + cur)
                    cur += n
                else:
                    t_g, h_g, w_g = next(grids[mod_type]).tolist()
                    tg, hg, wg = torch.meshgrid(
                        torch.arange(t_g, device=dev) + cur,
                        torch.arange(h_g // merge, device=dev) + cur,
                        torch.arange(w_g // merge, device=dev) + cur,
                        indexing="ij",
                    )
                    vpos = torch.stack([tg, hg, wg], dim=0).reshape(3, -1)
                    parts.append(vpos)
                    cur = int(vpos.max().item()) + 1
            llm_pos = torch.cat(parts, dim=1)
            if attention_mask is not None:
                pos_ids[:, b, attention_mask[b].bool()] = llm_pos
            else:
                pos_ids[:, b] = llm_pos
        return pos_ids

    def get_image_features(self, pixel_values: Tensor, image_grid_thw: Tensor) -> ZfaVisionOutput:
        vis_out = self.visual(pixel_values.to(dtype=torch.bfloat16), grid_thw=image_grid_thw)
        splits = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        vis_out.pooler_output = torch.split(vis_out.pooler_output, splits)
        vis_out.deepstack_features = [torch.split(f, splits) for f in vis_out.deepstack_features]
        return vis_out

    def _inject_visual(
        self,
        x: Tensor,
        input_ids: Tensor | None,
        pixel_values: Tensor | None,
        pixel_values_videos: Tensor | None,
        image_grid_thw: Tensor | None,
        video_grid_thw: Tensor | None,
    ) -> tuple[Tensor, Tensor | None, list[Tensor] | None, ZfaVisionOutput | None, ZfaVisionOutput | None]:
        vis_outs: dict[str, ZfaVisionOutput | None] = {"image": None, "video": None}
        masks: list[tuple[Tensor, ZfaVisionOutput]] = []
        for kind, pix, grid, tok_id in (
            ("image", pixel_values, image_grid_thw, self.config.image_token_id),
            ("video", pixel_values_videos, video_grid_thw, self.config.video_token_id),
        ):
            if pix is not None:
                vo = self.get_image_features(pix, grid)
                vis_outs[kind] = vo
                m = (input_ids == tok_id).to(x.device)
                x = x.masked_scatter(m.unsqueeze(-1), torch.cat(vo.pooler_output, dim=0).to(x.device, x.dtype))
                masks.append((m, vo))

        if not masks:
            return x, None, None, None, None
        if len(masks) == 1:
            return x, masks[0][0], [torch.cat(f, dim=0) for f in masks[0][1].deepstack_features], vis_outs["image"], vis_outs["video"]

        (m0, v0), (m1, v1) = masks
        vis_mask = m0 | m1
        ds_embeds = []
        for f0, f1 in zip(v0.deepstack_features, v1.deepstack_features):
            c0, c1 = torch.cat(f0, dim=0), torch.cat(f1, dim=0)
            joint = c0.new_zeros(int(vis_mask.sum().item()), c0.shape[-1])
            joint[m0[vis_mask]], joint[m1[vis_mask]] = c0, c1
            ds_embeds.append(joint)
        return x, vis_mask, ds_embeds, vis_outs["image"], vis_outs["video"]

    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        pixel_values: Tensor | None = None,
        pixel_values_videos: Tensor | None = None,
        image_grid_thw: Tensor | None = None,
        video_grid_thw: Tensor | None = None,
        mm_token_type_ids: Tensor | None = None,
        output_hidden_states: bool = False,
        **_kwargs,
    ) -> ZfaVLMOutput:
        x = self.language_model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        x, vis_mask, ds_embeds, img_out, vid_out = self._inject_visual(
            x, input_ids, pixel_values, pixel_values_videos, image_grid_thw, video_grid_thw
        )
        if position_ids is None and input_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
            if mm_token_type_ids is None:
                mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
                mm_token_type_ids[input_ids == self.config.image_token_id] = 1
                mm_token_type_ids[input_ids == self.config.video_token_id] = 2
            position_ids = self.get_rope_index(
                input_ids, mm_token_type_ids, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw, attention_mask=attention_mask
            )

        out = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=x,
            visual_pos_masks=vis_mask,
            deepstack_visual_embeds=ds_embeds,
            output_hidden_states=output_hidden_states,
        )
        out.image_outputs, out.video_outputs = img_out, vid_out
        return out


class ZfaQwen3VLForConditionalGeneration(nn.Module):
    """Drop-in `transformers.Qwen3VLForConditionalGeneration` as diffusion VLM encoder."""

    _repeated_blocks = ["ZfaQwen3VLTextDecoderLayer", "ZfaQwen3VLVisionBlock"]

    def __init__(self, config: Any, *, active_text_layers: int | None = None, load_lm_head: bool = False) -> None:
        super().__init__()
        self.config = config
        self.model = ZfaQwen3VLModel(config, active_text_layers=active_text_layers)
        self.lm_head = (
            ZfaLinear(int(config.text_config.hidden_size), int(config.text_config.vocab_size)) if load_lm_head else None
        )

    def compile_repeated_blocks(self, *args, **kwargs) -> None:
        for layer in self.model.language_model.layers:
            layer.compile(*args, **kwargs)
        for blk in self.model.visual.blocks:
            blk.compile(*args, **kwargs)

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    @property
    def device(self) -> torch.device:
        return self.model.language_model.embed_tokens.weight.device

    def get_memory_footprint(self, return_buffers: bool = True) -> int:
        return module_memory_footprint(self, return_buffers=return_buffers)

    def get_image_features(self, pixel_values: Tensor, image_grid_thw: Tensor) -> ZfaVisionOutput:
        return self.model.get_image_features(pixel_values, image_grid_thw)

    def forward(self, *args, logits_to_keep: int | Tensor = 0, **kwargs) -> ZfaVLMOutput:
        out = self.model(*args, **kwargs)
        if self.lm_head is not None and self.lm_head.weight is not None:
            hs = out.last_hidden_state[:, -logits_to_keep:, :] if isinstance(logits_to_keep, int) and logits_to_keep > 0 else out.last_hidden_state
            out.logits = self.lm_head(hs)
        return out

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path | Mapping[str, Tensor],
        *,
        config: Any | None = None,
        config_source: str | Path | None = None,
        config_subfolder: str | None = None,
        subfolder: str | None = None,
        filename: str | None = None,
        quant_config: QuantConfig = QuantConfig(),
        device: str | torch.device = "cuda",
        target_device: str | torch.device | None = None,
        active_text_layers: int | None = None,
        load_lm_head: bool = False,
        revision: str | None = None,
    ) -> ZfaQwen3VLForConditionalGeneration:
        if config is None:
            cfg_repo = config_source if config_source is not None else source
            cfg_sub = config_subfolder if config_source is not None else subfolder
            config = _dict_to_ns(load_json(cfg_repo, "config.json", subfolder=cfg_sub, revision=revision))
        qdev = torch.device(device)
        dst = torch.device(target_device) if target_device is not None else qdev
        model = cls(config, active_text_layers=active_text_layers, load_lm_head=load_lm_head)
        with CheckpointReader.from_source(source, subfolder=subfolder, filename=filename, revision=revision) as reader:
            model.model.visual.load_weights(reader, quant_config, quant_device=qdev, target_device=dst)
            model.model.language_model.load_weights(reader, quant_config, quant_device=qdev, target_device=dst)
            if load_lm_head and model.lm_head is not None and reader.has("lm_head.weight"):
                load_linear(model.lm_head, reader, "lm_head", QuantConfig(precision="bf16"), quant_device=qdev, target_device=dst)
        return model.eval()


def _dict_to_ns(d: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(**{k: _dict_to_ns(v) if isinstance(v, dict) and k in ("text_config", "vision_config") else v for k, v in d.items()})
