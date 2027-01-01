"""GPU equivalence & integration tests comparing zigfa diffusion models against stock diffusers & transformers.

Run with:
    uv run pytest -v
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import zigfa
from zfa_diffusion import (
    QuantConfig,
    ZfaQwen3VLForConditionalGeneration,
    ZfaQwenImage21Transformer2DModel,
)
from zfa_diffusion.quant import device_supports_mxfp8

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


@contextmanager
def _scoped_workspace(nbytes: int):
    zigfa.allocate_workspace(nbytes)
    try:
        yield
    finally:
        zigfa.set_workspace(None)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float((af - bf).norm().item() / max(bf.norm().item(), 1e-12))


def _make_torchao_rowwise_fp8_state(
    sd: dict[str, torch.Tensor], *, skip_substrings: tuple[str, ...] = (), min_features: int = 512
) -> dict[str, torch.Tensor]:
    """Convert dense linear `.weight` entries into Unsloth/TorchAO `_weight_qdata` + `_weight_scale`."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if (
            k.endswith(".weight")
            and v.ndim == 2
            and min(v.shape) >= min_features
            and v.shape[1] % 128 == 0
            and not any(s in k for s in skip_substrings)
        ):
            prefix = k[: -len(".weight")]
            q, s = zigfa.quantize_fp8(v.to("cuda", torch.bfloat16).contiguous(), granularity="rowwise", scale_dtype=torch.float32)
            out[f"{prefix}._weight_qdata"] = q.cpu()
            out[f"{prefix}._weight_scale"] = s.cpu()
        else:
            out[k] = v.cpu()
    return out


def _make_qwen_block128_fp8_state(
    sd: dict[str, torch.Tensor], *, skip_substrings: tuple[str, ...] = ("visual.", "embed_tokens", "lm_head")
) -> dict[str, torch.Tensor]:
    """Convert dense linear `.weight` entries into official Qwen `weight` (F8_E4M3) + `weight_scale_inv`."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if (
            k.endswith(".weight")
            and v.ndim == 2
            and v.shape[0] % 128 == 0
            and v.shape[1] % 128 == 0
            and not any(s in k for s in skip_substrings)
        ):
            prefix = k[: -len(".weight")]
            q, s = zigfa.quantize_fp8(
                v.to("cuda", torch.bfloat16).contiguous(),
                granularity="tile128",
                scale_dtype=torch.float32,
                scale_layout="linear",
            )
            out[k] = q.cpu()
            out[f"{prefix}.weight_scale_inv"] = s.cpu()
        else:
            out[k] = v.cpu()
    return out


def _make_precast_fp8_state(
    sd: dict[str, torch.Tensor], *, skip_substrings: tuple[str, ...] = ("visual.", "embed_tokens", "lm_head")
) -> dict[str, torch.Tensor]:
    """Simulate Unsloth's pre-cast FP8 text encoder (F8_E4M3 weights, no scales)."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if (
            k.endswith(".weight")
            and v.ndim == 2
            and v.shape[1] % 128 == 0
            and not any(s in k for s in skip_substrings)
        ):
            out[k] = v.to(torch.float8_e4m3fn).cpu()
        else:
            out[k] = v.cpu()
    return out


# =============================================================================
# 1. Qwen3-VL (ViT head_dim=72 + LLM GQA + DeepStack + norm hook + early stop)
# =============================================================================


def _build_tiny_qwen3vl_config():
    from transformers import Qwen3VLConfig

    return Qwen3VLConfig(
        image_token_id=151,
        video_token_id=152,
        vision_start_token_id=153,
        vision_end_token_id=154,
        tie_word_embeddings=False,
        text_config={
            "vocab_size": 256,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "rope_theta": 5000000.0,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_type": "default"},
            "attention_bias": False,
        },
        vision_config={
            "depth": 4,
            "hidden_size": 288,  # 4 heads x head_dim 72 (exact Qwen3-VL ViT head_dim!)
            "intermediate_size": 576,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 4,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 64,  # 8x8 grid
            "out_hidden_size": 512,
            "deepstack_visual_indexes": [1, 2],
            "hidden_act": "gelu_pytorch_tanh",
        },
    )


def _sample_qwen3vl_multimodal_inputs(cfg, device="cuda"):
    """Build two variable-size images (4x4 and 6x4 patches) interleaved with text."""
    torch.manual_seed(123)
    grid_thw = torch.tensor([[1, 4, 4], [1, 6, 4]], dtype=torch.long, device=device)
    total_patches = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item())
    patch_dim = cfg.vision_config.in_channels * cfg.vision_config.temporal_patch_size * (cfg.vision_config.patch_size**2)
    pixel_values = torch.randn(total_patches, patch_dim, dtype=torch.bfloat16, device=device) * 0.5

    # Merged vision token counts: 4x4/4 = 4 and 6x4/4 = 6 -> 10 total image tokens
    img_tok = cfg.image_token_id
    seq = [5, 12, 153] + [img_tok] * 4 + [154, 20, 31, 153] + [img_tok] * 6 + [154, 44, 55, 66]
    input_ids = torch.tensor([seq], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    mm_token_type_ids = torch.where(input_ids == img_tok, 1, 0).to(torch.int32)
    return dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_grid_thw=grid_thw,
        mm_token_type_ids=mm_token_type_ids,
    )


@torch.no_grad()
def test_qwen3vl_bf16_multimodal_vit_and_vlm():
    from transformers import Qwen3VLForConditionalGeneration

    torch.manual_seed(7)
    cfg = _build_tiny_qwen3vl_config()
    ref = Qwen3VLForConditionalGeneration(cfg).to("cuda", dtype=torch.bfloat16).eval()
    sd = {k: v.detach().cpu() for k, v in ref.state_dict().items()}

    zfa = ZfaQwen3VLForConditionalGeneration.from_pretrained(
        sd, config=cfg, quant_config=QuantConfig(precision="bf16"), device="cuda"
    )
    inputs = _sample_qwen3vl_multimodal_inputs(cfg)

    # 1. Exact ViT comparison (head_dim=72 varlen FlashAttention + bilinear pos_embed + DeepStack)
    ref_vis = ref.model.visual(inputs["pixel_values"], grid_thw=inputs["image_grid_thw"], return_dict=True)
    zfa_vis = zfa.model.visual(inputs["pixel_values"], grid_thw=inputs["image_grid_thw"])
    assert _cosine(zfa_vis.pooler_output, ref_vis.pooler_output) > 0.9999
    assert _rel_l2(zfa_vis.pooler_output, ref_vis.pooler_output) < 0.015
    for zf, rf in zip(zfa_vis.deepstack_features, ref_vis.deepstack_features):
        assert _cosine(zf, rf) > 0.9999

    # 2. Full VLM comparison + QwenImage21Pipeline's `text_model.norm` forward hook
    hook_ref = ref.model.language_model.norm.register_forward_hook(lambda m, args, out: args[0])
    hook_zfa = zfa.model.language_model.norm.register_forward_hook(lambda m, args, out: args[0])
    try:
        out_ref = ref(**inputs, output_hidden_states=True)
        out_zfa = zfa(**inputs, output_hidden_states=True)
    finally:
        hook_ref.remove()
        hook_zfa.remove()

    assert len(out_zfa.hidden_states) == len(out_ref.hidden_states) == cfg.text_config.num_hidden_layers + 1
    assert _cosine(out_zfa.hidden_states[-1], out_ref.hidden_states[-1]) > 0.9998
    assert _rel_l2(out_zfa.hidden_states[-1], out_ref.hidden_states[-1]) < 0.02

    # 3. Verify intermediate hidden_states[2] matches early-stop (`active_text_layers=2`)
    zfa_trunc = ZfaQwen3VLForConditionalGeneration.from_pretrained(
        sd, config=cfg, quant_config=QuantConfig(precision="bf16"), device="cuda", active_text_layers=2
    )
    out_trunc = zfa_trunc(**inputs, output_hidden_states=True)
    assert torch.equal(out_trunc.hidden_states[2], out_zfa.hidden_states[2])
    assert _cosine(out_trunc.hidden_states[2], out_ref.hidden_states[2]) > 0.9998


@torch.no_grad()
def test_qwen3vl_left_padded_batch():
    """Verify batched left-padded prompts (used by QwenImage21Pipeline) match transformers."""
    from transformers import Qwen3VLForConditionalGeneration

    torch.manual_seed(11)
    cfg = _build_tiny_qwen3vl_config()
    ref = Qwen3VLForConditionalGeneration(cfg).to("cuda", dtype=torch.bfloat16).eval()
    sd = {k: v.detach().cpu() for k, v in ref.state_dict().items()}
    zfa = ZfaQwen3VLForConditionalGeneration.from_pretrained(
        sd, config=cfg, quant_config=QuantConfig(precision="bf16"), device="cuda"
    )

    input_ids = torch.tensor(
        [
            [0, 0, 0, 10, 20, 30, 40, 50],
            [11, 22, 33, 44, 55, 66, 77, 88],
        ],
        dtype=torch.long,
        device="cuda",
    )
    attention_mask = torch.tensor(
        [
            [0, 0, 0, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
        device="cuda",
    )
    out_ref = ref(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    out_zfa = zfa(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)

    # Compare all valid (unmasked) positions
    valid = attention_mask.bool()
    assert _cosine(out_zfa.hidden_states[-1][valid], out_ref.hidden_states[-1][valid]) > 0.9998
    assert _rel_l2(out_zfa.hidden_states[-1][valid], out_ref.hidden_states[-1][valid]) < 0.02


@torch.no_grad()
@pytest.mark.parametrize("mode", ["fp8_block128_official", "fp8_precast", "fp8_rowwise_postquant", "mxfp8_postquant"])
def test_qwen3vl_quantized_modes(mode: str):
    if mode == "mxfp8_postquant" and not device_supports_mxfp8(torch.device("cuda")):
        pytest.skip("MXFP8 not supported on this GPU architecture")
    from transformers import Qwen3VLForConditionalGeneration

    torch.manual_seed(19)
    cfg = _build_tiny_qwen3vl_config()
    ref = Qwen3VLForConditionalGeneration(cfg).to("cuda", dtype=torch.bfloat16).eval()
    sd = {k: v.detach().cpu() for k, v in ref.state_dict().items()}
    inputs = _sample_qwen3vl_multimodal_inputs(cfg)
    out_ref = ref(**inputs, output_hidden_states=True)

    if mode == "fp8_block128_official":
        q_sd = _make_qwen_block128_fp8_state(sd)
        zfa = ZfaQwen3VLForConditionalGeneration.from_pretrained(
            q_sd, config=cfg, quant_config=QuantConfig(precision="fp8"), device="cuda"
        )
        assert zfa.model.language_model.layers[0].qkv_proj.mode == "fp8_block128"
        assert zfa.model.language_model.layers[0].mlp.mode == "fp8_block128"
        assert zfa.model.visual.blocks[0].qkv.mode == "bf16"
    elif mode == "fp8_precast":
        q_sd = _make_precast_fp8_state(sd)
        zfa = ZfaQwen3VLForConditionalGeneration.from_pretrained(
            q_sd, config=cfg, quant_config=QuantConfig(precision="fp8"), device="cuda"
        )
        assert zfa.model.language_model.layers[0].qkv_proj.mode == "fp8_rowwise"
    elif mode == "fp8_rowwise_postquant":
        zfa = ZfaQwen3VLForConditionalGeneration.from_pretrained(
            sd, config=cfg, quant_config=QuantConfig(precision="fp8", fp8_recipe="rowwise"), device="cuda"
        )
        assert zfa.model.language_model.layers[0].qkv_proj.mode == "fp8_rowwise"
    else:
        zfa = ZfaQwen3VLForConditionalGeneration.from_pretrained(
            sd, config=cfg, quant_config=QuantConfig(precision="mxfp8"), device="cuda"
        )
        # Default MXFP8 1:-1 policy keeps first and last LLM layers in BF16 and quantizes interior layers.
        assert zfa.model.language_model.layers[0].qkv_proj.mode == "bf16"
        assert zfa.model.language_model.layers[1].qkv_proj.mode == "mxfp8"
        assert zfa.model.language_model.layers[1].mlp.mode == "mxfp8"
        assert zfa.model.language_model.layers[2].qkv_proj.mode == "mxfp8"
        assert zfa.model.language_model.layers[3].qkv_proj.mode == "bf16"

    with _scoped_workspace(32 * 1024 * 1024 if mode in ("fp8_precast", "fp8_rowwise_postquant") else 0):
        out_zfa = zfa(**inputs, output_hidden_states=True)
        cos = _cosine(out_zfa.hidden_states[-1], out_ref.hidden_states[-1])
        assert cos > 0.992, f"{mode}: cosine={cos:.5f}"

        # Verify CPU <-> GPU offload + dtype cast preserves quantized weights & scales intact
        zfa.to("cpu")
        zfa.to("cuda", dtype=torch.bfloat16)
        quant_layer = zfa.model.language_model.layers[1] if mode == "mxfp8_postquant" else zfa.model.language_model.layers[0]
        assert quant_layer.qkv_proj.weight.dtype == torch.float8_e4m3fn
        out_after_offload = zfa(**inputs, output_hidden_states=True)
        assert torch.equal(out_after_offload.hidden_states[-1], out_zfa.hidden_states[-1])


# =============================================================================
# 2. Qwen-Image-2.1 DiT (inter-sequence block-causal prefill + KV cache decode)
# =============================================================================


def _build_tiny_qwen_image_21_cfg():
    return dict(
        patch_size=1,
        in_channels=64,
        out_channels=64,
        num_layers=4,
        attention_head_dim=128,
        num_attention_heads=4,  # inner_dim = 512
        context_in_dim=512,
        mlp_ratio=3,  # mlp_hidden = 1536 (12 * 128)
        axes_dims_rope=(16, 56, 56),
        eps=1e-6,
        causal_condition=True,
    )


def _sample_qwen_image_21_edit_inputs(cfg, *, batch_size: int = 1, right_pad: bool = False, device="cuda"):
    """Interleaved sequence: [text1(5), cond_img1(4x4=16 -> 4 slots), text2(3), cond_img2(2x4=8 -> 2 slots), text3(4), target(4x4=16 -> 4 slots)]."""
    torch.manual_seed(42)
    img_shapes = [[(1, 4, 4), (1, 2, 4), (1, 4, 4)] for _ in range(batch_size)]
    # Condition latents + target latents: 16 + 8 + 16 = 40 tokens
    hidden_states = torch.randn(batch_size, 40, cfg["in_channels"], dtype=torch.bfloat16, device=device) * 0.5
    # VLM prefix slots: 5 text + 4 img1 + 3 text + 2 img2 + 4 text = 18 VLM positions
    encoder_hidden_states = torch.randn(batch_size, 18, cfg["context_in_dim"], dtype=torch.bfloat16, device=device) * 0.5
    vlm_mask_row = (
        [False] * 5 + [True] * 4 + [False] * 3 + [True] * 2 + [False] * 4 + [True] * 4
    )  # 18 prefix + 4 target slots = 22
    img_mask = torch.tensor([vlm_mask_row for _ in range(batch_size)], dtype=torch.bool, device=device)

    enc_mask = None
    if right_pad:
        # Mark trailing 2 text tokens of sample 0 as padding (within the 18 VLM positions)
        enc_mask = torch.ones(batch_size, 18, dtype=torch.long, device=device)
        enc_mask[0, -2:] = 0

    t0 = torch.full((batch_size,), 0.8, dtype=torch.bfloat16, device=device)
    t1 = torch.full((batch_size,), 0.4, dtype=torch.bfloat16, device=device)
    return dict(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        img_shapes=img_shapes,
        img_mask=img_mask,
        encoder_hidden_states_mask=enc_mask,
        t0=t0,
        t1=t1,
    )


@torch.no_grad()
@pytest.mark.parametrize("batch_size,right_pad", [(1, False), (2, True)])
def test_qwen_image_21_bf16_prefill_and_kv_cache_decode(batch_size: int, right_pad: bool):
    from diffusers import QwenImage21Transformer2DModel
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

    torch.manual_seed(101)
    cfg = _build_tiny_qwen_image_21_cfg()
    ref = QwenImage21Transformer2DModel(**cfg).to("cuda", dtype=torch.bfloat16).eval()
    sd = {k: v.detach().cpu() for k, v in ref.state_dict().items()}

    zfa = ZfaQwenImage21Transformer2DModel.from_pretrained(
        sd, config=cfg, quant_config=QuantConfig(precision="bf16"), device="cuda"
    )
    inp = _sample_qwen_image_21_edit_inputs(cfg, batch_size=batch_size, right_pad=right_pad)

    ref_cache = QwenImage21KVCache(cfg["num_layers"])
    zfa_cache = QwenImage21KVCache(cfg["num_layers"])

    # Step 0: Block-causal prefill + KV cache extract (single-kernel inter_sequence FA vs diffusers multi-pass SDPA)
    ref_out0 = ref(
        hidden_states=inp["hidden_states"],
        encoder_hidden_states=inp["encoder_hidden_states"],
        timestep=inp["t0"],
        img_shapes=inp["img_shapes"],
        img_mask=inp["img_mask"],
        encoder_hidden_states_mask=inp["encoder_hidden_states_mask"],
        kv_cache=ref_cache,
        kv_cache_mode="extract",
        return_dict=False,
    )[0]
    zfa_out0 = zfa(
        hidden_states=inp["hidden_states"],
        encoder_hidden_states=inp["encoder_hidden_states"],
        timestep=inp["t0"],
        img_shapes=inp["img_shapes"],
        img_mask=inp["img_mask"],
        encoder_hidden_states_mask=inp["encoder_hidden_states_mask"],
        kv_cache=zfa_cache,
        kv_cache_mode="extract",
        return_dict=False,
    )[0]
    # Compare target image tokens (last 16 tokens)
    assert _cosine(zfa_out0[:, -16:], ref_out0[:, -16:]) > 0.9998
    assert _rel_l2(zfa_out0[:, -16:], ref_out0[:, -16:]) < 0.02

    # Step 1: Cached decode using the populated prefix KV cache
    hidden_step1 = inp["hidden_states"] + 0.1 * torch.randn_like(inp["hidden_states"])
    ref_out1 = ref(
        hidden_states=hidden_step1,
        encoder_hidden_states=inp["encoder_hidden_states"],
        timestep=inp["t1"],
        img_shapes=inp["img_shapes"],
        img_mask=inp["img_mask"],
        encoder_hidden_states_mask=inp["encoder_hidden_states_mask"],
        kv_cache=ref_cache,
        kv_cache_mode="cached",
        return_dict=False,
    )[0]
    zfa_out1 = zfa(
        hidden_states=hidden_step1,
        encoder_hidden_states=inp["encoder_hidden_states"],
        timestep=inp["t1"],
        img_shapes=inp["img_shapes"],
        img_mask=inp["img_mask"],
        encoder_hidden_states_mask=inp["encoder_hidden_states_mask"],
        kv_cache=zfa_cache,
        kv_cache_mode="cached",
        return_dict=False,
    )[0]
    assert zfa_out1.shape == ref_out1.shape
    assert _cosine(zfa_out1, ref_out1) > 0.9998
    assert _rel_l2(zfa_out1, ref_out1) < 0.02


@torch.no_grad()
@pytest.mark.parametrize("mode", ["fp8_torchao_rowwise", "fp8_block128_postquant", "mxfp8_postquant"])
def test_qwen_image_21_quantized_modes(mode: str, tmp_path: Path):
    if mode == "mxfp8_postquant" and not device_supports_mxfp8(torch.device("cuda")):
        pytest.skip("MXFP8 not supported on this GPU architecture")
    from diffusers import QwenImage21Transformer2DModel
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

    torch.manual_seed(202)
    cfg = _build_tiny_qwen_image_21_cfg()
    ref = QwenImage21Transformer2DModel(**cfg).to("cuda", dtype=torch.bfloat16).eval()
    sd = {k: v.detach().cpu() for k, v in ref.state_dict().items()}
    inp = _sample_qwen_image_21_edit_inputs(cfg)

    ref_cache = QwenImage21KVCache(cfg["num_layers"])
    ref_out0 = ref(
        hidden_states=inp["hidden_states"],
        encoder_hidden_states=inp["encoder_hidden_states"],
        timestep=inp["t0"],
        img_shapes=inp["img_shapes"],
        img_mask=inp["img_mask"],
        kv_cache=ref_cache,
        kv_cache_mode="extract",
        return_dict=False,
    )[0]
    ref_out1 = ref(
        hidden_states=inp["hidden_states"],
        encoder_hidden_states=inp["encoder_hidden_states"],
        timestep=inp["t1"],
        img_shapes=inp["img_shapes"],
        img_mask=inp["img_mask"],
        kv_cache=ref_cache,
        kv_cache_mode="cached",
        return_dict=False,
    )[0]

    if mode == "fp8_torchao_rowwise":
        # Exercise real single-file `.safetensors` TorchAO/Unsloth loading from disk!
        q_sd = _make_torchao_rowwise_fp8_state(sd)
        ckpt_file = tmp_path / "qwen_image_21_fp8.safetensors"
        save_file(q_sd, str(ckpt_file))
        zfa = ZfaQwenImage21Transformer2DModel.from_pretrained(
            ckpt_file, config=cfg, quant_config=QuantConfig(precision="fp8"), device="cuda"
        )
        assert zfa.transformer_blocks[0].qkv_proj.mode == "fp8_rowwise"
        assert zfa.transformer_blocks[0].img_mlp.mode == "fp8_rowwise"
        assert zfa.img_in.mode == "bf16"
        assert zfa.proj_out.mode == "bf16"
    elif mode == "fp8_block128_postquant":
        zfa = ZfaQwenImage21Transformer2DModel.from_pretrained(
            sd, config=cfg, quant_config=QuantConfig(precision="fp8", fp8_recipe="block128"), device="cuda"
        )
        assert zfa.transformer_blocks[0].qkv_proj.mode == "fp8_block128"
    else:
        # Exercise sharded safetensors streaming BF16 -> MXFP8 post-quant!
        shard_dir = tmp_path / "bf16_sharded"
        shard_dir.mkdir()
        keys = list(sd.keys())
        mid = len(keys) // 2
        s1 = {k: sd[k] for k in keys[:mid]}
        s2 = {k: sd[k] for k in keys[mid:]}
        save_file(s1, str(shard_dir / "model-00001-of-00002.safetensors"))
        save_file(s2, str(shard_dir / "model-00002-of-00002.safetensors"))
        wmap = {k: "model-00001-of-00002.safetensors" for k in s1} | {
            k: "model-00002-of-00002.safetensors" for k in s2
        }
        (shard_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
        (shard_dir / "config.json").write_text(json.dumps(cfg))

        zfa = ZfaQwenImage21Transformer2DModel.from_pretrained(
            shard_dir, subfolder=None, quant_config=QuantConfig(precision="mxfp8"), device="cuda"
        )
        # Default MXFP8 1:-1 policy keeps boundary blocks (0, -1) and conditioning layers BF16.
        assert zfa.modulation_linear.mode == "bf16"
        assert zfa.transformer_blocks[0].qkv_proj.mode == "bf16"
        assert zfa.transformer_blocks[1].qkv_proj.mode == "mxfp8"
        assert zfa.transformer_blocks[1].img_mlp.mode == "mxfp8"
        assert zfa.transformer_blocks[2].qkv_proj.mode == "mxfp8"
        assert zfa.transformer_blocks[3].qkv_proj.mode == "bf16"

    zfa_cache = QwenImage21KVCache(cfg["num_layers"])
    with _scoped_workspace(32 * 1024 * 1024 if mode == "fp8_torchao_rowwise" else 0):
        zfa_out0 = zfa(
            hidden_states=inp["hidden_states"],
            encoder_hidden_states=inp["encoder_hidden_states"],
            timestep=inp["t0"],
            img_shapes=inp["img_shapes"],
            img_mask=inp["img_mask"],
            kv_cache=zfa_cache,
            kv_cache_mode="extract",
            return_dict=False,
        )[0]
        zfa_out1 = zfa(
            hidden_states=inp["hidden_states"],
            encoder_hidden_states=inp["encoder_hidden_states"],
            timestep=inp["t1"],
            img_shapes=inp["img_shapes"],
            img_mask=inp["img_mask"],
            kv_cache=zfa_cache,
            kv_cache_mode="cached",
            return_dict=False,
        )[0]
    assert _cosine(zfa_out0[:, -16:], ref_out0[:, -16:]) > 0.992
    assert _cosine(zfa_out1, ref_out1) > 0.992


# =============================================================================
# 3. End-to-end diffusers Pipeline loop integration (stock scheduler + VAE)
# =============================================================================


@torch.no_grad()
def test_diffusers_qwen_image_21_pipeline_loop_integration():
    """Run a real 3-step `diffusers.QwenImage21Pipeline` denoising loop + VAE decode with our zigfa DiT."""
    from diffusers import AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline

    class _StubProcessor:
        class _Tok:
            def encode(self, _s):
                return [151]

        tokenizer = _Tok()

        def apply_chat_template(self, _msg, tokenize=True, return_dict=False):
            return [[1, 2, 3]]

    torch.manual_seed(606)
    cfg = _build_tiny_qwen_image_21_cfg()
    from diffusers import QwenImage21Transformer2DModel

    ref_dit = QwenImage21Transformer2DModel(**cfg).to("cuda", dtype=torch.bfloat16).eval()
    sd = {k: v.detach().cpu() for k, v in ref_dit.state_dict().items()}
    zfa_dit = ZfaQwenImage21Transformer2DModel.from_pretrained(
        sd, config=cfg, quant_config=QuantConfig(precision="fp8", fp8_recipe="rowwise"), device="cuda"
    )
    vae = AutoencoderKLQwenImage21(
        base_dim=16,
        z_dim=64,
        dim_mult=[1, 1],
        num_res_blocks=1,
        temperal_downsample=[False],
        latents_mean=[0.0] * 64,
        latents_std=[1.0] * 64,
    ).to("cuda", dtype=torch.bfloat16).eval()
    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=True)

    pipe = QwenImage21Pipeline(
        scheduler=scheduler,
        vae=vae,
        text_encoder=None,
        processor=_StubProcessor(),
        transformer=zfa_dit,
    )
    prompt_embeds = torch.randn(1, 10, 512, device="cuda", dtype=torch.bfloat16)
    with _scoped_workspace(32 * 1024 * 1024):
        out = pipe(
            prompt_embeds=prompt_embeds,
            width=64,
            height=64,
            num_inference_steps=3,
            use_kv_cache=True,
            output_type="latent",
            generator=torch.Generator("cuda").manual_seed(0),
        )
    assert out.images.shape == (1, 16, 64)
    assert torch.isfinite(out.images).all()


@torch.no_grad()
def test_per_layer_compile():
    """Verify per-layer torch.compile on DiT & VLM matches eager."""
    from diffusers import QwenImage21Transformer2DModel
    from transformers import Qwen3VLForConditionalGeneration

    torch.manual_seed(1212)
    dit_cfg = _build_tiny_qwen_image_21_cfg()
    ref_dit = QwenImage21Transformer2DModel(**dit_cfg).to("cuda", dtype=torch.bfloat16).eval()
    dit_sd = {k: v.detach().cpu() for k, v in ref_dit.state_dict().items()}
    prec = "mxfp8" if device_supports_mxfp8(torch.device("cuda")) else "fp8"
    zfa_dit = ZfaQwenImage21Transformer2DModel.from_pretrained(
        dit_sd, config=dit_cfg, quant_config=QuantConfig(precision=prec), device="cuda"
    )
    inp = _sample_qwen_image_21_edit_inputs(dit_cfg)
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

    cache_eager = QwenImage21KVCache(dit_cfg["num_layers"])
    eager0 = zfa_dit(
        inp["hidden_states"], inp["encoder_hidden_states"], inp["t0"], inp["img_shapes"], inp["img_mask"],
        kv_cache=cache_eager, kv_cache_mode="extract", return_dict=False,
    )[0]
    eager1 = zfa_dit(
        inp["hidden_states"], inp["encoder_hidden_states"], inp["t1"], inp["img_shapes"], inp["img_mask"],
        kv_cache=cache_eager, kv_cache_mode="cached", return_dict=False,
    )[0]

    zfa_dit.compile_repeated_blocks()
    cache_comp = QwenImage21KVCache(dit_cfg["num_layers"])
    comp0 = zfa_dit(
        inp["hidden_states"], inp["encoder_hidden_states"], inp["t0"], inp["img_shapes"], inp["img_mask"],
        kv_cache=cache_comp, kv_cache_mode="extract", return_dict=False,
    )[0]
    comp1 = zfa_dit(
        inp["hidden_states"], inp["encoder_hidden_states"], inp["t1"], inp["img_shapes"], inp["img_mask"],
        kv_cache=cache_comp, kv_cache_mode="cached", return_dict=False,
    )[0]
    assert _cosine(comp0[:, -16:], eager0[:, -16:]) > 0.9995
    assert _cosine(comp1, eager1) > 0.9995

    vlm_cfg = _build_tiny_qwen3vl_config()
    ref_vlm = Qwen3VLForConditionalGeneration(vlm_cfg).to("cuda", dtype=torch.bfloat16).eval()
    vlm_sd = {k: v.detach().cpu() for k, v in ref_vlm.state_dict().items()}
    zfa_vlm = ZfaQwen3VLForConditionalGeneration.from_pretrained(
        vlm_sd, config=vlm_cfg, quant_config=QuantConfig(precision=prec), device="cuda"
    )
    vlm_inp = _sample_qwen3vl_multimodal_inputs(vlm_cfg)
    vlm_eager = zfa_vlm(**vlm_inp, output_hidden_states=True).hidden_states[-1]
    zfa_vlm.compile_repeated_blocks()
    vlm_comp = zfa_vlm(**vlm_inp, output_hidden_states=True).hidden_states[-1]
    # Inductor fuses BF16 RoPE mul+add in FP32 (avoiding eager intermediate BF16 rounding),
    # so compiled output tracks eager within ~5e-4 cosine while matching the BF16 reference.
    assert _cosine(vlm_comp, vlm_eager) > 0.999


@torch.no_grad()
def test_real_scale_single_layer_shapes_and_unaligned_vit_fp8():
    """Verify actual production channel widths (ViT 1152/4304, Qwen2.1 4096/12288)."""
    from diffusers import QwenImage21Transformer2DModel
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    # 1. Real-scale 1-layer Qwen3-VL ViT (1152 dim, 16x72 heads, 4304 intermediate) with pre-cast F8_E4M3 weights + bias
    vit_cfg = Qwen3VLConfig(
        image_token_id=151,
        video_token_id=152,
        vision_start_token_id=153,
        vision_end_token_id=154,
        tie_word_embeddings=False,
        text_config={
            "vocab_size": 256,
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 1,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000.0,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_type": "default"},
        },
        vision_config={
            "depth": 1,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_heads": 16,
            "in_channels": 3,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 2304,
            "out_hidden_size": 4096,
            "deepstack_visual_indexes": [0],
            "hidden_act": "gelu_pytorch_tanh",
        },
    )
    torch.manual_seed(808)
    ref_vlm = Qwen3VLForConditionalGeneration(vit_cfg).to("cuda", dtype=torch.bfloat16).eval()
    sd_vlm = {k: v.detach().cpu() for k, v in ref_vlm.state_dict().items()}
    # Simulate Unsloth pre-cast FP8 text_encoder including F8_E4M3 ViT MLP weight (4304) and bias
    precast_sd = {}
    for k, v in sd_vlm.items():
        if ("visual.blocks.0.mlp." in k or "language_model.layers.0." in k) and ("weight" in k or "bias" in k):
            if "norm" not in k:
                precast_sd[k] = v.to(torch.float8_e4m3fn)
                continue
        precast_sd[k] = v

    zfa_vlm = ZfaQwen3VLForConditionalGeneration.from_pretrained(
        precast_sd, config=vit_cfg, quant_config=QuantConfig(precision="fp8"), device="cuda"
    )
    # K=4304 linear_fc2 safely falls back to BF16 while aligned LLM layers run FP8!
    assert zfa_vlm.model.visual.blocks[0].mlp_fc2.mode == "bf16"
    assert zfa_vlm.model.language_model.layers[0].qkv_proj.mode == "fp8_rowwise"

    grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long, device="cuda")
    pix = torch.randn(16, 3 * 2 * 16 * 16, device="cuda", dtype=torch.bfloat16) * 0.2
    vis_ref = ref_vlm.model.visual(pix, grid_thw=grid_thw, return_dict=True)
    vis_zfa = zfa_vlm.model.visual(pix, grid_thw=grid_thw)
    assert _cosine(vis_zfa.pooler_output, vis_ref.pooler_output) > 0.995
    del ref_vlm, zfa_vlm, sd_vlm, precast_sd
    torch.cuda.empty_cache()

    # 2. Real-scale 1-layer Qwen-Image-2.1 (dim=4096, 32x128, mlp=12288) in MXFP8
    if device_supports_mxfp8(torch.device("cuda")):
        q_cfg = dict(
            patch_size=1,
            in_channels=64,
            out_channels=64,
            num_layers=1,
            attention_head_dim=128,
            num_attention_heads=32,
            context_in_dim=4096,
            mlp_ratio=3,
            axes_dims_rope=(16, 56, 56),
            eps=1e-6,
            causal_condition=True,
        )
        ref_q = QwenImage21Transformer2DModel(**q_cfg).to("cuda", dtype=torch.bfloat16).eval()
        sd_q = {k: v.detach().cpu() for k, v in ref_q.state_dict().items()}
        zfa_q = ZfaQwenImage21Transformer2DModel.from_pretrained(
            sd_q,
            config=q_cfg,
            quant_config=QuantConfig(precision="mxfp8", skip_first_last_layers=False),
            device="cuda",
        )
        assert zfa_q.transformer_blocks[0].qkv_proj.mode == "mxfp8"
        h_in = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16) * 0.3
        e_in = torch.randn(1, 8, 4096, device="cuda", dtype=torch.bfloat16) * 0.3
        imask = torch.tensor([[False] * 8 + [True] * 4], dtype=torch.bool, device="cuda")
        t = torch.tensor([0.5], dtype=torch.bfloat16, device="cuda")
        r_out = ref_q(h_in, e_in, t, [[(1, 4, 4)]], imask, return_dict=False)[0]
        z_out = zfa_q(h_in, e_in, t, [[(1, 4, 4)]], imask, return_dict=False)[0]
        assert _cosine(z_out[:, -16:], r_out[:, -16:]) > 0.995
        del ref_q, zfa_q, sd_q
        torch.cuda.empty_cache()


def test_qwen3_vl_processor_requires_torchvision_backends():
    """Verify Qwen3VLProcessor image & video sub-processors instantiate cleanly (catches missing torchvision)."""
    from transformers import Qwen3VLProcessor, Qwen3VLVideoProcessor

    video_proc = Qwen3VLVideoProcessor()
    assert video_proc is not None
    assert hasattr(Qwen3VLProcessor, "from_pretrained")


@torch.no_grad()
def test_diffusers_qwen_image_21_pipeline_cpu_offload():
    """Verify QwenImage21Pipeline + enable_model_cpu_offload with zigfa VLM + FP8 DiT + VAE."""
    from diffusers import (
        AutoencoderKLQwenImage21,
        FlowMatchEulerDiscreteScheduler,
        QwenImage21Pipeline,
        QwenImage21Transformer2DModel,
    )
    from transformers import Qwen3VLForConditionalGeneration

    class _StubProcessor:
        class _Tok:
            def encode(self, _s):
                return [151]

        tokenizer = _Tok()

        def apply_chat_template(self, _msg, tokenize=True, return_dict=False):
            return [[1, 2, 3]]

    torch.manual_seed(909)
    dit_cfg = _build_tiny_qwen_image_21_cfg()
    ref_dit = QwenImage21Transformer2DModel(**dit_cfg).to("cuda", dtype=torch.bfloat16).eval()
    dit_sd = {k: v.detach().cpu() for k, v in ref_dit.state_dict().items()}
    zfa_dit = ZfaQwenImage21Transformer2DModel.from_pretrained(
        dit_sd, config=dit_cfg, quant_config=QuantConfig(precision="fp8", fp8_recipe="rowwise"), device="cuda", target_device="cpu"
    )
    vlm_cfg = _build_tiny_qwen3vl_config()
    ref_vlm = Qwen3VLForConditionalGeneration(vlm_cfg).to("cuda", dtype=torch.bfloat16).eval()
    vlm_sd = {k: v.detach().cpu() for k, v in ref_vlm.state_dict().items()}
    zfa_vlm = ZfaQwen3VLForConditionalGeneration.from_pretrained(
        vlm_sd, config=vlm_cfg, quant_config=QuantConfig(precision="fp8", fp8_recipe="rowwise"), device="cuda", target_device="cpu"
    )
    assert zfa_dit.get_memory_footprint() > 0
    assert zfa_vlm.get_memory_footprint() > 0

    vae = AutoencoderKLQwenImage21(
        base_dim=16,
        z_dim=64,
        dim_mult=[1, 1],
        num_res_blocks=1,
        temperal_downsample=[False],
        latents_mean=[0.0] * 64,
        latents_std=[1.0] * 64,
    ).to(dtype=torch.bfloat16).eval()
    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=True)

    pipe = QwenImage21Pipeline(
        scheduler=scheduler,
        vae=vae,
        text_encoder=zfa_vlm,
        processor=_StubProcessor(),
        transformer=zfa_dit,
    )
    pipe.enable_model_cpu_offload(device=torch.device("cuda"))

    # Trigger text_encoder hook then transformer hook via the pipeline loop
    with _scoped_workspace(32 * 1024 * 1024):
        ids = torch.randint(0, 100, (1, 6), device="cuda")
        vlm_out = pipe.text_encoder(input_ids=ids, output_hidden_states=True)
        assert torch.isfinite(vlm_out.last_hidden_state).all()

        prompt_embeds = torch.randn(1, 10, 512, device="cuda", dtype=torch.bfloat16)
        out = pipe(
            prompt_embeds=prompt_embeds,
            width=64,
            height=64,
            num_inference_steps=2,
            use_kv_cache=True,
            output_type="latent",
            generator=torch.Generator("cuda").manual_seed(0),
        )
    assert out.images.shape == (1, 16, 64)
    assert torch.isfinite(out.images).all()


def test_configure_workspace_policy(monkeypatch):
    """Verify default workspace sizing for bf16/mxfp8/fp8(rowwise+block128) and explicit overrides."""
    from zfa_diffusion.pipelines import (
        _DEFAULT_FP8_WORKSPACE_BYTES,
        _DEFAULT_WORKSPACE_BYTES,
        _configure_workspace,
    )

    state = {"bytes": 0, "calls": []}

    def fake_ws_bytes(*, device=None):
        return state["bytes"]

    def fake_alloc(nbytes, *, device=None):
        state["calls"].append(nbytes)
        state["bytes"] = nbytes

    monkeypatch.setattr(zigfa, "workspace_bytes", fake_ws_bytes)
    monkeypatch.setattr(zigfa, "allocate_workspace", fake_alloc)
    dev = torch.device("cuda")

    _configure_workspace("bf16", "rowwise", None, dev)
    assert state["bytes"] == _DEFAULT_WORKSPACE_BYTES

    # Larger existing workspace is preserved for bf16/mxfp8.
    state["bytes"] = _DEFAULT_FP8_WORKSPACE_BYTES
    state["calls"].clear()
    _configure_workspace("mxfp8", "rowwise", None, dev)
    assert state["calls"] == []

    # Smaller existing workspace is grown to 64 MiB for mxfp8 and 512 MiB for both fp8 recipes.
    state["bytes"] = 0
    _configure_workspace("mxfp8", "rowwise", None, dev)
    assert state["bytes"] == _DEFAULT_WORKSPACE_BYTES

    _configure_workspace("fp8", "block128", None, dev)
    assert state["bytes"] == _DEFAULT_FP8_WORKSPACE_BYTES

    state["bytes"] = 0
    _configure_workspace("fp8", "rowwise", None, dev)
    assert state["bytes"] == _DEFAULT_FP8_WORKSPACE_BYTES

    # Explicit overrides (including 0) always apply directly.
    state["calls"].clear()
    _configure_workspace("fp8", "rowwise", 0, dev)
    assert state["calls"] == [0]
    assert state["bytes"] == 0

    _configure_workspace("bf16", "rowwise", 128 * 1024 * 1024, dev)
    assert state["bytes"] == 128 * 1024 * 1024


def test_mxfp8_arch_validation_rejects_sm90(monkeypatch):
    """Verify MXFP8 fails fast with a clear RuntimeError on SM90 before quantizing weights."""
    from zfa_diffusion.pipelines import load_qwen_image_21_pipeline
    from zfa_diffusion.quant import CheckpointReader, Scheme, ZfaLinear, load_linear, quantize_weight

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (9, 0))
    dev = torch.device("cuda")

    with pytest.raises(RuntimeError, match="SM90"):
        load_qwen_image_21_pipeline(precision="mxfp8", device=dev)

    w = torch.randn((512, 512), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="SM90"):
        quantize_weight(w, Scheme.MXFP8, dev)

    lin = ZfaLinear(512, 512)
    reader = CheckpointReader(state_dict={"proj.weight": w})
    with pytest.raises(RuntimeError, match="SM90"):
        load_linear(lin, reader, "proj", QuantConfig(precision="mxfp8"), quant_device=dev)


def test_load_linear_block128_unaligned_bf16_fallback():
    """Verify pre-quantized FP8_BLOCK128 falls back cleanly to BF16 when N, K, or part rows are not 128-aligned."""
    from zfa_diffusion.quant import CheckpointReader, Scheme, ZfaLinear, load_linear

    torch.manual_seed(0)
    dev = torch.device("cpu")
    qcfg = QuantConfig(precision="fp8", fp8_recipe="block128")

    def _ref_deq(w_fp8: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        n, k = w_fp8.shape
        sf = s.repeat_interleave(128, dim=0)[:n].repeat_interleave(128, dim=1)[:, :k]
        return (w_fp8.float() * sf.float()).to(torch.bfloat16)

    # 1. Unaligned K (N=256, K=300), unaligned N (N=300, K=256), and small K<=128 (N=256, K=64).
    for n, k in ((256, 300), (300, 256), (256, 64)):
        w = torch.randn((n, k), dtype=torch.float32).to(torch.float8_e4m3fn)
        s = torch.rand(((n + 127) // 128, (k + 127) // 128), dtype=torch.float32) + 0.1
        lin = ZfaLinear(k, n)
        reader = CheckpointReader(state_dict={"p.weight": w, "p.weight_scale_inv": s})
        load_linear(lin, reader, "p", qcfg, quant_device=dev)
        assert lin.mode == Scheme.BF16
        assert lin.weight_scale is None
        assert torch.equal(lin.weight, _ref_deq(w, s))

    # 2. Row-concatenated parts whose sum is 128-aligned (64 + 64 = 128) but individual parts are not.
    w1 = torch.randn((64, 256), dtype=torch.float32).to(torch.float8_e4m3fn)
    s1 = torch.rand((1, 2), dtype=torch.float32) + 0.1
    w2 = torch.randn((64, 256), dtype=torch.float32).to(torch.float8_e4m3fn)
    s2 = torch.rand((1, 2), dtype=torch.float32) + 0.5
    lin_cat = ZfaLinear(256, 128)
    reader_cat = CheckpointReader(
        state_dict={"a.weight": w1, "a.weight_scale_inv": s1, "b.weight": w2, "b.weight_scale_inv": s2}
    )
    load_linear(lin_cat, reader_cat, ("a", "b"), qcfg, quant_device=dev)
    assert lin_cat.mode == Scheme.BF16
    assert torch.equal(lin_cat.weight, torch.cat([_ref_deq(w1, s1), _ref_deq(w2, s2)], dim=0))

    # 3. Aligned (N=256, K=256) stays FP8_BLOCK128 with padded 4-col scale layout.
    wa = torch.randn((256, 256), dtype=torch.float32).to(torch.float8_e4m3fn)
    sa = torch.rand((2, 2), dtype=torch.float32) + 0.1
    lin_ok = ZfaLinear(256, 256)
    reader_ok = CheckpointReader(state_dict={"ok.weight": wa, "ok.weight_scale_inv": sa})
    load_linear(lin_ok, reader_ok, "ok", qcfg, quant_device=dev)
    assert lin_ok.mode == Scheme.FP8_BLOCK128
    assert lin_ok.weight_scale.shape == (2, 4)


