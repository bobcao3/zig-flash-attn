"""Diffusers pipeline builders wiring zigfa DiT + VLM/ViT into stock diffusers loops and VAEs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import zigfa

from .qwen3_vl import ZfaQwen3VLForConditionalGeneration
from .qwen_image_21 import ZfaQwenImage21Transformer2DModel
from .quant import Fp8Recipe, Precision, QuantConfig, load_json, require_mxfp8_support

QWEN_IMAGE_21_DEFAULTS: dict[str, str] = {
    "base_repo": "Qwen/Qwen-Image-2.1",
    "turbo_repo": "Qwen/Qwen-Image-2.1-Turbo",
    "fp8_dit_repo": "unsloth/Qwen-Image-2.1-FP8",
    "fp8_dit_file": "Qwen-Image-2.1-FP8.safetensors",
    "fp8_turbo_dit_repo": "unsloth/Qwen-Image-2.1-Turbo-FP8",
    "fp8_turbo_dit_file": "Qwen-Image-2.1-Turbo-FP8.safetensors",
    "fp8_vlm_repo": "Qwen/Qwen3-VL-8B-Instruct-FP8",
}


def _read_model_index(repo_or_dir: str | Path, *, revision: str | None = None) -> dict[str, Any]:
    return load_json(repo_or_dir, "model_index.json", revision=revision)


def _resolve_sources(
    repo: str | Path,
    precision: Precision,
    turbo: bool,
    base_repo: str | Path | None,
    dit_override: str | Path | None,
    dit_file: str | None,
    te_override: str | Path | None,
    te_file: str | None,
) -> tuple[tuple[str | Path, str | None, str | None], tuple[str | Path, str | None, str | None]]:
    def pick(override, fname, default_repo, default_file, default_sub):
        if override is None:
            return default_repo, default_file, None if default_file is not None else default_sub
        is_file = fname is not None or Path(str(override)).is_file()
        return override, fname, None if is_file else default_sub

    fp8 = precision == "fp8"
    dit = pick(
        dit_override,
        dit_file,
        QWEN_IMAGE_21_DEFAULTS["fp8_turbo_dit_repo" if turbo else "fp8_dit_repo"] if fp8 else repo,
        QWEN_IMAGE_21_DEFAULTS["fp8_turbo_dit_file" if turbo else "fp8_dit_file"] if fp8 else None,
        "transformer",
    )
    te_default = QWEN_IMAGE_21_DEFAULTS["fp8_vlm_repo"] if fp8 else (QWEN_IMAGE_21_DEFAULTS["base_repo"] if turbo and base_repo is None else repo)
    te = pick(te_override, te_file, te_default, None, None if (fp8 and te_override is None) else "text_encoder")
    return dit, te


_DEFAULT_FP8_WORKSPACE_BYTES = 512 * 1024 * 1024
_DEFAULT_WORKSPACE_BYTES = 64 * 1024 * 1024


def _configure_workspace(precision: Precision, fp8_recipe: Fp8Recipe, workspace_bytes: int | None, dev: torch.device) -> None:
    if workspace_bytes is not None:
        zigfa.allocate_workspace(workspace_bytes, device=dev)
        return
    target = _DEFAULT_FP8_WORKSPACE_BYTES if precision == "fp8" else _DEFAULT_WORKSPACE_BYTES
    if zigfa.workspace_bytes(device=dev) < target:
        zigfa.allocate_workspace(target, device=dev)


def load_qwen_image_21_pipeline(
    *,
    precision: Precision = "bf16",
    turbo: bool = False,
    base_repo: str | Path | None = None,
    transformer_source: str | Path | None = None,
    transformer_filename: str | None = None,
    text_encoder_source: str | Path | None = None,
    text_encoder_filename: str | None = None,
    fp8_recipe: Fp8Recipe = "rowwise",
    fast_accum: bool = False,
    quantize_vit: bool = False,
    skip_first_last_layers: bool | None = None,
    compile_model: bool = True,
    compile_kwargs: dict[str, Any] | None = None,
    workspace_bytes: int | None = None,
    device: str | torch.device = "cuda",
    cpu_offload: bool = False,
    revision: str | None = None,
):
    """Build a stock diffusers `QwenImage21Pipeline` with zigfa DiT and Qwen3-VL encoder/ViT."""
    qdev = torch.device(device)
    if precision == "mxfp8":
        require_mxfp8_support(qdev)

    from diffusers import AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
    from transformers import Qwen3VLProcessor

    repo = base_repo or QWEN_IMAGE_21_DEFAULTS["turbo_repo" if turbo else "base_repo"]
    dst = torch.device("cpu") if cpu_offload else qdev
    _configure_workspace(precision, fp8_recipe, workspace_bytes, qdev)
    qcfg = QuantConfig(
        precision=precision,
        fp8_recipe=fp8_recipe,
        fast_accum=fast_accum,
        quantize_vit=quantize_vit,
        skip_first_last_layers=skip_first_last_layers,
    )

    sample_sigmas = _read_model_index(repo, revision=revision).get("sample_sigmas")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(repo, subfolder="scheduler", revision=revision)
    processor = Qwen3VLProcessor.from_pretrained(repo, subfolder="processor", revision=revision)
    vae = AutoencoderKLQwenImage21.from_pretrained(repo, subfolder="vae", torch_dtype=torch.bfloat16, revision=revision)
    if not cpu_offload:
        vae = vae.to(qdev)

    (dit_src, dit_file, dit_sub), (te_src, te_file, te_sub) = _resolve_sources(
        repo, precision, turbo, base_repo, transformer_source, transformer_filename, text_encoder_source, text_encoder_filename
    )
    transformer = ZfaQwenImage21Transformer2DModel.from_pretrained(
        dit_src,
        config_source=repo,
        subfolder=dit_sub,
        filename=dit_file,
        quant_config=qcfg,
        device=qdev,
        target_device=dst,
        revision=revision if dit_src == repo else None,
    )
    te_cfg_src = repo if (te_file is not None or Path(str(te_src)).is_file()) else None
    text_encoder = ZfaQwen3VLForConditionalGeneration.from_pretrained(
        te_src,
        config_source=te_cfg_src,
        config_subfolder="text_encoder" if te_cfg_src is not None else None,
        subfolder=te_sub,
        filename=te_file,
        quant_config=qcfg,
        device=qdev,
        target_device=dst,
        revision=revision if te_src == repo else None,
    )

    if compile_model:
        ckw = dict(compile_kwargs or {})
        transformer.compile_repeated_blocks(**ckw)
        text_encoder.compile_repeated_blocks(**ckw)

    pipe = QwenImage21Pipeline(
        scheduler=scheduler,
        vae=vae,
        text_encoder=text_encoder,
        processor=processor,
        transformer=transformer,
        sample_sigmas=sample_sigmas,
    )
    if cpu_offload:
        pipe.enable_model_cpu_offload(device=qdev)
    return pipe
