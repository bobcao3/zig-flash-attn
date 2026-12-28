"""CLI entrypoint for Qwen-Image-2.1 and Qwen-Image-2.1-Turbo inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from .pipelines import load_qwen_image_21_pipeline


def main_qwen_image_21(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="zfa-qwen-image-21",
        description="Qwen-Image-2.1 inference with zigfa kernels + diffusers loop/VAE",
    )
    p.add_argument("--prompt", type=str, required=True, help="Text prompt")
    p.add_argument("--image", type=str, nargs="*", default=None, help="Optional condition image path(s) for editing")
    p.add_argument("--output", type=str, default="qwen_image_21.png", help="Output PNG path")
    p.add_argument("--precision", choices=["bf16", "fp8", "mxfp8"], default="bf16", help="Model precision mode")
    p.add_argument("--turbo", action="store_true", help="Use Qwen-Image-2.1-Turbo (8-step schedule)")
    p.add_argument("--base-repo", type=str, default=None, help="Override HF repo or local dir for VAE/scheduler/configs")
    p.add_argument("--transformer-source", type=str, default=None, help="Override DiT HF repo, dir, or .safetensors path")
    p.add_argument("--transformer-filename", type=str, default=None, help="Filename inside HF repo for single-file DiT")
    p.add_argument("--text-encoder-source", type=str, default=None, help="Override Qwen3-VL HF repo, dir, or .safetensors path")
    p.add_argument("--text-encoder-filename", type=str, default=None, help="Filename inside HF repo for single-file VLM")
    p.add_argument("--fp8-recipe", choices=["rowwise", "block128"], default="rowwise", help="Online FP8 recipe if quantizing BF16")
    p.add_argument("--fast-accum", action="store_true", help="Enable FP8/MXFP8 fast accumulation")
    p.add_argument("--width", type=int, default=None, help="Output width (default: 2048 for T2I, auto from input image for edit)")
    p.add_argument("--height", type=int, default=None, help="Output height (default: 2048 for T2I, auto from input image for edit)")
    p.add_argument("--output-resolution", type=int, default=1024, help="Target area side length for edit aspect-ratio sizing")
    p.add_argument("--steps", type=int, default=40, help="Denoising steps (ignored if checkpoint sets sample_sigmas)")
    p.add_argument("--true-cfg-scale", type=float, default=1.0, help="Classifier-free guidance scale (>1.0 with --negative-prompt)")
    p.add_argument("--negative-prompt", type=str, default=None, help="Optional negative prompt for true CFG")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--no-kv-cache", action="store_true", help="Disable prefix KV caching")
    p.add_argument("--no-compile", action="store_true", help="Disable per-layer torch.compile on DiT and VLM")
    p.add_argument("--cpu-offload", action="store_true", help="Enable diffusers model CPU offload")
    args = p.parse_args(argv)

    pipe = load_qwen_image_21_pipeline(
        precision=args.precision,
        turbo=args.turbo,
        base_repo=args.base_repo,
        transformer_source=args.transformer_source,
        transformer_filename=args.transformer_filename,
        text_encoder_source=args.text_encoder_source,
        text_encoder_filename=args.text_encoder_filename,
        fp8_recipe=args.fp8_recipe,
        fast_accum=args.fast_accum,
        compile_model=not args.no_compile,
        cpu_offload=args.cpu_offload,
    )

    cond_images = [Image.open(path) for path in args.image] if args.image else None
    width = args.width if args.width is not None else (None if cond_images else 2048)
    height = args.height if args.height is not None else (None if cond_images else 2048)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)

    result = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        true_cfg_scale=args.true_cfg_scale,
        image=cond_images,
        width=width,
        height=height,
        output_resolution=args.output_resolution,
        num_inference_steps=args.steps,
        generator=gen,
        use_kv_cache=not args.no_kv_cache,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(out_path)
    print(f"Saved {out_path} ({result.images[0].size}, mode={result.images[0].mode}, precision={args.precision})")
