# Diffusion examples (`zigfa` DiT + ViT + VLM encoder, `diffusers` loop + VAE)

`zfa-diffusion` is a standalone `uv` Python package consuming the root `zigfa` package. It reimplements the diffusion transformer (DiT), vision encoder (ViT), and vision-language text encoder (VLM) for **Qwen-Image-2.1** and **Qwen-Image-2.1-Turbo** on `zigfa` CUDA kernels, while delegating the denoising loop, schedulers, tokenization/preprocessing, and BF16 VAE to stock Hugging Face `diffusers`.

## Architecture coverage

| Component | Model | `zigfa` kernels used |
| --- | --- | --- |
| **Qwen-Image-2.1 DiT** ([qwen_image_21.py](src/zfa_diffusion/qwen_image_21.py)) | 32-layer Causal-MMDiT (`dim=4096`, `32x128` heads, `mlp=12288`) | `flash_attn_inter_sequence_func` (single-pass block-causal prefill), `flash_attn_func` / `flash_attn_varlen_func` (KV-cached decode), `rms_norm` (zero-centered `a=1.0` & QK-RMSNorm), `gemm_bf16` / `gemm_bf16_gated`, `gemm_fp8` / `gemm_fp8_glu_quantize`, `gemm_mxfp8` / `gemm_mxfp8_glu_quantize` |
| **Qwen3-VL ViT** ([qwen3_vl.py](src/zfa_diffusion/qwen3_vl.py)) | 27-layer ViT (`dim=1152`, `16x72` heads, DeepStack mergers at layers 8, 16, 24) | `flash_attn_varlen_func` (native `head_dim=72`), `gemm_bf16` (fused `gelu_tanh`, `gelu`, and residual adds; optional FP8/MXFP8) |
| **Qwen3-VL LLM** ([qwen3_vl.py](src/zfa_diffusion/qwen3_vl.py)) | 36-layer Qwen3-VL-8B | `flash_attn_func` / `flash_attn_varlen_func` (causal GQA 4:1), `rms_norm`, `rms_norm_quantize_fp8`, fused QKV + fused SwiGLU GEMMs (`bf16`, `fp8`, `mxfp8`) |

## Precision modes and checkpoints

| Model | Precision | DiT source | VLM + ViT source | Format |
| --- | --- | --- | --- | --- |
| **Qwen-Image-2.1** | `bf16` | `Qwen/Qwen-Image-2.1` | `Qwen/Qwen-Image-2.1` | Official BF16 |
| **Qwen-Image-2.1** | `fp8` | `unsloth/Qwen-Image-2.1-FP8` (`Qwen-Image-2.1-FP8.safetensors`) | `Qwen/Qwen3-VL-8B-Instruct-FP8` | Rowwise FP8 DiT + official Qwen block-128 FP8 VLM (all FP8; ViT kept BF16) |
| **Qwen-Image-2.1** | `mxfp8` | `Qwen/Qwen-Image-2.1` | `Qwen/Qwen-Image-2.1` | Shard-streaming BF16 -> MXFP8 post-quantization via `zigfa.quantize_mxfp8` (layers `1:-1`, first/last layers kept BF16) |
| **Qwen-Image-2.1-Turbo** | `fp8` / `mxfp8` / `bf16` | `unsloth/Qwen-Image-2.1-Turbo-FP8` / `Qwen/Qwen-Image-2.1-Turbo` | `Qwen/Qwen3-VL-8B-Instruct-FP8` / `Qwen/Qwen-Image-2.1-Turbo` | 8-step distilled schedule (`sample_sigmas` from `model_index.json`) |

The checkpoint loader in [quant.py](src/zfa_diffusion/quant.py) auto-detects TorchAO/Unsloth rowwise FP8 (`_weight_qdata` + `_weight_scale`), official Qwen block-128 FP8 (`weight` + `weight_scale_inv`), pre-cast unit-scale FP8, and dense BF16/FP32 weights.

## Setup

From `examples/diffusion/`, create the package's own `uv` environment (targeting latest PyTorch `>=2.16` and building/installing the parent `zigfa` package as a self-contained wheel):

```sh
cd examples/diffusion

# Full multi-architecture zigfa wheel build + uv venv
uv sync

# Or restrict zigfa cubins to your local GPU architecture for faster builds (e.g. Ada sm_89).
# Keep ZIGFA_SM exported (or pass `uv run --no-sync`) because root `pyproject.toml`
# keys the cached zigfa wheel on `ZIGFA_SM` / `ZIGFA_TARGET` / `ZIGFA_CPU`:
export ZIGFA_SM=sm_89
uv sync
```

## Usage

```sh
# Official BF16 (2048x2048, 40 steps, per-layer torch.compile + eager BF16 VAE)
uv run zfa-qwen-image-21 --precision bf16 --prompt "A glass lighthouse on basalt cliffs at dusk"

# Pre-quantized FP8 (rowwise FP8 DiT + official block-128 FP8 Qwen3-VL-8B)
uv run zfa-qwen-image-21 --precision fp8 --prompt "A glass lighthouse on basalt cliffs at dusk"

# BF16 -> MXFP8 post-quantization (layers 1:-1; requires SM89 Ada, SM100, or SM120 Blackwell)
uv run zfa-qwen-image-21 --precision mxfp8 --prompt "A glass lighthouse on basalt cliffs at dusk"

# Qwen-Image-2.1-Turbo (8 steps)
uv run zfa-qwen-image-21 --turbo --precision mxfp8 --prompt "A glass lighthouse on basalt cliffs at dusk"
uv run zfa-qwen-image-21 --turbo --precision fp8 --prompt "A glass lighthouse on basalt cliffs at dusk"

# Image editing (use a distinct seed when editing a generated image; omit width/height to derive from input aspect ratio)
uv run zfa-qwen-image-21 --precision fp8 --image input.png --seed 43 --prompt "Replace the sky with northern lights"
```

## Verification

Run GPU equivalence tests against stock `diffusers` (`QwenImage21Transformer2DModel`) and `transformers` (`Qwen3VLForConditionalGeneration`):

```sh
uv run pytest -v
```
