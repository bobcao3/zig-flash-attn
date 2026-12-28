"""zigfa-backed DiT, ViT, and VLM encoder modules for Qwen-Image-2.1 and Qwen-Image-2.1-Turbo."""

from .pipelines import QWEN_IMAGE_21_DEFAULTS, load_qwen_image_21_pipeline
from .qwen3_vl import (
    ZfaQwen3VLForConditionalGeneration,
    ZfaQwen3VLModel,
    ZfaQwen3VLTextModel,
    ZfaQwen3VLVisionModel,
)
from .qwen_image_21 import ZfaQwenImage21KVCache, ZfaQwenImage21Transformer2DModel
from .quant import (
    AttnConfig,
    CheckpointReader,
    Fp8Recipe,
    Precision,
    QuantConfig,
    Scheme,
    ZfaLinear,
    ZfaRMSNorm,
    ZfaSwiGLU,
)

__all__ = [
    "AttnConfig",
    "CheckpointReader",
    "Fp8Recipe",
    "Precision",
    "QWEN_IMAGE_21_DEFAULTS",
    "QuantConfig",
    "Scheme",
    "ZfaLinear",
    "ZfaQwen3VLForConditionalGeneration",
    "ZfaQwen3VLModel",
    "ZfaQwen3VLTextModel",
    "ZfaQwen3VLVisionModel",
    "ZfaQwenImage21KVCache",
    "ZfaQwenImage21Transformer2DModel",
    "ZfaRMSNorm",
    "ZfaSwiGLU",
    "load_qwen_image_21_pipeline",
]
