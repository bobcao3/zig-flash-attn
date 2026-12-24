"""Pure-Zig CUDA kernels (FlashAttention, GEMM, RMSNorm, FP8/MXFP8 quantization, elementwise) for PyTorch."""

from . import _ops  # noqa: F401
from .attn import (
    InterSequenceMetadata,
    flash_attn_func,
    flash_attn_inter_sequence_func,
    flash_attn_inter_sequence_kvpacked_func,
    flash_attn_kvpacked_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
    flash_attn_varlen_kvpacked_func,
    prepare_inter_sequence_metadata,
)
from .elementwise import axpby, randn
from .gemm import (
    gemm_bf16,
    gemm_bf16_gated,
    gemm_fp8,
    gemm_fp8_gated,
    gemm_fp8_glu_quantize,
    gemm_mxfp8,
    gemm_mxfp8_glu_quantize,
    gemm_mxfp8_qk_rms_norm_rope,
    gemm_mxfp8_tn,
)
from .norm import (
    qk_rms_norm_rope,
    rms_norm,
    rms_norm_quantize_fp8,
    rms_norm_residual,
    rms_norm_residual_quantize_fp8,
)
from .quant import (
    glu_bwd,
    glu_quantize_fp8,
    glu_quantize_mxfp8,
    glu_quantize_mxfp8_bwd,
    quantize_fp8,
    quantize_mxfp8,
    quantize_mxfp8_col,
    quantize_mxfp8_dual,
)

__all__ = [
    "InterSequenceMetadata",
    "axpby",
    "flash_attn_func",
    "flash_attn_inter_sequence_func",
    "flash_attn_inter_sequence_kvpacked_func",
    "flash_attn_kvpacked_func",
    "flash_attn_qkvpacked_func",
    "flash_attn_varlen_func",
    "flash_attn_varlen_kvpacked_func",
    "gemm_bf16",
    "gemm_bf16_gated",
    "gemm_fp8",
    "gemm_fp8_gated",
    "gemm_fp8_glu_quantize",
    "gemm_mxfp8",
    "gemm_mxfp8_glu_quantize",
    "gemm_mxfp8_qk_rms_norm_rope",
    "gemm_mxfp8_tn",
    "glu_bwd",
    "glu_quantize_fp8",
    "glu_quantize_mxfp8",
    "glu_quantize_mxfp8_bwd",
    "prepare_inter_sequence_metadata",
    "qk_rms_norm_rope",
    "quantize_fp8",
    "quantize_mxfp8",
    "quantize_mxfp8_col",
    "quantize_mxfp8_dual",
    "randn",
    "rms_norm",
    "rms_norm_quantize_fp8",
    "rms_norm_residual",
    "rms_norm_residual_quantize_fp8",
]
