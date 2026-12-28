# Non-attention operator naming and interface conventions

This reference defines the canonical vocabulary, grammar, and interface boundaries for all non-attention operators across the C ABI (`__tvm_ffi_<op>`, `zfa_<op>`) and Python (`zigfa`).

For the host runtime and PyTorch ABI layer underneath these interfaces, see [the host runtime architecture](host-architecture.md) and [the PyTorch bindings reference](pytorch-bindings.md).

## Naming grammar

Every non-attention operator name is strictly verb-first and suffix-composed. Do not use operation prefixes such as `fused_` or `add_`.

```text
<verb>[_<format>][_<fusion>...][_<layout|axis>][_<dir>][_fast_accum]
```

- Put `<verb>` first so every symbol starts with the primary operation.
- Put `<format>` immediately after the verb or fusion stage whose numeric format it defines (`gemm_fp8`, `quantize_mxfp8`, `rms_norm_quantize_fp8`).
- Append `<fusion>` tokens in dataflow order (`rms_norm_quantize_fp8`, `gemm_mxfp8_glu_quantize`).
- Append `<layout|axis>` only for non-default layouts or quantization axes (`gemm_mxfp8_tn`, `quantize_mxfp8_col`).
- Append `<dir>` (`_bwd`) for backward passes (`glu_bwd`, `glu_quantize_mxfp8_bwd`); omit for forward passes.
- Append `_fast_accum` at the very end for high-throughput reduced-intermediate accumulation (`gemm_fp8_fast_accum`, `gemm_mxfp8_fast_accum`, `gemm_mxfp8_glu_quantize_fast_accum`); omit for default full-precision accumulation.

## Canonical vocabulary

### Verbs

| Verb | Meaning | Replaces |
| --- | --- | --- |
| `axpby` | Linear combination `alpha * x + beta * y` | `axpby` |
| `randn` | Deterministic keyed Gaussian tensor generation (`Philox4x32-10` + Box-Muller) | `randn` |
| `select_experts` | Score FP32 logits and select experts and weights per token | — |
| `sort_routing` | Build stable expert-major maps from selected pairs | — |
| `dispatch_tokens` | Expand token slots into padded expert order | `permute` |
| `grouped_gemm` | Multiply contiguous segments by expert weights | `gemm_grouped` |
| `combine_tokens` | Sum weighted slots in token order | `unpermute` |
| `rms_norm_varlen` | Normalize packed rows with per-sequence gains | `varlen_rms_norm` |
| `gemm` | Matrix multiplication (`A @ B^T` by default) | `mm`, `bf16_gemm`, `fp8_mm` |
| `rms_norm` | Root mean square normalization | `rmsnorm` |
| `quantize` | Convert floating-point values to quantized codes and scales | `pack`, `quant` |
| `glu` | Gated linear unit activation (`swiglu`, `geglu_tanh`) | `glu`, `mxfp8_glu_backward` |
| `qk_rms_norm_rope` | Per-head Q/K RMSNorm, interleaved RoPE, and V passthrough on `[Q \| K \| V]` | `qkv_prep` |

### Formats

| Format | Data dtype | Scale specification |
| --- | --- | --- |
| `bf16` | `bfloat16` | None |
| `f32` | `float32` | None (used in parameter/scale dtypes; omitted from op names when inferred from tensor dtype) |
| `fp8` | `float8_e4m3fn` | `tensorwise`, `rowwise`, `block128` (`1x128`), or `tile128` (`128x128`) in `f32` or `e8m0` |
| `mxfp8` | `float8_e4m3fn` | OCP microscaling `1x32` blocks with `e8m0` scales in `swizzled_128x4` layout |
| `e8m0` | `float8_e8m0fnu` / `uint8` | Unsigned power-of-two shared exponent scale |

### Fusion suffixes

| Suffix | Fused stage (appended in dataflow order) |
| --- | --- |
| `_residual` | Post-norm residual or adaptive offset add `+ R` (`(d,)`, `(B, [1,] d)`, or `(..., d)`) on `rms_norm` |
| `_gated` | Two-matrix gated GEMM `act(A @ W_gate^T) * (A @ W_up^T)` writing `bf16` |
| `_glu_quantize` | Single-matrix `[W_gate; W_up]` GEMM fused with GLU activation and requantization into the GEMM format |
| `_quantize_fp8` | Trailing FP8 quantization on a `bf16`/`f32` operator |
| `_quantize_mxfp8` | Trailing MXFP8 quantization on a `bf16` operator |
| `_qk_rms_norm_rope` | QKV projection GEMM fused with per-head Q/K RMSNorm, RoPE, and V split |

### Layouts, axes, directions, modifiers, granularities, and activations

| Category | Canonical value | Meaning |
| --- | --- | --- |
| Matrix layout suffix | *(omitted)* | `NT`: `A[M, K] @ B[N, K]^T` (row-major operands, matches `nn.Linear`) |
| Matrix layout suffix | `_tn` | `TN`: `A[K, M]^T @ B[K, N]` (replaces `_atb`) |
| Quantization axis suffix | *(omitted)* | Rowwise along the contiguous last dimension |
| Quantization axis suffix | `_col` | Columnwise along dim `-2` (transposed scale atoms for `_tn` GEMM) |
| Quantization axis suffix | `_dual` | Single-pass rowwise and columnwise quantization |
| Direction modifier suffix | *(omitted)* | Forward pass |
| Direction modifier suffix | `_bwd` | Backward pass (applied uniformly to any op, e.g. `glu_bwd`, `glu_quantize_mxfp8_bwd`) |
| Accumulation modifier suffix | *(omitted)* | Default full-precision accumulation |
| Accumulation modifier suffix | `_fast_accum` | High-throughput reduced-intermediate accumulation (e.g. `QMMA.16832.F16` + in-register E4M3 exponent preshift -> FP32 two-level promotion on `sm_89` for 2x consumer RTX 4090 Tensor Core rate, or fast FP22/F16 intermediate accumulation where applicable) |
| Scale granularity (`granularity`) | `"tensorwise"` | One scalar scale per tensor |
| Scale granularity (`granularity`) | `"rowwise"` | One scale per row (`[..., 1]`) |
| Scale granularity (`granularity`) | `"block128"` | One scale per `1x128` activation block |
| Scale granularity (`granularity`) | `"tile128"` | One scale per `128x128` weight tile |
| Scale layout (`scale_layout`) | `"linear"` | Flat 2D scales (`[M, K/128]` col-major for `block128`, `[N/128, K/128]` row-major for `tile128`, `[..., 1]` for `rowwise`) |
| Scale layout (`scale_layout`) | `"swizzled_128x4"` | 4D scale-atom layout `[ceil(R/128), ceil(blocks/4), 32, 16]` (PTX ISA 9.7.18.9.2); padded `[N/128, 4 * ceil(K/512)]` for `tile128` weights |
| GEMM activation (`activation`) | `"none"`, `"silu"`, `"gelu_tanh"`, `"gelu"` | Pointwise epilogue activation on `gemm_bf16*` and `gemm_fp8*` |
| GLU activation (`activation`) | `"swiglu"`, `"geglu_tanh"` | Gated linear unit activation on `glu_*` and `gemm_*_glu_quantize` |

## Interface design rules

1. **Plain tensors across every boundary.** Quantizers return plain `(values, scales)` tensor tuples; GEMMs accept plain `(a, b, a_scale, b_scale)` tensors. Do not introduce wrapper dataclasses such as `Fp8Pack`.
2. **Fixed return arity per Python function.** Split Python wrappers when the returned tensor tuple changes (for example `rms_norm` vs `rms_norm_quantize_fp8`), even when multiple wrappers dispatch to one shared Zig C ABI op.
3. **Split distinct numeric standards; merge scale layouts.** Keep `mxfp8` (`1x32` UE8M0) separate from `fp8` (`tensorwise`/`rowwise`/`block128`/`tile128`). Merge linear and `swizzled_128x4` FP8 variants into `quantize_fp8` and `gemm_fp8`, dispatching from `scale_layout` and scale tensor metadata.
4. **No hardware, backend, or strategy names.** Never expose `sm80`/`sm89`/`sm90`/`sm100`/`sm120`, `decode_`, `bulk_`, `split_`, or backend names in public or C ABI symbols. All target and tiling decisions stay inside `zig/host/select/`.

## Forbidden names

| Avoid | Use instead | Reason |
| --- | --- | --- |
| `pack`, `fp8_pack`, `Fp8Pack` | `quantize_fp8`, `quantize_mxfp8`, plain `(q, scale)` tuples | Overloaded with bit-packing and sequence packing; wrapper structs hinder `torch.export` |
| `mm`, `fp8_mm` | `gemm`, `gemm_fp8`, `gemm_mxfp8` | Duplicate synonym for `gemm` |
| `quant`, `glu_quant` | `quantize`, `glu_quantize_fp8`, `glu_quantize_mxfp8` | Inconsistent abbreviation of `quantize` |
| `rmsnorm` | `rms_norm` | Inconsistent snake_case |
| `add_*`, `fused_*` prefixes | dataflow suffixes | Breaks verb-first grouping |
| `qkv_prep` | `qk_rms_norm_rope` | Opaque verb that hides what is computed |
| `_abt`, `_atb` | *(omit for NT)*, `_tn` | Non-standard BLAS transpose notation |
| `mxfp8_glu_backward_bf16` | `glu_bwd` | Misleading `mxfp8_` prefix on a `bf16` backward op |

## Canonical operator catalog

### Quantization

| Python API | Return | Zig C ABI op | Notes |
| --- | --- | --- | --- |
| `quantize_fp8(x, *, granularity="rowwise", scale_dtype=float32, scale_layout="linear", scale=None)` | `(q, scale)` | `quantize_fp8` | Unifies flat and `swizzled_128x4` FP8 quantizers (`tensorwise`, `rowwise`, `block128`, `tile128`) |
| `quantize_mxfp8(x)` | `(q, scale)` | `quantize_mxfp8` | 2D/3D rowwise MXFP8 (`1x32` UE8M0, `swizzled_128x4`) |
| `quantize_mxfp8_col(x)` | `(q_col, scale_col)` | `quantize_mxfp8` | Columnwise MXFP8 for `gemm_mxfp8_tn` |
| `quantize_mxfp8_dual(x)` | `(q_row, s_row, q_col, s_col)` | `quantize_mxfp8` | Single-pass rowwise and columnwise MXFP8 |

### GEMM

| Python API | Return | Zig C ABI op | Notes |
| --- | --- | --- | --- |
| `gemm_bf16(a, b, *, bias=None, residual=None, activation="none", out_dtype=bfloat16, out=None)` | `out` | `gemm_bf16` | `bf16` or `f32` output |
| `gemm_bf16_gated(a, w_gate, w_up, *, bias_gate=None, bias_up=None, residual=None, activation="silu", out=None)` | `out` | `gemm_bf16` | Two-matrix gated `bf16` GEMM |
| `gemm_fp8(a, b, a_scale, b_scale, *, bias=None, residual=None, activation="none", fast_accum=False, out=None)` | `out` | `gemm_fp8` | Unifies linear and `swizzled_128x4` FP8 GEMM/decode across all targets |
| `gemm_fp8_fast_accum(a, b, a_scale, b_scale, *, bias=None, residual=None, activation="none", out=None)` | `out` | `gemm_fp8` | Canonical `_fast_accum` FP8 GEMM (`fast_accum=True`) |
| `gemm_fp8_gated(a, w_gate, w_up, a_scale, gate_scale, up_scale, *, bias_gate=None, bias_up=None, residual=None, activation="silu", fast_accum=False, out=None)` | `out` | `gemm_fp8` | Two-matrix gated FP8 GEMM writing `bf16` |
| `gemm_fp8_gated_fast_accum(a, w_gate, w_up, a_scale, gate_scale, up_scale, *, bias_gate=None, bias_up=None, residual=None, activation="silu", out=None)` | `out` | `gemm_fp8` | Canonical `_fast_accum` two-matrix gated FP8 GEMM (`fast_accum=True`) |
| `gemm_mxfp8(a, b, a_scale, b_scale, *, bias=None, residual=None, low=None, up=None, out=None)` | `out` | `gemm_mxfp8` | Dedicated MXFP8 NT GEMM/decode with optional low-rank adapter `low @ up^T` |
| `gemm_mxfp8_fast_accum(a, b, a_scale, b_scale, *, bias=None, residual=None, low=None, up=None, out=None)` | `out` | `gemm_mxfp8` | Canonical `_fast_accum` MXFP8 NT GEMM (`fast_accum=True`) |
| `gemm_mxfp8_tn(a, b, a_scale, b_scale, *, out=None)` | `out` | `gemm_mxfp8` | MXFP8 TN (`A^T @ B`) weight-gradient GEMM |
| `gemm_fp8_glu_quantize(a, w1, a_scale, w1_scale, *, activation="swiglu", gate_first=True, clamp_limit=inf, hidden=None, out_z=None)` | `(h, h_scale)` | `gemm_glu_quantize` | Fused FP8 GEMM + GLU + FP8 requantization; optional caller-provided `out_z` |
| `gemm_fp8_glu_quantize_fast_accum(a, w1, a_scale, w1_scale, *, activation="swiglu", gate_first=True, clamp_limit=inf, hidden=None, out_z=None)` | `(h, h_scale)` | `gemm_glu_quantize` | Canonical `_fast_accum` fused FP8 GEMM + GLU + FP8 requantization (`fast_accum=True`) |
| `gemm_mxfp8_glu_quantize(a, w1, a_scale, w1_scale, *, activation="swiglu", gate_first=True, clamp_limit=inf, hidden=None, out_z=None)` | `(h, h_scale)` | `gemm_glu_quantize` | Fused MXFP8 GEMM + GLU + MXFP8 requantization; optional caller-provided `out_z` |
| `gemm_mxfp8_glu_quantize_fast_accum(a, w1, a_scale, w1_scale, *, activation="swiglu", gate_first=True, clamp_limit=inf, hidden=None, out_z=None)` | `(h, h_scale)` | `gemm_glu_quantize` | Canonical `_fast_accum` fused MXFP8 GEMM + GLU + MXFP8 requantization (`fast_accum=True`) |
| `gemm_mxfp8_qk_rms_norm_rope(a, b, a_scale, b_scale, qk_scales, rope, *, head_dim, eps=1e-6, out_z=None)` | `(q, kv)` | `gemm_mxfp8_qk_rms_norm_rope` | Fused MXFP8 QKV projection + Q/K RMSNorm + RoPE + V split |
| `gemm_mxfp8_qk_rms_norm_rope_fast_accum(a, b, a_scale, b_scale, qk_scales, rope, *, head_dim, eps=1e-6, out_z=None)` | `(q, kv)` | `gemm_mxfp8_qk_rms_norm_rope` | Canonical `_fast_accum` fused MXFP8 QKV projection + Q/K RMSNorm + RoPE + V split (`fast_accum=True`) |

Dense GLU quantizers also accept `(a, w_gate, w_up, a_scale, gate_scale, up_scale)`.
The `gemm_glu_quantize_views` binding accepts independent weight and scale pointers.
The packed signature keeps its original argument order and ABI.

### Expert routing and grouped GEMM

| Python API | Return | Zig C ABI op | Notes |
| --- | --- | --- | --- |
| `select_experts(logits, *, top_k, ...)` | `(expert_ids, combine_weights)` | `select_experts` | Lower IDs win ties |
| `sort_routing(expert_ids, combine_weights, *, num_experts, ...)` | `(padded_order, padded_offsets, gather_index, padded_to_src, combine_sorted, counts)` | `sort_routing` | Stable within each expert |
| `sort_routing_with_row_counts(expert_ids, combine_weights, bias_rows, *, num_experts, num_bias_rows, ...)` | Six maps plus `row_counts` | `sort_routing` | One histogram per bias row |
| `dispatch_tokens_bf16(x, padded_order, padded_offsets, *, top_k, out=None)` | `a` | `dispatch_tokens_bf16` | Zero internal padding |
| `dispatch_tokens_mxfp8(x, x_scale, padded_order, padded_offsets, *, top_k)` | `(a, a_scale)` | `dispatch_tokens_mxfp8` | Gather codes and swizzled scale atoms |
| `grouped_gemm_bf16(a, b, offsets, *, out=None)` | `y` | `grouped_gemm_bf16` | Segmented product with ragged rows |
| `grouped_gemm_bf16_gated(a, w_gate, w_up, offsets, *, activation="silu", clamp_limit=inf, out=None)` | `h` | `grouped_gemm_bf16_gated` | SiLU or tanh GELU gate |
| `grouped_gemm_mxfp8(a, b, a_scale, b_scale, offsets, *, n=None, out=None)` | `y` | `grouped_gemm_mxfp8` | Optional logical output width |
| `grouped_gemm_mxfp8_glu_quantize(a, w_gate, w_up, a_scale, gate_scale, up_scale, offsets, *, activation="swiglu", clamp_limit=inf, hidden=None)` | `(h, h_scale)` | `grouped_gemm_mxfp8_glu_quantize` | Mask hidden padding before quantization |
| `combine_tokens_bf16(y, gather_index, padded_to_src, combine_sorted, *, top_k, out=None)` | `out` | `combine_tokens_bf16` | FP32 weighted reduction |

Use `route_tokens` and `route_tokens_with_row_counts` to compose selection and sorting.
Use `grouped_mlp_*` and `routed_mlp_*` for Python compositions. Only
SiLU gates accept a finite positive clamp. Reserve `grouped_gemm_` for
segmented projections and `gemm_` for dense projections.

### Normalization and RoPE

| Python API | Return | Zig C ABI op | Notes |
| --- | --- | --- | --- |
| `rms_norm(x, weight=None, *, a=None, eps=1e-6, out=None)` | `y` | `rms_norm` | Normalize and multiply by the broadcast gain. BF16 inputs accept BF16 or FP32 weights |
| `rms_norm_residual(x, residual, weight=None, *, a=None, eps=1e-6, out=None)` | `y` | `rms_norm_residual` | `Y = rms_norm(X) * (a + W) + R`; matrix arguments match `x.dtype`, 1D vector `weight`/`residual` accept `x.dtype` or `f32` |
| `rms_norm_quantize_fp8(x, weight=None, *, a=None, granularity="rowwise", scale_dtype=float32, static_scale=None, eps=1e-6, out=None, scale_out=None)` | `(y_fp8, scale)` | `rms_norm` | Tensorwise static scale or rowwise and block128 scales in FP32 or E8M0 |
| `rms_norm_quantize_mxfp8(x, weight=None, *, a=None, eps=1e-6)` | `(y, scale)` | `rms_norm` | Swizzled 1x32 E8M0 |
| `rms_norm_varlen(x, weight, cu_seqlens, *, a=None, eps=1e-6, out=None)` | `y` | `rms_norm_varlen` | BF16 or FP32 |
| `rms_norm_varlen_quantize_fp8(x, weight, cu_seqlens, *, a=None, granularity="rowwise", scale_dtype=float32, eps=1e-6, out=None, scale_out=None)` | `(y, scale)` | `rms_norm_varlen` | Rowwise or block128 |
| `rms_norm_varlen_quantize_mxfp8(x, weight, cu_seqlens, *, a=None, eps=1e-6)` | `(y, scale)` | `rms_norm_varlen` | Swizzled 1x32 E8M0 |
| `rms_norm_residual_quantize_fp8(x, residual, weight=None, *, a=None, granularity="rowwise", scale_dtype=float32, static_scale=None, eps=1e-6, out=None, scale_out=None)` | `(y_fp8, scale)` | `rms_norm_residual` | `Y = rms_norm(X) * (a + W) + R` fused with FP8 quantization (`x` and multi-row `weight`/`residual` in `bf16`, 1D vector `weight`/`residual` in `bf16` or `f32`) |
| `qk_rms_norm_rope(z, qk_scales, rope, *, head_dim, eps=1e-6)` | `(q, kv)` | `qk_rms_norm_rope` | Standalone Q/K RMSNorm + interleaved RoPE + V passthrough |

### Activations (standalone GLU)

| Python API | Return | Zig C ABI op | Notes |
| --- | --- | --- | --- |
| `glu_quantize_fp8(z, *, activation="swiglu", granularity="rowwise", scale_dtype=float32, gate_first=True, clamp_limit=inf, hidden=None)` | `(h, h_scale)` | `glu_quantize` | Standalone GLU + FP8 quantization |
| `glu_quantize_mxfp8(z, *, activation="swiglu", gate_first=True, clamp_limit=inf, hidden=None)` | `(h, h_scale)` | `glu_quantize` | Standalone GLU + MXFP8 quantization |
| `glu_bwd(dh, z, *, activation="swiglu", gate_first=True, clamp_limit=inf, out_dz_fp8=None, out_dz_scale=None, out_h=None)` | `dz` | `glu_bwd` | `bf16` GLU backward with optional `out_dz_fp8`/`out_dz_scale` and `out_h` |
| `glu_quantize_mxfp8_bwd(dh, z, *, activation="swiglu", gate_first=True, clamp_limit=inf)` | `(dz_row, s_row, dz_col, s_col, h_col, s_h)` | `glu_quantize_mxfp8_bwd` | Backward of `glu_quantize_mxfp8`, writing all three MXFP8 backward GEMM operands |

### Elementwise

| Python API | Return | Zig C ABI op | Notes |
| --- | --- | --- | --- |
| `axpby(x, y, alpha=1.0, beta=1.0, *, out=None)` | `out` | `axpby` | `alpha * x + beta * y` (`bf16` or `f32`) |
| `randn(shape, *, key=0, mean=0.0, std=1.0, dtype=bfloat16, device="cuda", out=None)` | `out` | `randn` | Bit-exact CPU/GPU keyed Gaussian (`f32`, `bf16`, `f16`, `fp8_e4m3`, `fp8_e5m2`) |
