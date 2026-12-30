# zigfa

`zigfa` is a library of pure-Zig NVIDIA GPU kernels compiled to cubins with the self-hosted Zig NVPTX backend. One pure-Zig shared library, `libzigfa.so`, drives all kernels. It links only against `libc` and loads `libcuda.so.1` and `libtorch.so` dynamically at runtime.

The 34 operators share one Zig host runtime with three entry points.

- Apache TVM FFI through `__tvm_ffi_<op>` for framework-agnostic callers.
- PyTorch Stable C ABI through `torch.ops.zfa.zfa_<op>` for eager execution and `torch.compile`.
- Direct C-shims through `aoti_torch_cuda_zfa_<op>` for TorchInductor with `cpp_wrapper=True` and AOTInductor `.pt2` packages.

## Requirements

Runtime execution requires the following components:

- Python 3.10 or newer.
- PyTorch `>=2.6`.
- An NVIDIA CUDA driver that provides `libcuda.so.1`.

`zigfa` has no other Python runtime dependencies. It does not require `cuda-core`, `numpy`, CUDA package extras, or a C++ compiler.

Source builds require the following tools:

- A Zig compiler with the self-hosted NVPTX backend.
- The CUDA toolkit tools `ptxas` and `fatbinary`.

## Operators

`zigfa` exports 34 operators across eight families in [`src/configs/catalog.zig`](src/configs/catalog.zig). All public Python wrappers live in [`python/zigfa/__init__.py`](python/zigfa/__init__.py) and pass plain `torch.Tensor` values.

### FlashAttention

The attention family implements FlashAttention-4 forward, backward, variable-length, grouped-query, sliding window, and inter-sequence block-sparse attention. It exposes eight functions in [`python/zigfa/attn.py`](python/zigfa/attn.py):

- `flash_attn_func`
- `flash_attn_varlen_func`
- `flash_attn_qkvpacked_func`
- `flash_attn_kvpacked_func`
- `flash_attn_varlen_kvpacked_func`
- `flash_attn_inter_sequence_func`
- `flash_attn_inter_sequence_kvpacked_func`
- `prepare_inter_sequence_metadata`

### GEMM and fused epilogues

The GEMM family implements BF16, FP8, and MXFP8 matrix multiplication with optional bias, residual, activation, gating, GLU requantization, and QKV normalization epilogues. It exposes 15 functions in [`python/zigfa/gemm.py`](python/zigfa/gemm.py):

- `gemm_bf16` and `gemm_bf16_gated`
- `gemm_fp8`, `gemm_fp8_fast_accum`, `gemm_fp8_gated`, and `gemm_fp8_gated_fast_accum`
- `gemm_mxfp8`, `gemm_mxfp8_fast_accum`, and `gemm_mxfp8_tn`
- `gemm_fp8_glu_quantize` and `gemm_fp8_glu_quantize_fast_accum`
- `gemm_mxfp8_glu_quantize` and `gemm_mxfp8_glu_quantize_fast_accum`
- `gemm_mxfp8_qk_rms_norm_rope` and `gemm_mxfp8_qk_rms_norm_rope_fast_accum`

The dense GLU quantizers accept independent gate and up weights as
`(a, w_gate, w_up, a_scale, gate_scale, up_scale)`. Packed weights and
`gate_first` remain available through the original binding.

### Grouped GEMM and mixture of experts

[`python/zigfa/moe.py`](python/zigfa/moe.py) provides forward-only operators. Each
grouped projection uses one grid for all experts. Inputs and routing maps
stay on the same CUDA device.

- `select_experts` accepts contiguous FP32 logits of shape `[T, E]` and returns
  int32 expert IDs and FP32 weights of shape `[T, K]`. It supports 1–1024
  experts and `1 <= K <= min(E, 32)`. Choose `softmax`, `softmax_renorm`,
  `sigmoid_renorm` (default), or `sqrtsoftplus_renorm`. Lower IDs win ties.
  An optional bias changes selection only. Use int32 `bias_rows[T]` to
  index a bias matrix. The optional `expert_scale[E]` scales weights only.
  Grouped sigmoid routing ranks equal-width groups by the sum of their
  best two biased scores and keeps `topk_group` of `n_group` groups.
- `sort_routing` stably sorts pairs into expert-major order. It returns
  `padded_order, padded_offsets, gather_index, padded_to_src, combine_sorted, counts`.
  Set `pad_align=1` for ragged rows or use the default 128. A nonnegative
  `expert_start` restricts sorting to the following `num_experts` global IDs.
  Excluded slots have gather index -1 and contribute zero. Padding maps use
  -1 and unused sorted weights use zero.
- `route_tokens` composes selection and sorting. The `_with_row_counts`
  versions of both routing helpers append counts by bias row (up to eight).
  For example, `maps = zigfa.route_tokens(logits, top_k=8)` feeds
  `zigfa.routed_mlp_bf16(x, gate, up, down, *maps[:5], top_k=8)`.
- `dispatch_tokens_bf16` and `dispatch_tokens_mxfp8` expand token rows using
  `padded_order`. Each entry is a flattened token and slot index or `-1` for padding.
- `grouped_gemm_bf16` and `grouped_gemm_mxfp8` multiply rows in each segment
  by the corresponding transposed expert weight. The gated forms are
  `grouped_gemm_bf16_gated` and `grouped_gemm_mxfp8_glu_quantize`. Gate and
  up weights may be views of a packed allocation in either order.
- `combine_tokens_bf16` uses `gather_index` to find each slot, indexes
  `combine_sorted` through `padded_to_src`, and accumulates in FP32.
- `grouped_mlp_bf16` and `grouped_mlp_mxfp8` compose the two projections.
  `routed_mlp_bf16` and `routed_mlp_mxfp8` add dispatch, weighted combination
  after the down projection, and an optional unweighted shared expert.

For `E` experts, pass contiguous int32 offsets of length `E + 1`. They must
start at zero, never decrease, and end within row capacity. Equal offsets
represent empty experts. Only rows before the final offset are defined.
BF16 accepts ragged segments and multiples of eight features. MXFP8 requires
128-row boundaries and complete 128-column atoms. Use `hidden` and `n` to
specify logical widths inside padded weights. Each scale atom has shape
`[32, 16]`. Quantize tokens once before dispatch.

### Normalization and RoPE

The normalization family runs RMSNorm with the register engine only and implements standalone QK RMSNorm with interleaved RoPE. It exposes nine functions in [`python/zigfa/norm.py`](python/zigfa/norm.py):

- `rms_norm`
- `rms_norm_residual`
- `rms_norm_quantize_fp8`
- `rms_norm_residual_quantize_fp8`
- `rms_norm_quantize_mxfp8`
- `rms_norm_varlen`
- `rms_norm_varlen_quantize_fp8`
- `rms_norm_varlen_quantize_mxfp8`
- `qk_rms_norm_rope`

Packed RMSNorm takes `x[T, D]`, `weight[B, D]` and contiguous int32
`cu_seqlens[B + 1]` from zero through `T`. Repeated boundaries skip empty
sequences. Dense and packed BF16 inputs accept BF16 or FP32 gain matrices.
Both variants can emit rowwise or block128 scales in FP32 or E8M0, or
swizzled MXFP8 scales. Block128 and MXFP8 require `D` divisible by 128.
Residual RMSNorm retains its original formats. Rowwise FP8 GEMM requires
FP32 scales.

### Quantization

The quantization family implements FP8 and MXFP8 quantizers. It exposes four functions in [`python/zigfa/quantize.py`](python/zigfa/quantize.py):

- `quantize_fp8`
- `quantize_mxfp8`, `quantize_mxfp8_col`, and `quantize_mxfp8_dual`

### GLU

The activations family implements standalone GLU activations with quantization and backward passes. It exposes four functions in [`python/zigfa/activations.py`](python/zigfa/activations.py):

- `glu_quantize_fp8` and `glu_quantize_mxfp8`
- `glu_bwd` and `glu_quantize_mxfp8_bwd`

### Convolution and pixel shuffle

The convolution family implements variable-size packed 2D convolutions (`1x1` and `3x3`) with ONNX DCR sub-pixel-major layouts, optional skip concatenation, fused SiLU, deterministic split-M weight gradients, and standalone DCR pixel shuffle and unshuffle with full autograd support. It exposes `PackedGrids`, `ConvLayout`, and three functions in [`python/zigfa/conv.py`](python/zigfa/conv.py):

- `conv2d_varlen` (backed by `conv2d_varlen` forward and `conv2d_varlen_bwd` backward)
- `pixel_shuffle_varlen`
- `pixel_unshuffle_varlen`

### Elementwise

The elementwise family implements linear combination and bit-exact CPU and GPU keyed Gaussian generation. It exposes two functions in [`python/zigfa/elementwise.py`](python/zigfa/elementwise.py):

- `axpby`
- `randn`

### Quick example

Call `zigfa` functions directly on CUDA tensors:

```python
import torch
import zigfa

q = zigfa.randn((2, 1024, 16, 128), key=1, dtype=torch.bfloat16, device="cuda")
k = zigfa.randn((2, 1024, 16, 128), key=2, dtype=torch.bfloat16, device="cuda")
v = zigfa.randn((2, 1024, 16, 128), key=3, dtype=torch.bfloat16, device="cuda")
out = zigfa.flash_attn_func(q, k, v, causal=True)
```

## Install from source

Run `pip` from the repository root to compile `libzigfa.so` and the kernel cubins:

```sh
pip install .
```

For an editable install without build isolation, run this command:

```sh
pip install -e . --no-build-isolation
```

To build a distributable wheel, run this command:

```sh
python -m build --wheel
```

[`setup.py`](setup.py) reads the following environment variables during builds:

| Variable | Effect |
| --- | --- |
| `ZIG` | Path to the `zig` executable. Defaults to `zig` on `PATH`. |
| `PTXAS` | Path to `ptxas`. Passes `-Dptxas=<value>` to `zig build`. |
| `ZIGFA_SM` | Comma-separated GPU targets passed as `-Dsm=<value>`. |
| `ZIGFA_TARGET` | Host target triple passed as `-Dtarget=<value>`. |
| `ZIGFA_CPU` | Host CPU model passed as `-Dcpu=<value>`. |
| `ZIGFA_VERBOSE` | Set to `1` to pass `--verbose` to `zig build`. |
| `ZIGFA_RELEASE_VERSION` | Release tag that must match [`VERSION`](VERSION) for a release package. |

## Build and test with Zig

You can invoke [`build.zig`](build.zig) directly without Python packaging. The build graph defines the following steps:

| Step | Action |
| --- | --- |
| `all` | Build all kernels, `libzigfa.so`, and generated Python output allocators. |
| `host` | Build `libzigfa.so` and generate `python/zigfa/_output_allocators.py`. |
| `attn` | Build only the FlashAttention kernels and manifests. |
| `ops` | Build only the GEMM, MoE, normalization, quantization, GLU, convolution, and elementwise kernels. |
| `test-host` | Run CPU layout, multi-architecture workspace bound, and TUI unit tests without a GPU. |
| `test-errors` | Run compile-error ABI and device-module validation tests without a GPU. |
| `test` | Run cached GPU accuracy verification with warm 1-process-per-GPU reference generation. |
| `test-torch` | Run warm 1-process-per-GPU PyTorch eager, `cpp_wrapper`, and AOTInductor checks. |
| `bench` | Run live speed-of-light calibration and cold-L2 GPU benchmarks. |
| `test-bundle` | Package a self-contained `zig-out/test-bundle/` directory for remote GPU tests. |

Pass `-Dprofiling=true` to compile FlashAttention forward cubins and `libzigfa.so` with warp-zone profiling enabled. The runtime verifies `profile_zones` parity when loading each attention cubin and rejects mismatched builds with `ProfilingAbiMismatch`.

Run CPU host tests without a GPU:

```sh
zig build test-host
```

Run GPU accuracy or PyTorch binding tests for one operator or family with `-Dfilter`:

```sh
zig build test -Dfilter=rms_norm
zig build test-torch -Dfilter=gemm
```

## Target architectures

When you omit `-Dsm`, [`build.zig`](build.zig) and [`src/configs/device_module.zig`](src/configs/device_module.zig) assemble default cubins for the following module groups (`test`, `test-torch`, and `bench` auto-target the local GPU SM when `-Dsm` is omitted):

| Module group | Modules | Default targets |
| --- | --- | --- |
| Architecture 80 | Attention SM80, BF16 GEMM and MoE, BF16 and FP32 RMSNorm, `axpby`, `randn`, and `sol_bw` | `sm_80`, `sm_89`, `sm_90`, `sm_100f`, `sm_120f`, `ptx_80` |
| Architecture 89 | FP8 GEMM, MXFP8 MoE, quantizers, GLU, `qk_rms_norm_rope`, `gemm_decode_reduce`, and FP8 RMSNorm | `sm_89`, `sm_90`, `sm_100f`, `sm_120f` |
| Hopper WGMMA | Hopper attention and WGMMA GEMM modules | `sm_90a` |
| Blackwell 10.x | Blackwell 10.x attention and `tcgen05` GEMM modules | `sm_100f` |
| Blackwell 12.x | Blackwell 12.x attention and GEMM modules | `sm_120f` |

When you omit `-Dtarget` and `-Dcpu`, [`build.zig`](build.zig) builds `libzigfa.so` for the following host defaults:

- glibc 2.34 on glibc Linux hosts.
- `x86_64_v3` on `x86_64` hosts.
- `cortex_a725` on `aarch64` hosts for NVIDIA GB10.

## Documentation and reports

Read the local reference documents for architecture details and measured results:

- [Operator naming and interface conventions](docs/op-naming.md)
- [Host runtime and kernel selection](docs/host-architecture.md)
- [PyTorch bindings reference](docs/pytorch-bindings.md)
- [Performance report](reports/perf_report.html)
