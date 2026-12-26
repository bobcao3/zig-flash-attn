# zigfa

`zigfa` is a library of pure-Zig NVIDIA GPU kernels compiled to cubins with the self-hosted Zig NVPTX backend. One pure-Zig shared library, `libzigfa.so`, drives all kernels. It links only against `libc` and loads `libcuda.so.1` and `libtorch.so` dynamically at runtime.

All 20 C ABI operators share one Zig host runtime across three entry points:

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

`zigfa` exports 20 C ABI operators across six families in [`zig/host/abi/ops_table.zig`](zig/host/abi/ops_table.zig). All public Python wrappers live in [`src/zigfa/__init__.py`](src/zigfa/__init__.py) and pass plain `torch.Tensor` values.

### FlashAttention

The attention family implements FlashAttention-4 forward, backward, variable-length, grouped-query, sliding window, and inter-sequence block-sparse attention. It exposes eight functions in [`src/zigfa/attn.py`](src/zigfa/attn.py):

- `flash_attn_func`
- `flash_attn_varlen_func`
- `flash_attn_qkvpacked_func`
- `flash_attn_kvpacked_func`
- `flash_attn_varlen_kvpacked_func`
- `flash_attn_inter_sequence_func`
- `flash_attn_inter_sequence_kvpacked_func`
- `prepare_inter_sequence_metadata`

### GEMM and fused epilogues

The GEMM family implements BF16, FP8, and MXFP8 matrix multiplication with optional bias, residual, activation, gating, GLU requantization, and QKV normalization epilogues. It exposes 15 functions in [`src/zigfa/gemm.py`](src/zigfa/gemm.py):

- `gemm_bf16` and `gemm_bf16_gated`
- `gemm_fp8`, `gemm_fp8_fast_accum`, `gemm_fp8_gated`, and `gemm_fp8_gated_fast_accum`
- `gemm_mxfp8`, `gemm_mxfp8_fast_accum`, and `gemm_mxfp8_tn`
- `gemm_fp8_glu_quantize` and `gemm_fp8_glu_quantize_fast_accum`
- `gemm_mxfp8_glu_quantize` and `gemm_mxfp8_glu_quantize_fast_accum`
- `gemm_mxfp8_qk_rms_norm_rope` and `gemm_mxfp8_qk_rms_norm_rope_fast_accum`

### Normalization and RoPE

The normalization family runs RMSNorm with the register engine only and implements standalone QK RMSNorm with interleaved RoPE. It exposes five functions in [`src/zigfa/norm.py`](src/zigfa/norm.py):

- `rms_norm`
- `rms_norm_residual`
- `rms_norm_quantize_fp8`
- `rms_norm_residual_quantize_fp8`
- `qk_rms_norm_rope`

### Quantization

The quantization family implements FP8 and MXFP8 quantizers. It exposes four functions in [`src/zigfa/quantize.py`](src/zigfa/quantize.py):

- `quantize_fp8`
- `quantize_mxfp8`, `quantize_mxfp8_col`, and `quantize_mxfp8_dual`

### GLU

The activations family implements standalone GLU activations with quantization and backward passes. It exposes four functions in [`src/zigfa/activations.py`](src/zigfa/activations.py):

- `glu_quantize_fp8` and `glu_quantize_mxfp8`
- `glu_bwd` and `glu_quantize_mxfp8_bwd`

### Elementwise

The elementwise family implements linear combination and bit-exact CPU and GPU keyed Gaussian generation. It exposes two functions in [`src/zigfa/elementwise.py`](src/zigfa/elementwise.py):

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
| `ZIGFA_SOURCE` | Comma-separated kernel sources passed as `-Dsource=<value>`. |
| `ZIGFA_MODULE` | Comma-separated op modules passed as `-Dmodule=<value>`. |
| `ZIGFA_HEAD_DIM` | Comma-separated attention head dimensions passed as `-Dhead-dim=<value>`. |
| `ZIGFA_VARIANT` | Comma-separated attention variants passed as `-Dvariant=<value>`. |
| `ZIGFA_TARGET` | Host target triple passed as `-Dtarget=<value>`. |
| `ZIGFA_CPU` | Host CPU model passed as `-Dcpu=<value>`. |
| `ZIGFA_VERBOSE` | Set to `1` to pass `--verbose` to `zig build`. |
| `ZIGFA_PROFILE` | Set to `1` to pass `-Dprofile` to `zig build`. |
| `ZIGFA_ALLOW_PARTIAL` | Set to `1` to package a filtered kernel build. Partial builds fail when this variable is unset. |
| `ZIGFA_RELEASE_VERSION` | Release tag that must match [`VERSION`](VERSION) for a release package. |

## Build and test with Zig

You can invoke [`build.zig`](build.zig) directly without Python packaging. The build graph defines the following steps:

| Step | Action |
| --- | --- |
| `all` | Build all kernels, `libzigfa.so`, and generated Python output allocators. |
| `host` | Build `libzigfa.so` and generate `src/zigfa/_output_allocators.py`. |
| `attn` | Build only the FlashAttention kernels and manifests. |
| `ops` | Build only the GEMM, normalization, quantization, GLU, and elementwise kernels. |
| `test-host` | Run CPU layout, multi-architecture workspace bound, and TUI unit tests without a GPU. |
| `test` | Run per-op cached GPU accuracy verification. |
| `test-torch` | Run per-op cached PyTorch eager, `cpp_wrapper`, and AOTInductor checks. |
| `bench` | Run live speed-of-light calibration and cold-L2 GPU benchmarks. |
| `test-bundle` | Package a self-contained `zig-out/test-bundle/` directory for remote GPU tests. |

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

When you omit `-Dsm`, [`build.zig`](build.zig) and [`zig/configs/ops/root.zig`](zig/configs/ops/root.zig) assemble default cubins for the following module groups:

| Module group | Modules | Default targets |
| --- | --- | --- |
| Architecture 80 | Attention SM80, BF16 GEMM, BF16 and FP32 RMSNorm, `axpby`, `randn`, and `sol_bw` | `sm_80`, `sm_89`, `sm_90`, `sm_100f`, `sm_120f`, `ptx_80` |
| Architecture 89 | FP8 GEMM, quantizers, GLU, `qk_rms_norm_rope`, `gemm_decode_reduce`, and FP8 RMSNorm | `sm_89`, `sm_90`, `sm_100f`, `sm_120f` |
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
