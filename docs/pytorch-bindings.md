# PyTorch bindings reference

This reference defines the one way to bind Zig CUDA kernels into PyTorch in this repository. Do not add C++ shims, hand-written boxing code, or separate eager dispatch paths.

For the framework-agnostic host runtime under `src/host/` (`runtime/`, `ops/`, cubin caching, and workspace memory rules), see [the host runtime reference](host-architecture.md).

## Build and runtime dependencies

Build one pure-Zig shared library (`libzigfa.so`) with `zig build`, linking only `libc`.

- Write no C++, `pybind11`, Cython, or `torch.utils.cpp_extension` code.
- Do not compile against `libtorch` or CUDA C headers.
- Resolve `libcuda.so.1` and `libtorch.so` at runtime with `dlopen` and `dlsym`.
- Load `libzigfa.so` from Python with `ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)` so TorchInductor (`cpp_wrapper=True`) and AOTInductor (`.pt2`) resolve exported `aoti_torch_cuda_*` symbols with no extra linker flags.
- Depend on no Python runtime package other than `torch`. Define the Apache TVM FFI C ABI structs (`DLTensor` and `TVMFFIAny`) directly in Zig so Python never needs `apache-tvm-ffi`.

## Stream-K counter storage

On SM89, `zigfa.allocate_workspace(nbytes, stream=s, reuse_counters=True)` reserves 4 KiB for MXFP8 Stream-K counters after the requested temporary storage and up to 15 bytes of padding. `workspace_bytes(stream=s)` still reports `nbytes`. This option returns `None` to keep the underlying storage private. The ordinary allocator continues to return its tensor for a nonzero allocation. Unsupported devices keep the ordinary counter clears.

Allocate before CUDA graph capture. Omitting `stream` binds the device default and allows only the current stream to reuse its counters. Keep the allocation and stream alive until all launches finish and all captured graphs are destroyed. See [workspace and scheduling](host-architecture.md#workspace-and-scheduling) for the native contract.

## Single source of truth with `BindOp`

Add the op to [the catalog](../src/configs/catalog.zig) and declare its struct in `src/host/ops/`. The generated family index supplies the struct to [root.zig](../src/host/root.zig). The first 34 entries have standalone test cases. The two-view GEMM binding follows them in ABI order and shares the public GLU test coverage.

Every struct supplies `Params`, `Exec`, `layouts`, `plan` and `run`. A `Workspace` policy supplies exact and symbolic sizes when scratch is needed. Omit `workCounts` for zero-FLOP ops with ordinary tensor traffic. The default counts reads and writes and excludes workspace.

Use `host.Dim` for an integer that contributes an extent. Its ABI representation is an integer, while symbolic allocation keeps the shape expression. Closed `enum(i64)` fields branch automatically in the allocator generator. Keep only caller-output metadata, optional presence and other explicit choices in `layout_branches`. The flat workspace query omits floating-point scalars and has no live pointers or strides. Keep checks that need these in `plan`.

From that single op struct, `BindOp`, `ExportRegistry`, and `src/tools/emit_python_allocators.zig` generate seven artifacts at compile/build time:

- `export fn __tvm_ffi_<op>`, the Apache TVM FFI C ABI entry point.
- `export fn aoti_torch_cuda_zfa_<op>`, the direct TorchInductor and AOTInductor C-shim.
- `fn boxed_zfa_<op>`, the PyTorch Stable C ABI CUDA kernel registered automatically in `zig_register_all_ops`.
- `export fn zig_op_workspace_bytes` and `export fn zig_op_work_counts`, generic host queries driven directly by `Op.layouts` and the binding’s work-count function.
- The PyTorch schema string (`Library.define`) embedded in `zig_ops_manifest()`.
- The C prototype string (`custom_ops_to_c_shims`) embedded in `zig_ops_manifest()`.
- `python/zigfa/_output_allocators.py`, generated during `zig build host` by evaluating `Op.layouts` with `PythonLayoutEmitter` (emitting `allocate_<op>_outputs(...)` with exact eager `query_ws_bytes` and symbolic `not torch.compiler.is_compiling()` upper-bound expressions using `torch.sym_max`/`torch.sym_min` and `torch.uint8` for `.e8m0`).

At runtime, all calls converge on the same launcher:

- PyTorch Eager and Python-wrapper `torch.compile` call `boxed_zfa_<op>`, which calls `__tvm_ffi_<op>`, which calls the Zig launcher.
- `cpp_wrapper=True` and AOTInductor call `aoti_torch_cuda_zfa_<op>` directly, which calls `__tvm_ffi_<op>`, which calls the Zig launcher.
- Non-PyTorch callers call `__tvm_ffi_<op>` directly, which calls the Zig launcher.

`BindOp` enforces five compile-time invariants:

- The PyTorch schema, C-shim declaration, `aoti_torch_cuda_*` signature, `boxed_*` unpacking, and `__tvm_ffi_*` unpacking all come from the same `Params` struct fields.
- `Tensor` and `MutTensor` are distinct Zig types. `BindOp` emits `Tensor(a!)` and `Tensor(b!)?` only for `MutTensor` and `?MutTensor`, and fails compilation if an op has zero mutable outputs.
- `ParamKind.fromZigType` accepts only `Tensor`, `?Tensor`, `MutTensor`, `?MutTensor`, `i64`, `host.Dim`, `enum(i64)` (validated against enum tags on FFI/C-shim entry), `f64`, and `bool`. Any other type fails compilation.
- Generated `boxed_*` releases every owning `AtenTensorHandle` and optional `StableIValue*` before calling `aoti_torch_check`. Generated `aoti_torch_cuda_*` never deletes borrowed handles.
- Generated names always carry the `<ns>_` prefix and the trailing `void*` C-shim parameter required for `-> ()` ops.

## Op schema and registration rules

- Every op returns `-> ()` and mutates caller-allocated output tensors. Never allocate output tensors in Zig, and never define functional plus `torch.Tag.out` op pairs.
- Express optional returns with `?MutTensor` (`Tensor(b!)?`) on the single op. Do not use dotted `torch.ops` overloads such as `ns::op.default` and `ns::op.with_lse`. In PyTorch, `ExternKernel.set_cpp_kernel_name` drops the overload name on non-`aten` ops (`self.cpp_kernel_name = kernel._schema.name`). Two dotted overloads therefore emit conflicting `extern "C"` declarations for the same `aoti_torch_cuda_<op>` symbol and fail compilation under `cpp_wrapper=True` and AOTInductor. With `?MutTensor`, one schema allocates nothing when `None` and preserves Inductor `std::move` buffer reuse when allocated. The Zig launcher branches on `p.lse != null` on the host to pick a specialized PTX kernel with zero GPU branching.
- Prefix every op name with `<ns>_` (`BindOp` enforces this). `CppWrapperCpu.get_c_shim_func_name` strips the namespace and emits `aoti_torch_cuda_<op_name>`. The prefix prevents collisions with ATen's `aoti_torch_cuda_*` symbols.
- Use only concrete scalar types (`i64`, `f64`, and `bool`). Never use polymorphic `Scalar`, which forces proxy fallback in C-shim codegen.
- Register all schemas, fake implementations, CUDA implementations, and `custom_ops_to_c_shims` entries through the generic `zig_ops_manifest()` bootstrap loop in `_ops.py`.
- Register C-shims on `torch._inductor.config._config["aot_inductor.custom_ops_to_c_shims"].default` (via `register_c_shims()` in `_ops.py`) instead of mutating `torch._inductor.config.aot_inductor.custom_ops_to_c_shims` directly. PyTorch's `ConfigModule` backs `user_override` with a per-context `ContextVar` and copies `entry.default` into only the reading thread on first attribute access, which leaves every other thread and fresh `contextvars.Context` with an empty shim table. Updating `entry.default` atomically, updating any already-materialized `user_override` in the current context, and invalidating Inductor's config hash and dict caches keeps C-shims visible across all threads and contexts (import `zigfa` before worker threads access `custom_ops_to_c_shims`, or call `zigfa._ops.register_c_shims()` idempotently in a pre-materialized context).

## C ABI type and ownership mapping

`BindOp` maps each Zig `Params` field across PyTorch schemas, borrowed C-shim parameters, and owning `StableIValue` slots as follows:

| Zig `Params` field | PyTorch schema | `aoti_torch_cuda_*` param (borrowed) | `boxed_*` `StableIValue` slot (owning) |
| --- | --- | --- | --- |
| `Tensor` | `Tensor` | `AtenTensorHandle` (`?*anyopaque`) | Unwrap `ath = @ptrFromInt(stack[i])`. Delete with `aoti_torch_delete_tensor_object`. |
| `MutTensor` | `Tensor(a!)` | `AtenTensorHandle` (`?*anyopaque`) | Unwrap `ath = @ptrFromInt(stack[i])`. Delete with `aoti_torch_delete_tensor_object`. |
| `?Tensor` | `Tensor?` | `?*const AtenTensorHandle` (`null` or `ptr.*`) | Unwrap `sivp: ?*StableIValue = @ptrFromInt(stack[i])`. When non-null, read `ath = @ptrFromInt(sivp.*)`, free `sivp` with `torch_delete_stable_ivalue`, and delete `ath` with `aoti_torch_delete_tensor_object`. |
| `?MutTensor` | `Tensor(b!)?` | `?*const AtenTensorHandle` (`null` or `ptr.*`) | Same unwrap and cleanup as `?Tensor`. |
| `i64` | `int` | `i64` (`int64_t`) | `@bitCast(stack[i])` as `i64`. |
| `host.Dim` | `SymInt` | `i64` (`int64_t`) | `@bitCast(stack[i])` as `i64` wrapped in `host.Dim` (keeps symbolic extent in allocator emission). |
| `enum(i64)` | `int` | `i64` (`int64_t`) | Validated against closed enum tags before converting from `i64`. |
| `f64` | `float` | `f64` (`double`) | `@bitCast(stack[i])` as `f64`. |
| `bool` | `bool` | `i32` (`int32_t`, `0` or `1`) | `stack[i] != 0`. |
| `-> ()` return | `-> ()` | Trailing `_: ?*anyopaque` (`void*`, always `nullptr`) | Write nothing to `stack`. |

### `DLTensor` population in `Abi.fillDL`

- Always set `DLTensor.byte_offset = 0`. `aoti_torch_get_data_ptr` already includes `storage_offset` for sliced views. Adding `storage_offset` again corrupts slices.
- Read `data`, `ndim`, `shape`, `strides`, `dtype`, `device.device_type`, and `device.device_id` exclusively through `aoti_torch_get_*` functions.
- Cache `aoti_torch_device_type_cuda()` and all `aoti_torch_dtype_*()` constants once in `Abi.load`.

## Python API and autograd rules

- Allocate every output tensor and workspace buffer through the generated `allocate_<op>_outputs(...)` helper in `python/zigfa/_output_allocators.py`, then call `torch.ops.zfa.zfa_<op>.default(...)`. Do not hand-write `torch.empty*`, workspace sizing formulas, or symbolic fallbacks in `python/zigfa/{elementwise,norm,quantize,activations,gemm,moe,attn,conv}.py`. Under `torch.compile` and AOTInductor, Inductor lowers `torch.empty` to `empty_strided_cuda` or `aoti_torch_empty_strided` (bypassing `c10::Dispatcher`), reinplaces the mutating op, and reuses dead buffers across op sequences via `std::move`.
- Expose a plain Python function for inference-only ops.
- Wrap forward and backward in one `torch.autograd.Function` for differentiable ops.
- Allocate optional outputs only when requested by a static `bool` flag (such as `return_lse=True`) or required for backward (`torch.is_grad_enabled()` and any input has `requires_grad=True`). Provide `@typing.overload` signatures for `Literal[False]` and `Literal[True]`.
- Normalize layout invariants in Python before calling the op. Call `.contiguous()` on `grad_out` in `backward()` when the kernel requires contiguous memory, because upstream reductions produce stride-0 expanded gradients.
- Keep `torch._inductor.config.memory_planning = False`. Default `allow_buffer_reuse=True` emits zero-cost `std::move` handle transfers, while `memory_planning=True` adds per-step `aoti_torch__alloc_from_pool` view allocations.

## Streams and error propagation

- `BindOp` calls `aoti_torch_get_current_cuda_stream(dev_idx, &stream)` on every launch using the first tensor's device index and passes that stream to the launcher. Never launch on stream `0`.
- Return normal Zig errors from launchers (`return error.InvalidDtype`). `BindOp` stores `@errorName(err).ptr` in thread-local storage, frees every owning handle in `boxed_*`, and calls `aoti_torch_check(false, op_name, file, line, last_err_msg)`. Python then raises a `RuntimeError` with the Zig error name and zero handle leaks.

## Forbidden patterns

- Do not hand-write `boxed_*`, `aoti_torch_cuda_*`, or `__tvm_ffi_*` wrappers per op. Route every op through `BindOp`.
- Do not hand-write per-op `Library.define` or `custom_ops_to_c_shims` entries in Python. Drive registration from `zig_ops_manifest()`.
- Do not write C++ bindings (`TORCH_LIBRARY`, `STABLE_TORCH_LIBRARY`, `pybind11`, or `cpp_extension`).
- Do not implement `@torch.library.custom_op` in Python calling `tvm_ffi` or `ctypes`. C++ wrappers re-enter Python on every call even in AOTInductor.
- Do not allocate GPU memory inside Zig kernels.
- Do not define dotted `torch.ops` overloads (`ns::op.overload`) on custom ops.
- Do not define `torch.Tag.out` dual-op pairs.
- Do not use polymorphic `Scalar` schema arguments.
- Do not maintain separate eager and compiled Python dispatch branches.

## Reference examples

### From a catalog entry to a call

[cdylib.zig](../src/host/cdylib.zig) instantiates `BindOp("zfa", entry.name, entry.Op)` and triggers deferred `@export` calls (`exportSymbols()`) for every entry in `host.bindings`, avoiding premature C-symbol export during host test imports. [runtime/bind.zig](../src/host/runtime/bind.zig) implements decoding, validation, launch, and registration. [runtime/layout.zig](../src/host/runtime/layout.zig) defines `DLTensor`, output descriptors, and the host evaluator.

The generated allocator and the live validation pass both call the same layout function. The live pass checks every non-workspace output before planning. It skips device workspace selection, leaving the plan free to choose a schedule that fits the actual stream workspace. CPU-capable `randn` accepts a CPU output without a CUDA device lookup. See [elementwise.zig](../src/host/ops/elementwise.zig) for a small operator and [fwd.zig](../src/host/ops/attn/fwd.zig) for an operator with device-dependent workspace.

### Generic Python bootstrap (`_ops.py`)

Run these three steps in order at package import time to register every op emitted by `zig_ops_manifest()`:

```python
import ctypes
from pathlib import Path
from typing import Callable
import torch

_FAKE_VALIDATORS: dict[str, Callable[..., None]] = {}

_SO_PATH = Path(__file__).parent / "libzigfa.so"
_DLL = ctypes.CDLL(str(_SO_PATH), mode=ctypes.RTLD_GLOBAL)
_DLL.zig_ops_manifest.restype = ctypes.c_char_p
_DLL.zig_register_all_ops.argtypes = [ctypes.c_char_p]
_DLL.zig_register_all_ops.restype = ctypes.c_int

_ENTRIES = [
    line.split("\t")
    for line in _DLL.zig_ops_manifest().decode().splitlines()
    if line
]

# 1. Define schemas and fake implementations from the Zig manifest.
_LIB = torch.library.Library("zfa", "DEF")
for _full_name, _schema, _ in _ENTRIES:
    _LIB.define(_schema, tags=[torch.Tag.pt2_compliant_tag])
    torch.library.register_fake(f"zfa::{_full_name}")(
        _FAKE_VALIDATORS.get(_full_name, lambda *args: None)
    )

# 2. Register CUDA Stable C ABI kernels in Zig.
_LIBTORCH_PATH = Path(torch.__file__).parent / "lib" / "libtorch.so"
_RC = _DLL.zig_register_all_ops(str(_LIBTORCH_PATH).encode())
if _RC != 0:
    raise RuntimeError(f"zig_register_all_ops failed with code {_RC}")

# 3. Register direct C-shim prototypes on Inductor's default config for all threads
#    and ContextVar contexts (and update any already-materialized override in the
#    current context, then invalidate Inductor's config hash/dict caches).
_C_SHIMS = {
    getattr(torch.ops.zfa, _full_name).default: [_cshim_decl]
    for _full_name, _, _cshim_decl in _ENTRIES
}
register_c_shims(_C_SHIMS)
```

### Python public wrappers

Inference-only op (from [`python/zigfa/norm.py`](../python/zigfa/norm.py)):

```python
from ._output_allocators import allocate_rms_norm_outputs


def rms_norm(
	x: Tensor,
	weight: Tensor | None = None,
	*,
	a: float | None = None,
	eps: float = 1e-6,
	out: Tensor | None = None,
) -> Tensor:
	_inference(x, weight, out)
	eff_a = (1.0 if weight is None else 0.0) if a is None else float(a)
	out, _ = allocate_rms_norm_outputs(x, weight=weight, fp8_scaling=0, out=out)
	torch.ops.zfa.zfa_rms_norm.default(x, weight, None, eff_a, float(eps), 0, out, None)
	return out
```

Differentiable op with generated output and workspace allocators (from [`python/zigfa/attn.py`](../python/zigfa/attn.py)):

```python
from ._output_allocators import (
	allocate_attn_bwd_outputs,
	allocate_attn_fwd_outputs,
)


class _AttnFn(torch.autograd.Function):
	@staticmethod
	def forward(ctx, q, k, v, cu_q, cu_k, max_sq, max_sk, scale, window):
		q, k, v = _ready(q), _ready(k), _ready(v)
		out, lse, ws = allocate_attn_fwd_outputs(
			q,
			k,
			v,
			cu_seqlens_q=cu_q,
			cu_seqlens_k=cu_k,
			max_seqlen_q=max_sq,
			max_seqlen_k=max_sk,
			window_left=window[0],
			window_right=window[1],
		)
		torch.ops.zfa.zfa_attn_fwd.default(
			q, k, v, cu_q, cu_k, max_sq, max_sk, scale, window[0], window[1], out, lse, ws
		)
		ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k)
		ctx.meta = (max_sq, max_sk, scale, window)
		ctx.mark_non_differentiable(lse)
		return out, lse

	@staticmethod
	def backward(ctx, dout, _dlse):
		q, k, v, out, lse, cu_q, cu_k = ctx.saved_tensors
		max_sq, max_sk, scale, window = ctx.meta
		dout = _ready(dout.contiguous())
		lse = lse.contiguous()
		dq, dk, dv, ws = allocate_attn_bwd_outputs(
			q,
			k,
			v,
			out,
			dout,
			lse,
			cu_seqlens_q=cu_q,
			cu_seqlens_k=cu_k,
			max_seqlen_q=max_sq,
			max_seqlen_k=max_sk,
			window_left=window[0],
			window_right=window[1],
		)
		torch.ops.zfa.zfa_attn_bwd.default(
			q, k, v, out, dout, lse, cu_q, cu_k, max_sq, max_sk, scale, window[0], window[1], dq, dk, dv, ws
		)
		return dq, dk, dv, None, None, None, None, None, None
```

## Verification checklist

Every bound op must pass seven checks before landing:

- Eager execution matches the reference on contiguous tensors, omitted and allocated optional outputs, and slices with non-zero `storage_offset` such as `x[4:]`.
- Launching inside `with torch.cuda.stream(torch.cuda.Stream()):` produces accurate results with no default-stream synchronization.
- Passing an invalid dtype, shape, or layout raises a Python `RuntimeError` that contains the Zig error name and leaks zero tensor handles.
- Differentiable ops match reference gradients in Eager and `torch.compile(fullgraph=True)`, including stride-0 gradients from `loss.sum().backward()`, for both `return_<opt>=False` and `return_<opt>=True`.
- Generated C++ under `cpp_wrapper=True` contains zero `aoti_torch_call_dispatcher` calls, zero `aoti_torch_new_tensor_handle` calls, direct `aoti_torch_cuda_zfa_<op>` calls, and `// reuse` buffer reuse across multi-op sequences.
- `torch.export.export` with `torch.export.Dim`, `torch._inductor.aoti_compile_and_package`, and `torch._inductor.aoti_load_package` succeed across unseen shapes, and the packaged `.wrapper.cpp` contains zero `aoti_torch_proxy_executor_call_function` calls.
- `ldd libzigfa.so` lists only `libc`, `linux-vdso`, and `ld-linux`, with no links to `libstdc++`, `libtorch`, `libcuda`, or `libpython`.
