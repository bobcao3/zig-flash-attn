# Agent rules

`zig-flash-attn` compiles pure-Zig NVIDIA GPU kernels with the self-hosted NVPTX backend and runs them through one pure-Zig shared library, `libzigfa.so`. Use [README.md](README.md) for the build-step and target-architecture tables, [docs/host-architecture.md](docs/host-architecture.md) for `zig/host/` runtime design, [docs/pytorch-bindings.md](docs/pytorch-bindings.md) for `BindOp` and PyTorch ABI rules, [docs/op-naming.md](docs/op-naming.md) for canonical naming, and [docs/pdl.md](docs/pdl.md) for PDL invariants.

## Commands

Run these commands from the repository root:

- Pure-CPU invariants, layout/workspace bounds, and negative compile-error checks without a GPU or Python use `zig build test-host`.
- Single-target kernel iteration uses `zig build ops -Dsm=<target>` or `zig build attn -Dsm=<target>`. Omit `-Dsm` to assemble all default targets.
- GPU accuracy and PyTorch binding verification use `zig build test -Dfilter=<op_or_family>` and `zig build test-torch -Dfilter=<op_or_family>`. When `-Dsm` is omitted, `test`, `test-torch`, and `bench` auto-target the local GPU SM from `nvidia-smi` while `zig build`, `ops`, `attn`, `all`, and `test-bundle` remain full-matrix. Pass `-Dpython=<path>` when PyTorch is not in `python3`, and pass `-Dforce` to bypass cached GPU results.
- After rebuilding the local self-hosted `zig` compiler in `../zig` without changing its commit version string, set fresh `ZIG_GLOBAL_CACHE_DIR` and `ZIG_LOCAL_CACHE_DIR` so Zig does not reuse stale PTX or cubins.

## Triggers

- Before adding or renaming any operator, `DeviceModule`, kernel symbol, or test or benchmark case, read [docs/op-naming.md](docs/op-naming.md). Verify verb-first dataflow order (`<verb>[_<format>][_<fusion>...][_<layout|axis>][_<dir>][_fast_accum]`, for example `_glu_silu_quantize`, `_glu_gelu_tanh_quantize`, `glu_silu_bwd`, trailing `_fast_accum`, and no `_glu` plus `_swiglu` stutter).

## Registration and test architecture

### Kernel registration

[zig/configs/catalog.zig](zig/configs/catalog.zig) owns family membership, host and case paths, dependency edges and ABI order. Append a public op to `registered_ops`. The suffix of `operators` binds `gemm_glu_quantize_views` without a second standalone case set. Keep existing indices stable. The build generates `ops_index.zig` and `cases_index.zig` and derives reference inputs and cubin dependencies from this catalog.

1. Define the kernel parameter struct in the family config with plain Zig pointers (`[*]const T`, `[*]T`, `[*]allowzero ...`, explicit `align(N)` where stricter than the element alignment) and [TensorMap](zig/configs/kernel_abi.zig). Define a specialization key with a symbol and a device body. Put the key, `KernelAbi`, block policy, and `LaunchMeta` in a [KernelSpec](zig/configs/device_module.zig). Group at most 16 entries in each `DeviceModule` and declare its device package imports. GEMM, attention, and convolution use `zig/configs/gemm/`, `zig/configs/attn/`, and `zig/configs/conv/`.
2. Implement the device body in `zig/kernels/`. [export_entry.zig](zig/kernels/export_entry.zig) exports every specialization using `kernel_abi.Entry`, which projects plain Zig pointers to `addrspace(.global)` device pointers and preserves addresses of by-value tensor map parameters.
3. Implement `Params`, `Exec`, `layouts`, `plan`, and `run` in `zig/host/ops/`. Select with typed `device_table.slot(Key)` handles (`device_table.Slots(...)`) and submit with `ctx.launch`. Use the named `host` module and declare inter-family imports in `family_deps`. Only `run` has CUDA capabilities. Follow [the host runtime guide](docs/host-architecture.md) and [binding rules](docs/pytorch-bindings.md) for workspace policies, dimensions, and generated allocators.

### Test registration

Define `<op>_cases` in `tests/cases/<family>.zig` as `KernelCase(Op.Params)` entries. Include shape and input rules, output tolerances, at least one benchmark, and dynamic groups where applicable. Add a `ref_<op>` in `tests/torch/reference/<family>.py` and dispatch the public API in `tests/torch/runner.py`. Colocate CPU tests with the family. Keep cross-family, catalog, and ABI checks in [tests/host_tests.zig](tests/host_tests.zig). Run `zig build test-host` for these checks and the negative compilation tests.

### Cached PyTorch reference system

`zig build test` separates reference generation from GPU execution through a per-operator, content-addressed cache in [build.zig](build.zig).

**Shared deterministic inputs.** Both [tests/gpu_runner.zig](tests/gpu_runner.zig) and [tests/torch/runner.py](tests/torch/runner.py) reconstruct bit-identical inputs from the same `KernelCase` spec. They call `zigfa.randn`, which uses `Philox4x32-10` with bit-exact CPU and GPU output, keyed by length-prefixed SHA-256 `randnKey(op, case_id, field, seed_epoch)` from [tests/hash_keys.zig](tests/hash_keys.zig). Quantized FP8 and MXFP8 input pairs quantize one parent tensor per `parent_id` with `zigfa.quantize_*` using `refgen_cubins_wf`, which stages only `randn_sm80` and quantize cubins so edits to other kernels never invalidate references.

**Three-stage cached DAG.** [build.zig](build.zig) runs three cached stages:

1. `dump_json --op=<op>` serializes `tests/cases/<family>.zig` to `<op>.cases.json` and computes `ref_cache_key` as `SHA256(op, case_id, canonical_inputs_outputs_json, "v1")`.
2. A single warm `python -m tests.torch generate-refs` batch (one process on single-GPU hosts, or sharded one worker per visible GPU on multi-GPU hosts) executes `tests.torch.reference.<family>.ref_<op>` and writes `<out-dir>/<ref_cache_key>/meta.json` plus `<field>.bin` tensors, backed by persistent per-case caching in `.zig-cache/torch-refs`. `build.zig` tracks matched reference Python files, `libzigfa.so`, and `refgen_cubins_wf` as inputs. Under `zig build test-bundle -Dbundle-bitwise-hashes-only`, `.bitwise` outputs store only their SHA-256 digests in `meta.json`.
3. `gpu_runner verify --op=<op>` runs `__tvm_ffi_<op>` against a minimal per-operator cubin set (`op_cubins_wf` built by `opNeedsCubin`), compares outputs in [tests/ref_compare.zig](tests/ref_compare.zig) using the SHA-256 fast path for `.bitwise` outputs or `.bin` data for ULP and `atol` or `rtol` tolerances, and writes `<op>.result.json` for `gpu_runner report-tests`.

**Warm PyTorch execution, invalidation, and bundles.** All PyTorch entrypoints (`generate-refs`, `test-bindings` in `zig build test-torch`, and `bench-baselines`) follow the warm 1-process-per-GPU model to avoid repeated Python, CUDA, and Inductor pool startup while keeping per-case and per-operator caches in `.zig-cache/torch-refs` and `.zig-cache/torch-bindings`. `build.zig` folds `nvidia-smi` output (`gpu_stamp`) into Stage 3 and `test-torch` arguments so GPU or driver changes invalidate cached results. Concurrent CUDA steps serialize on `.zig-cache/gpu.lock` with `flock`. `zig build test-bundle` packages `gpu_runner`, `libzigfa.so`, full-matrix cubins, and generated references into `zig-out/test-bundle/` for remote GPU runs without Python.

## Rule table

| Rule | Enforced by |
| --- | --- |
| Never dispatch GPU epilogues, activations, or scale formats dynamically with `inline else` or runtime ABI flags. Specialize at compile time in `zig/configs/` and dispatch in `zig/host/ops/`. | Compile-time `@compileError` in [zig/configs/kernel_abi.zig](zig/configs/kernel_abi.zig) and code review |
| Mark compile-time predicates and helpers (`if (comptime ...)`, `comptime ShuffleClamp.fromWidth(...)`, `comptime builtin.optimize.runtimeSafety()`) explicitly in GPU code because stage2 NVPTX (`-fno-llvm`) does not fold runtime calls. | Code review and stdlib fixes in `std.nvptx` and `std.safety` |
| Keep every `DeviceModule` at `<= 16` kernels by splitting heavy families across device modules so Zig and `ptxas` parallelize across cores. | Compile-time `@compileError` in [zig/configs/device_module.zig](zig/configs/device_module.zig) (`max_kernels_per_module = 16`) |
| Follow the [docs/op-naming.md](docs/op-naming.md) verb-first dataflow grammar and derive host lookup names from `zig/configs/` builders. | Trigger above and case-ID checks in [tests/host_tests.zig](tests/host_tests.zig) |
| Keep `build.zig`, `setup.py`, and `pyproject.toml` full-matrix. Never add kernel-slicing build flags or non-ABI `ZIGFA_*` environment variables. | Code review |
| Do not wrap single `std.nvptx` calls in one-line pass-through helpers such as `GpuMath`. Call `std.nvptx` directly so behavior stays explicit. | Code review |
| Do not use `std.posix` ([ziglang/zig#31694](https://codeberg.org/ziglang/zig/issues/31694)). Use `std.Io`, `std.c`, or direct OS APIs instead. | Code review |
| Manage [build.zig.zon](build.zig.zon) only with `zig fetch` and the Zig CLI. Do not edit it directly. | Code review |
| Keep the repository free of absolute paths, user names, machine or GPU specifics, and process artifacts such as phases, review threads, chat sessions, and work logs. | Code review |
| Run `zig fmt` on touched `.zig` files, and cite the PTX ISA section for non-obvious PTX or memory-model rules. | Code review |

## VCS

This repository uses colocated `jj`. Use `jj` for VCS mutations, describe changes with `jj describe`, and do not push without explicit approval.
