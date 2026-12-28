# Agent rules

`zig-flash-attn` compiles pure-Zig NVIDIA GPU kernels with the self-hosted NVPTX backend and runs them through one pure-Zig shared library, `libzigfa.so`. Use [README.md](README.md) for the build-step and target-architecture tables, [docs/host-architecture.md](docs/host-architecture.md) for `zig/host/` runtime design, [docs/pytorch-bindings.md](docs/pytorch-bindings.md) for `BindOp` and PyTorch ABI rules, [docs/op-naming.md](docs/op-naming.md) for canonical naming, and [docs/pdl.md](docs/pdl.md) for PDL invariants.

## Commands

Run these commands from the repository root:

- Pure-CPU invariants and AST lints without a GPU or Python use `zig build test-host`.
- Single-target kernel iteration uses `zig build ops -Dsm=<target>` or `zig build attn -Dsm=<target>`. Omit `-Dsm` to assemble all default targets.
- GPU accuracy and PyTorch binding verification use `zig build test -Dfilter=<op_or_family>` and `zig build test-torch -Dfilter=<op_or_family>`. Pass `-Dpython=<path>` when PyTorch is not in `python3`, and pass `-Dforce` to bypass cached GPU results.
- After rebuilding the local self-hosted `zig` compiler in `../zig` without changing its commit version string, set fresh `ZIG_GLOBAL_CACHE_DIR` and `ZIG_LOCAL_CACHE_DIR` so Zig does not reuse stale PTX or cubins.

## Triggers

- Before adding or renaming any operator, `ops.Module`, kernel symbol, or test or benchmark case, read [docs/op-naming.md](docs/op-naming.md). Verify verb-first dataflow order (`<verb>[_<format>][_<fusion>...][_<layout|axis>][_<dir>][_fast_accum]`, for example `_glu_silu_quantize`, `_glu_gelu_tanh_quantize`, `glu_silu_bwd`, trailing `_fast_accum`, and no `_glu` plus `_swiglu` stutter).

## Registration and test architecture

### Kernel registration

Device kernels register through two compile-time inventories that both [build.zig](build.zig) and [zig/host/select/types.zig](zig/host/select/types.zig) read directly.

**Operator kernels.** Register non-attention GPU kernels in four steps:

1. Declare the host-to-device argument struct and its `abi.Kind` tag in [zig/configs/ops/abi.zig](zig/configs/ops/abi.zig).
2. Declare kernel launch records (including `.abi`), symbol-name builders, and `ops.Module` slices in `zig/configs/ops/<family>.zig`, splitting modules with `module.variant` to stay at most 16 kernels per module. Register the source in `Source` in [zig/configs/ops/root.zig](zig/configs/ops/root.zig).
3. Export each specialized entry point in `zig/kernels/exports/<arch>/<module>.zig`. Switch on `build_options.variant`, instantiate `abi.Exporter(configurations.modules[idx]).init()`, call `exporter.exportKernel(AbiStruct, &entry, name)` for every kernel, and finish with `exporter.finish()` to verify exact module membership, ABI struct parity, and launch thread bounds at compile time.
4. Let `buildOps` in [build.zig](build.zig) compile each entry in `configs.ops.modules` into `zig-out/cubin/<module.name>.cubin` and `ops.manifest`. [zig/host/select/types.zig](zig/host/select/types.zig) derives `ops_modules` and `ops_kernels` from the same table so selectors mint typed `types.Kernel(AbiStruct)` handles via `types.kernel(source, name)` and launchers invoke them through `registry.launch` or `registry.launchWithSmem`.

**FlashAttention kernels.** Register attention kernels in three steps:

1. Add tiling or specialization variants in `zig/configs/{sm80,sm90,sm100,sm120,inter_sequence}.zig`, and wire `Source`, `variants`, and `launch` in [zig/configs/manifest.zig](zig/configs/manifest.zig).
2. Export entry points in `zig/kernels/exports/<arch>/flash_*.zig`, parameterized by `build_options.head_dim` and `build_options.variant`.
3. Let `buildAttn` in [build.zig](build.zig) and `attn_modules` in [zig/host/select/types.zig](zig/host/select/types.zig) derive `cubin/<source><variant>_hd<d>.cubin`, `kernels.manifest`, and host lookup tables from `configs.Source`, `headDims`, and `variants`.

**Host C ABI and PyTorch registration.** Define each operator's `BindOp` struct in `zig/host/launch/` and list it once in [zig/host/abi/ops_table.zig](zig/host/abi/ops_table.zig). Follow [docs/host-architecture.md](docs/host-architecture.md) and [docs/pytorch-bindings.md](docs/pytorch-bindings.md) for `select/`, `BindOp`, and `_output_allocators.py` generation.

### Test registration

Define test and benchmark cases as `KernelCase(Op.Params)` entries in `tests/cases/<family>.zig`. Each case types directly against the operator's `Params` struct and specifies shapes, `InitRule` input generators, per-output `Tolerance`, optional `dynamic_group` for dynamic-shape AOTInductor tests, and `benchmark`.

When adding a new operator to [zig/host/abi/ops_table.zig](zig/host/abi/ops_table.zig), register it in five test sites:

1. Add the operator to `familyForOp` and `casesForOp` in [tests/cases/root.zig](tests/cases/root.zig).
2. Add the operator to `opCases` in [tests/dump_json.zig](tests/dump_json.zig), which `dump_json`, `gpu_runner`, and `report_gen` share.
3. Add the operator to `registered_ops` in [build.zig](build.zig), and update `opNeedsCubin` if you add a new family.
4. Implement `ref_<op>` in `tests/torch/reference/<family>.py` and dispatch in `_invoke_public_op` in [tests/torch/runner.py](tests/torch/runner.py).
5. Add CPU layout, workspace-bound, and selector tests in [tests/host_tests.zig](tests/host_tests.zig). Existing checks in `zig build test-host` already verify that every entry in `ops_table.all_ops` has cases, at least one benchmark case, unique canonical case IDs, and required `BindOp` declarations.

### Cached PyTorch reference system

`zig build test` separates reference generation from GPU execution through a per-operator, content-addressed cache in [build.zig](build.zig).

**Shared deterministic inputs.** Both [tests/gpu_runner.zig](tests/gpu_runner.zig) and [tests/torch/runner.py](tests/torch/runner.py) reconstruct bit-identical inputs from the same `KernelCase` spec. They call `zigfa.randn`, which uses `Philox4x32-10` with bit-exact CPU and GPU output, keyed by length-prefixed SHA-256 `randnKey(op, case_id, field, seed_epoch)` from [tests/hash_keys.zig](tests/hash_keys.zig). Quantized FP8 and MXFP8 input pairs quantize one parent tensor per `parent_id` with `zigfa.quantize_*` using `refgen_cubins_wf`, which stages only `randn_sm80` and quantize cubins so edits to other kernels never invalidate references.

**Three-stage cached DAG.** For each matched operator, [build.zig](build.zig) runs three cached stages:

1. `dump_json --op=<op>` serializes `tests/cases/<family>.zig` to `<op>.cases.json` and computes `ref_cache_key` as `SHA256(op, case_id, canonical_inputs_outputs_json, "v1")`.
2. `python -m tests.torch generate-refs` executes `tests.torch.reference.<family>.ref_<op>` and writes `<out-dir>/<ref_cache_key>/meta.json` plus `<field>.bin` tensors. `build.zig` tracks each family's reference Python files, `libzigfa.so`, and `refgen_cubins_wf` as inputs so Zig caches references per operator. Under `zig build test-bundle -Dbundle-bitwise-hashes-only`, `.bitwise` outputs store only their SHA-256 digests in `meta.json`.
3. `gpu_runner verify --op=<op>` runs `__tvm_ffi_<op>` against a minimal per-operator cubin set (`op_cubins_wf` built by `opNeedsCubin`), compares outputs in [tests/ref_compare.zig](tests/ref_compare.zig) using the SHA-256 fast path for `.bitwise` outputs or `.bin` data for ULP and `atol` or `rtol` tolerances, and writes `<op>.result.json` for `gpu_runner report-tests`.

**Invalidation, locking, and bundles.** `build.zig` folds `nvidia-smi` output (`gpu_stamp`) into Stage 3 and `test-torch` arguments so GPU or driver changes invalidate cached results. Concurrent CUDA steps serialize on `.zig-cache/gpu.lock` with `flock`. `zig build test-bundle` packages `gpu_runner`, `libzigfa.so`, cubins, and generated references into `zig-out/test-bundle/` for remote GPU runs without Python.

## Rule table

| Rule | Enforced by |
| --- | --- |
| Never dispatch GPU epilogues, activations, or scale formats dynamically with `inline else` or runtime ABI flags. Specialize at compile time in `zig/configs/ops/` and dispatch in `zig/host/select/`. | Compile-time `@compileError` in [zig/configs/ops/abi.zig](zig/configs/ops/abi.zig) and `std.zig.Ast` lint in [tests/host_tests.zig](tests/host_tests.zig) |
| Mark compile-time predicates and helpers (`if (comptime ...)`, `comptime ShuffleClamp.fromWidth(...)`, `comptime builtin.optimize.runtimeSafety()`) explicitly in GPU code because stage2 NVPTX (`-fno-llvm`) does not fold runtime calls. | Scope-aware `std.zig.Ast` lint in [tests/host_tests.zig](tests/host_tests.zig) and stdlib fixes in `std.nvptx` and `std.safety` |
| Keep every `ops.Module` at `<= 16` kernels by splitting heavy families with `module.variant` and `build_options` so Zig and `ptxas` parallelize across cores. | Compile-time `@compileError` on `ops.modules` in [zig/configs/ops/root.zig](zig/configs/ops/root.zig) (`max_kernels_per_module = 16`) |
| Follow the [docs/op-naming.md](docs/op-naming.md) verb-first dataflow grammar and derive host lookup names from `zig/configs/ops/` builders. | Trigger above and legacy-token and case-ID checks in [tests/host_tests.zig](tests/host_tests.zig) |
| Keep `build.zig`, `setup.py`, and `pyproject.toml` full-matrix. Never add kernel-slicing build flags or non-ABI `ZIGFA_*` environment variables. | `std.zig.Ast` `b.option` allowlist in [tests/host_tests.zig](tests/host_tests.zig) |
| Do not wrap single `std.nvptx` calls in one-line pass-through helpers such as `GpuMath`. Call `std.nvptx` directly so behavior stays explicit. | Code review |
| Do not use `std.posix` ([ziglang/zig#31694](https://codeberg.org/ziglang/zig/issues/31694)). Use `std.Io`, `std.c`, or direct OS APIs instead. | Code review |
| Manage [build.zig.zon](build.zig.zon) only with `zig fetch` and the Zig CLI. Do not edit it directly. | Code review |
| Keep the repository free of absolute paths, user names, machine or GPU specifics, and process artifacts such as phases, review threads, chat sessions, and work logs. | Code review |
| Run `zig fmt` on touched `.zig` files, and cite the PTX ISA section for non-obvious PTX or memory-model rules. | Code review |

## VCS

This repository uses colocated `jj`. Use `jj` for VCS mutations, describe changes with `jj describe`, and do not push without explicit approval.
