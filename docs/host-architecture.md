# Host runtime and kernel selection

This reference specifies the planned host runtime under `zig/host/` for `libzigfa.so`. All callers use the same host runtime through Apache TVM FFI (`__tvm_ffi_<op>`), including C, Rust, JAX, CuPy, Zig, and PyTorch.

For PyTorch integration on top of this runtime, see [the PyTorch bindings reference](pytorch-bindings.md). For non-attention operator naming and interface conventions, see [the operator naming reference](op-naming.md).

## Keep dispatch and heuristics in Zig

Put all SM-architecture checks, tile selection, split-K heuristics, and kernel lookup in Zig. Do not place kernel selection in Python or any other frontend binding.

- Every caller that enters through `__tvm_ffi_<op>` runs the same constraints, selector, and launch plan.
- TorchInductor with `cpp_wrapper=True` and AOTInductor `.pt2` packages call `libzigfa.so` directly with runtime shapes and skip Python per op. Keeping selection in Zig handles dynamic shapes with zero frontend guards or recompilations.
- Host selectors import `zig/configs/root.zig` directly (`variants`, `launch`, `ops.modules`, `rms_norm.sizesOf`, tile dimensions, `shared_bytes`, and `maxWidth`). You do not duplicate tiling tables or parse manifests in another language.
- `build.zig` and every NVPTX device kernel import `zig/configs/`. Placing runtime heuristics in `zig/host/select/`, which imports `zig/configs/` read-only, lets you tune thresholds by rebuilding only `libzigfa.so` without recompiling PTX or cubins.

## Planned source tree and import order

The device directories (`zig/configs/`, `zig/hw/`, `zig/attn/`, and `zig/kernels/`) already exist at the repository root. The `zig/host/` directory below is the planned layout for `libzigfa.so`.

```text
zig/
├── configs/                 # Compile-time kernel inventory and Launch specs (device and host)
├── hw/                      # Device-only PTX, MMA, TMA, and barrier code (imports configs/)
├── attn/                    # Device-only attention blocks and schedulers (imports configs/ and hw/)
├── kernels/                 # Device-only NVPTX entry points built into cubin/<name>.cubin
└── host/                    # Host-only libzigfa.so (imports configs/, never hw/, attn/, or kernels/)
    ├── select/              # Pure heuristics and launch planning (no CUDA or framework deps)
    │   ├── types.zig        # DeviceInfo, KernelId, ModuleId, and LaunchPlan
    │   ├── attn.zig         # FlashAttention forward, backward, and inter-sequence selectors
    │   ├── gemm.zig         # SM80, SM89, SM90, SM100, and SM120 GEMM and decode selectors
    │   ├── moe.zig          # Grouped GEMM, dispatch and combine selectors
    │   ├── norm.zig         # Dense and packed RMSNorm and QK-RMSNorm-RoPE selectors
    │   ├── quantize.zig     # FP8 and MXFP8 quantization selectors
    │   ├── activations.zig  # Standalone activation / GLU quantization and backward selectors
    │   └── elementwise.zig  # Elementwise selectors
    ├── cuda/                # CUDA Driver API runtime (libcuda.so.1 loaded with dlopen and dlsym)
    │   ├── driver.zig       # Dynamic libcuda.so.1 symbols
    │   ├── device.zig       # Per-device cached DeviceInfo
    │   ├── registry.zig     # Per-device lazy CUmodule and CUfunction cache indexed by KernelId
    │   └── tma.zig          # Stack CUtensorMap encoding helpers
    ├── launch/              # Cohesive BindOp structs (Params, outputLayouts, workCounts, launch)
    │   ├── attn.zig
    │   ├── gemm.zig
    │   ├── moe.zig
    │   ├── norm.zig
    │   ├── quantize.zig
    │   ├── activations.zig
    │   └── elementwise.zig
    ├── abi/                 # External C ABI exports and layout evaluation
    │   ├── tensor_layout.zig # Pure CPU HostLayoutEvaluator, WorkCounts, deviceWorkspace, enum(i64)
    │   ├── bind.zig         # Tensor, MutTensor, CUstream, BindOp, validateOutputBuffers, ExportRegistry
    │   ├── ops_table.zig    # Non-exporting 30-op table shared by libzigfa, codegen, and test runners
    │   └── ops.zig          # libzigfa.so exports (all_ops, zig_op_workspace_bytes, zig_op_work_counts)
    └── tools/
        └── emit_python_allocators.zig # Build-time PythonLayoutEmitter -> src/zigfa/_output_allocators.py
```

Imports inside `zig/host/` follow one strict direction:

- `select/` imports only `std` and `configs`. It contains no CUDA driver symbols, no PyTorch symbols, and no I/O.
- `cuda/` imports only `std`, `configs`, and `select/types.zig`.
- `launch/` imports `std`, `configs`, `select/`, `cuda/`, and the `Tensor`, `MutTensor`, and `CUstream` value types from `abi/bind.zig`.
- `abi/` imports `std` and `launch/`.

No file under `zig/host/` imports `zig/hw/`, `zig/attn/`, or `zig/kernels/`.

## Comptime module and kernel identifiers

Derive dense enum indices directly from `zig/configs/` at compile time. Hot-path lookup then indexes a flat array instead of hashing strings at runtime.

- Each fatbin installed at `cubin/<name>.cubin` by `build.zig` gets a unique comptime `ModuleId`. This covers both attention instances from `configs.Source` and `configs.variants` and operator modules from `configs.ops.modules`.
- Each exported GPU entry point gets a unique comptime `KernelId` that maps to its `ModuleId`, symbol name, and `Launch` record.
- Removing or renaming a kernel variant in `zig/configs/` causes any selector that names it to fail compilation.

```zig
pub const DeviceInfo = struct {
    device_id: i32,
    sm_arch: u32, // 80, 86, 89, 90, 100, or 120
    sm_count: u32,
    max_shared_mem_optin: u32,
    has_tma: bool,
};

pub const LaunchPlan = struct {
    kernel: KernelId,
    grid: [3]u32,
    block: [3]u32,
    cluster: [3]u32 = .{ 1, 1, 1 },
    shared_bytes: u32 = 0,
    l2_swizzle: u32 = 0,
};
```

## Pure heuristic selectors

Write every selector in `zig/host/select/` as a pure function that takes a `DeviceInfo` and a problem struct and returns `!LaunchPlan`:

```zig
pub const RmsNormProblem = struct {
    rows: u64,
    cols: u64,
    x_dtype: Element,
    weight: Operand,
    residual: Operand,
    out_dtype: Output,
};

pub fn selectRmsNorm(dev: DeviceInfo, p: RmsNormProblem) !LaunchPlan {
    // 1. Check architecture and width limits from zig/configs/ops/rms_norm.zig.
    // 2. Pick the smallest Size in rms_norm.sizesOf(opts) where maxWidth() >= p.cols.
    // 3. Compute grid, block, and shared_bytes and return LaunchPlan.
}
```

Follow four rules in every selector:

- Check feasibility before scoring. Return typed Zig errors such as `error.UnsupportedArch`, `error.UnsupportedHeadDim`, `error.WidthExceedsKernelLimit`, or `error.AlignmentRequired` when no compiled kernel fits the problem.
- Do not allocate memory or perform I/O inside a selector.
- Do not read environment variables on the hot path. If a benchmark needs an override, parse it once at initialization into an immutable config struct passed next to `DeviceInfo`.
- Test every selector on CPU. Because `select/` has no CUDA dependency, `zig build test-host` can test every boundary across synthetic `DeviceInfo` profiles (`sm_80`, `sm_89`, `sm_90`, `sm_100`, and `sm_120`) without a GPU.

## CUDA driver runtime

Link `libzigfa.so` only against `libc` and load `libcuda.so.1` at runtime with `dlopen` and `dlsym`.

### Device capability cache

Query `cuDeviceGetAttribute` once per device ordinal in `zig/host/cuda/device.zig`. Guard lazy initialization per device slot with a mutex and an atomic flag, then cache `DeviceInfo` for the life of the process. Query these attributes once:

- `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR` and `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR` (`sm_arch = major * 10 + minor`)
- `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT` (`sm_count`)
- `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` (`max_shared_mem_optin`)

Never query device attributes during a kernel launch.

### Per-device module and function cache

Resolve the `cubin/` directory once relative to `libzigfa.so` using `dladdr` on an internal symbol. Expose `export fn zig_set_cubin_dir(path: [*:0]const u8)` for custom packaging layouts.

Store a `[max_devices]DeviceCache` table in `zig/host/cuda/registry.zig`. Each `DeviceCache` holds `[num_modules]?CUmodule` and `[num_kernels]?CUfunction`. On the first use of a `KernelId` on `device_id`, run these steps in order:

1. Retain and push the device primary context with `cuDevicePrimaryCtxRetain` and `cuCtxPushCurrent`, and pop it on exit with `cuCtxPopCurrent`.
2. Load `cubin/<module>.cubin` with `cuModuleLoad` or `cuModuleLoadData`.
3. Resolve the entry point with `cuModuleGetFunction`.
4. If `launch.shared_bytes` exceeds 48 KiB, set `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` once on the `CUfunction`.
5. Publish the `CUfunction` with a release store so later launches read `cache.funcs[@intFromEnum(id)]` without locking.

### Kernel launch and TMA descriptors

- Call `cuLaunchKernel` in `zig/host/cuda/driver.zig` when `plan.cluster` is `{ 1, 1, 1 }`.
- Call `cuLaunchKernelEx` with `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION` for cluster launches on `sm_90` and later. Add `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` when the kernel requires it.
- Encode `CUtensorMap` descriptors on the stack with `cuTensorMapEncodeTiled` in `zig/host/cuda/tma.zig` right before launch. Never heap-allocate descriptors per launch.

## Workspace and scratch memory

`libzigfa.so` never calls `cuMemAlloc` or `cuMemFree` during op execution. Raw CUDA allocations stall the GPU, bypass caller memory pools such as PyTorch's `CUDACachingAllocator` or JAX's BFC allocator, and break stream-ordered memory safety and graph capture.

- Pass every output tensor and temporary scratch buffer (such as `dq_accum` or split-K partials) as a caller-owned `MutTensor`.
- Some scratch buffers depend on problem geometry or `sm_count`, such as split-K `gemm_decode_reduce` partials or inter-sequence metadata. Declare each workspace buffer through `eval.deviceWorkspace(Policy, policy_args, device)` inside the op's `outputLayouts` function (`Policy.exactBytes` for concrete host sizing and `Policy.boundBytes` for symbolic upper-bound codegen). `ExportRegistry` automatically exports the generic `zig_op_workspace_bytes(op_index, dev_id, flat_args, num_args)` query (and `zig_op_work_counts` for roofline accounting) with no hand-written per-op size exports.
- For reusable prepared metadata (such as `prepare_inter_sequence_metadata`), write into a caller-allocated tensor once and pass it back as a read-only `Tensor`.

## Op launcher sequence

Every launcher in `zig/host/launch/` executes four steps in order:

1. Validate `DLTensor` invariants: CUDA device, matching device ordinals, supported dtypes, rank, shape relations, alignment, and contiguity. Return a typed Zig error on violation.
2. Build the problem struct and call `select.<op>(dev_info, problem)` to get a verified `LaunchPlan`.
3. Fetch the `CUfunction` from `cuda.registry.get(dev_id, plan.kernel)` and pack stack kernel parameter pointers (plus stack `CUtensorMap` descriptors when required).
4. Launch on the caller-provided `CUstream` via `cuda.driver.launch` and return `error.CudaLaunchFailed` on a non-zero `CUresult`.

## Verification checklist

Every new op family in `zig/host/` must pass four checks:

- CPU heuristic tests (`zig build test-host`) cover `select/<family>.zig` across all supported `sm_arch` targets, boundary shapes, optional outputs both present and omitted, and unsupported-config errors.
- Comptime manifest tests confirm every `KernelId` returned by `select/` maps to a `cubin/<name>.cubin` artifact built by `build.zig`.
- `nm -u libzigfa.so` and `zig/host/cuda/driver.zig` show zero `cuMemAlloc` or `cuMemFree` references on op execution paths.
- A minimal C or Zig test invokes `__tvm_ffi_<op>` directly on a non-default `CUstream` with no PyTorch dependency.
