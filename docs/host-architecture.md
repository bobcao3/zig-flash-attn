# Host runtime and kernel selection

Eager callers, compiled PyTorch graphs, and direct TVM FFI clients use the same Zig selection and launch code. The shared library loads CUDA on demand.

## Registration

[The catalog](../src/configs/catalog.zig) connects each family to its device modules, host source, case source, and family dependencies. Its operator array fixes ABI order. The generated `ops_index.zig` imports family modules. [root.zig](../src/host/root.zig) resolves names against that index and exposes `all_ops` for tests and `bindings` for the shared library and Python generator. The additional two-view GLU binding follows the 34 tested operators. The generated `cases_index.zig` selects each family's `<op>_cases` using the same metadata.

| Location | Responsibility |
| --- | --- |
| [configs/device_module.zig](../src/configs/device_module.zig) | Device packages, `DeviceModule`, `KernelSpec`, `LaunchMeta`, and typed `Slots` |
| [configs/kernel_abi.zig](../src/configs/kernel_abi.zig) | Native Zig pointer reflection into `HostArgs`, `DeviceParams`, `BodyArgs`, and `Entry` |
| [kernels/export_entry.zig](../src/kernels/export_entry.zig) | Shared export loop for one selected module |
| [host/cdylib.zig](../src/host/cdylib.zig) | Binding instantiation, `zig_set_profiling_buffer`, and C exports |
| [runtime/framework.zig](../src/host/runtime/framework.zig) | The named `host` module visible to family implementations |
| [runtime/device_table.zig](../src/host/runtime/device_table.zig) | Device resources, launch geometry, and dense module and kernel tables |
| [runtime/bind.zig](../src/host/runtime/bind.zig) and [layout.zig](../src/host/runtime/layout.zig) | ABI conversion, layout evaluation, validation, and execution |
| [runtime/context.zig](../src/host/runtime/context.zig) | Stream-bound operations available to `run` |
| [runtime/profiling.zig](../src/host/runtime/profiling.zig) | Caller-owned profiling capture buffer registry for `-Dprofiling=true` builds |
| [ops/](../src/host/ops/) | Family selectors, operator specs, and unit tests |

The build gives each family a module root with `configs`, `host`, and the imports in `family_deps`. Relative imports cannot traverse into runtime internals. Elementwise, normalization, quantization, activations, and MoE each occupy a single file. GEMM, attention, and convolution use subdirectories with a root for shared helpers, selection logic, and operator files.

## Canonical terminology

Use one name for each concept across configs, kernels, host runtime, and docs:

| Term | Location | Meaning |
| --- | --- | --- |
| `KernelAbi` | `src/configs/` | Parameter struct for one specialized kernel entry point, using plain Zig pointers and `kernel_abi.TensorMap` |
| `DeviceModule` | `src/configs/device_module.zig` | One compiled cubin unit, its package imports, target architectures, and at most 16 `KernelSpec` entries |
| `KernelSpec` | `src/configs/device_module.zig` | One kernel entry: domain `Key`, `KernelAbi`, block policy, register and cluster limits, and `LaunchMeta` |
| `LaunchMeta` | `src/configs/device_module.zig` | Compile-time launch geometry (`threads`, `shared_bytes`, tile sizes, stages, splits) |
| `HostArgs` | `src/configs/kernel_abi.zig` | Host-side argument struct derived from a `KernelAbi` with pointers projected to `u64` |
| `DeviceParams` | `src/configs/kernel_abi.zig` | NVPTX kernel parameter struct with pointers projected into `addrspace(.global)` |
| `Slots` | `src/host/runtime/device_table.zig` | Exhaustive enum of global kernel IDs sharing one `HostArgs` layout |
| `AttnFwdSlot` | `src/host/runtime/device_table.zig` | Typed kernel ID for FlashAttention forward occupancy queries |
| `host.tma` | `src/host/runtime/tma.zig` | Pure TMA tensor-map descriptor constants exported on the `host` module (driver-backed encoders live on `host.Context`) |
| `-Dprofiling=` | `build.zig` | Build option enabling warp-zone profiling in FlashAttention forward cubins and `libzigfa.so` |

## Device modules and kernel ABIs

A `DeviceModule` describes one cubin, its package imports, and up to 16 kernels. Each kernel has a domain key, a `KernelAbi` struct, and a `LaunchMeta` record. The key identifies a specialized device body and its exported symbol. The block policy selects the required thread count, an upper bound, or no fixed bound. Register limits and cluster dimensions are independent. Attention keys include source, variant, head dimension, and kernel role, so the same entry name can appear in different cubins.

Declare device memory operands directly as plain Zig pointer types (`[*]const T`, `[*]T`, `[*]allowzero const T`, `[*]allowzero T`, with explicit `align(N)` where the kernel needs stricter alignment than the element type) and use `kernel_abi.TensorMap` for TMA descriptors. Use generic `fn Abi(comptime ...) type` functions with a canonical `*Host` alias (`kernel_abi.HostArgs(Abi(...))`) when specializations share a host ABI shape while differing in pointer element types or nullability. `kernel_abi.pointerAlign(P, field)` exposes device pointer alignment to host validators. `kernel_abi.Entry` generates the NVPTX kernel entry, projects pointer fields into `addrspace(.global)`, and passes addresses of by-value tensor map parameters to the body. PTX ISA 5.1.6.1 describes kernel parameter space.

The host calls `device_table.slot(Key)` to obtain a member of `device_table.Slots(KernelAbi)`. Its exhaustive enum contains only the global kernel IDs matching `HostArgs(KernelAbi)`. The launch argument type is derived directly from that slot. Attention selects a module and role, narrows the kernel ID to the matching `KernelAbi`, and supplies arguments by field name. The runtime resolves the symbol from the same inventory used to build the cubin.

## Executing an operator

1. `BindOp` decodes `Params`, resolves the device, and obtains the stream workspace once. A CPU tensor is accepted only for operators declaring `runCpu`. The CPU random generator uses the same seed derivation and conversions as the GPU implementation.
2. `layouts(eval, args)` describes shapes, dtypes, optional outputs, and strides. The Python emitter uses symbolic extents. Full CPU evaluation answers allocation and workspace queries. Live execution uses `.validate_outputs_only` to validate caller buffers and skip device workspace computation. Attention output rows may be padded when the last axis is contiguous.
3. `plan(env, p)` uses concrete tensors, a `DeviceInfo`, and a workspace address and byte count. It checks feasibility before scoring candidates. It returns an `Exec`, a typed error, or `null` for a no-op. Empty routing can still require a clear operation. Planning performs no CUDA I/O.
4. `run(ctx, p, exec)` submits work on the caller's stream. Context methods launch a kernel, initialize scratch, encode tensor maps, query occupancy, read the caller-owned profiling buffer (`ctx.profilingBuf()`), and invoke another op. Live occupancy can refine forward attention schedules. The same selection code handles synthetic and live inputs.

Use `host.Dim` for scalar extents. Closed `enum(i64)` fields generate allocator branches automatically. Override `workCounts` for nonzero FLOPs or specialized traffic. [The binding reference](pytorch-bindings.md) documents ownership, device streams, ABI types, and Python registration.

## Workspace and scheduling

An explicit workspace tensor takes precedence over the per-stream binding, which takes precedence over the device default. The default budget is zero. [workspace.zig](../src/host/runtime/workspace.zig) manages caller-owned slices. The runtime allocates no device memory on the launch path. Metadata prepared by an earlier op is passed back as a read-only tensor.

### Counters shared by thread blocks

Use [counter.zig](../src/hw/base/counter.zig) for counter updates and flags shared by blocks. Keep the block barriers and fences that publish partial results at the call site. In host code, call `ctx.counters(.memset, count, planned_addr)` for workspace counters. A zero count returns address zero. Otherwise the complete array must fit at its planned address in temporary storage, even when a launch can skip the clear.

Only SM89 MXFP8 Stream-K launches can request `.reuse_sm89_mxfp8`. The last block contributing to each split tile already resets its counter. The device atomic orders access to the partial sums. A zero counter does not signal that the kernel has finished reading them.

`zig_set_workspace_with_counters(device_id, stream, counter_stream, ptr, bytes, allocation_bytes)` registers one allocation. The first `bytes` remain available for temporary storage. The next 16-byte boundary begins an array of 1,024 unsigned 32-bit counters. The caller must provide the true allocation size, zero this array on `counter_stream` before first use, and keep it inaccessible through other tensors and workspaces. A null `stream` sets the device default. A stream override must match `counter_stream`.

Each eligible launch starts at the same counter address. CUDA stream order prevents overlap. There is no ring buffer or host release call. Explicit tensors, nested calls, other streams, the per-thread default stream handle, and requests larger than the array use a full clear in temporary storage. Serialize all uses of a shared workspace, including graph replays. Use separate allocations for concurrent work.

### Workspace size

A workspace policy provides `exactBytes` for a device query and `boundBytes` for symbolic allocation and numerical CPU checks. Allocation can succeed with no workspace on an architecture lacking a native kernel. Concrete planning rejects an unsupported launch. A caller can supply a smaller budget when another valid schedule fits. Forward attention aligns the base to 256 bytes and subtracts the lost prefix before selection. Backward attention can use a lower-scratch schedule.

## Driver state

[device.zig](../src/host/runtime/device.zig) caches compute capability, SM count, memory limits, and resource properties. [registry.zig](../src/host/runtime/registry.zig) finds cubins relative to the library or the configured directory, retains the owning primary context safely, and validates `profile_zones` parity at module load time (`ProfilingAbiMismatch` when host and cubin profiling modes disagree). The per-device lock protects module loading and increases to dynamic shared memory limits. An acquire load reuses an already published function with enough shared memory.

[driver.zig](../src/host/runtime/driver.zig) selects the extended CUDA launch API for cluster or programmatic launch attributes and requires `cuModuleGetGlobal_v2` for profiling ABI verification. [tma.zig](../src/host/runtime/tma.zig) encodes tensor maps for the current launch. Keep [PDL invariants](pdl.md) consistent between selection, launch, and the specialized device body.

## Verification

Run `zig build test-host` without a GPU for synthetic device checks, layout and workspace tests, and catalog invariants, and `zig build test-errors` for negative compile-error tests. Use `zig build host` to regenerate allocators and `libzigfa.so`. Build target cubins with `zig build ops` and `zig build attn`. Verify accuracy and PyTorch bindings with `zig build test` and `zig build test-torch`, which run PyTorch in a warm 1-process-per-GPU model and default to the local GPU SM when `-Dsm` is omitted.
