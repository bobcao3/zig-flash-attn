# Host runtime and kernel selection

Eager callers, compiled PyTorch graphs and direct TVM FFI clients use the same Zig selection and launch code. The shared library loads CUDA on demand.

## Registration

[The catalog](../zig/configs/catalog.zig) connects each family to its device modules, host source, case source and family dependencies. Its operator array fixes ABI order. The generated `ops_index.zig` imports family modules. [root.zig](../zig/host/root.zig) resolves names against that index and exposes `all_ops` for tests and `bindings` for the shared library and Python generator. The additional two-view GLU binding follows the 30 tested operators. The generated `cases_index.zig` selects each family's `<op>_cases` using the same metadata.

| Location | Responsibility |
| --- | --- |
| [configs/contract.zig](../zig/configs/contract.zig) | Device packages, modules, launch records, specialization keys and typed slots |
| [configs/wire.zig](../zig/configs/wire.zig) | Host values, NVPTX entry parameters and body arguments |
| [kernels/export_entry.zig](../zig/kernels/export_entry.zig) | Shared export loop for one selected module |
| [host/cdylib.zig](../zig/host/cdylib.zig) | Binding instantiation and C exports |
| [runtime/framework.zig](../zig/host/runtime/framework.zig) | The named `host` module visible to family implementations |
| [runtime/catalog.zig](../zig/host/runtime/catalog.zig) | Device resources, launch geometry and dense module and kernel tables |
| [runtime/bind.zig](../zig/host/runtime/bind.zig) and [layout.zig](../zig/host/runtime/layout.zig) | ABI conversion, layout evaluation, validation and execution |
| [runtime/context.zig](../zig/host/runtime/context.zig) | Stream-bound operations available to `run` |
| [ops/](../zig/host/ops/) | Family selectors, operator contracts and unit tests |

The build gives each family a module root with `configs`, `host` and the imports in `family_deps`. Relative imports cannot traverse into runtime internals. Elementwise, normalization, quantization, activations and MoE each occupy a single file. GEMM and attention use subdirectories with a root for shared helpers, a selection file and operator files.

## Device contracts

A `DeviceModule` describes one cubin, its package imports and up to 16 kernels. Each kernel has a domain key, a parameter contract and a launch record. The key identifies a specialized body and its exported symbol. The block policy selects the required thread count, an upper bound, or no fixed bound. Register limits and cluster dimensions are independent. Attention keys include source, variant, head dimension and kernel role, so the same entry name can appear in different cubins.

Use `wire.Read`, `Write`, optional or keyed pointers for memory operands and `wire.TensorMap` for tensor maps. Host pointers are integer addresses. The device projection supplies typed pointers and the body receives addresses of by-value map parameters. The generated entry elides unused parameters up to the 48-argument limit. PTX ISA §5.1.6.1 describes kernel parameter space.

The host uses `types.slot(Key)` to obtain a member of `Slots(Contract)`. Its exhaustive enum contains only the global kernel IDs for that contract. The launch argument type is derived from this slot. Attention first selects a module and role, then narrows its kernel ID to the matching contract and supplies arguments by field name. The runtime resolves the symbol from the same inventory used to build the cubin.

## Executing an operator

1. `BindOp` decodes `Params`, resolves the device and obtains the stream workspace once. A CPU tensor is accepted only for operators declaring `supports_cpu`. The CPU random generator uses the same seed derivation and conversions as the GPU implementation.
2. `layouts(eval, args)` describes shapes, dtypes, optional outputs and strides. The Python emitter uses symbolic extents. Full CPU evaluation answers allocation and workspace queries. Live execution uses `.validate_outputs_only` to validate caller buffers and skip device workspace computation. Attention output rows may be padded when the last axis is contiguous.
3. `plan(env, p)` uses concrete tensors, a device profile and a workspace address and byte count. It checks feasibility before scoring candidates. It returns an `Exec`, a typed error, or `null` for a no-op. Empty routing can still require a clear operation. Planning does no I/O.
4. `run(ctx, p, exec)` submits work on the caller's stream. Context methods launch a kernel, initialize scratch, encode tensor maps, query occupancy and invoke another op. Live occupancy can refine forward attention schedules. The same selection code handles synthetic and live inputs.

Use `host.Dim` for scalar extents. Closed integer enums generate allocator branches automatically. Override `workCounts` for nonzero FLOPs or specialized traffic. [The binding reference](pytorch-bindings.md) documents ownership, device streams, ABI types and Python registration.

## Workspace and scheduling

An explicit workspace tensor takes precedence over the per-stream binding, which takes precedence over the device default. The default budget is zero. [workspace.zig](../zig/host/runtime/workspace.zig) manages caller-owned slices. The runtime allocates no device memory on the launch path. Metadata prepared by an earlier op is passed back as a read-only tensor.

A workspace policy provides `exactBytes` for a device query and `boundBytes` for symbolic allocation and numerical CPU checks. Allocation can succeed with no workspace on an architecture lacking a native kernel. Concrete planning rejects an unsupported launch. A caller can supply a smaller budget when another valid schedule fits. Forward attention aligns the base to 256 bytes and subtracts the lost prefix before selection. Backward attention can use a lower-scratch schedule.

## Driver state

[device.zig](../zig/host/runtime/device.zig) caches compute capability, SM count, memory limits and resource properties. [registry.zig](../zig/host/runtime/registry.zig) finds cubins relative to the library or the configured directory and loads them in the owning primary context. The per-device lock protects module loading and increases to dynamic shared memory limits. An acquire load can reuse an already published function with enough shared memory.

[driver.zig](../zig/host/runtime/driver.zig) selects the extended CUDA launch API for cluster or programmatic launch attributes. [tma.zig](../zig/host/runtime/tma.zig) encodes tensor maps for the current launch. Keep [PDL invariants](pdl.md) consistent between selection, launch and the specialized device body.

## Verification

Run `zig build test-host` without a GPU for synthetic device profiles, layout and workspace tests, catalog invariants, AST lints and expected compile failures. Use `zig build host` to regenerate allocators and the library. Build the target cubins with `zig build ops` and `zig build attn`. Verify accuracy and bindings with `zig build test` and `zig build test-torch`.
