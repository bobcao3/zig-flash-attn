# PyTorch bindings reference

This reference defines the one way to bind Zig CUDA kernels into PyTorch in this repository. Do not add C++ shims, hand-written boxing code, or separate eager dispatch paths.

For the framework-agnostic host runtime under `zig/host/` (`select/`, `cuda/`, `launch/`, cubin caching, and workspace memory rules), see [the host runtime reference](host-architecture.md).

## Build and runtime dependencies

Build one pure-Zig shared library (`libzigfa.so`) with `zig build`, linking only `libc`.

- Write no C++, `pybind11`, Cython, or `torch.utils.cpp_extension` code.
- Do not compile against `libtorch` or CUDA C headers.
- Resolve `libcuda.so.1` and `libtorch.so` at runtime with `dlopen` and `dlsym`.
- Load `libzigfa.so` from Python with `ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)` so TorchInductor (`cpp_wrapper=True`) and AOTInductor (`.pt2`) resolve exported `aoti_torch_cuda_*` symbols with no extra linker flags.
- Depend on no Python runtime package other than `torch`. Define the Apache TVM FFI C ABI structs (`DLTensor` and `TVMFFIAny`) directly in Zig so Python never needs `apache-tvm-ffi`.

## Single source of truth with `BindOp`

Declare each op once as a cohesive Zig struct in `zig/host/launch/` exposing `Params`, `outputLayouts`, `workCounts`, and `launch`, plus optional `layout_branches` and `extent_scalar_fields` declarations when output shapes depend on branch parameters or extent scalars. Register it once in `zig/host/abi/ops_table.zig` (re-exported by `zig/host/abi/ops.zig` via `BindOp(ns, name, Op)`).

From that single op struct, `BindOp`, `ExportRegistry`, and `zig/tools/emit_python_allocators.zig` generate seven artifacts at compile/build time:

- `export fn __tvm_ffi_<op>`, the Apache TVM FFI C ABI entry point.
- `export fn aoti_torch_cuda_zfa_<op>`, the direct TorchInductor and AOTInductor C-shim.
- `fn boxed_zfa_<op>`, the PyTorch Stable C ABI CUDA kernel registered automatically in `zig_register_all_ops`.
- `export fn zig_op_workspace_bytes` and `export fn zig_op_work_counts`, generic host queries driven directly by `Op.outputLayouts` and `Op.workCounts`.
- The PyTorch schema string (`Library.define`) embedded in `zig_ops_manifest()`.
- The C prototype string (`custom_ops_to_c_shims`) embedded in `zig_ops_manifest()`.
- `src/zigfa/_output_allocators.py`, generated during `zig build host` by evaluating `Op.outputLayouts` with `PythonLayoutEmitter` (emitting `allocate_<op>_outputs(...)` with exact eager `query_ws_bytes` and symbolic `not torch.compiler.is_compiling()` upper-bound expressions using `torch.sym_max`/`torch.sym_min` and `torch.uint8` for `.e8m0`).

At runtime, all calls converge on the same launcher:

- PyTorch Eager and Python-wrapper `torch.compile` call `boxed_zfa_<op>`, which calls `__tvm_ffi_<op>`, which calls the Zig launcher.
- `cpp_wrapper=True` and AOTInductor call `aoti_torch_cuda_zfa_<op>` directly, which calls `__tvm_ffi_<op>`, which calls the Zig launcher.
- Non-PyTorch callers call `__tvm_ffi_<op>` directly, which calls the Zig launcher.

`BindOp` enforces five compile-time invariants:

- The PyTorch schema, C-shim declaration, `aoti_torch_cuda_*` signature, `boxed_*` unpacking, and `__tvm_ffi_*` unpacking all come from the same `Params` struct fields.
- `Tensor` and `MutTensor` are distinct Zig types. `BindOp` emits `Tensor(a!)` and `Tensor(b!)?` only for `MutTensor` and `?MutTensor`, and fails compilation if an op has zero mutable outputs.
- `ParamKind.fromZigType` accepts only `Tensor`, `?Tensor`, `MutTensor`, `?MutTensor`, `i64`, `enum(i64)` (validated against enum tags on FFI/C-shim entry), `f64`, and `bool`. Any other type fails compilation.
- Generated `boxed_*` releases every owning `AtenTensorHandle` and optional `StableIValue*` before calling `aoti_torch_check`. Generated `aoti_torch_cuda_*` never deletes borrowed handles.
- Generated names always carry the `<ns>_` prefix and the trailing `void*` C-shim parameter required for `-> ()` ops.

## Op schema and registration rules

- Every op returns `-> ()` and mutates caller-allocated output tensors. Never allocate output tensors in Zig, and never define functional plus `torch.Tag.out` op pairs.
- Express optional returns with `?MutTensor` (`Tensor(b!)?`) on the single op. Do not use dotted `torch.ops` overloads such as `ns::op.default` and `ns::op.with_lse`. In PyTorch, `ExternKernel.set_cpp_kernel_name` drops the overload name on non-`aten` ops (`self.cpp_kernel_name = kernel._schema.name`). Two dotted overloads therefore emit conflicting `extern "C"` declarations for the same `aoti_torch_cuda_<op>` symbol and fail compilation under `cpp_wrapper=True` and AOTInductor. With `?MutTensor`, one schema allocates nothing when `None` and preserves Inductor `std::move` buffer reuse when allocated. The Zig launcher branches on `p.lse != null` on the host to pick a specialized PTX kernel with zero GPU branching.
- Prefix every op name with `<ns>_` (`BindOp` enforces this). `CppWrapperCpu.get_c_shim_func_name` strips the namespace and emits `aoti_torch_cuda_<op_name>`. The prefix prevents collisions with ATen's `aoti_torch_cuda_*` symbols.
- Use only concrete scalar types (`i64`, `f64`, and `bool`). Never use polymorphic `Scalar`, which forces proxy fallback in C-shim codegen.
- Register all schemas, fake implementations, CUDA implementations, and `custom_ops_to_c_shims` entries through the generic `zig_ops_manifest()` bootstrap loop in `_ops.py`.

## C ABI type and ownership mapping

`BindOp` maps each Zig `Params` field across PyTorch schemas, borrowed C-shim parameters, and owning `StableIValue` slots as follows:

| Zig `Params` field | PyTorch schema | `aoti_torch_cuda_*` param (borrowed) | `boxed_*` `StableIValue` slot (owning) |
| --- | --- | --- | --- |
| `Tensor` | `Tensor` | `AtenTensorHandle` (`?*anyopaque`) | Unwrap `ath = @ptrFromInt(stack[i])`. Delete with `aoti_torch_delete_tensor_object`. |
| `MutTensor` | `Tensor(a!)` | `AtenTensorHandle` (`?*anyopaque`) | Unwrap `ath = @ptrFromInt(stack[i])`. Delete with `aoti_torch_delete_tensor_object`. |
| `?Tensor` | `Tensor?` | `?*const AtenTensorHandle` (`null` or `ptr.*`) | Unwrap `sivp: ?*StableIValue = @ptrFromInt(stack[i])`. When non-null, read `ath = @ptrFromInt(sivp.*)`, free `sivp` with `torch_delete_stable_ivalue`, and delete `ath` with `aoti_torch_delete_tensor_object`. |
| `?MutTensor` | `Tensor(b!)?` | `?*const AtenTensorHandle` (`null` or `ptr.*`) | Same unwrap and cleanup as `?Tensor`. |
| `i64` | `int` | `i64` (`int64_t`) | `@bitCast(stack[i])` as `i64`. |
| `f64` | `float` | `f64` (`double`) | `@bitCast(stack[i])` as `f64`. |
| `bool` | `bool` | `i32` (`int32_t`, `0` or `1`) | `stack[i] != 0`. |
| `-> ()` return | `-> ()` | Trailing `_: ?*anyopaque` (`void*`, always `nullptr`) | Write nothing to `stack`. |

### `DLTensor` population in `Abi.fillDL`

- Always set `DLTensor.byte_offset = 0`. `aoti_torch_get_data_ptr` already includes `storage_offset` for sliced views. Adding `storage_offset` again corrupts slices.
- Read `data`, `ndim`, `shape`, `strides`, `dtype`, `device.device_type`, and `device.device_id` exclusively through `aoti_torch_get_*` functions.
- Cache `aoti_torch_device_type_cuda()` and all `aoti_torch_dtype_*()` constants once in `Abi.load`.

## Python API and autograd rules

- Allocate every output tensor and workspace buffer through the generated `allocate_<op>_outputs(...)` helper in `src/zigfa/_output_allocators.py`, then call `torch.ops.zfa.zfa_<op>.default(...)`. Do not hand-write `torch.empty*`, workspace sizing formulas, or symbolic fallbacks in `src/zigfa/{elementwise,norm,quantize,activations,gemm,attn}.py`. Under `torch.compile` and AOTInductor, Inductor lowers `torch.empty` to `empty_strided_cuda` or `aoti_torch_empty_strided` (bypassing `c10::Dispatcher`), reinplaces the mutating op, and reuses dead buffers across op sequences via `std::move`.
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

### Declarative binding engine (`zig/host/abi/bind.zig`)

Write this module once for the repository. Extend the `switch (N)` table in `CShimWrapper` once for each arity you use.

```zig
const std = @import("std");

extern "c" fn dlopen(filename: ?[*:0]const u8, flags: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;

pub const AOTITorchError = i32;
pub const TorchLibraryHandle = ?*anyopaque;
pub const AtenTensorHandle = ?*anyopaque;
pub const StableIValue = u64;
pub const BoxedFn = *const fn ([*]StableIValue, u64, u64) callconv(.c) void;

pub const kDLCPU: i32 = 1;
pub const kDLCUDA: i32 = 2;
pub const kDLInt: u8 = 0;
pub const kDLUInt: u8 = 1;
pub const kDLFloat: u8 = 2;
pub const kDLBfloat: u8 = 4;
pub const kDLBool: u8 = 6;
pub const kDLFloat8_e4m3fn: u8 = 10;
pub const kDLFloat8_e5m2: u8 = 12;
pub const kDLFloat8_e8m0fnu: u8 = 14;

pub const kTVMFFINone: i32 = 0;
pub const kTVMFFIInt: i32 = 1;
pub const kTVMFFIBool: i32 = 2;
pub const kTVMFFIFloat: i32 = 3;
pub const kTVMFFIOpaquePtr: i32 = 4;
pub const kTVMFFIDLTensorPtr: i32 = 7;

pub const DLDevice = extern struct { device_type: i32, device_id: i32 };
pub const DLDataType = extern struct { code: u8, bits: u8, lanes: u16 };
pub const DLTensor = extern struct {
    data: ?*anyopaque,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: ?[*]i64,
    strides: ?[*]i64,
    byte_offset: u64,
};

pub const TVMFFIAny = extern struct {
    type_index: i32,
    zero_padding: u32,
    payload: extern union {
        v_int64: i64,
        v_float64: f64,
        v_ptr: ?*anyopaque,
        v_uint64: u64,
    },
};

/// Distinct wrapper types prevent swapping read-only inputs and mutated outputs.
pub const Tensor = struct { dl: *const DLTensor };
pub const MutTensor = struct { dl: *const DLTensor };
pub const CUstream = ?*anyopaque;

threadlocal var last_err_msg: [*:0]const u8 = "unknown error";

pub const ParamKind = enum {
    tensor,
    opt_tensor,
    mut_tensor,
    opt_mut_tensor,
    int,
    float,
    bool,

    pub fn fromZigType(comptime T: type) ParamKind {
        if (T == Tensor) return .tensor;
        if (T == ?Tensor) return .opt_tensor;
        if (T == MutTensor) return .mut_tensor;
        if (T == ?MutTensor) return .opt_mut_tensor;
        if (T == i64) return .int;
        if (T == f64) return .float;
        if (T == bool) return .bool;
        @compileError("Unsupported op parameter type: " ++ @typeName(T) ++
            " (allowed: Tensor, ?Tensor, MutTensor, ?MutTensor, i64, f64, bool)");
    }

    pub fn CShimType(comptime self: ParamKind) type {
        return switch (self) {
            .tensor, .mut_tensor => AtenTensorHandle,
            .opt_tensor, .opt_mut_tensor => ?*const AtenTensorHandle,
            .int => i64,
            .float => f64,
            .bool => i32,
        };
    }

    pub fn cDeclType(comptime self: ParamKind) []const u8 {
        return switch (self) {
            .tensor, .mut_tensor => "AtenTensorHandle",
            .opt_tensor, .opt_mut_tensor => "AtenTensorHandle*",
            .int => "int64_t",
            .float => "double",
            .bool => "int32_t",
        };
    }
};

pub const Abi = struct {
    const FnInitImpl = *const fn ([*:0]const u8, [*:0]const u8, [*:0]const u8, u32, *TorchLibraryHandle) callconv(.c) AOTITorchError;
    const FnImpl = *const fn (TorchLibraryHandle, [*:0]const u8, BoxedFn, u64) callconv(.c) AOTITorchError;
    const FnAbiVersion = *const fn () callconv(.c) u64;
    const FnGetDataPtr = *const fn (AtenTensorHandle, *?*anyopaque) callconv(.c) AOTITorchError;
    const FnGetDim = *const fn (AtenTensorHandle, *i64) callconv(.c) AOTITorchError;
    const FnGetSizes = *const fn (AtenTensorHandle, *?[*]i64) callconv(.c) AOTITorchError;
    const FnGetStrides = *const fn (AtenTensorHandle, *?[*]i64) callconv(.c) AOTITorchError;
    const FnGetDtype = *const fn (AtenTensorHandle, *i32) callconv(.c) AOTITorchError;
    const FnGetDevType = *const fn (AtenTensorHandle, *i32) callconv(.c) AOTITorchError;
    const FnGetDevIdx = *const fn (AtenTensorHandle, *i32) callconv(.c) AOTITorchError;
    const FnGetStream = *const fn (i32, *?*anyopaque) callconv(.c) AOTITorchError;
    const FnDelTensor = *const fn (AtenTensorHandle) callconv(.c) AOTITorchError;
    const FnDelSiv = *const fn (*StableIValue) callconv(.c) AOTITorchError;
    const FnCheck = *const fn (bool, [*:0]const u8, [*:0]const u8, u32, [*:0]const u8) callconv(.c) void;
    const FnConstI32 = *const fn () callconv(.c) i32;

    pub var init_impl: FnInitImpl = undefined;
    pub var register_impl: FnImpl = undefined;
    pub var abi_version: FnAbiVersion = undefined;
    pub var get_data_ptr: FnGetDataPtr = undefined;
    pub var get_dim: FnGetDim = undefined;
    pub var get_sizes: FnGetSizes = undefined;
    pub var get_strides: FnGetStrides = undefined;
    pub var get_dtype: FnGetDtype = undefined;
    pub var get_dev_type: FnGetDevType = undefined;
    pub var get_dev_idx: FnGetDevIdx = undefined;
    pub var get_stream: FnGetStream = undefined;
    pub var del_tensor: FnDelTensor = undefined;
    pub var del_siv: FnDelSiv = undefined;
    pub var check: FnCheck = undefined;

    var dev_cuda: i32 = 0;
    var dtype_f32: i32 = 0;
    var dtype_bf16: i32 = 0;
    var dtype_f16: i32 = 0;
    var dtype_fp8_e4m3fn: i32 = 0;
    var dtype_fp8_e5m2: i32 = 0;
    var dtype_fp8_e8m0fnu: i32 = 0;
    var dtype_i32: i32 = 0;
    var dtype_i64: i32 = 0;
    var dtype_u8: i32 = 0;
    var dtype_bool: i32 = 0;
    pub var lib_impl: TorchLibraryHandle = null;

    fn sym(comptime T: type, lib: ?*anyopaque, name: [*:0]const u8) ?T {
        const p = dlsym(lib, name) orelse return null;
        return @ptrCast(@alignCast(p));
    }

    pub fn load(libtorch_path: [*:0]const u8) bool {
        const lt = dlopen(libtorch_path, 1) orelse return false;
        init_impl = sym(FnInitImpl, lt, "aoti_torch_library_init_impl") orelse return false;
        register_impl = sym(FnImpl, lt, "torch_library_impl") orelse return false;
        abi_version = sym(FnAbiVersion, lt, "aoti_torch_abi_version") orelse return false;
        get_data_ptr = sym(FnGetDataPtr, lt, "aoti_torch_get_data_ptr") orelse return false;
        get_dim = sym(FnGetDim, lt, "aoti_torch_get_dim") orelse return false;
        get_sizes = sym(FnGetSizes, lt, "aoti_torch_get_sizes") orelse return false;
        get_strides = sym(FnGetStrides, lt, "aoti_torch_get_strides") orelse return false;
        get_dtype = sym(FnGetDtype, lt, "aoti_torch_get_dtype") orelse return false;
        get_dev_type = sym(FnGetDevType, lt, "aoti_torch_get_device_type") orelse return false;
        get_dev_idx = sym(FnGetDevIdx, lt, "aoti_torch_get_device_index") orelse return false;
        get_stream = sym(FnGetStream, lt, "aoti_torch_get_current_cuda_stream") orelse return false;
        del_tensor = sym(FnDelTensor, lt, "aoti_torch_delete_tensor_object") orelse return false;
        del_siv = sym(FnDelSiv, lt, "torch_delete_stable_ivalue") orelse return false;
        check = sym(FnCheck, lt, "aoti_torch_check") orelse return false;

        dev_cuda = (sym(FnConstI32, lt, "aoti_torch_device_type_cuda") orelse return false)();
        dtype_f32 = (sym(FnConstI32, lt, "aoti_torch_dtype_float32") orelse return false)();
        dtype_bf16 = (sym(FnConstI32, lt, "aoti_torch_dtype_bfloat16") orelse return false)();
        dtype_f16 = (sym(FnConstI32, lt, "aoti_torch_dtype_float16") orelse return false)();
        dtype_fp8_e4m3fn = (sym(FnConstI32, lt, "aoti_torch_dtype_float8_e4m3fn") orelse return false)();
        dtype_fp8_e5m2 = (sym(FnConstI32, lt, "aoti_torch_dtype_float8_e5m2") orelse return false)();
        dtype_fp8_e8m0fnu = (sym(FnConstI32, lt, "aoti_torch_dtype_float8_e8m0fnu") orelse return false)();
        dtype_i32 = (sym(FnConstI32, lt, "aoti_torch_dtype_int32") orelse return false)();
        dtype_i64 = (sym(FnConstI32, lt, "aoti_torch_dtype_int64") orelse return false)();
        dtype_u8 = (sym(FnConstI32, lt, "aoti_torch_dtype_uint8") orelse return false)();
        dtype_bool = (sym(FnConstI32, lt, "aoti_torch_dtype_bool") orelse return false)();
        return true;
    }

    inline fn mapDtype(torch_dtype: i32) DLDataType {
        if (torch_dtype == dtype_bf16) return .{ .code = kDLBfloat, .bits = 16, .lanes = 1 };
        if (torch_dtype == dtype_f32) return .{ .code = kDLFloat, .bits = 32, .lanes = 1 };
        if (torch_dtype == dtype_f16) return .{ .code = kDLFloat, .bits = 16, .lanes = 1 };
        if (torch_dtype == dtype_fp8_e4m3fn) return .{ .code = kDLFloat8_e4m3fn, .bits = 8, .lanes = 1 };
        if (torch_dtype == dtype_fp8_e5m2) return .{ .code = kDLFloat8_e5m2, .bits = 8, .lanes = 1 };
        if (torch_dtype == dtype_fp8_e8m0fnu) return .{ .code = kDLFloat8_e8m0fnu, .bits = 8, .lanes = 1 };
        if (torch_dtype == dtype_i32) return .{ .code = kDLInt, .bits = 32, .lanes = 1 };
        if (torch_dtype == dtype_i64) return .{ .code = kDLInt, .bits = 64, .lanes = 1 };
        if (torch_dtype == dtype_u8) return .{ .code = kDLUInt, .bits = 8, .lanes = 1 };
        if (torch_dtype == dtype_bool) return .{ .code = kDLBool, .bits = 8, .lanes = 1 };
        return .{ .code = 255, .bits = 0, .lanes = 0 };
    }

    /// Populate stack DLTensor from a borrowed AtenTensorHandle.
    /// `byte_offset` is 0 because `aoti_torch_get_data_ptr` already includes `storage_offset`.
    pub inline fn fillDL(ath: AtenTensorHandle, dl: *DLTensor) void {
        var data: ?*anyopaque = null;
        var dim: i64 = 0;
        var sizes: ?[*]i64 = null;
        var strides: ?[*]i64 = null;
        var dtype: i32 = 0;
        var dev_type: i32 = 0;
        var dev_idx: i32 = 0;
        _ = get_data_ptr(ath, &data);
        _ = get_dim(ath, &dim);
        _ = get_sizes(ath, &sizes);
        _ = get_strides(ath, &strides);
        _ = get_dtype(ath, &dtype);
        _ = get_dev_type(ath, &dev_type);
        _ = get_dev_idx(ath, &dev_idx);
        dl.* = .{
            .data = data,
            .device = .{
                .device_type = if (dev_type == dev_cuda) kDLCUDA else kDLCPU,
                .device_id = dev_idx,
            },
            .ndim = @intCast(dim),
            .dtype = mapDtype(dtype),
            .shape = sizes,
            .strides = strides,
            .byte_offset = 0,
        };
    }

    pub inline fn takeOptTensor(slot: StableIValue) AtenTensorHandle {
        const sivp: ?*StableIValue = @ptrFromInt(slot);
        if (sivp) |p| {
            const ath: AtenTensorHandle = @ptrFromInt(p.*);
            _ = del_siv(p);
            return ath;
        }
        return null;
    }
};

pub fn BindOp(comptime ns: [:0]const u8, comptime name: [:0]const u8, comptime impl: anytype) type {
    const fn_info = @typeInfo(@TypeOf(impl)).@"fn";
    comptime {
        if (fn_info.param_types.len != 2 or fn_info.param_types[1].? != CUstream) {
            @compileError("Op '" ++ name ++ "' must have signature `fn (ParamsStruct, CUstream) !void`");
        }
    }
    const Params = fn_info.param_types[0].?;
    const s_info = @typeInfo(Params).@"struct";
    const field_names = s_info.field_names;
    const field_types = s_info.field_types;
    const N = field_names.len;
    const kinds: [N]ParamKind = comptime blk: {
        var k: [N]ParamKind = undefined;
        var has_mut = false;
        for (field_types, 0..) |ft, i| {
            k[i] = ParamKind.fromZigType(ft);
            if (k[i] == .mut_tensor or k[i] == .opt_mut_tensor) has_mut = true;
        }
        if (!has_mut) @compileError("Op '" ++ name ++ "' must declare at least one MutTensor or ?MutTensor");
        break :blk k;
    };

    const op_full_name: [:0]const u8 = ns ++ "_" ++ name;
    const tvm_sym_name: [:0]const u8 = "__tvm_ffi_" ++ name;
    const cshim_sym_name: [:0]const u8 = "aoti_torch_cuda_" ++ op_full_name;

    return struct {
        pub const full_name = op_full_name;

        pub fn tvmFfi(
            _: ?*anyopaque,
            args: [*]const TVMFFIAny,
            num_args: i32,
            _: *TVMFFIAny,
        ) callconv(.c) c_int {
            if (num_args != N and num_args != N + 1) {
                last_err_msg = "InvalidArgCount";
                return -1;
            }
            var params: Params = undefined;
            inline for (field_names, 0..) |fname, i| {
                const a = args[i];
                switch (kinds[i]) {
                    .tensor, .mut_tensor => {
                        if (a.type_index != kTVMFFIDLTensorPtr or a.payload.v_ptr == null) {
                            last_err_msg = "ExpectedTensor";
                            return -1;
                        }
                        @field(params, fname) = .{ .dl = @ptrCast(@alignCast(a.payload.v_ptr.?)) };
                    },
                    .opt_tensor, .opt_mut_tensor => {
                        if (a.type_index == kTVMFFINone) {
                            @field(params, fname) = null;
                        } else if (a.type_index == kTVMFFIDLTensorPtr and a.payload.v_ptr != null) {
                            @field(params, fname) = .{ .dl = @ptrCast(@alignCast(a.payload.v_ptr.?)) };
                        } else {
                            last_err_msg = "ExpectedOptionalTensor";
                            return -1;
                        }
                    },
                    .int => {
                        if (a.type_index != kTVMFFIInt) {
                            last_err_msg = "ExpectedInt";
                            return -1;
                        }
                        @field(params, fname) = a.payload.v_int64;
                    },
                    .float => {
                        if (a.type_index == kTVMFFIFloat) {
                            @field(params, fname) = a.payload.v_float64;
                        } else if (a.type_index == kTVMFFIInt) {
                            @field(params, fname) = @floatFromInt(a.payload.v_int64);
                        } else {
                            last_err_msg = "ExpectedFloat";
                            return -1;
                        }
                    },
                    .bool => {
                        if (a.type_index != kTVMFFIBool and a.type_index != kTVMFFIInt) {
                            last_err_msg = "ExpectedBool";
                            return -1;
                        }
                        @field(params, fname) = a.payload.v_int64 != 0;
                    },
                }
            }
            const stream: CUstream = if (num_args == N + 1 and args[N].type_index == kTVMFFIOpaquePtr)
                args[N].payload.v_ptr
            else
                null;

            impl(params, stream) catch |err| {
                last_err_msg = @errorName(err).ptr;
                return -1;
            };
            return 0;
        }

        fn invokeFromCShimTuple(c_vals: anytype) c_int {
            var dls: [N]DLTensor = undefined;
            var ffi_args: [N + 1]TVMFFIAny = undefined;
            var dev_id: i32 = 0;
            var have_dev = false;

            inline for (0..N) |i| {
                const v = c_vals[i];
                switch (kinds[i]) {
                    .tensor, .mut_tensor => {
                        Abi.fillDL(v, &dls[i]);
                        if (!have_dev) {
                            dev_id = dls[i].device.device_id;
                            have_dev = true;
                        }
                        ffi_args[i] = .{ .type_index = kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &dls[i] } };
                    },
                    .opt_tensor, .opt_mut_tensor => {
                        if (v) |ptr| {
                            Abi.fillDL(ptr.*, &dls[i]);
                            if (!have_dev) {
                                dev_id = dls[i].device.device_id;
                                have_dev = true;
                            }
                            ffi_args[i] = .{ .type_index = kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &dls[i] } };
                        } else {
                            ffi_args[i] = .{ .type_index = kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
                        }
                    },
                    .int => ffi_args[i] = .{ .type_index = kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = v } },
                    .float => ffi_args[i] = .{ .type_index = kTVMFFIFloat, .zero_padding = 0, .payload = .{ .v_float64 = v } },
                    .bool => ffi_args[i] = .{ .type_index = kTVMFFIBool, .zero_padding = 0, .payload = .{ .v_int64 = @intFromBool(v != 0) } },
                }
            }
            var stream: ?*anyopaque = null;
            _ = Abi.get_stream(dev_id, &stream);
            ffi_args[N] = .{ .type_index = kTVMFFIOpaquePtr, .zero_padding = 0, .payload = .{ .v_ptr = stream } };

            var res = TVMFFIAny{ .type_index = kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
            return tvmFfi(null, &ffi_args, N + 1, &res);
        }

        fn checkCShim(rc: c_int) AOTITorchError {
            if (rc != 0) {
                Abi.check(false, cshim_sym_name, @src().file, @src().line, last_err_msg);
                return 1;
            }
            return 0;
        }

        const CShimWrapper = switch (N) {
            4 => struct {
                pub fn call(
                    a0: kinds[0].CShimType(),
                    a1: kinds[1].CShimType(),
                    a2: kinds[2].CShimType(),
                    a3: kinds[3].CShimType(),
                    _: ?*anyopaque,
                ) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3 }));
                }
            },
            7 => struct {
                pub fn call(
                    a0: kinds[0].CShimType(),
                    a1: kinds[1].CShimType(),
                    a2: kinds[2].CShimType(),
                    a3: kinds[3].CShimType(),
                    a4: kinds[4].CShimType(),
                    a5: kinds[5].CShimType(),
                    a6: kinds[6].CShimType(),
                    _: ?*anyopaque,
                ) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6 }));
                }
            },
            11 => struct {
                pub fn call(
                    a0: kinds[0].CShimType(),
                    a1: kinds[1].CShimType(),
                    a2: kinds[2].CShimType(),
                    a3: kinds[3].CShimType(),
                    a4: kinds[4].CShimType(),
                    a5: kinds[5].CShimType(),
                    a6: kinds[6].CShimType(),
                    a7: kinds[7].CShimType(),
                    a8: kinds[8].CShimType(),
                    a9: kinds[9].CShimType(),
                    a10: kinds[10].CShimType(),
                    _: ?*anyopaque,
                ) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10 }));
                }
            },
            else => @compileError("add arity case to CShimWrapper in zig/host/abi/bind.zig"),
        };

        pub fn boxed(stack: [*]StableIValue, _: u64, _: u64) callconv(.c) void {
            var owned_tensors: [N]AtenTensorHandle = @splat(null);
            var c_vals: blk: {
                var types: [N]type = undefined;
                for (0..N) |i| types[i] = kinds[i].CShimType();
                break :blk @Tuple(&types);
            } = undefined;

            inline for (0..N) |i| {
                switch (kinds[i]) {
                    .tensor, .mut_tensor => {
                        const ath: AtenTensorHandle = @ptrFromInt(stack[i]);
                        owned_tensors[i] = ath;
                        c_vals[i] = ath;
                    },
                    .opt_tensor, .opt_mut_tensor => {
                        const ath = Abi.takeOptTensor(stack[i]);
                        owned_tensors[i] = ath;
                        c_vals[i] = if (ath != null) &owned_tensors[i] else null;
                    },
                    .int => c_vals[i] = @bitCast(stack[i]),
                    .float => c_vals[i] = @bitCast(stack[i]),
                    .bool => c_vals[i] = @intFromBool(stack[i] != 0),
                }
            }

            const rc = invokeFromCShimTuple(c_vals);
            inline for (0..N) |i| {
                if (owned_tensors[i] != null) _ = Abi.del_tensor(owned_tensors[i]);
            }
            if (rc != 0) {
                Abi.check(false, op_full_name, @src().file, @src().line, last_err_msg);
            }
        }

        pub const torch_schema: []const u8 = blk: {
            var out: []const u8 = op_full_name ++ "(";
            var alias_char: u8 = 'a';
            for (field_names, 0..) |fname, i| {
                if (i > 0) out = out ++ ", ";
                const ty: []const u8 = switch (kinds[i]) {
                    .tensor => "Tensor",
                    .opt_tensor => "Tensor?",
                    .mut_tensor => "Tensor(" ++ &[_]u8{alias_char} ++ "!)",
                    .opt_mut_tensor => "Tensor(" ++ &[_]u8{alias_char} ++ "!)?",
                    .int => "int",
                    .float => "float",
                    .bool => "bool",
                };
                if (kinds[i] == .mut_tensor or kinds[i] == .opt_mut_tensor) alias_char += 1;
                out = out ++ ty ++ " " ++ fname;
            }
            break :blk out ++ ") -> ()";
        };

        pub const cshim_decl: []const u8 = blk: {
            var out: []const u8 = "AOTITorchError " ++ cshim_sym_name ++ "(";
            for (0..N) |i| {
                if (i > 0) out = out ++ ", ";
                out = out ++ kinds[i].cDeclType();
            }
            break :blk out ++ ", void*)";
        };

        comptime {
            @export(&tvmFfi, .{ .name = tvm_sym_name });
            @export(&CShimWrapper.call, .{ .name = cshim_sym_name });
        }
    };
}

/// Emit `zig_ops_manifest()` and `zig_register_all_ops(libtorch_path)` from `all_ops`.
pub fn ExportRegistry(comptime ns: [:0]const u8, comptime all_ops: anytype) type {
    const manifest: [:0]const u8 = comptime blk: {
        var out: []const u8 = "";
        for (all_ops) |B| {
            out = out ++ B.full_name ++ "\t" ++ B.torch_schema ++ "\t" ++ B.cshim_decl ++ "\n";
        }
        break :blk out ++ "";
    };

    return struct {
        pub fn opsManifest() callconv(.c) [*:0]const u8 {
            return manifest.ptr;
        }

        pub fn registerAllOps(libtorch_path: [*:0]const u8) callconv(.c) c_int {
            if (!Abi.load(libtorch_path)) return -1;
            if (Abi.init_impl(ns, "CUDA", @src().file, @src().line, &Abi.lib_impl) != 0) return -2;
            const ver = Abi.abi_version();
            inline for (all_ops) |B| {
                if (Abi.register_impl(Abi.lib_impl, B.full_name, &B.boxed, ver) != 0) return -3;
            }
            return 0;
        }

        comptime {
            for (all_ops) |B| _ = B;
            @export(&opsManifest, .{ .name = "zig_ops_manifest" });
            @export(&registerAllOps, .{ .name = "zig_register_all_ops" });
        }
    };
}
```

### Registering ops (`zig/host/abi/ops.zig`)

Each op adds one launcher and one line in `all_ops`:

```zig
const bind = @import("bind.zig");
const Tensor = bind.Tensor;
const MutTensor = bind.MutTensor;
const CUstream = bind.CUstream;

fn launchRmsNorm(p: struct {
    x: Tensor,
    weight: Tensor,
    eps: f64,
    out: MutTensor,
}, stream: CUstream) !void {
    if (p.x.dl.device.device_type != bind.kDLCUDA) return error.ExpectedCudaTensor;
    // Validate shapes, dtypes, and contiguity, then launch on `stream`.
    _ = stream;
}

fn launchFlashAttnFwd(p: struct {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    softmax_scale: f64,
    is_causal: bool,
    out: MutTensor,
    lse: ?MutTensor,
}, stream: CUstream) !void {
    // Select the specialized LSE or non-LSE PTX kernel on the host.
    const write_lse = p.lse != null;
    _ = .{ write_lse, stream };
}

fn launchFlashAttnBwd(p: struct {
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    lse: Tensor,
    softmax_scale: f64,
    is_causal: bool,
    dq: MutTensor,
    dk: MutTensor,
    dv: MutTensor,
}, stream: CUstream) !void {
    _ = .{ p, stream };
}

const all_ops = .{
    bind.BindOp("zfa", "rms_norm", launchRmsNorm),
    bind.BindOp("zfa", "flash_attn_fwd", launchFlashAttnFwd),
    bind.BindOp("zfa", "flash_attn_bwd", launchFlashAttnBwd),
};

comptime {
    _ = bind.ExportRegistry("zfa", all_ops);
}
```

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

# 3. Register direct C-shim prototypes once for cpp_wrapper=True and AOTInductor.
_SHIMS = torch._inductor.config.aot_inductor.custom_ops_to_c_shims
for _full_name, _, _cshim_decl in _ENTRIES:
    _SHIMS[getattr(torch.ops.zfa, _full_name).default] = [_cshim_decl]
```

### Python public wrappers

Inference-only op:

```python
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    out = torch.empty_like(x)
    torch.ops.zfa.zfa_rms_norm.default(x, weight, eps, out)
    return out
```

Differentiable op with an optional `lse` return:

```python
import math
from typing import Literal, overload
import torch


class _FlashAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, softmax_scale, is_causal, need_lse):
        out = torch.empty_like(q)
        lse = (
            torch.empty(
                (q.shape[0], q.shape[2], q.shape[1]),
                device=q.device,
                dtype=torch.float32,
            )
            if need_lse
            else None
        )
        torch.ops.zfa.zfa_flash_attn_fwd.default(
            q, k, v, softmax_scale, is_causal, out, lse
        )
        if need_lse:
            ctx.save_for_backward(q, k, v, out, lse)
        ctx.softmax_scale = softmax_scale
        ctx.is_causal = is_causal
        return out, lse

    @staticmethod
    def backward(ctx, dout, _dlse):
        q, k, v, out, lse = ctx.saved_tensors
        dout = dout.contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        torch.ops.zfa.zfa_flash_attn_bwd.default(
            dout, q, k, v, out, lse, ctx.softmax_scale, ctx.is_causal, dq, dk, dv
        )
        return dq, dk, dv, None, None, None


@overload
def flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
    return_lse: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
    return_lse: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


def flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
    return_lse: bool = False,
):
    scale = (1.0 / math.sqrt(q.shape[-1])) if softmax_scale is None else float(softmax_scale)
    need_lse = return_lse or (
        torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
    )
    out, lse = _FlashAttnFn.apply(q, k, v, scale, causal, need_lse)
    return (out, lse) if return_lse else out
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
