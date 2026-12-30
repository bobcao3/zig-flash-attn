//! Single-source-of-truth Zig `comptime` ABI engine for Apache TVM FFI, PyTorch Stable C ABI,
//! AOTInductor direct C shims, host output-layout resolution, validation, and roofline work counts.
//!
//! Derives `__tvm_ffi_<op>`, `aoti_torch_cuda_<ns>_<op>`, `boxed_<ns>_<op>`, `zig_ops_manifest`,
//! `zig_register_all_ops`, ONE generic `zig_op_workspace_bytes` (delegating directly to
//! `Op.layouts` with `HostLayoutEvaluator`), ONE generic `zig_op_work_counts`, and
//! `zig_last_error`. Contains zero symbolic tape in `libzigfa.so`.

const std = @import("std");
const dt = @import("device_table.zig");
const device = @import("device.zig");
pub const layout = @import("layout");

pub const DeviceInfo = layout.DeviceInfo;
pub const kDLCPU = layout.kDLCPU;
pub const kDLCUDA = layout.kDLCUDA;
pub const kDLInt = layout.kDLInt;
pub const kDLUInt = layout.kDLUInt;
pub const kDLFloat = layout.kDLFloat;
pub const kDLBfloat = layout.kDLBfloat;
pub const kDLBool = layout.kDLBool;
pub const kDLFloat8_e4m3fn = layout.kDLFloat8_e4m3fn;
pub const kDLFloat8_e5m2 = layout.kDLFloat8_e5m2;
pub const kDLFloat8_e8m0fnu = layout.kDLFloat8_e8m0fnu;
pub const DLDevice = layout.DLDevice;
pub const DLDataType = layout.DLDataType;
pub const DLTensor = layout.DLTensor;
pub const Tensor = layout.Tensor;
pub const MutTensor = layout.MutTensor;
pub const ParamKind = layout.ParamKind;
pub const ElementType = layout.ElementType;
pub const max_ndim = layout.max_ndim;
pub const max_params = layout.max_params;
pub const max_outputs = layout.max_outputs;
pub const BufferRole = layout.BufferRole;
pub const StrideRule = layout.StrideRule;
pub const OutputPresence = layout.OutputPresence;
pub const ComputeUnit = layout.ComputeUnit;
pub const WorkCounts = layout.WorkCounts;
pub const LayoutBranch = layout.LayoutBranch;
pub const HostLayoutEvaluator = layout.HostLayoutEvaluator;
pub const OutputLayoutArgs = layout.OutputLayoutArgs;

pub const OutputLayouts = layout.OutputLayouts;
pub const leadingAxisProductDL = layout.leadingAxisProductDL;
pub const lastAxisDL = layout.lastAxisDL;
pub const optionalBytesDL = layout.optionalBytesDL;
pub const optionalMutBytesDL = layout.optionalMutBytesDL;

extern "c" fn dlopen(filename: ?[*:0]const u8, flags: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;

const RTLD_DEFAULT: ?*anyopaque = null;

pub const AOTITorchError = i32;
pub const TorchLibraryHandle = ?*anyopaque;
pub const AtenTensorHandle = ?*anyopaque;
pub const StableIValue = u64;
pub const BoxedFn = *const fn ([*]StableIValue, u64, u64) callconv(.c) void;

pub const kTVMFFINone: i32 = 0;
pub const kTVMFFIInt: i32 = 1;
pub const kTVMFFIBool: i32 = 2;
pub const kTVMFFIFloat: i32 = 3;
pub const kTVMFFIOpaquePtr: i32 = 4;
pub const kTVMFFIDLTensorPtr: i32 = 7;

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

comptime {
    std.debug.assert(@sizeOf(TVMFFIAny) == 16);
    std.debug.assert(@alignOf(TVMFFIAny) == 8);
    std.debug.assert(@offsetOf(TVMFFIAny, "type_index") == 0);
    std.debug.assert(@offsetOf(TVMFFIAny, "zero_padding") == 4);
    std.debug.assert(@offsetOf(TVMFFIAny, "payload") == 8);
}

pub const CUstream = ?*anyopaque;

threadlocal var last_err_msg: [*:0]const u8 = "unknown error";

pub fn lastError() [*:0]const u8 {
    return last_err_msg;
}

pub fn setLastError(msg: [*:0]const u8) void {
    last_err_msg = msg;
}

const FnTvmEnvGetStream = *const fn (i32, i32) callconv(.c) ?*anyopaque;
const FnTvmErrorSet = *const fn ([*:0]const u8, [*:0]const u8) callconv(.c) void;
const TvmSymsState = enum(u32) { uninit, loading, ready };
var tvm_syms_state: std.atomic.Value(TvmSymsState) = .init(.uninit);
var p_tvm_get_stream: ?FnTvmEnvGetStream = null;
var p_tvm_err_set: ?FnTvmErrorSet = null;

fn resolveTvmSyms() void {
    if (tvm_syms_state.load(.acquire) == .ready) return;
    while (tvm_syms_state.cmpxchgWeak(.uninit, .loading, .acquire, .monotonic) != null) {
        if (tvm_syms_state.load(.acquire) == .ready) return;
        std.atomic.spinLoopHint();
    }
    if (dlsym(RTLD_DEFAULT, "TVMFFIEnvGetStream")) |p| {
        p_tvm_get_stream = @ptrCast(@alignCast(p));
    }
    if (dlsym(RTLD_DEFAULT, "TVMFFIErrorSetRaisedFromCStr")) |p| {
        p_tvm_err_set = @ptrCast(@alignCast(p));
    }
    tvm_syms_state.store(.ready, .release);
}

fn setTvmError(msg: [*:0]const u8) void {
    last_err_msg = msg;
    resolveTvmSyms();
    if (p_tvm_err_set) |f| f("RuntimeError", msg);
}

fn cShimType(comptime kind: ParamKind) type {
    return switch (kind) {
        .tensor, .mut_tensor => AtenTensorHandle,
        .opt_tensor, .opt_mut_tensor => ?*const AtenTensorHandle,
        .int, .int_enum => i64,
        .float => f64,
        .bool => i32,
    };
}

fn cDeclType(comptime kind: ParamKind) []const u8 {
    return switch (kind) {
        .tensor, .mut_tensor => "AtenTensorHandle",
        .opt_tensor, .opt_mut_tensor => "AtenTensorHandle*",
        .int, .int_enum => "int64_t",
        .float => "double",
        .bool => "int32_t",
    };
}

pub fn layoutArgsFromParams(comptime Op: type, params: Op.Params) !OutputLayoutArgs(HostLayoutEvaluator, Op.Params) {
    const Params = Op.Params;

    const ArgsT = OutputLayoutArgs(HostLayoutEvaluator, Op.Params);
    const s_info = @typeInfo(Params).@"struct";
    var args: ArgsT = undefined;

    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime ParamKind.fromZigType(ft);
        const val = @field(params, fname);
        switch (k) {
            .tensor => @field(args, fname) = try HostLayoutEvaluator.TensorDescriptor.fromDL(val.dl),
            .opt_tensor => @field(args, fname) = if (val) |t| try HostLayoutEvaluator.TensorDescriptor.fromDL(t.dl) else null,
            .mut_tensor => @field(args, fname) = try HostLayoutEvaluator.CallerOutput.fromDL(val.dl),
            .opt_mut_tensor => @field(args, fname) = try HostLayoutEvaluator.CallerOutput.fromOptDL(val),
            .int => {
                if (comptime ft == layout.Dim) {
                    if (@backingInt(val) < 0) return error.InvalidShape;
                    @field(args, fname) = @intCast(@backingInt(val));
                } else {
                    @field(args, fname) = val;
                }
            },
            .int_enum, .float, .bool => @field(args, fname) = val,
        }
    }
    return args;
}

pub fn resolveHostOutputLayouts(
    comptime Op: type,
    dev: DeviceInfo,
    args: OutputLayoutArgs(HostLayoutEvaluator, Op.Params),
) !OutputLayouts(HostLayoutEvaluator, Op.Params) {
    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";
    var overflow = false;
    const eval: HostLayoutEvaluator = .{ .device = dev, .overflow = &overflow };
    var layouts = Op.layouts(&eval, args) catch |err| {
        if (overflow) return error.ShapeOverflow;
        return err;
    };
    if (overflow) return error.ShapeOverflow;

    // Collapse concrete 0-byte optional workspace buffers to `null` for native callers.
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime ParamKind.fromZigType(ft);
        if (k == .opt_mut_tensor) {
            if (@field(layouts, fname)) |buf| {
                if (buf.role == .workspace and (try buf.nbytes()) == 0) {
                    @field(layouts, fname) = null;
                }
            }
        }
    }
    return layouts;
}

fn validateTensorMeta(dl: *const DLTensor) !u64 {
    _ = try ElementType.fromDL(dl.dtype);
    const nbytes = try dl.checkedNbytes();
    if (dl.strides) |s| {
        const nd: usize = @intCast(dl.ndim);
        for (0..nd) |i| {
            if (s[i] < 0) return error.InvalidStride;
        }
    }
    _ = try dl.checkedAddr();
    return nbytes;
}

fn validateInputDL(dl: *const DLTensor) !void {
    const nbytes = try validateTensorMeta(dl);
    if (nbytes > 0) {
        if (dl.data == null) return error.NullPointer;
        const addr = try dl.checkedAddr();
        const span = try dl.checkedSpanBytes();
        _ = std.math.add(u64, addr, span) catch return error.AddressOverflow;
    }
}

pub fn validateOutputBuffers(
    comptime Op: type,
    dev: DeviceInfo,
    params: Op.Params,
) !void {
    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";
    // Preflight all input tensor descriptors before Op.layouts performs shape arithmetic.
    inline for (s_info.field_names, s_info.field_types) |name, T| {
        switch (comptime ParamKind.fromZigType(T)) {
            .tensor => try validateInputDL(@field(params, name).dl),
            .opt_tensor => if (@field(params, name)) |t| try validateInputDL(t.dl),
            else => {},
        }
    }
    const args = try layoutArgsFromParams(Op, params);
    var overflow = false;
    const eval: layout.HostEvaluator(.validate_outputs_only) = .{ .device = dev, .overflow = &overflow };
    const layouts = Op.layouts(&eval, args) catch |err| {
        if (overflow) return error.ShapeOverflow;
        return err;
    };
    if (overflow) return error.ShapeOverflow;
    inline for (s_info.field_names, s_info.field_types) |name, T| {
        if (comptime std.mem.eql(u8, name, "workspace")) continue;
        switch (comptime ParamKind.fromZigType(T)) {
            .mut_tensor => try @field(layouts, name).validateDL(@field(params, name).dl),
            .opt_mut_tensor => {
                const out = @field(params, name);
                if (@field(layouts, name)) |expected| {
                    try expected.validateDL((out orelse return error.MissingOutput).dl);
                } else if (out != null) return error.UnexpectedOptionalOutput;
            },
            else => {},
        }
    }
}

const context = @import("context.zig");
pub fn checkedByteCounts(p: anytype) !WorkCounts {
    var result: WorkCounts = .{ .read_bytes = 0, .write_bytes = 0, .flop_count = 0, .compute_unit = .none };
    const fields = @typeInfo(@TypeOf(p)).@"struct";
    inline for (fields.field_names, fields.field_types) |name, T| {
        if (comptime std.mem.eql(u8, name, "workspace")) continue;
        const v = @field(p, name);
        switch (comptime ParamKind.fromZigType(T)) {
            .tensor => result.read_bytes = try layout.checkedAddU64(result.read_bytes, try v.dl.checkedNbytes()),
            .opt_tensor => result.read_bytes = try layout.checkedAddU64(result.read_bytes, try layout.checkedOptionalBytesDL(v)),
            .mut_tensor => result.write_bytes = try layout.checkedAddU64(result.write_bytes, try v.dl.checkedNbytes()),
            .opt_mut_tensor => result.write_bytes = try layout.checkedAddU64(result.write_bytes, try layout.checkedOptionalMutBytesDL(v)),
            else => {},
        }
    }
    return result;
}
pub fn byteCounts(p: anytype) WorkCounts {
    return checkedByteCounts(p) catch unreachable;
}
pub fn checkedWorkCountsForOp(comptime Op: type, p: Op.Params) !WorkCounts {
    if (@hasDecl(Op, "workCounts")) {
        const Ret = @typeInfo(@TypeOf(Op.workCounts)).@"fn".return_type.?;
        if (comptime @typeInfo(Ret) == .error_union) {
            return Op.workCounts(p);
        }
        return Op.workCounts(p);
    }
    return checkedByteCounts(p);
}
pub fn workCountsForOp(comptime Op: type, p: Op.Params) WorkCounts {
    return checkedWorkCountsForOp(Op, p) catch unreachable;
}
fn resolveOpWorkspace(
    comptime Op: type,
    p: Op.Params,
    dev: ?DeviceInfo,
    stream: CUstream,
    inherited: ?context.WorkspaceSlice,
) !context.WorkspaceSlice {
    if (comptime !@hasField(Op.Params, "workspace")) return inherited orelse .{};
    const explicit_only = comptime (@hasDecl(Op, "allocate_workspace") and Op.allocate_workspace);
    const d = dev orelse return .{};
    const ws_opt: ?MutTensor = p.workspace;
    if (explicit_only) {
        if (ws_opt) |w| return try @import("workspace.zig").validateExplicit(d.device_id, w);
        return .{};
    }
    if (ws_opt != null) return try @import("workspace.zig").resolve(d.device_id, stream, ws_opt);
    if (inherited) |ws| return ws;
    return try @import("workspace.zig").resolve(d.device_id, stream, null);
}
pub fn execute(comptime Op: type, p: Op.Params, stream: CUstream) !void {
    const info = @typeInfo(Op.Params).@"struct";
    var dev: ?DeviceInfo = null;
    var saw_cpu = false;
    inline for (info.field_names, info.field_types) |name, T| {
        if ((T == Tensor or T == MutTensor) and dev == null) {
            const dl = @field(p, name).dl;
            if (dl.isCuda()) {
                dev = try device.getInfo(dl.device.device_id);
            } else if (comptime @hasDecl(Op, "runCpu")) {
                if (dl.isCpu()) saw_cpu = true else return error.UnsupportedDevice;
            } else {
                return error.ExpectedCudaTensor;
            }
        }
    }
    if (comptime @hasDecl(Op, "runCpu")) {
        if (dev == null and saw_cpu) return Op.runCpu(p);
    }
    const d = dev orelse return error.ExpectedCudaTensor;
    const ws = try resolveOpWorkspace(Op, p, d, stream, null);
    const state = context.State{ .env = .{ .dev = d, .workspace = ws }, .stream = stream };
    try invoke(Op, p, &state);
}
pub fn invokeOnContext(comptime Op: type, p: Op.Params, parent: *const context.State) !void {
    const ws = try resolveOpWorkspace(Op, p, parent.env.dev, parent.stream, parent.env.workspace);
    const state = context.State{ .env = .{ .dev = parent.env.dev, .workspace = ws }, .stream = parent.stream };
    try invoke(Op, p, &state);
}
pub fn invoke(comptime Op: type, p: Op.Params, state: *const context.State) !void {
    try validateOutputBuffers(Op, state.env.dev, p);
    const exec = try Op.plan(state.env, p) orelse return;
    try Op.run(@ptrCast(state), p, exec);
}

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

    fn uninitInitImpl(_: [*:0]const u8, _: [*:0]const u8, _: [*:0]const u8, _: u32, _: *TorchLibraryHandle) callconv(.c) AOTITorchError {
        return 1;
    }
    fn uninitImpl(_: TorchLibraryHandle, _: [*:0]const u8, _: BoxedFn, _: u64) callconv(.c) AOTITorchError {
        return 1;
    }
    fn uninitAbiVersion() callconv(.c) u64 {
        return 0;
    }
    fn uninitGetDataPtr(_: AtenTensorHandle, _: *?*anyopaque) callconv(.c) AOTITorchError {
        return 1;
    }
    fn uninitGetDim(_: AtenTensorHandle, _: *i64) callconv(.c) AOTITorchError {
        return 1;
    }
    fn uninitGetSizes(_: AtenTensorHandle, _: *?[*]i64) callconv(.c) AOTITorchError {
        return 1;
    }
    fn uninitGetStrides(_: AtenTensorHandle, _: *?[*]i64) callconv(.c) AOTITorchError {
        return 1;
    }
    fn uninitGetDtype(_: AtenTensorHandle, _: *i32) callconv(.c) AOTITorchError {
        return 1;
    }
    fn uninitGetDevType(_: AtenTensorHandle, _: *i32) callconv(.c) AOTITorchError {
        return 1;
    }
    fn uninitGetDevIdx(_: AtenTensorHandle, _: *i32) callconv(.c) AOTITorchError {
        return 1;
    }
    fn uninitGetStream(_: i32, _: *?*anyopaque) callconv(.c) AOTITorchError {
        return 1;
    }
    fn uninitDelTensor(_: AtenTensorHandle) callconv(.c) AOTITorchError {
        return 1;
    }
    fn uninitDelSiv(_: *StableIValue) callconv(.c) AOTITorchError {
        return 1;
    }
    fn uninitCheck(_: bool, _: [*:0]const u8, _: [*:0]const u8, _: u32, _: [*:0]const u8) callconv(.c) void {}

    pub var init_impl: FnInitImpl = &uninitInitImpl;
    pub var register_impl: FnImpl = &uninitImpl;
    pub var abi_version: FnAbiVersion = &uninitAbiVersion;
    pub var get_data_ptr: FnGetDataPtr = &uninitGetDataPtr;
    pub var get_dim: FnGetDim = &uninitGetDim;
    pub var get_sizes: FnGetSizes = &uninitGetSizes;
    pub var get_strides: FnGetStrides = &uninitGetStrides;
    pub var get_dtype: FnGetDtype = &uninitGetDtype;
    pub var get_dev_type: FnGetDevType = &uninitGetDevType;
    pub var get_dev_idx: FnGetDevIdx = &uninitGetDevIdx;
    pub var get_stream: FnGetStream = &uninitGetStream;
    pub var del_tensor: FnDelTensor = &uninitDelTensor;
    pub var del_siv: FnDelSiv = &uninitDelSiv;
    pub var check: FnCheck = &uninitCheck;

    pub const Snapshot = struct {
        init_impl: FnInitImpl,
        register_impl: FnImpl,
        abi_version: FnAbiVersion,
        get_data_ptr: FnGetDataPtr,
        get_dim: FnGetDim,
        get_sizes: FnGetSizes,
        get_strides: FnGetStrides,
        get_dtype: FnGetDtype,
        get_dev_type: FnGetDevType,
        get_dev_idx: FnGetDevIdx,
        get_stream: FnGetStream,
        del_tensor: FnDelTensor,
        del_siv: FnDelSiv,
        check: FnCheck,
        dev_cpu: i32,
        dev_cuda: i32,
        dtype_f32: i32,
        dtype_bf16: i32,
        dtype_f16: i32,
        dtype_fp8_e4m3fn: i32,
        dtype_fp8_e5m2: i32,
        dtype_fp8_e8m0fnu: i32,
        dtype_i32: i32,
        dtype_i64: i32,
        dtype_u8: i32,
        dtype_bool: i32,
        lib_impl: TorchLibraryHandle,
    };

    pub fn snapshot() Snapshot {
        return .{
            .init_impl = init_impl,
            .register_impl = register_impl,
            .abi_version = abi_version,
            .get_data_ptr = get_data_ptr,
            .get_dim = get_dim,
            .get_sizes = get_sizes,
            .get_strides = get_strides,
            .get_dtype = get_dtype,
            .get_dev_type = get_dev_type,
            .get_dev_idx = get_dev_idx,
            .get_stream = get_stream,
            .del_tensor = del_tensor,
            .del_siv = del_siv,
            .check = check,
            .dev_cpu = dev_cpu,
            .dev_cuda = dev_cuda,
            .dtype_f32 = dtype_f32,
            .dtype_bf16 = dtype_bf16,
            .dtype_f16 = dtype_f16,
            .dtype_fp8_e4m3fn = dtype_fp8_e4m3fn,
            .dtype_fp8_e5m2 = dtype_fp8_e5m2,
            .dtype_fp8_e8m0fnu = dtype_fp8_e8m0fnu,
            .dtype_i32 = dtype_i32,
            .dtype_i64 = dtype_i64,
            .dtype_u8 = dtype_u8,
            .dtype_bool = dtype_bool,
            .lib_impl = lib_impl,
        };
    }

    pub fn restore(s: Snapshot) void {
        init_impl = s.init_impl;
        register_impl = s.register_impl;
        abi_version = s.abi_version;
        get_data_ptr = s.get_data_ptr;
        get_dim = s.get_dim;
        get_sizes = s.get_sizes;
        get_strides = s.get_strides;
        get_dtype = s.get_dtype;
        get_dev_type = s.get_dev_type;
        get_dev_idx = s.get_dev_idx;
        get_stream = s.get_stream;
        del_tensor = s.del_tensor;
        del_siv = s.del_siv;
        check = s.check;
        dev_cpu = s.dev_cpu;
        dev_cuda = s.dev_cuda;
        dtype_f32 = s.dtype_f32;
        dtype_bf16 = s.dtype_bf16;
        dtype_f16 = s.dtype_f16;
        dtype_fp8_e4m3fn = s.dtype_fp8_e4m3fn;
        dtype_fp8_e5m2 = s.dtype_fp8_e5m2;
        dtype_fp8_e8m0fnu = s.dtype_fp8_e8m0fnu;
        dtype_i32 = s.dtype_i32;
        dtype_i64 = s.dtype_i64;
        dtype_u8 = s.dtype_u8;
        dtype_bool = s.dtype_bool;
        lib_impl = s.lib_impl;
    }

    pub var dev_cpu: i32 = 0;
    pub var dev_cuda: i32 = 1;
    pub var dtype_f32: i32 = 0;
    pub var dtype_bf16: i32 = 0;
    pub var dtype_f16: i32 = 0;
    pub var dtype_fp8_e4m3fn: i32 = 0;
    pub var dtype_fp8_e5m2: i32 = 0;
    pub var dtype_fp8_e8m0fnu: i32 = 0;
    pub var dtype_i32: i32 = 0;
    pub var dtype_i64: i32 = 0;
    pub var dtype_u8: i32 = 0;
    pub var dtype_bool: i32 = 0;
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

        dev_cpu = (sym(FnConstI32, lt, "aoti_torch_device_type_cpu") orelse return false)();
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

    pub inline fn fillDL(ath: AtenTensorHandle, dl: *DLTensor) !void {
        var data: ?*anyopaque = null;
        var dim: i64 = 0;
        var sizes: ?[*]i64 = null;
        var strides: ?[*]i64 = null;
        var dtype: i32 = 0;
        var dev_type: i32 = 0;
        var dev_idx: i32 = 0;
        if (get_data_ptr(ath, &data) != 0) return error.AotiGetterFailed;
        if (get_dim(ath, &dim) != 0) return error.AotiGetterFailed;
        if (get_sizes(ath, &sizes) != 0) return error.AotiGetterFailed;
        if (get_strides(ath, &strides) != 0) return error.AotiGetterFailed;
        if (get_dtype(ath, &dtype) != 0) return error.AotiGetterFailed;
        if (get_dev_type(ath, &dev_type) != 0) return error.AotiGetterFailed;
        if (get_dev_idx(ath, &dev_idx) != 0) return error.AotiGetterFailed;
        if (dim < 0 or dim > std.math.maxInt(i32)) return error.InvalidRank;
        const dl_dev_type: i32 = if (dev_type == dev_cuda)
            kDLCUDA
        else if (dev_type == dev_cpu)
            kDLCPU
        else
            -1;
        dl.* = .{
            .data = data,
            .device = .{
                .device_type = dl_dev_type,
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

fn decodeElementI64(raw: i64) !ElementType {
    if (raw < 0 or raw > std.math.maxInt(u8)) return error.UnsupportedDtype;
    return std.enums.fromInt(ElementType, @as(u8, @intCast(raw))) orelse error.UnsupportedDtype;
}

const FlatArgCursor = struct {
    ptr: [*]const i64,
    len: usize,
    pos: usize = 0,

    fn next(self: *FlatArgCursor) !i64 {
        if (self.pos >= self.len) return error.InvalidArgCount;
        const v = self.ptr[self.pos];
        self.pos += 1;
        return v;
    }

    fn nextU64(self: *FlatArgCursor) !u64 {
        const v = try self.next();
        if (v < 0) return error.InvalidShape;
        return @intCast(v);
    }

    fn nextTensorDescriptor(self: *FlatArgCursor, cuda_dev: DLDevice) !HostLayoutEvaluator.TensorDescriptor {
        const et = try decodeElementI64(try self.next());
        const nd_raw = try self.nextU64();
        if (nd_raw > max_ndim) return error.InvalidRank;
        const nd: u8 = @intCast(nd_raw);
        var desc: HostLayoutEvaluator.TensorDescriptor = .{
            .element_type = et,
            .ndim = nd,
            .device = cuda_dev,
        };
        for (0..nd) |k| desc.shape[k] = try self.nextU64();
        return desc;
    }

    fn nextOptTensorDescriptor(self: *FlatArgCursor, cuda_dev: DLDevice) !?HostLayoutEvaluator.TensorDescriptor {
        const et_raw = try self.next();
        const nd_raw = try self.nextU64();
        if (et_raw == 0) {
            if (nd_raw != 0) return error.InvalidRank;
            return null;
        }
        if (nd_raw > max_ndim) return error.InvalidRank;
        const nd: u8 = @intCast(nd_raw);
        var desc: HostLayoutEvaluator.TensorDescriptor = .{
            .element_type = try decodeElementI64(et_raw),
            .ndim = nd,
            .device = cuda_dev,
        };
        for (0..nd) |k| desc.shape[k] = try self.nextU64();
        return desc;
    }

    fn nextCallerOutput(self: *FlatArgCursor, cuda_dev: DLDevice) !HostLayoutEvaluator.CallerOutput {
        const pres_raw = try self.next();
        if (pres_raw < 0 or pres_raw > 2) return error.InvalidHint;
        const pres: OutputPresence = @fromBackingInt(@as(u8, @intCast(pres_raw)));
        if (pres == .default or pres == .omitted) return .{ .presence = pres };
        const et_raw = try self.next();
        const et: ?ElementType = if (et_raw == 0) null else try decodeElementI64(et_raw);
        const has_le = try self.next();
        const le: ?u64 = if (has_le != 0) try self.nextU64() else null;
        return .{
            .presence = pres,
            .element_type = et,
            .last_extent = le,
            .device = cuda_dev,
        };
    }
};

pub fn BindOp(comptime ns: [:0]const u8, comptime name: [:0]const u8, comptime Op: type) type {
    comptime {
        @setEvalBranchQuota(50_000);
        for (.{ "Params", "Exec", "layouts", "plan", "run" }) |member| if (!@hasDecl(Op, member)) @compileError("missing " ++ member ++ " for " ++ name);
    }
    const ParamsT = Op.Params;
    const impl = struct {
        fn launch(p: ParamsT, stream: CUstream) !void {
            try execute(Op, p, stream);
        }
    }.launch;
    const work_fn = struct {
        fn counts(p: ParamsT) !WorkCounts {
            return checkedWorkCountsForOp(Op, p);
        }
    }.counts;
    const HostArgsT = OutputLayoutArgs(HostLayoutEvaluator, Op.Params);
    const HostLayoutsT = OutputLayouts(HostLayoutEvaluator, ParamsT);

    const s_info = @typeInfo(ParamsT).@"struct";
    const field_names = s_info.field_names;
    const field_types = s_info.field_types;
    const N = field_names.len;
    const M = layout.countMutOutputs(ParamsT);
    comptime {
        if (N > max_params) @compileError("Op '" ++ name ++ "' exceeds max_params");
        if (M > max_outputs) @compileError("Op '" ++ name ++ "' exceeds max_outputs");
    }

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
        pub const OpType = Op;
        pub const full_name = op_full_name;
        pub const op_name = name;
        pub const Params = ParamsT;
        pub const HostArgs = HostArgsT;
        pub const HostLayouts = HostLayoutsT;

        pub const launch = impl;
        pub const workCounts = work_fn;

        pub fn resolveLayouts(dev: DeviceInfo, args: HostArgs) !HostLayouts {
            return resolveHostOutputLayouts(Op, dev, args);
        }

        pub fn validate(dev: DeviceInfo, params: Params) !void {
            return validateOutputBuffers(Op, dev, params);
        }

        /// Generic workspace byte query backed strictly by `Op.layouts(&eval, args)`.
        /// Returns `std.math.maxInt(u64)` on error (with `last_err_msg` populated).
        pub fn abiWorkspaceBytes(dev: DeviceInfo, dev_id: i32, args_ptr: ?[*]const i64, args_len: u32) u64 {
            const cuda_dev: DLDevice = .{ .device_type = kDLCUDA, .device_id = dev_id };
            var cur: FlatArgCursor = .{
                .ptr = args_ptr orelse if (args_len == 0) undefined else {
                    setTvmError("NullArgs");
                    return std.math.maxInt(u64);
                },
                .len = args_len,
            };
            var args: HostArgs = undefined;
            inline for (field_names, 0..) |fname, i| {
                switch (kinds[i]) {
                    .tensor => @field(args, fname) = cur.nextTensorDescriptor(cuda_dev) catch |err| {
                        setTvmError(@errorName(err).ptr);
                        return std.math.maxInt(u64);
                    },
                    .opt_tensor => @field(args, fname) = cur.nextOptTensorDescriptor(cuda_dev) catch |err| {
                        setTvmError(@errorName(err).ptr);
                        return std.math.maxInt(u64);
                    },
                    .mut_tensor, .opt_mut_tensor => @field(args, fname) = cur.nextCallerOutput(cuda_dev) catch |err| {
                        setTvmError(@errorName(err).ptr);
                        return std.math.maxInt(u64);
                    },
                    .int => {
                        if (comptime field_types[i] == layout.Dim) {
                            @field(args, fname) = cur.nextU64() catch |err| {
                                setTvmError(@errorName(err).ptr);
                                return std.math.maxInt(u64);
                            };
                        } else {
                            @field(args, fname) = cur.next() catch |err| {
                                setTvmError(@errorName(err).ptr);
                                return std.math.maxInt(u64);
                            };
                        }
                    },
                    .int_enum => {
                        const raw = cur.next() catch |err| {
                            setTvmError(@errorName(err).ptr);
                            return std.math.maxInt(u64);
                        };
                        @field(args, fname) = std.enums.fromInt(field_types[i], raw) orelse {
                            setTvmError("InvalidEnumValue");
                            return std.math.maxInt(u64);
                        };
                    },
                    .float => @field(args, fname) = 0.0,
                    .bool => {
                        const v = cur.next() catch |err| {
                            setTvmError(@errorName(err).ptr);
                            return std.math.maxInt(u64);
                        };
                        @field(args, fname) = v != 0;
                    },
                }
            }

            if (cur.pos != cur.len) {
                setTvmError("InvalidArgCount");
                return std.math.maxInt(u64);
            }

            var overflow = false;
            const eval: HostLayoutEvaluator = .{ .device = dev, .overflow = &overflow };
            const layouts = Op.layouts(&eval, args) catch |err| {
                setTvmError(@errorName(if (overflow) error.ShapeOverflow else err).ptr);
                return std.math.maxInt(u64);
            };
            if (overflow) {
                setTvmError(@errorName(error.ShapeOverflow).ptr);
                return std.math.maxInt(u64);
            }

            inline for (field_names, 0..) |fname, i| {
                if (kinds[i] == .mut_tensor) {
                    const buf = @field(layouts, fname);
                    if (buf.role == .workspace) {
                        return buf.nbytes() catch |err| {
                            setTvmError(@errorName(err).ptr);
                            return std.math.maxInt(u64);
                        };
                    }
                } else if (kinds[i] == .opt_mut_tensor) {
                    if (@field(layouts, fname)) |buf| {
                        if (buf.role == .workspace) {
                            return buf.nbytes() catch |err| {
                                setTvmError(@errorName(err).ptr);
                                return std.math.maxInt(u64);
                            };
                        }
                    }
                }
            }
            return 0;
        }

        fn unpackTvmParams(args: [*]const TVMFFIAny, num_args: i32, out_first_dev: *i32, out_have_dev: *bool) ?Params {
            if (num_args != N and num_args != N + 1) {
                setTvmError("InvalidArgCount");
                return null;
            }
            if (num_args == N + 1 and args[N].type_index != kTVMFFIOpaquePtr and args[N].type_index != kTVMFFINone) {
                setTvmError("ExpectedStream");
                return null;
            }
            var params: Params = undefined;
            var first_dev: i32 = 0;
            var have_dev = false;
            inline for (field_names, 0..) |fname, i| {
                const a = args[i];
                switch (kinds[i]) {
                    .tensor, .mut_tensor => {
                        if (a.type_index != kTVMFFIDLTensorPtr or a.payload.v_ptr == null) {
                            setTvmError("ExpectedTensor");
                            return null;
                        }
                        if (@intFromPtr(a.payload.v_ptr.?) % @alignOf(DLTensor) != 0) {
                            setTvmError("AlignmentRequired");
                            return null;
                        }
                        const dl: *const DLTensor = @ptrCast(@alignCast(a.payload.v_ptr.?));
                        if (!have_dev and dl.isCuda()) {
                            first_dev = dl.device.device_id;
                            have_dev = true;
                        }
                        @field(params, fname) = .{ .dl = dl };
                    },
                    .opt_tensor, .opt_mut_tensor => {
                        if (a.type_index == kTVMFFINone) {
                            @field(params, fname) = null;
                        } else if (a.type_index == kTVMFFIDLTensorPtr and a.payload.v_ptr != null) {
                            if (@intFromPtr(a.payload.v_ptr.?) % @alignOf(DLTensor) != 0) {
                                setTvmError("AlignmentRequired");
                                return null;
                            }
                            const dl: *const DLTensor = @ptrCast(@alignCast(a.payload.v_ptr.?));
                            if (!have_dev and dl.isCuda()) {
                                first_dev = dl.device.device_id;
                                have_dev = true;
                            }
                            @field(params, fname) = .{ .dl = dl };
                        } else {
                            setTvmError("ExpectedOptionalTensor");
                            return null;
                        }
                    },
                    .int => {
                        if (a.type_index != kTVMFFIInt) {
                            setTvmError("ExpectedInt");
                            return null;
                        }
                        @field(params, fname) = if (field_types[i] == layout.Dim) @fromBackingInt(a.payload.v_int64) else a.payload.v_int64;
                    },
                    .int_enum => {
                        if (a.type_index != kTVMFFIInt) {
                            setTvmError("ExpectedInt");
                            return null;
                        }
                        @field(params, fname) = std.enums.fromInt(field_types[i], a.payload.v_int64) orelse {
                            setTvmError("InvalidEnumValue");
                            return null;
                        };
                    },
                    .float => {
                        if (a.type_index == kTVMFFIFloat) {
                            @field(params, fname) = a.payload.v_float64;
                        } else if (a.type_index == kTVMFFIInt) {
                            @field(params, fname) = @floatFromInt(a.payload.v_int64);
                        } else {
                            setTvmError("ExpectedFloat");
                            return null;
                        }
                    },
                    .bool => {
                        if (a.type_index != kTVMFFIBool and a.type_index != kTVMFFIInt) {
                            setTvmError("ExpectedBool");
                            return null;
                        }
                        @field(params, fname) = a.payload.v_int64 != 0;
                    },
                }
            }
            out_first_dev.* = first_dev;
            out_have_dev.* = have_dev;
            return params;
        }

        pub fn abiWorkCounts(args: [*]const TVMFFIAny, num_args: i32, out_work: *WorkCounts) c_int {
            var first_dev: i32 = 0;
            var have_dev = false;
            const params = unpackTvmParams(args, num_args, &first_dev, &have_dev) orelse return -1;
            inline for (field_names, 0..) |fname, i| {
                switch (kinds[i]) {
                    .tensor, .mut_tensor => _ = validateTensorMeta(@field(params, fname).dl) catch |err| {
                        setTvmError(@errorName(err).ptr);
                        return -1;
                    },
                    .opt_tensor, .opt_mut_tensor => if (@field(params, fname)) |t| {
                        _ = validateTensorMeta(t.dl) catch |err| {
                            setTvmError(@errorName(err).ptr);
                            return -1;
                        };
                    },
                    else => {},
                }
            }
            const counts = work_fn(params) catch |err| {
                setTvmError(@errorName(err).ptr);
                return -1;
            };
            out_work.* = counts;
            return 0;
        }

        pub fn tvmFfi(
            _: ?*anyopaque,
            args: [*]const TVMFFIAny,
            num_args: i32,
            _: *TVMFFIAny,
        ) callconv(.c) c_int {
            var first_dev: i32 = 0;
            var have_dev = false;
            const params = unpackTvmParams(args, num_args, &first_dev, &have_dev) orelse return -1;

            const stream: CUstream = if (num_args == N + 1) blk_s: {
                if (args[N].type_index == kTVMFFIOpaquePtr) break :blk_s args[N].payload.v_ptr;
                if (args[N].type_index == kTVMFFINone) {
                    if (!have_dev) break :blk_s null;
                    resolveTvmSyms();
                    break :blk_s if (p_tvm_get_stream) |f| f(kDLCUDA, first_dev) else null;
                }
                setTvmError("ExpectedStream");
                return -1;
            } else if (!have_dev)
                null
            else blk: {
                resolveTvmSyms();
                break :blk if (p_tvm_get_stream) |f| f(kDLCUDA, first_dev) else null;
            };

            impl(params, stream) catch |err| {
                setTvmError(@errorName(err).ptr);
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
                        Abi.fillDL(v, &dls[i]) catch |err| {
                            setTvmError(@errorName(err).ptr);
                            return -1;
                        };
                        if (!have_dev and dls[i].isCuda()) {
                            dev_id = dls[i].device.device_id;
                            have_dev = true;
                        }
                        ffi_args[i] = .{ .type_index = kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &dls[i] } };
                    },
                    .opt_tensor, .opt_mut_tensor => {
                        if (v) |ptr| {
                            Abi.fillDL(ptr.*, &dls[i]) catch |err| {
                                setTvmError(@errorName(err).ptr);
                                return -1;
                            };
                            if (!have_dev and dls[i].isCuda()) {
                                dev_id = dls[i].device.device_id;
                                have_dev = true;
                            }
                            ffi_args[i] = .{ .type_index = kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &dls[i] } };
                        } else {
                            ffi_args[i] = .{ .type_index = kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
                        }
                    },
                    .int, .int_enum => ffi_args[i] = .{ .type_index = kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = v } },
                    .float => ffi_args[i] = .{ .type_index = kTVMFFIFloat, .zero_padding = 0, .payload = .{ .v_float64 = v } },
                    .bool => ffi_args[i] = .{ .type_index = kTVMFFIBool, .zero_padding = 0, .payload = .{ .v_int64 = @intFromBool(v != 0) } },
                }
            }
            var stream: ?*anyopaque = null;
            if (have_dev and Abi.get_stream(dev_id, &stream) != 0) {
                setTvmError("AotiGetStreamFailed");
                return -1;
            }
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
            1 => struct {
                pub fn call(a0: cShimType(kinds[0]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{a0}));
                }
            },
            2 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1 }));
                }
            },
            3 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2 }));
                }
            },
            4 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3 }));
                }
            },
            5 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4 }));
                }
            },
            6 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), a5: cShimType(kinds[5]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5 }));
                }
            },
            7 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), a5: cShimType(kinds[5]), a6: cShimType(kinds[6]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6 }));
                }
            },
            8 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), a5: cShimType(kinds[5]), a6: cShimType(kinds[6]), a7: cShimType(kinds[7]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6, a7 }));
                }
            },
            9 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), a5: cShimType(kinds[5]), a6: cShimType(kinds[6]), a7: cShimType(kinds[7]), a8: cShimType(kinds[8]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8 }));
                }
            },
            10 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), a5: cShimType(kinds[5]), a6: cShimType(kinds[6]), a7: cShimType(kinds[7]), a8: cShimType(kinds[8]), a9: cShimType(kinds[9]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9 }));
                }
            },
            11 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), a5: cShimType(kinds[5]), a6: cShimType(kinds[6]), a7: cShimType(kinds[7]), a8: cShimType(kinds[8]), a9: cShimType(kinds[9]), a10: cShimType(kinds[10]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10 }));
                }
            },
            12 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), a5: cShimType(kinds[5]), a6: cShimType(kinds[6]), a7: cShimType(kinds[7]), a8: cShimType(kinds[8]), a9: cShimType(kinds[9]), a10: cShimType(kinds[10]), a11: cShimType(kinds[11]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11 }));
                }
            },
            13 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), a5: cShimType(kinds[5]), a6: cShimType(kinds[6]), a7: cShimType(kinds[7]), a8: cShimType(kinds[8]), a9: cShimType(kinds[9]), a10: cShimType(kinds[10]), a11: cShimType(kinds[11]), a12: cShimType(kinds[12]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12 }));
                }
            },
            14 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), a5: cShimType(kinds[5]), a6: cShimType(kinds[6]), a7: cShimType(kinds[7]), a8: cShimType(kinds[8]), a9: cShimType(kinds[9]), a10: cShimType(kinds[10]), a11: cShimType(kinds[11]), a12: cShimType(kinds[12]), a13: cShimType(kinds[13]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13 }));
                }
            },
            15 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), a5: cShimType(kinds[5]), a6: cShimType(kinds[6]), a7: cShimType(kinds[7]), a8: cShimType(kinds[8]), a9: cShimType(kinds[9]), a10: cShimType(kinds[10]), a11: cShimType(kinds[11]), a12: cShimType(kinds[12]), a13: cShimType(kinds[13]), a14: cShimType(kinds[14]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14 }));
                }
            },
            16 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), a5: cShimType(kinds[5]), a6: cShimType(kinds[6]), a7: cShimType(kinds[7]), a8: cShimType(kinds[8]), a9: cShimType(kinds[9]), a10: cShimType(kinds[10]), a11: cShimType(kinds[11]), a12: cShimType(kinds[12]), a13: cShimType(kinds[13]), a14: cShimType(kinds[14]), a15: cShimType(kinds[15]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15 }));
                }
            },
            17 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), a5: cShimType(kinds[5]), a6: cShimType(kinds[6]), a7: cShimType(kinds[7]), a8: cShimType(kinds[8]), a9: cShimType(kinds[9]), a10: cShimType(kinds[10]), a11: cShimType(kinds[11]), a12: cShimType(kinds[12]), a13: cShimType(kinds[13]), a14: cShimType(kinds[14]), a15: cShimType(kinds[15]), a16: cShimType(kinds[16]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16 }));
                }
            },
            18 => struct {
                pub fn call(a0: cShimType(kinds[0]), a1: cShimType(kinds[1]), a2: cShimType(kinds[2]), a3: cShimType(kinds[3]), a4: cShimType(kinds[4]), a5: cShimType(kinds[5]), a6: cShimType(kinds[6]), a7: cShimType(kinds[7]), a8: cShimType(kinds[8]), a9: cShimType(kinds[9]), a10: cShimType(kinds[10]), a11: cShimType(kinds[11]), a12: cShimType(kinds[12]), a13: cShimType(kinds[13]), a14: cShimType(kinds[14]), a15: cShimType(kinds[15]), a16: cShimType(kinds[16]), a17: cShimType(kinds[17]), _: ?*anyopaque) callconv(.c) AOTITorchError {
                    return checkCShim(invokeFromCShimTuple(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17 }));
                }
            },
            else => @compileError("unsupported arity in CShimWrapper"),
        };

        pub const cShim = CShimWrapper.call;

        pub fn boxed(stack: [*]StableIValue, _: u64, _: u64) callconv(.c) void {
            var owned_tensors: [N]AtenTensorHandle = @splat(null);
            var c_vals: blk: {
                var types_arr: [N]type = undefined;
                for (0..N) |i| types_arr[i] = cShimType(kinds[i]);
                break :blk @Tuple(&types_arr);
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
                    .int, .int_enum => c_vals[i] = @bitCast(stack[i]),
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
                    .int => if (field_types[i] == layout.Dim) "SymInt" else "int",
                    .int_enum => "int",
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
                out = out ++ cDeclType(kinds[i]);
            }
            break :blk out ++ ", void*)";
        };

        pub fn exportSymbols() void {
            @export(&tvmFfi, .{ .name = tvm_sym_name });
            @export(&CShimWrapper.call, .{ .name = cshim_sym_name });
        }
    };
}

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

        pub fn opWorkspaceBytes(
            op_index: u32,
            device_id: i32,
            args_ptr: ?[*]const i64,
            args_len: u32,
        ) callconv(.c) u64 {
            const dev = device.getInfo(device_id) catch |err| {
                setTvmError(@errorName(err).ptr);
                return std.math.maxInt(u64);
            };
            inline for (all_ops, 0..) |B, idx| {
                if (op_index == idx) return B.abiWorkspaceBytes(dev, device_id, args_ptr, args_len);
            }
            setTvmError("UnknownOpIndex");
            return std.math.maxInt(u64);
        }

        pub fn opWorkCounts(
            op_index: u32,
            args: [*]const TVMFFIAny,
            num_args: i32,
            out_work: *WorkCounts,
        ) callconv(.c) c_int {
            inline for (all_ops, 0..) |B, idx| {
                if (op_index == idx) return B.abiWorkCounts(args, num_args, out_work);
            }
            setTvmError("UnknownOpIndex");
            return -1;
        }

        pub fn getLastError() callconv(.c) [*:0]const u8 {
            return last_err_msg;
        }

        comptime {
            for (all_ops) |B| B.exportSymbols();
            @export(&opsManifest, .{ .name = "zig_ops_manifest" });
            @export(&registerAllOps, .{ .name = "zig_register_all_ops" });
            @export(&opWorkspaceBytes, .{ .name = "zig_op_workspace_bytes" });
            @export(&opWorkCounts, .{ .name = "zig_op_work_counts" });
            @export(&getLastError, .{ .name = "zig_last_error" });
        }
    };
}
