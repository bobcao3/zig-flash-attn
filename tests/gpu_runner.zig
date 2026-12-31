//! Native Zig GPU correctness verifier, test summary aggregator, and Speed-of-Light
//! benchmark runner (`verify`, `report-tests`, `bench`).
//!
//! Links against `libzigfa.so`, drives kernels via `__tvm_ffi_<op>` + CUDA Driver API,
//! compares outputs directly against content-addressed PyTorch reference caches, and
//! renders Platinum terminal reports via `tui_report.zig`.

const std = @import("std");
const host = @import("host");
const tl = host.layout;
const bind = host.bind;
const kc = @import("cases_index").kc;
const hash_keys = @import("hash_keys.zig");
const ref_compare = @import("ref_compare.zig");
const sol_bench = @import("sol_bench.zig");
const bench_clock = @import("bench_clock.zig");
const cupti_timer = @import("cupti_timer.zig");
const tui_report = @import("tui_report.zig");
const cases = @import("cases_index");
const dump_json = @import("dump_json.zig");

extern "c" fn dlopen(filename: ?[*:0]const u8, flags: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
extern "c" fn dlclose(handle: ?*anyopaque) c_int;
extern "c" fn flock(fd: c_int, operation: c_int) c_int;

extern "c" fn zig_set_cubin_dir(path: [*:0]const u8) c_int;
extern "c" fn zig_set_workspace(device_id: i32, ptr: u64, bytes: u64) c_int;
extern "c" fn zig_randn_cpu(
    out_data: ?*anyopaque,
    dtype_code: u8,
    dtype_bits: u8,
    ndim: u32,
    shape: ?[*]const i64,
    key: u64,
    mean: f32,
    std_dev: f32,
) c_int;
extern "c" fn zig_last_error() [*:0]const u8;
extern "c" fn zig_device_props(
    device_id: i32,
    out_sm_arch: *u32,
    out_sm_count: *u32,
    out_l2_bytes: *u32,
    out_max_smem_per_sm: *u32,
) c_int;

const RTLD_DEFAULT: ?*anyopaque = null;
const RTLD_LAZY: c_int = 1;
const LOCK_EX: c_int = 2;
const LOCK_UN: c_int = 8;

const FnTvmFfi = *const fn (?*anyopaque, [*]const bind.TVMFFIAny, i32, *bind.TVMFFIAny) callconv(.c) c_int;

// ============================================================================
// Exclusive GPU file lock (no std.posix; uses std.Io + libc flock)
// ============================================================================

const GpuLock = struct {
    file: ?std.Io.File = null,

    fn acquire(io: std.Io, lock_path: ?[]const u8) !GpuLock {
        const path = lock_path orelse return .{};
        if (std.fs.path.dirname(path)) |parent| {
            if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
        }
        const f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = false });
        errdefer f.close(io);
        while (true) {
            if (flock(@intCast(f.handle), LOCK_EX) == 0) break;
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.LockFailed;
        }
        return .{ .file = f };
    }

    fn release(self: *GpuLock, io: std.Io) void {
        if (self.file) |f| {
            _ = flock(@intCast(f.handle), LOCK_UN);
            f.close(io);
            self.file = null;
        }
    }
};

// ============================================================================
// Dynamic CUDA Driver API wrapper (`libcuda.so.1`)
// ============================================================================

const CUresult = i32;
const CUdevice = i32;
const CUcontext = ?*anyopaque;
const CUmodule = ?*anyopaque;
const CUfunction = ?*anyopaque;
const CUstream = ?*anyopaque;
const CUevent = ?*anyopaque;
const CUgraph = ?*anyopaque;
const CUgraphExec = ?*anyopaque;
const CUdeviceptr = u64;

const CUDA_SUCCESS: CUresult = 0;
const CU_EVENT_DEFAULT: u32 = 0;
const CU_EVENT_RECORD_EXTERNAL: u32 = 1;
const CU_STREAM_NON_BLOCKING: u32 = 1;
const CU_STREAM_CAPTURE_MODE_GLOBAL: i32 = 0;

const FnCuInit = *const fn (u32) callconv(.c) CUresult;
const FnCuDeviceGet = *const fn (*CUdevice, i32) callconv(.c) CUresult;
const FnCuDevicePrimaryCtxRetain = *const fn (*CUcontext, CUdevice) callconv(.c) CUresult;
const FnCuCtxPushCurrent = *const fn (CUcontext) callconv(.c) CUresult;
const FnCuCtxPopCurrent = *const fn (*CUcontext) callconv(.c) CUresult;
const FnCuCtxSynchronize = *const fn () callconv(.c) CUresult;
const FnCuMemAlloc = *const fn (*CUdeviceptr, usize) callconv(.c) CUresult;
const FnCuMemFree = *const fn (CUdeviceptr) callconv(.c) CUresult;
const FnCuMemcpyHtoD = *const fn (CUdeviceptr, *const anyopaque, usize) callconv(.c) CUresult;
const FnCuMemcpyDtoH = *const fn (*anyopaque, CUdeviceptr, usize) callconv(.c) CUresult;
const FnCuMemsetD8 = *const fn (CUdeviceptr, u8, usize) callconv(.c) CUresult;
const FnCuStreamCreate = *const fn (*CUstream, u32) callconv(.c) CUresult;
const FnCuStreamDestroy = *const fn (CUstream) callconv(.c) CUresult;
const FnCuStreamSynchronize = *const fn (CUstream) callconv(.c) CUresult;
const FnCuStreamBeginCapture = *const fn (CUstream, i32) callconv(.c) CUresult;
const FnCuStreamEndCapture = *const fn (CUstream, *CUgraph) callconv(.c) CUresult;
const FnCuGraphInstantiateWithFlags = *const fn (*CUgraphExec, CUgraph, u64) callconv(.c) CUresult;
const FnCuGraphLaunch = *const fn (CUgraphExec, CUstream) callconv(.c) CUresult;
const FnCuGraphExecDestroy = *const fn (CUgraphExec) callconv(.c) CUresult;
const FnCuGraphDestroy = *const fn (CUgraph) callconv(.c) CUresult;
const FnCuEventCreate = *const fn (*CUevent, u32) callconv(.c) CUresult;
const FnCuEventRecord = *const fn (CUevent, CUstream) callconv(.c) CUresult;
const FnCuEventRecordWithFlags = *const fn (CUevent, CUstream, u32) callconv(.c) CUresult;
const FnCuEventSynchronize = *const fn (CUevent) callconv(.c) CUresult;
const FnCuEventElapsedTime = *const fn (*f32, CUevent, CUevent) callconv(.c) CUresult;
const FnCuEventDestroy = *const fn (CUevent) callconv(.c) CUresult;
const FnCuModuleLoad = *const fn (*CUmodule, [*:0]const u8) callconv(.c) CUresult;
const FnCuModuleUnload = *const fn (CUmodule) callconv(.c) CUresult;
const FnCuModuleGetFunction = *const fn (*CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult;
const FnCuLaunchKernel = *const fn (
    CUfunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    CUstream,
    ?[*]?*anyopaque,
    ?[*]?*anyopaque,
) callconv(.c) CUresult;

fn loadSym(comptime T: type, lib: ?*anyopaque, name: [*:0]const u8) ?T {
    const ptr = dlsym(lib, name) orelse return null;
    return @ptrCast(@alignCast(ptr));
}

const CudaRuntime = struct {
    lib: *anyopaque,
    device: CUdevice,
    ctx: CUcontext,
    cuInit: FnCuInit,
    cuDeviceGet: FnCuDeviceGet,
    cuDevicePrimaryCtxRetain: FnCuDevicePrimaryCtxRetain,
    cuCtxPushCurrent: FnCuCtxPushCurrent,
    cuCtxPopCurrent: FnCuCtxPopCurrent,
    cuCtxSynchronize: FnCuCtxSynchronize,
    cuMemAlloc: FnCuMemAlloc,
    cuMemFree: FnCuMemFree,
    cuMemcpyHtoD: FnCuMemcpyHtoD,
    cuMemcpyDtoH: FnCuMemcpyDtoH,
    cuMemsetD8: FnCuMemsetD8,
    cuStreamCreate: ?FnCuStreamCreate,
    cuStreamDestroy: ?FnCuStreamDestroy,
    cuStreamSynchronize: ?FnCuStreamSynchronize,
    cuStreamBeginCapture: ?FnCuStreamBeginCapture,
    cuStreamEndCapture: ?FnCuStreamEndCapture,
    cuGraphInstantiateWithFlags: ?FnCuGraphInstantiateWithFlags,
    cuGraphLaunch: ?FnCuGraphLaunch,
    cuGraphExecDestroy: ?FnCuGraphExecDestroy,
    cuGraphDestroy: ?FnCuGraphDestroy,
    cuEventCreate: FnCuEventCreate,
    cuEventRecord: FnCuEventRecord,
    cuEventRecordWithFlags: ?FnCuEventRecordWithFlags,
    cuEventSynchronize: FnCuEventSynchronize,
    cuEventElapsedTime: FnCuEventElapsedTime,
    cuEventDestroy: FnCuEventDestroy,
    cuModuleLoad: FnCuModuleLoad,
    cuModuleUnload: FnCuModuleUnload,
    cuModuleGetFunction: FnCuModuleGetFunction,
    cuLaunchKernel: FnCuLaunchKernel,

    fn init(device_id: i32) !CudaRuntime {
        const lib = dlopen("libcuda.so.1", RTLD_LAZY) orelse
            dlopen("libcuda.so", RTLD_LAZY) orelse
            return error.CudaDriverUnavailable;
        errdefer _ = dlclose(lib);

        var rt: CudaRuntime = .{
            .lib = lib,
            .device = 0,
            .ctx = null,
            .cuInit = loadSym(FnCuInit, lib, "cuInit") orelse return error.CudaDriverSymbolMissing,
            .cuDeviceGet = loadSym(FnCuDeviceGet, lib, "cuDeviceGet") orelse return error.CudaDriverSymbolMissing,
            .cuDevicePrimaryCtxRetain = loadSym(FnCuDevicePrimaryCtxRetain, lib, "cuDevicePrimaryCtxRetain") orelse return error.CudaDriverSymbolMissing,
            .cuCtxPushCurrent = loadSym(FnCuCtxPushCurrent, lib, "cuCtxPushCurrent_v2") orelse
                loadSym(FnCuCtxPushCurrent, lib, "cuCtxPushCurrent") orelse return error.CudaDriverSymbolMissing,
            .cuCtxPopCurrent = loadSym(FnCuCtxPopCurrent, lib, "cuCtxPopCurrent_v2") orelse
                loadSym(FnCuCtxPopCurrent, lib, "cuCtxPopCurrent") orelse return error.CudaDriverSymbolMissing,
            .cuCtxSynchronize = loadSym(FnCuCtxSynchronize, lib, "cuCtxSynchronize") orelse return error.CudaDriverSymbolMissing,
            .cuMemAlloc = loadSym(FnCuMemAlloc, lib, "cuMemAlloc_v2") orelse
                loadSym(FnCuMemAlloc, lib, "cuMemAlloc") orelse return error.CudaDriverSymbolMissing,
            .cuMemFree = loadSym(FnCuMemFree, lib, "cuMemFree_v2") orelse
                loadSym(FnCuMemFree, lib, "cuMemFree") orelse return error.CudaDriverSymbolMissing,
            .cuMemcpyHtoD = loadSym(FnCuMemcpyHtoD, lib, "cuMemcpyHtoD_v2") orelse
                loadSym(FnCuMemcpyHtoD, lib, "cuMemcpyHtoD") orelse return error.CudaDriverSymbolMissing,
            .cuMemcpyDtoH = loadSym(FnCuMemcpyDtoH, lib, "cuMemcpyDtoH_v2") orelse
                loadSym(FnCuMemcpyDtoH, lib, "cuMemcpyDtoH") orelse return error.CudaDriverSymbolMissing,
            .cuMemsetD8 = loadSym(FnCuMemsetD8, lib, "cuMemsetD8_v2") orelse
                loadSym(FnCuMemsetD8, lib, "cuMemsetD8") orelse return error.CudaDriverSymbolMissing,
            .cuStreamCreate = loadSym(FnCuStreamCreate, lib, "cuStreamCreate"),
            .cuStreamDestroy = loadSym(FnCuStreamDestroy, lib, "cuStreamDestroy_v2") orelse
                loadSym(FnCuStreamDestroy, lib, "cuStreamDestroy"),
            .cuStreamSynchronize = loadSym(FnCuStreamSynchronize, lib, "cuStreamSynchronize"),
            .cuStreamBeginCapture = loadSym(FnCuStreamBeginCapture, lib, "cuStreamBeginCapture_v2") orelse
                loadSym(FnCuStreamBeginCapture, lib, "cuStreamBeginCapture"),
            .cuStreamEndCapture = loadSym(FnCuStreamEndCapture, lib, "cuStreamEndCapture"),
            .cuGraphInstantiateWithFlags = loadSym(FnCuGraphInstantiateWithFlags, lib, "cuGraphInstantiateWithFlags"),
            .cuGraphLaunch = loadSym(FnCuGraphLaunch, lib, "cuGraphLaunch"),
            .cuGraphExecDestroy = loadSym(FnCuGraphExecDestroy, lib, "cuGraphExecDestroy"),
            .cuGraphDestroy = loadSym(FnCuGraphDestroy, lib, "cuGraphDestroy"),
            .cuEventCreate = loadSym(FnCuEventCreate, lib, "cuEventCreate") orelse return error.CudaDriverSymbolMissing,
            .cuEventRecord = loadSym(FnCuEventRecord, lib, "cuEventRecord") orelse return error.CudaDriverSymbolMissing,
            .cuEventRecordWithFlags = loadSym(FnCuEventRecordWithFlags, lib, "cuEventRecordWithFlags"),
            .cuEventSynchronize = loadSym(FnCuEventSynchronize, lib, "cuEventSynchronize") orelse return error.CudaDriverSymbolMissing,
            .cuEventElapsedTime = loadSym(FnCuEventElapsedTime, lib, "cuEventElapsedTime_v2") orelse
                loadSym(FnCuEventElapsedTime, lib, "cuEventElapsedTime") orelse return error.CudaDriverSymbolMissing,
            .cuEventDestroy = loadSym(FnCuEventDestroy, lib, "cuEventDestroy_v2") orelse
                loadSym(FnCuEventDestroy, lib, "cuEventDestroy") orelse return error.CudaDriverSymbolMissing,
            .cuModuleLoad = loadSym(FnCuModuleLoad, lib, "cuModuleLoad") orelse return error.CudaDriverSymbolMissing,
            .cuModuleUnload = loadSym(FnCuModuleUnload, lib, "cuModuleUnload") orelse return error.CudaDriverSymbolMissing,
            .cuModuleGetFunction = loadSym(FnCuModuleGetFunction, lib, "cuModuleGetFunction") orelse return error.CudaDriverSymbolMissing,
            .cuLaunchKernel = loadSym(FnCuLaunchKernel, lib, "cuLaunchKernel") orelse return error.CudaDriverSymbolMissing,
        };

        if (rt.cuInit(0) != CUDA_SUCCESS) return error.CudaInitFailed;
        if (rt.cuDeviceGet(&rt.device, device_id) != CUDA_SUCCESS) return error.CudaDeviceNotFound;
        if (rt.cuDevicePrimaryCtxRetain(&rt.ctx, rt.device) != CUDA_SUCCESS) return error.CudaContextFailed;
        if (rt.cuCtxPushCurrent(rt.ctx) != CUDA_SUCCESS) return error.CudaContextFailed;
        return rt;
    }

    fn deinit(self: *CudaRuntime) void {
        var popped: CUcontext = null;
        _ = self.cuCtxPopCurrent(&popped);
    }

    fn allocDevice(self: *const CudaRuntime, bytes: usize) !CUdeviceptr {
        const actual: usize = @max(bytes, 16);
        var ptr: CUdeviceptr = 0;
        if (self.cuMemAlloc(&ptr, actual) != CUDA_SUCCESS) return error.CudaAllocFailed;
        return ptr;
    }

    fn freeDevice(self: *const CudaRuntime, ptr: CUdeviceptr) void {
        if (ptr != 0) _ = self.cuMemFree(ptr);
    }

    fn sync(self: *const CudaRuntime) !void {
        if (self.cuCtxSynchronize() != CUDA_SUCCESS) return error.CudaSyncFailed;
    }

    fn syncStream(self: *const CudaRuntime, stream: CUstream) !void {
        if (stream != null) {
            if (self.cuStreamSynchronize) |fn_sync| {
                if (fn_sync(stream) != CUDA_SUCCESS) return error.CudaSyncFailed;
                return;
            }
        }
        try self.sync();
    }

    fn supportsGraph(self: *const CudaRuntime) bool {
        return self.cuStreamCreate != null and
            self.cuStreamDestroy != null and
            self.cuStreamSynchronize != null and
            self.cuStreamBeginCapture != null and
            self.cuStreamEndCapture != null and
            self.cuGraphInstantiateWithFlags != null and
            self.cuGraphLaunch != null and
            self.cuGraphExecDestroy != null and
            self.cuGraphDestroy != null;
    }

    fn supportsExternalGraphEvents(self: *const CudaRuntime) bool {
        return self.supportsGraph() and self.cuEventRecordWithFlags != null;
    }
};

fn resolveTvmOp(comptime op_name: [:0]const u8) !FnTvmFfi {
    const sym_name: [:0]const u8 = "__tvm_ffi_" ++ op_name;
    return loadSym(FnTvmFfi, RTLD_DEFAULT, sym_name.ptr) orelse error.TvmFfiSymbolNotFound;
}

// ============================================================================
// Deterministic RNG & exact IEEE-754 RNE scalar encoders
// ============================================================================

fn splitmix64(x: u64) u64 {
    var z = x +% 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return 0x7FC0;
    const rounding_bias: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @intCast((bits +% rounding_bias) >> 16);
}

inline fn f32ToF16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const sign: u16 = @intCast((bits >> 16) & 0x8000);
    const exp: i32 = @intCast((bits >> 23) & 0xFF);
    const mant: u32 = bits & 0x007F_FFFF;

    if (exp == 255) {
        return if (mant != 0) sign | 0x7E00 else sign | 0x7C00;
    }
    const new_exp: i32 = exp - 112;
    if (new_exp >= 31) return sign | 0x7C00;
    if (new_exp >= 1) {
        const out_exp_mant: u32 = (@as(u32, @intCast(new_exp)) << 10) | (mant >> 13);
        const rem: u32 = mant & 0x1FFF;
        const inc: u32 = @intFromBool(rem > 0x1000 or (rem == 0x1000 and (out_exp_mant & 1) != 0));
        return sign | @as(u16, @intCast(out_exp_mant + inc));
    }
    if (new_exp < -10) return sign;
    const shift: u5 = @intCast(14 - new_exp);
    const sig: u32 = mant | 0x0080_0000;
    const sub: u32 = sig >> shift;
    const rem_mask: u32 = (@as(u32, 1) << shift) - 1;
    const half: u32 = @as(u32, 1) << (shift - 1);
    const rem: u32 = sig & rem_mask;
    const inc: u32 = @intFromBool(rem > half or (rem == half and (sub & 1) != 0));
    return sign | @as(u16, @intCast(sub + inc));
}

inline fn f32ToFp8E4m3(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const exp: i32 = @intCast((bits >> 23) & 0xFF);
    const mant: u32 = bits & 0x007F_FFFF;

    if (exp == 255) {
        return if (mant != 0) sign | 0x7F else sign | 0x7E;
    }
    const new_exp: i32 = exp - 120;
    if (new_exp > 15) return sign | 0x7E;
    if (new_exp >= 1) {
        const out_exp_mant: u32 = (@as(u32, @intCast(new_exp)) << 3) | (mant >> 20);
        const rem: u32 = mant & 0x000F_FFFF;
        const inc: u32 = @intFromBool(rem > 0x0008_0000 or (rem == 0x0008_0000 and (out_exp_mant & 1) != 0));
        return sign | @as(u8, @intCast(@min(out_exp_mant + inc, 0x7E)));
    }
    if (new_exp < -3) return sign;
    const shift: u5 = @intCast(21 - new_exp);
    const sig: u32 = mant | 0x0080_0000;
    const sub: u32 = sig >> shift;
    const rem_mask: u32 = (@as(u32, 1) << shift) - 1;
    const half: u32 = @as(u32, 1) << (shift - 1);
    const rem: u32 = sig & rem_mask;
    const inc: u32 = @intFromBool(rem > half or (rem == half and (sub & 1) != 0));
    return sign | @as(u8, @intCast(sub + inc));
}

inline fn f32ToFp8E5m2(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const exp: i32 = @intCast((bits >> 23) & 0xFF);
    const mant: u32 = bits & 0x007F_FFFF;

    if (exp == 255) {
        return if (mant != 0) sign | 0x7F else sign | 0x7B;
    }
    const new_exp: i32 = exp - 112;
    if (new_exp >= 31) return sign | 0x7B;
    if (new_exp >= 1) {
        const out_exp_mant: u32 = (@as(u32, @intCast(new_exp)) << 2) | (mant >> 21);
        const rem: u32 = mant & 0x001F_FFFF;
        const inc: u32 = @intFromBool(rem > 0x0010_0000 or (rem == 0x0010_0000 and (out_exp_mant & 1) != 0));
        return sign | @as(u8, @intCast(@min(out_exp_mant + inc, 0x7B)));
    }
    if (new_exp < -2) return sign;
    const shift: u5 = @intCast(22 - new_exp);
    const sig: u32 = mant | 0x0080_0000;
    const sub: u32 = sig >> shift;
    const rem_mask: u32 = (@as(u32, 1) << shift) - 1;
    const half: u32 = @as(u32, 1) << (shift - 1);
    const rem: u32 = sig & rem_mask;
    const inc: u32 = @intFromBool(rem > half or (rem == half and (sub & 1) != 0));
    return sign | @as(u8, @intCast(sub + inc));
}

fn writeFloatElem(et: tl.ElementType, buf: []u8, idx: usize, v: f32) void {
    switch (et) {
        .f32 => std.mem.writeInt(u32, buf[idx * 4 ..][0..4], @bitCast(v), .little),
        .bf16 => std.mem.writeInt(u16, buf[idx * 2 ..][0..2], f32ToBf16(v), .little),
        .f16 => std.mem.writeInt(u16, buf[idx * 2 ..][0..2], f32ToF16(v), .little),
        .fp8_e4m3 => buf[idx] = f32ToFp8E4m3(v),
        .fp8_e5m2 => buf[idx] = f32ToFp8E5m2(v),
        .e8m0, .u8 => buf[idx] = @intFromFloat(std.math.clamp(v, 0.0, 255.0)),
        .i32 => std.mem.writeInt(i32, buf[idx * 4 ..][0..4], @intFromFloat(v), .little),
        .i64 => std.mem.writeInt(i64, buf[idx * 8 ..][0..8], @intFromFloat(v), .little),
        .bool => buf[idx] = if (v != 0.0) 1 else 0,
    }
}

fn writeIntElem(et: tl.ElementType, buf: []u8, idx: usize, v: i32) void {
    switch (et) {
        .i32 => std.mem.writeInt(i32, buf[idx * 4 ..][0..4], v, .little),
        .i64 => std.mem.writeInt(i64, buf[idx * 8 ..][0..8], v, .little),
        .u8, .e8m0 => buf[idx] = @truncate(@as(u32, @bitCast(v))),
        .bool => buf[idx] = if (v != 0) 1 else 0,
        else => writeFloatElem(et, buf, idx, @floatFromInt(v)),
    }
}

// ============================================================================
// Tensor allocation, strided scatter/compact, and input construction
// ============================================================================

const ManagedTensor = struct {
    dl: tl.DLTensor,
    shape: [tl.max_ndim]i64 = @splat(0),
    strides: [tl.max_ndim]i64 = @splat(0),
    has_custom_strides: bool = false,
    dev_ptr: CUdeviceptr = 0,
    host_buf: ?[]u8 = null,
    alloc_bytes: usize = 0,
    element_type: tl.ElementType,

    fn dimsU64(self: *const ManagedTensor) [tl.max_ndim]u64 {
        var out: [tl.max_ndim]u64 = @splat(0);
        const nd: usize = @intCast(self.dl.ndim);
        for (0..nd) |i| out[i] = @intCast(self.shape[i]);
        return out;
    }

    fn numel(self: *const ManagedTensor) u64 {
        var n: u64 = 1;
        const nd: usize = @intCast(self.dl.ndim);
        for (0..nd) |i| n *= @intCast(self.shape[i]);
        return n;
    }

    fn nbytes(self: *const ManagedTensor) usize {
        return @intCast(self.numel() * self.element_type.byteSize());
    }

    fn toDescriptor(self: *const ManagedTensor) tl.HostLayoutEvaluator.TensorDescriptor {
        var desc: tl.HostLayoutEvaluator.TensorDescriptor = .{
            .element_type = self.element_type,
            .ndim = @intCast(self.dl.ndim),
            .device = self.dl.device,
        };
        for (0..desc.ndim) |i| desc.shape[i] = @intCast(self.shape[i]);
        return desc;
    }
};

const CaseMem = struct {
    arena: std.heap.ArenaAllocator,
    gpa: std.mem.Allocator,
    cuda: *const CudaRuntime,
    parents: std.StringHashMapUnmanaged(*ManagedTensor) = .empty,
    gpu_ptrs: std.ArrayList(CUdeviceptr) = .empty,

    fn init(gpa: std.mem.Allocator, cuda: *const CudaRuntime) CaseMem {
        return .{
            .arena = std.heap.ArenaAllocator.init(gpa),
            .gpa = gpa,
            .cuda = cuda,
        };
    }

    fn deinit(self: *CaseMem) void {
        for (self.gpu_ptrs.items) |ptr| {
            self.cuda.freeDevice(ptr);
        }
        self.gpu_ptrs.deinit(self.gpa);
        self.arena.deinit();
    }

    fn allocGpu(self: *CaseMem, bytes: usize) !CUdeviceptr {
        const ptr = try self.cuda.allocDevice(bytes);
        errdefer self.cuda.freeDevice(ptr);
        try self.gpu_ptrs.append(self.gpa, ptr);
        return ptr;
    }

    fn createTensor(
        self: *CaseMem,
        dims: []const u64,
        strides_opt: ?[]const u64,
        et: tl.ElementType,
        is_cpu: bool,
    ) !*ManagedTensor {
        const t = try self.arena.allocator().create(ManagedTensor);
        t.* = .{
            .dl = undefined,
            .has_custom_strides = strides_opt != null,
            .element_type = et,
        };
        const nd = dims.len;
        var total_elems: u64 = 1;
        for (dims, 0..) |d, i| {
            t.shape[i] = @intCast(d);
            total_elems *= d;
        }

        if (strides_opt) |st| {
            for (st, 0..) |s, i| t.strides[i] = @intCast(s);
        } else if (nd > 0) {
            t.strides[nd - 1] = 1;
            var i: usize = nd - 1;
            while (i > 0) {
                i -= 1;
                t.strides[i] = t.strides[i + 1] * t.shape[i + 1];
            }
        }

        const alloc_bytes: usize = blk: {
            if (total_elems == 0) break :blk 0;
            if (strides_opt) |st| {
                var max_off: u64 = 0;
                for (0..nd) |i| {
                    if (dims[i] > 1) max_off += (dims[i] - 1) * st[i];
                }
                break :blk @intCast((max_off + 1) * et.byteSize());
            }
            break :blk @intCast(total_elems * et.byteSize());
        };
        t.alloc_bytes = alloc_bytes;

        var data_ptr: ?*anyopaque = null;
        if (is_cpu) {
            const hbuf = try self.arena.allocator().alloc(u8, @max(alloc_bytes, 16));
            @memset(hbuf, 0);
            t.host_buf = hbuf;
            data_ptr = hbuf.ptr;
        } else {
            const dptr = try self.allocGpu(alloc_bytes);
            t.dev_ptr = dptr;
            data_ptr = @ptrFromInt(dptr);
        }

        t.dl = .{
            .data = data_ptr,
            .device = .{
                .device_type = if (is_cpu) tl.kDLCPU else tl.kDLCUDA,
                .device_id = 0,
            },
            .ndim = @intCast(nd),
            .dtype = et.toDL(),
            .shape = &t.shape,
            .strides = if (t.has_custom_strides) &t.strides else null,
            .byte_offset = 0,
        };
        return t;
    }

    fn createFromOutputBuffer(self: *CaseMem, ob: tl.HostLayoutEvaluator.OutputBuffer) !*ManagedTensor {
        const strides_opt: ?[]const u64 = if (ob.has_custom_strides) ob.strideSlice() else null;
        const is_cpu = ob.device.device_type == tl.kDLCPU;
        return self.createTensor(ob.dims(), strides_opt, ob.element_type, is_cpu);
    }
};

fn scatterRowMajorToStrided(
    alloc: std.mem.Allocator,
    et: tl.ElementType,
    dims: []const u64,
    strides: []const u64,
    alloc_bytes: usize,
    src_contig: []const u8,
) ![]u8 {
    const dst = try alloc.alloc(u8, @max(alloc_bytes, 16));
    @memset(dst, 0);
    const elem_size: usize = @intCast(et.byteSize());
    if (dims.len == 0 or src_contig.len == 0) return dst;

    var total: u64 = 1;
    for (dims) |d| total *= d;
    if (total == 0) return dst;

    var coords: [tl.max_ndim]u64 = @splat(0);
    for (0..@intCast(total)) |flat| {
        var off: u64 = 0;
        for (0..dims.len) |d| off += coords[d] * strides[d];
        const dst_off: usize = @intCast(off * elem_size);
        @memcpy(dst[dst_off .. dst_off + elem_size], src_contig[flat * elem_size ..][0..elem_size]);

        var d: usize = dims.len;
        while (d > 0) {
            d -= 1;
            coords[d] += 1;
            if (coords[d] < dims[d]) break;
            coords[d] = 0;
        }
    }
    return dst;
}

fn compactStridedToRowMajor(
    gpa: std.mem.Allocator,
    et: tl.ElementType,
    dims: []const u64,
    strides: []const i64,
    has_custom_strides: bool,
    raw_bytes: []const u8,
) ![]u8 {
    const elem_size: usize = @intCast(et.byteSize());
    var total: u64 = 1;
    for (dims) |d| total *= d;
    const out_bytes: usize = @intCast(total * elem_size);

    const dst = try gpa.alloc(u8, out_bytes);
    if (out_bytes == 0) return dst;
    if (!has_custom_strides or dims.len == 0) {
        @memcpy(dst, raw_bytes[0..out_bytes]);
        return dst;
    }

    var coords: [tl.max_ndim]u64 = @splat(0);
    for (0..@intCast(total)) |flat| {
        var off: u64 = 0;
        for (0..dims.len) |d| off += coords[d] * @as(u64, @intCast(strides[d]));
        const src_off: usize = @intCast(off * elem_size);
        @memcpy(dst[flat * elem_size ..][0..elem_size], raw_bytes[src_off .. src_off + elem_size]);

        var d: usize = dims.len;
        while (d > 0) {
            d -= 1;
            coords[d] += 1;
            if (coords[d] < dims[d]) break;
            coords[d] = 0;
        }
    }
    return dst;
}

fn callTvmRandn(
    out_dl: *const tl.DLTensor,
    key: u64,
    mean: f32,
    std_dev: f32,
) !void {
    const fn_randn = try resolveTvmOp("randn");
    var args = [_]bind.TVMFFIAny{
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = @constCast(out_dl) } },
        .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = @bitCast(key) } },
        .{ .type_index = bind.kTVMFFIFloat, .zero_padding = 0, .payload = .{ .v_float64 = @floatCast(mean) } },
        .{ .type_index = bind.kTVMFFIFloat, .zero_padding = 0, .payload = .{ .v_float64 = @floatCast(std_dev) } },
        .{ .type_index = bind.kTVMFFIOpaquePtr, .zero_padding = 0, .payload = .{ .v_ptr = null } },
    };
    var res = bind.TVMFFIAny{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
    if (fn_randn(null, &args, @intCast(args.len), &res) != 0) return error.RandnLaunchFailed;
}

fn fillHostRule(
    buf: []u8,
    et: tl.ElementType,
    dims: []const u64,
    key: u64,
    init: kc.InitRule,
) !void {
    var total: u64 = 1;
    for (dims) |d| total *= d;
    const n: usize = @intCast(total);
    if (n == 0) return;

    switch (init) {
        .offsets => |v| @memcpy(buf, std.mem.sliceAsBytes(v)),
        .routing => |v| {
            _ = v.recipe.fill(v.field, buf);
        },
        .gaussian => |g| {
            var shape_i64: [tl.max_ndim]i64 = @splat(0);
            for (dims, 0..) |d, i| shape_i64[i] = @intCast(d);
            const dl_dt = et.toDL();
            const rc = zig_randn_cpu(
                buf.ptr,
                dl_dt.code,
                dl_dt.bits,
                @intCast(dims.len),
                if (dims.len > 0) &shape_i64 else null,
                key,
                g.mean,
                g.std_dev,
            );
            if (rc != 0) return error.RandnCpuFailed;
        },
        .positive_scale => |p| {
            const lo: f64 = @floatCast(p.min);
            const span: f64 = @as(f64, @floatCast(p.max)) - lo;
            for (0..n) |i| {
                const r = splitmix64(key +% @as(u64, i));
                const u: f64 = @as(f64, @floatFromInt(r >> 40)) / 16777216.0;
                writeFloatElem(et, buf, i, @floatCast(lo + u * span));
            }
        },
        .e8m0_exponents => |e| {
            const min_e: i32 = e.min_exp;
            const max_e: i32 = e.max_exp;
            const span: u64 = @intCast(@max(max_e - min_e + 1, 1));
            for (0..n) |i| {
                const r = splitmix64(key +% @as(u64, i));
                const exp_val: i32 = min_e + @as(i32, @intCast(r % span));
                const byte: u8 = @intCast(std.math.clamp(127 + exp_val, 0, 254));
                buf[i] = byte;
            }
        },
        .constant_f32 => |v| {
            for (0..n) |i| writeFloatElem(et, buf, i, v);
        },
        .cyclic_i32 => |modulus| {
            for (std.mem.bytesAsSlice(u32, buf), 0..) |*v, i| v.* = @intCast(i % modulus);
        },
        .constant_i32 => |v| {
            for (0..n) |i| writeIntElem(et, buf, i, v);
        },
        .rope_freqs => |r| {
            if (dims.len < 2) return error.InvalidRopeShape;
            const width: usize = @intCast(dims[dims.len - 1]);
            const rows: usize = n / width;
            const half: usize = width / 2;
            const base_f64: f64 = @floatCast(r.base);
            const hd_f64: f64 = @floatFromInt(r.head_dim);
            for (0..rows) |pos| {
                const pos_f64: f64 = @floatFromInt(pos);
                for (0..half) |j| {
                    const exponent = (2.0 * @as(f64, @floatFromInt(j))) / hd_f64;
                    const inv_freq = 1.0 / std.math.pow(f64, base_f64, exponent);
                    const angle = pos_f64 * inv_freq;
                    const c: f32 = @floatCast(@cos(angle));
                    const s: f32 = @floatCast(@sin(angle));
                    writeFloatElem(et, buf, pos * width + 2 * j, c);
                    writeFloatElem(et, buf, pos * width + 2 * j + 1, s);
                }
            }
        },
        .varlen_seqlens => |v| {
            var acc: i32 = 0;
            writeIntElem(et, buf, 0, 0);
            for (v.lengths, 0..) |len, i| {
                acc += @intCast(len);
                if (i + 1 < n) writeIntElem(et, buf, i + 1, acc);
            }
        },
        .visibility_bits => |v| {
            if (dims.len != 2) return error.InvalidVisibilityShape;
            const num_seq: usize = @intCast(dims[0]);
            const num_words: usize = @intCast(dims[1]);
            for (0..num_seq) |q| {
                for (0..num_words) |w| {
                    var word: u32 = 0;
                    for (0..32) |bit| {
                        const k = w * 32 + bit;
                        if (k >= num_seq) break;
                        if (v.pattern.visible(q, k)) word |= (@as(u32, 1) << @intCast(bit));
                    }
                    writeIntElem(et, buf, q * num_words + w, @bitCast(word));
                }
            }
        },
        .window_sizes => |ws| {
            const half = n / 2;
            for (0..half) |i| writeIntElem(et, buf, i, ws.left);
            for (half..n) |i| writeIntElem(et, buf, i, ws.right);
        },
        .adversarial => |pat| {
            switch (pat) {
                .all_zeros => @memset(buf, 0),
                .subnormals => {
                    const val: f32 = switch (et) {
                        .bf16 => @floatCast(std.math.ldexp(@as(f64, 1.0), -130)),
                        .f16 => @floatCast(std.math.ldexp(@as(f64, 1.0), -18)),
                        .fp8_e4m3 => @floatCast(std.math.ldexp(@as(f64, 1.0), -9)),
                        .fp8_e5m2 => @floatCast(std.math.ldexp(@as(f64, 1.0), -16)),
                        else => @floatCast(std.math.ldexp(@as(f64, 1.0), -130)),
                    };
                    for (0..n) |i| writeFloatElem(et, buf, i, val);
                },
                .large_finite => {
                    const val: f32 = switch (et) {
                        .f16 => 65000.0,
                        .fp8_e4m3 => 400.0,
                        .fp8_e5m2 => 50000.0,
                        else => 10000.0,
                    };
                    for (0..n) |i| writeFloatElem(et, buf, i, val);
                },
                .near_fp8_max => {
                    for (0..n) |i| writeFloatElem(et, buf, i, if ((i & 1) == 0) 448.0 else -448.0);
                },
                .alternating_sign => {
                    for (0..n) |i| writeFloatElem(et, buf, i, if ((i & 1) == 0) 1.0 else -1.0);
                },
            }
        },
        .fp8_quantized_data, .fp8_quantized_scale, .mxfp8_quantized_data, .mxfp8_quantized_scale => {
            return error.UnexpectedQuantizedInit;
        },
    }
}

const QuantizedBuiltPair = struct {
    parent_id: []const u8,
    data: *ManagedTensor,
    scale: *ManagedTensor,
};

fn buildFp8QuantizedPair(
    mem: *CaseMem,
    dev: tl.DeviceInfo,
    op_name: []const u8,
    case_id: []const u8,
    case_epoch: u64,
    data_input: kc.TensorInput,
) !QuantizedBuiltPair {
    const q = data_input.init.fp8_quantized_data;
    const eff_epoch = dump_json.effectiveEpoch(case_epoch, data_input.seed_epoch);
    const parent_key = hash_keys.randnKey(op_name, case_id, q.parent_id, eff_epoch);

    var dims: [tl.max_ndim]u64 = @splat(0);
    for (data_input.axes, 0..) |ax, i| dims[i] = ax.extent;
    const shape_slice = if (data_input.view) |v| v.shape else dims[0..data_input.axes.len];

    const x_parent = try mem.createTensor(shape_slice, null, q.parent_element, false);
    try callTvmRandn(&x_parent.dl, parent_key, 0.0, q.std_dev);

    const QOp = host.ops.quantize.quantize_fp8;
    const q_args: tl.OutputLayoutArgs(tl.HostLayoutEvaluator, QOp.Params) = .{
        .x = x_parent.toDescriptor(),
        .granularity = q.granularity,
        .scale_layout = q.scale_layout,
        .static_scale = null,
        .q_out = .{},
        .scale_out = tl.HostLayoutEvaluator.CallerOutput.withElementType(q.scale_element),
        .amax_scratch = .{},
    };
    const layouts = try bind.resolveHostOutputLayouts(QOp, dev, q_args);
    const q_out = try mem.createFromOutputBuffer(layouts.q_out);
    const scale_out = try mem.createFromOutputBuffer(layouts.scale_out orelse return error.MissingQuantizedScale);
    const amax_opt: ?*ManagedTensor = if (layouts.amax_scratch) |ab| try mem.createFromOutputBuffer(ab) else null;

    const fn_q = try resolveTvmOp("quantize_fp8");
    var ffi_args = [_]bind.TVMFFIAny{
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &x_parent.dl } },
        .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = @backingInt(q.granularity) } },
        .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = @backingInt(q.scale_layout) } },
        .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } },
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &q_out.dl } },
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &scale_out.dl } },
        if (amax_opt) |am|
            .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &am.dl } }
        else
            .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } },
        .{ .type_index = bind.kTVMFFIOpaquePtr, .zero_padding = 0, .payload = .{ .v_ptr = null } },
    };
    var res = bind.TVMFFIAny{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
    if (fn_q(null, &ffi_args, @intCast(ffi_args.len), &res) != 0) return error.QuantizeFp8InputFailed;

    return .{
        .parent_id = q.parent_id,
        .data = q_out,
        .scale = scale_out,
    };
}

fn buildMxfp8QuantizedPair(
    mem: *CaseMem,
    dev: tl.DeviceInfo,
    op_name: []const u8,
    case_id: []const u8,
    case_epoch: u64,
    data_input: kc.TensorInput,
) !QuantizedBuiltPair {
    const q = data_input.init.mxfp8_quantized_data;
    const eff_epoch = dump_json.effectiveEpoch(case_epoch, data_input.seed_epoch);
    const parent_key = hash_keys.randnKey(op_name, case_id, q.parent_id, eff_epoch);

    var dims: [tl.max_ndim]u64 = @splat(0);
    for (data_input.axes, 0..) |ax, i| dims[i] = ax.extent;
    const shape_slice = if (data_input.view) |v| v.shape else dims[0..data_input.axes.len];

    const x_parent = try mem.createTensor(shape_slice, null, q.parent_element, false);
    try callTvmRandn(&x_parent.dl, parent_key, 0.0, q.std_dev);

    const QOp = host.ops.quantize.quantize_mxfp8;
    const q_args: tl.OutputLayoutArgs(tl.HostLayoutEvaluator, QOp.Params) = .{
        .x = x_parent.toDescriptor(),
        .axis_mode = q.axis_mode,
        .q_out = .{},
        .scale_out = .{},
        .col_q_out = .{},
        .col_scale_out = .{},
    };
    const layouts = try bind.resolveHostOutputLayouts(QOp, dev, q_args);
    const q_out = try mem.createFromOutputBuffer(layouts.q_out);
    const scale_out = try mem.createFromOutputBuffer(layouts.scale_out);
    const col_q_opt: ?*ManagedTensor = if (layouts.col_q_out) |b| try mem.createFromOutputBuffer(b) else null;
    const col_s_opt: ?*ManagedTensor = if (layouts.col_scale_out) |b| try mem.createFromOutputBuffer(b) else null;

    const fn_q = try resolveTvmOp("quantize_mxfp8");
    var ffi_args = [_]bind.TVMFFIAny{
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &x_parent.dl } },
        .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = @backingInt(q.axis_mode) } },
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &q_out.dl } },
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &scale_out.dl } },
        if (col_q_opt) |cq|
            .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &cq.dl } }
        else
            .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } },
        if (col_s_opt) |cs|
            .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &cs.dl } }
        else
            .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } },
        .{ .type_index = bind.kTVMFFIOpaquePtr, .zero_padding = 0, .payload = .{ .v_ptr = null } },
    };
    var res = bind.TVMFFIAny{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
    if (fn_q(null, &ffi_args, @intCast(ffi_args.len), &res) != 0) return error.QuantizeMxfp8InputFailed;

    return .{
        .parent_id = q.parent_id,
        .data = q_out,
        .scale = scale_out,
    };
}

fn buildDirectInputTensor(
    mem: *CaseMem,
    op_name: []const u8,
    case_id: []const u8,
    field_name: []const u8,
    case_epoch: u64,
    input: kc.TensorInput,
) !*ManagedTensor {
    var dims: [tl.max_ndim]u64 = @splat(0);
    for (input.axes, 0..) |ax, i| dims[i] = ax.extent;
    const shape_slice = dims[0..input.axes.len];

    const eff_epoch = dump_json.effectiveEpoch(case_epoch, input.seed_epoch);
    const key = hash_keys.randnKey(op_name, case_id, field_name, eff_epoch);

    const t = try mem.createTensor(shape_slice, input.stride_override, input.element_type, input.is_cpu);
    const nbytes = t.nbytes();
    if (nbytes == 0) return t;

    if (!input.is_cpu and input.stride_override == null and input.init == .gaussian) {
        const g = input.init.gaussian;
        try callTvmRandn(&t.dl, key, g.mean, g.std_dev);
        return t;
    }

    const contig_buf = try mem.gpa.alloc(u8, nbytes);
    defer mem.gpa.free(contig_buf);
    try fillHostRule(contig_buf, input.element_type, shape_slice, key, input.init);

    if (input.stride_override) |st| {
        const strided = try scatterRowMajorToStrided(mem.gpa, input.element_type, shape_slice, st, t.alloc_bytes, contig_buf);
        defer mem.gpa.free(strided);
        if (input.is_cpu) {
            @memcpy(t.host_buf.?[0..t.alloc_bytes], strided[0..t.alloc_bytes]);
        } else {
            if (mem.cuda.cuMemcpyHtoD(t.dev_ptr, strided.ptr, t.alloc_bytes) != CUDA_SUCCESS) {
                return error.CudaMemcpyFailed;
            }
        }
    } else if (input.is_cpu) {
        @memcpy(t.host_buf.?[0..nbytes], contig_buf);
    } else {
        if (mem.cuda.cuMemcpyHtoD(t.dev_ptr, contig_buf.ptr, nbytes) != CUDA_SUCCESS) {
            return error.CudaMemcpyFailed;
        }
    }
    return t;
}

fn PreparedCall(comptime Op: type) type {
    const N = @typeInfo(Op.Params).@"struct".field_names.len;
    return struct {
        params: Op.Params,
        ffi_args: [N + 1]bind.TVMFFIAny,
        outputs: tl.OutputLayouts(tl.HostLayoutEvaluator, Op.Params),
        out_tensors: [N]?*ManagedTensor,
    };
}

fn prepareOpCase(
    comptime Op: type,
    comptime op_name: [:0]const u8,
    case: kc.KernelCase(Op.Params),
    dev: tl.DeviceInfo,
    mem: *CaseMem,
) !PreparedCall(Op) {
    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";
    const N = s_info.field_names.len;

    var quant_pairs: [tl.max_params]QuantizedBuiltPair = undefined;
    var num_pairs: usize = 0;

    // Pass 1: Build each FP8/MXFP8 quantized (data, scale) pair once per `parent_id`.
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        if (k == .tensor or k == .opt_tensor) {
            const opt_ti: ?kc.TensorInput = if (k == .tensor) @field(case.inputs, fname) else @field(case.inputs, fname);
            if (opt_ti) |ti| {
                switch (ti.init) {
                    .fp8_quantized_data => {
                        quant_pairs[num_pairs] = try buildFp8QuantizedPair(mem, dev, op_name, case.id, case.seed_epoch, ti);
                        num_pairs += 1;
                    },
                    .mxfp8_quantized_data => |q| make: {
                        for (quant_pairs[0..num_pairs]) |pair| if (std.mem.eql(u8, pair.parent_id, q.parent_id)) break :make;
                        quant_pairs[num_pairs] = try buildMxfp8QuantizedPair(mem, dev, op_name, case.id, case.seed_epoch, ti);
                        num_pairs += 1;
                    },
                    else => {},
                }
            }
        }
    }

    // Pass 2: Materialize all input tensors and populate `HostLayoutEvaluator` args.
    var field_tensors: [N]?*ManagedTensor = @splat(null);
    var layout_args: tl.OutputLayoutArgs(tl.HostLayoutEvaluator, Op.Params) = undefined;

    inline for (s_info.field_names, s_info.field_types, 0..) |fname, ft, idx| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        switch (k) {
            .tensor => {
                const ti = @field(case.inputs, fname);
                const t = try resolveOrBuildInput(mem, op_name, case.id, fname, case.seed_epoch, ti, quant_pairs[0..num_pairs]);
                field_tensors[idx] = t;
                @field(layout_args, fname) = t.toDescriptor();
            },
            .opt_tensor => {
                if (@field(case.inputs, fname)) |ti| {
                    const t = try resolveOrBuildInput(mem, op_name, case.id, fname, case.seed_epoch, ti, quant_pairs[0..num_pairs]);
                    field_tensors[idx] = t;
                    @field(layout_args, fname) = t.toDescriptor();
                } else {
                    @field(layout_args, fname) = null;
                }
            },
            .mut_tensor, .opt_mut_tensor => {
                @field(layout_args, fname) = dump_json.callerOutputFromSpec(@field(case.outputs, fname));
            },
            .int => {
                const v = @field(case.inputs, fname);
                if (comptime @FieldType(Op.Params, fname) == tl.Dim) {
                    @field(layout_args, fname) = @intCast(v);
                } else {
                    @field(layout_args, fname) = v;
                }
            },
            .int_enum, .float, .bool => {
                @field(layout_args, fname) = @field(case.inputs, fname);
            },
        }
    }

    // Pass 3: Resolve output & workspace layouts and allocate device buffers.
    const layouts = try bind.resolveHostOutputLayouts(Op, dev, layout_args);

    var params: Params = undefined;
    var ffi_args: [N + 1]bind.TVMFFIAny = undefined;
    var out_tensors: [N]?*ManagedTensor = @splat(null);

    inline for (s_info.field_names, s_info.field_types, 0..) |fname, ft, idx| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        switch (k) {
            .tensor => {
                const t = field_tensors[idx].?;
                @field(params, fname) = .{ .dl = &t.dl };
                ffi_args[idx] = .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &t.dl } };
            },
            .opt_tensor => {
                if (field_tensors[idx]) |t| {
                    @field(params, fname) = .{ .dl = &t.dl };
                    ffi_args[idx] = .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &t.dl } };
                } else {
                    @field(params, fname) = null;
                    ffi_args[idx] = .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
                }
            },
            .mut_tensor => {
                const ob = @field(layouts, fname);
                const t = try mem.createFromOutputBuffer(ob);
                out_tensors[idx] = t;
                @field(params, fname) = .{ .dl = &t.dl };
                ffi_args[idx] = .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &t.dl } };
            },
            .opt_mut_tensor => {
                if (@field(layouts, fname)) |ob| {
                    const t = try mem.createFromOutputBuffer(ob);
                    out_tensors[idx] = t;
                    @field(params, fname) = .{ .dl = &t.dl };
                    ffi_args[idx] = .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &t.dl } };
                } else {
                    @field(params, fname) = null;
                    ffi_args[idx] = .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
                }
            },
            .int => {
                const v = @field(case.inputs, fname);
                @field(params, fname) = if (@FieldType(Op.Params, fname) == tl.Dim) @fromBackingInt(v) else v;
                ffi_args[idx] = .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = v } };
            },
            .int_enum => {
                const v = @field(case.inputs, fname);
                @field(params, fname) = if (@FieldType(Op.Params, fname) == tl.Dim) @fromBackingInt(v) else v;
                ffi_args[idx] = .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = @backingInt(v) } };
            },
            .float => {
                const v = @field(case.inputs, fname);
                @field(params, fname) = v;
                ffi_args[idx] = .{ .type_index = bind.kTVMFFIFloat, .zero_padding = 0, .payload = .{ .v_float64 = v } };
            },
            .bool => {
                const v = @field(case.inputs, fname);
                @field(params, fname) = v;
                ffi_args[idx] = .{ .type_index = bind.kTVMFFIBool, .zero_padding = 0, .payload = .{ .v_int64 = @intFromBool(v) } };
            },
        }
    }

    // Trailing CUDA stream argument (`null` = default stream).
    ffi_args[N] = .{ .type_index = bind.kTVMFFIOpaquePtr, .zero_padding = 0, .payload = .{ .v_ptr = null } };

    return .{
        .params = params,
        .ffi_args = ffi_args,
        .outputs = layouts,
        .out_tensors = out_tensors,
    };
}

fn inputView(mem: *CaseMem, parent: *ManagedTensor, input: kc.TensorInput) !*ManagedTensor {
    const v = input.view orelse return parent;
    if (v.strides.len != input.axes.len or v.shape.len != parent.dl.ndim) return error.InvalidParent;
    for (v.shape, 0..) |d, i| if (d != parent.dl.dim(i)) return error.InvalidParent;
    const t = try mem.arena.allocator().create(ManagedTensor);
    t.* = parent.*;
    var end = v.offset;
    for (input.axes, v.strides, 0..) |axis, stride, i| {
        t.shape[i] = @intCast(axis.extent);
        t.strides[i] = @intCast(stride);
        end += (axis.extent -| 1) * stride;
    }
    if (end >= parent.numel()) return error.InvalidView;
    t.dl.ndim = @intCast(input.axes.len);
    t.dl.shape = &t.shape;
    t.dl.strides = &t.strides;
    t.has_custom_strides = true;
    t.dev_ptr += v.offset * t.element_type.byteSize();
    t.dl.data = @ptrFromInt(t.dev_ptr);
    t.alloc_bytes = (end - v.offset + 1) * t.element_type.byteSize();
    return t;
}

fn resolveOrBuildInput(
    mem: *CaseMem,
    op_name: []const u8,
    case_id: []const u8,
    field_name: []const u8,
    case_epoch: u64,
    input: kc.TensorInput,
    pairs: []const QuantizedBuiltPair,
) !*ManagedTensor {
    switch (input.init) {
        .fp8_quantized_data => |q| {
            for (pairs) |p| {
                if (std.mem.eql(u8, p.parent_id, q.parent_id)) return inputView(mem, p.data, input);
            }
            return error.MissingQuantizedPair;
        },
        .fp8_quantized_scale => |q| {
            for (pairs) |p| {
                if (std.mem.eql(u8, p.parent_id, q.parent_id)) return inputView(mem, p.scale, input);
            }
            return error.MissingQuantizedPair;
        },
        .mxfp8_quantized_data => |q| {
            for (pairs) |p| {
                if (std.mem.eql(u8, p.parent_id, q.parent_id)) return inputView(mem, p.data, input);
            }
            return error.MissingQuantizedPair;
        },
        .mxfp8_quantized_scale => |q| {
            for (pairs) |p| {
                if (std.mem.eql(u8, p.parent_id, q.parent_id)) return inputView(mem, p.scale, input);
            }
            return error.MissingQuantizedPair;
        },
        else => {
            if (input.view) |v| {
                const slot = try mem.parents.getOrPut(mem.arena.allocator(), v.id);
                if (!slot.found_existing) {
                    var axes: [tl.max_ndim]kc.Axis = undefined;
                    for (v.shape, 0..) |d, i| axes[i] = kc.Axis.fixed(d);
                    var spec = input;
                    spec.view = null;
                    spec.axes = axes[0..v.shape.len];
                    slot.value_ptr.* = try buildDirectInputTensor(mem, op_name, case_id, v.id, case_epoch, spec);
                }
                return inputView(mem, slot.value_ptr.*, input);
            }
            return buildDirectInputTensor(mem, op_name, case_id, field_name, case_epoch, input);
        },
    }
}

// ============================================================================
// Formatting helpers for shape strings, dynamic extents, and diagnostics
// ============================================================================

fn formatAxesDims(arena: std.mem.Allocator, axes: []const kc.Axis) ![]const u8 {
    var aw: std.Io.Writer.Allocating = .init(arena);
    for (axes, 0..) |ax, i| {
        if (i > 0) try aw.writer.writeByte('x');
        try aw.writer.print("{d}", .{ax.extent});
    }
    return aw.written();
}

fn formatCaseShape(comptime Op: type, arena: std.mem.Allocator, case: kc.KernelCase(Op.Params)) ![]const u8 {
    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";

    const InputsT = kc.CaseInputs(Params);

    // GEMM convenience: show MxNxK when `a` and (`b` or `w1`) are TensorInputs.
    if (comptime @hasField(InputsT, "a") and @FieldType(InputsT, "a") == kc.TensorInput) {
        const a_ti: kc.TensorInput = @field(case.inputs, "a");
        if (a_ti.axes.len >= 2) {
            var m: u64 = 1;
            for (a_ti.axes[0 .. a_ti.axes.len - 1]) |ax| m *= ax.extent;
            const k = a_ti.axes[a_ti.axes.len - 1].extent;
            if (comptime @hasField(InputsT, "b") and @FieldType(InputsT, "b") == kc.TensorInput) {
                const b_ti: kc.TensorInput = @field(case.inputs, "b");
                if (b_ti.axes.len == 2) {
                    const n = b_ti.axes[0].extent;
                    return std.fmt.allocPrint(arena, "{d}x{d}x{d}", .{ m, n, k });
                }
            }
            if (comptime @hasField(InputsT, "w1") and @FieldType(InputsT, "w1") == kc.TensorInput) {
                const w1_ti: kc.TensorInput = @field(case.inputs, "w1");
                if (w1_ti.axes.len == 2) {
                    const n = w1_ti.axes[0].extent;
                    return std.fmt.allocPrint(arena, "{d}x{d}x{d}", .{ m, n, k });
                }
            }
        }
    }

    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        if (k == .tensor) {
            return formatAxesDims(arena, @field(case.inputs, fname).axes);
        }
    }
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        if (k == .mut_tensor or k == .opt_mut_tensor) {
            if (@field(case.outputs, fname).axes) |axes| {
                return formatAxesDims(arena, axes);
            }
        }
    }
    return "-";
}

fn firstDynamicExtent(comptime Op: type, case: kc.KernelCase(Op.Params)) u64 {
    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        if (k == .tensor) {
            for (@field(case.inputs, fname).axes) |ax| {
                if (ax.dynamic_name != null) return ax.extent;
            }
        } else if (k == .opt_tensor) {
            if (@field(case.inputs, fname)) |ti| {
                for (ti.axes) |ax| {
                    if (ax.dynamic_name != null) return ax.extent;
                }
            }
        }
    }
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        if (k == .mut_tensor or k == .opt_mut_tensor) {
            if (@field(case.outputs, fname).axes) |axes| {
                for (axes) |ax| {
                    if (ax.dynamic_name != null) return ax.extent;
                }
            }
        }
    }
    return 0;
}

fn formatToleranceShort(arena: std.mem.Allocator, tol: kc.Tolerance) ![]const u8 {
    return switch (tol) {
        .bitwise => "bitwise",
        .ulp => |u| std.fmt.allocPrint(arena, "ulp<={d}", .{u.max_ulp}),
        .ulp_split => |us| std.fmt.allocPrint(arena, "ulp<={d}/{d}", .{ us.normal_ulp, us.subnormal_ulp }),
        .atol_rtol => |ar| std.fmt.allocPrint(arena, "a={e:.1},r={e:.1}", .{ ar.atol, ar.rtol }),
    };
}

fn formatCoords(arena: std.mem.Allocator, coords: [tl.max_ndim]u64, ndim: u8) ![]const u8 {
    var aw: std.Io.Writer.Allocating = .init(arena);
    try aw.writer.writeByte('[');
    for (0..ndim) |i| {
        if (i > 0) try aw.writer.writeByte(',');
        try aw.writer.print("{d}", .{coords[i]});
    }
    try aw.writer.writeByte(']');
    return aw.written();
}

fn matchesFilter(filter: ?[]const u8, op_name: []const u8, family: []const u8, case_id: []const u8) bool {
    const f = filter orelse return true;
    if (f.len == 0) return true;
    return std.mem.indexOf(u8, case_id, f) != null or
        std.mem.indexOf(u8, op_name, f) != null or
        std.mem.indexOf(u8, family, f) != null;
}

// ============================================================================
// Subcommand 1: `verify`
// ============================================================================

fn opMayRequireWorkspaceAtZero(comptime op_name: []const u8, dev: tl.DeviceInfo) bool {
    if (comptime std.mem.eql(u8, op_name, "gemm_glu_quantize")) return true;
    if (comptime std.mem.eql(u8, op_name, "gemm_mxfp8_qk_rms_norm_rope")) return true;
    if (comptime std.mem.eql(u8, op_name, "glu_quantize")) return true;
    if (comptime std.mem.eql(u8, op_name, "attn_fwd")) return dev.isSm90a();
    return false;
}

const OutputCheckSummary = struct {
    all_passed: bool = true,
    tol_summary: []const u8 = "-",
    max_diff_summary: []const u8 = "0",
    err_detail: ?[]const u8 = null,
    fail_heatmap: ?ref_compare.Heatmap2D = null,
};

fn compareOutputsAgainstRef(
    comptime Op: type,
    case: kc.KernelCase(Op.Params),
    out_tensors: anytype,
    cuda: *const CudaRuntime,
    case_ref_dir: []const u8,
    is_split_k: bool,
    label_prefix: []const u8,
    io: std.Io,
    gpa: std.mem.Allocator,
    report_arena: std.mem.Allocator,
) !OutputCheckSummary {
    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";

    var out: OutputCheckSummary = .{};
    var worst_abs: f64 = -1.0;
    var worst_ulp: u64 = 0;

    inline for (s_info.field_names, s_info.field_types, 0..) |fname, ft, idx| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        if (k == .mut_tensor or k == .opt_mut_tensor) {
            if (@field(case.tolerances, fname)) |out_tol| {
                const eff_tol = if (is_split_k) (out_tol.on_split_k orelse out_tol.default) else out_tol.default;
                if (std.mem.eql(u8, out.tol_summary, "-")) {
                    out.tol_summary = try formatToleranceShort(report_arena, eff_tol);
                }

                if (out_tensors[idx]) |ot| check_field: {
                    var dims_arr = ot.dimsU64();
                    const dims_slice = dims_arr[0..@intCast(ot.dl.ndim)];
                    var raw_len = ot.alloc_bytes;
                    if (@field(case.outputs, fname).compare_rows) |rows| {
                        if (dims_slice.len == 0 or rows > dims_slice[0]) return error.InvalidComparisonExtent;
                        dims_slice[0] = rows;
                        if (rows == 0) {
                            const meta = ref_compare.readRefFieldMeta(gpa, io, case_ref_dir, fname) catch |err| {
                                out.all_passed = false;
                                if (out.err_detail == null) {
                                    out.err_detail = try std.fmt.allocPrint(
                                        report_arena,
                                        "{s}output '{s}' empty-extent meta error at {s}: {s}",
                                        .{ label_prefix, fname, case_ref_dir, @errorName(err) },
                                    );
                                }
                                out.max_diff_summary = "ref_err";
                                break :check_field;
                            };
                            const et_ok = meta.element_type == ot.element_type or
                                (meta.element_type.isE8m0Compatible() and ot.element_type.isE8m0Compatible());
                            if (meta.nbytes != 0 or !et_ok) {
                                out.all_passed = false;
                                if (out.err_detail == null) {
                                    out.err_detail = try std.fmt.allocPrint(
                                        report_arena,
                                        "{s}output '{s}' empty-extent schema mismatch (meta.nbytes={d}, et={s})",
                                        .{ label_prefix, fname, meta.nbytes, meta.element_type.jsonName() },
                                    );
                                }
                                out.max_diff_summary = "schema_err";
                            }
                            break :check_field;
                        }
                        const row_stride: usize = @intCast(ot.strides[0]);
                        raw_len = raw_len - (ot.dimsU64()[0] - rows) * row_stride * ot.element_type.byteSize();
                    }
                    const raw_host = try gpa.alloc(u8, raw_len);
                    defer gpa.free(raw_host);

                    if (raw_len > 0) {
                        if (ot.dl.isCpu()) {
                            @memcpy(raw_host, ot.host_buf.?[0..raw_len]);
                        } else {
                            if (cuda.cuMemcpyDtoH(raw_host.ptr, ot.dev_ptr, raw_len) != CUDA_SUCCESS) {
                                out.all_passed = false;
                                if (out.err_detail == null) {
                                    out.err_detail = try std.fmt.allocPrint(report_arena, "{s}output '{s}': cuMemcpyDtoH failed", .{ label_prefix, fname });
                                }
                                out.max_diff_summary = "dtoh_err";
                                break :check_field;
                            }
                        }
                    }

                    const got_contig = try compactStridedToRowMajor(
                        gpa,
                        ot.element_type,
                        dims_slice,
                        ot.strides[0..dims_slice.len],
                        ot.has_custom_strides,
                        raw_host,
                    );
                    defer gpa.free(got_contig);

                    var cmp = ref_compare.compareAgainstCache(
                        gpa,
                        io,
                        case_ref_dir,
                        fname,
                        ot.element_type,
                        dims_slice,
                        got_contig,
                        out_tol,
                        is_split_k,
                    ) catch |err| {
                        out.all_passed = false;
                        if (out.err_detail == null) {
                            out.err_detail = try std.fmt.allocPrint(
                                report_arena,
                                "{s}output '{s}' ref compare error at {s}: {s}",
                                .{ label_prefix, fname, case_ref_dir, @errorName(err) },
                            );
                        }
                        out.max_diff_summary = "ref_err";
                        break :check_field;
                    };
                    defer cmp.deinit(gpa);

                    if (cmp.max_ulp_diff >= worst_ulp and (eff_tol == .ulp or eff_tol == .ulp_split or eff_tol == .bitwise)) {
                        worst_ulp = cmp.max_ulp_diff;
                        out.max_diff_summary = if (eff_tol == .bitwise and cmp.passed)
                            "0"
                        else
                            try std.fmt.allocPrint(report_arena, "{d} ulp", .{cmp.max_ulp_diff});
                    } else if (cmp.max_abs_diff > worst_abs) {
                        worst_abs = cmp.max_abs_diff;
                        out.max_diff_summary = try std.fmt.allocPrint(report_arena, "{e:.2}", .{cmp.max_abs_diff});
                    }

                    if (!cmp.passed) {
                        out.all_passed = false;
                        if (out.err_detail == null) {
                            const coords_str = try formatCoords(report_arena, cmp.first_bad_coords, cmp.ndim);
                            if (cmp.hash_only_mismatch) {
                                out.err_detail = try std.fmt.allocPrint(
                                    report_arena,
                                    "{s}output '{s}' ({s}): bitwise SHA-256 mismatch (no .bin cached)",
                                    .{ label_prefix, fname, cmp.tolerance_label },
                                );
                            } else {
                                out.err_detail = try std.fmt.allocPrint(
                                    report_arena,
                                    "{s}output '{s}' ({s}): {d}/{d} mismatches (non_finite={d}), max_abs={e:.3}, max_ulp={d}, first@{s}: got={d:.6} (0x{x}) ref={d:.6} (0x{x})",
                                    .{
                                        label_prefix,
                                        fname,
                                        cmp.tolerance_label,
                                        cmp.mismatch_count,
                                        cmp.total_elements,
                                        cmp.non_finite_count,
                                        cmp.max_abs_diff,
                                        cmp.max_ulp_diff,
                                        coords_str,
                                        cmp.first_got_f64,
                                        cmp.first_got_bits,
                                        cmp.first_ref_f64,
                                        cmp.first_ref_bits,
                                    },
                                );
                            }
                        }
                        if (out.fail_heatmap == null) {
                            if (cmp.heatmap) |hm| {
                                out.fail_heatmap = .{
                                    .width = hm.width,
                                    .height = hm.height,
                                    .max_val = hm.max_val,
                                    .values = try report_arena.dupe(f32, hm.values),
                                };
                            }
                        }
                    }
                } else {
                    out.all_passed = false;
                    if (out.err_detail == null) {
                        out.err_detail = try std.fmt.allocPrint(report_arena, "{s}output '{s}' has tolerance but resolved layout was null", .{ label_prefix, fname });
                    }
                    out.max_diff_summary = "missing_out";
                }
            }
        }
    }
    return out;
}

fn verifyOneCase(
    comptime Op: type,
    comptime op_name: [:0]const u8,
    comptime family_name: []const u8,
    case: kc.KernelCase(Op.Params),
    cuda: *const CudaRuntime,
    dev: tl.DeviceInfo,
    refs_dir: []const u8,
    io: std.Io,
    gpa: std.mem.Allocator,
    report_arena: std.mem.Allocator,
) !tui_report.TestCaseReport {
    const shape_str = try formatCaseShape(Op, report_arena, case);
    const rerun_cmd = try std.fmt.allocPrint(report_arena, "zig build test -Dfilter={s}", .{case.id});

    if (dev.sm_arch < case.min_sm_arch or dev.sm_arch > case.max_sm_arch) {
        return .{
            .op_name = op_name,
            .family = family_name,
            .case_id = case.id,
            .shape_str = shape_str,
            .tolerance = "-",
            .max_diff_str = try std.fmt.allocPrint(report_arena, "sm_{d}..{d}", .{ case.min_sm_arch, case.max_sm_arch }),
            .passed = true,
            .skipped = true,
            .cached = false,
            .rerun_cmd = rerun_cmd,
        };
    }

    const ref_key = try dump_json.computeCaseRefCacheKey(Op, op_name, case, gpa);
    const case_ref_dir = try std.fs.path.join(gpa, &.{ refs_dir, &ref_key });
    defer gpa.free(case_ref_dir);

    var mem = CaseMem.init(gpa, cuda);
    defer mem.deinit();

    var prepared = prepareOpCase(Op, op_name, case, dev, &mem) catch |err| {
        const err_msg = std.mem.span(zig_last_error());
        return .{
            .op_name = op_name,
            .family = family_name,
            .case_id = case.id,
            .shape_str = shape_str,
            .tolerance = "-",
            .max_diff_str = "prep_err",
            .passed = false,
            .skipped = false,
            .cached = false,
            .error_detail = try std.fmt.allocPrint(report_arena, "prepare failed: {s} (zig_last_error: {s})", .{ @errorName(err), err_msg }),
            .rerun_cmd = rerun_cmd,
        };
    };

    const fn_op = resolveTvmOp(op_name) catch |err| {
        return .{
            .op_name = op_name,
            .family = family_name,
            .case_id = case.id,
            .shape_str = shape_str,
            .tolerance = "-",
            .max_diff_str = "sym_err",
            .passed = false,
            .skipped = false,
            .cached = false,
            .error_detail = try std.fmt.allocPrint(report_arena, "symbol lookup failed for __tvm_ffi_{s}: {s}", .{ op_name, @errorName(err) }),
            .rerun_cmd = rerun_cmd,
        };
    };

    const opt_ws_idx: ?usize = comptime blk: {
        if (@hasDecl(Op, "allocate_workspace") and Op.allocate_workspace) break :blk null;
        const s_info = @typeInfo(Op.Params).@"struct";
        for (s_info.field_names, s_info.field_types, 0..) |fname, ft, idx| {
            if (std.mem.eql(u8, fname, "workspace") and tl.ParamKind.fromZigType(ft) == .opt_mut_tensor) {
                break :blk idx;
            }
        }
        break :blk null;
    };

    defer _ = zig_set_workspace(0, 0, 0);

    var explicit_ws_bytes: u64 = std.math.maxInt(u64);
    if (opt_ws_idx) |widx| {
        const exact_bytes: u64 = if (prepared.out_tensors[widx]) |wt| wt.alloc_bytes else 0;
        explicit_ws_bytes = @max(exact_bytes, 32 * 1024 * 1024);
        const ws_ptr = try mem.allocGpu(@intCast(explicit_ws_bytes));
        if (zig_set_workspace(0, ws_ptr, explicit_ws_bytes) != 0) {
            return .{
                .op_name = op_name,
                .family = family_name,
                .case_id = case.id,
                .shape_str = shape_str,
                .tolerance = "-",
                .max_diff_str = "ws_err",
                .passed = false,
                .skipped = false,
                .cached = false,
                .error_detail = "zig_set_workspace failed",
                .rerun_cmd = rerun_cmd,
            };
        }
        // Pass None for the optional workspace tensor so the host-configured cuBLAS-style workspace is exercised.
        prepared.ffi_args[widx] = .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
    }

    var res = bind.TVMFFIAny{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
    const rc = fn_op(null, &prepared.ffi_args, @intCast(prepared.ffi_args.len), &res);
    if (rc != 0) {
        const err_msg = std.mem.span(zig_last_error());
        return .{
            .op_name = op_name,
            .family = family_name,
            .case_id = case.id,
            .shape_str = shape_str,
            .tolerance = "-",
            .max_diff_str = "launch_err",
            .passed = false,
            .skipped = false,
            .cached = false,
            .error_detail = try std.fmt.allocPrint(report_arena, "__tvm_ffi_{s} returned {d}: {s}", .{ op_name, rc, err_msg }),
            .rerun_cmd = rerun_cmd,
        };
    }

    cuda.sync() catch |err| {
        return .{
            .op_name = op_name,
            .family = family_name,
            .case_id = case.id,
            .shape_str = shape_str,
            .tolerance = "-",
            .max_diff_str = "sync_err",
            .passed = false,
            .skipped = false,
            .cached = false,
            .error_detail = try std.fmt.allocPrint(report_arena, "cuCtxSynchronize failed: {s}", .{@errorName(err)}),
            .rerun_cmd = rerun_cmd,
        };
    };

    const is_split_k = if (comptime @hasDecl(Op, "isSplitK")) Op.isSplitK(dev, prepared.params, explicit_ws_bytes) else false;
    var summary = try compareOutputsAgainstRef(
        Op,
        case,
        prepared.out_tensors,
        cuda,
        case_ref_dir,
        is_split_k,
        "",
        io,
        gpa,
        report_arena,
    );

    // Second pass for optional-workspace ops: verify strict 0-byte workspace behavior on GPU.
    if (summary.all_passed and opt_ws_idx != null) {
        _ = zig_set_workspace(0, 0, 0);
        const s_info = @typeInfo(Op.Params).@"struct";
        inline for (s_info.field_names, s_info.field_types, 0..) |fname, ft, idx| {
            const k = comptime tl.ParamKind.fromZigType(ft);
            if ((k == .mut_tensor or k == .opt_mut_tensor) and @field(case.tolerances, fname) != null) {
                if (prepared.out_tensors[idx]) |ot| {
                    if (!ot.dl.isCpu() and ot.alloc_bytes > 0) {
                        _ = cuda.cuMemsetD8(ot.dev_ptr, 0, ot.alloc_bytes);
                    }
                }
            }
        }
        var res0 = bind.TVMFFIAny{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
        const rc0 = fn_op(null, &prepared.ffi_args, @intCast(prepared.ffi_args.len), &res0);
        if (rc0 != 0) {
            const err_msg = std.mem.span(zig_last_error());
            const allowed = opMayRequireWorkspaceAtZero(op_name, dev) and std.mem.eql(u8, err_msg, "WorkspaceRequired");
            if (!allowed) {
                summary.all_passed = false;
                summary.max_diff_summary = "ws0_err";
                summary.err_detail = try std.fmt.allocPrint(
                    report_arena,
                    "[ws=0] __tvm_ffi_{s} returned {d}: {s}",
                    .{ op_name, rc0, err_msg },
                );
            }
        } else {
            cuda.sync() catch |err| {
                return .{
                    .op_name = op_name,
                    .family = family_name,
                    .case_id = case.id,
                    .shape_str = shape_str,
                    .tolerance = summary.tol_summary,
                    .max_diff_str = "sync_err",
                    .passed = false,
                    .skipped = false,
                    .cached = false,
                    .error_detail = try std.fmt.allocPrint(report_arena, "[ws=0] cuCtxSynchronize failed: {s}", .{@errorName(err)}),
                    .rerun_cmd = rerun_cmd,
                };
            };
            const is_split_k0 = if (comptime @hasDecl(Op, "isSplitK")) Op.isSplitK(dev, prepared.params, 0) else false;
            if (is_split_k0) {
                summary.all_passed = false;
                summary.max_diff_summary = "ws0_sk";
                summary.err_detail = "[ws=0] isSplitK returned true at 0-byte workspace";
            } else {
                const s0 = try compareOutputsAgainstRef(
                    Op,
                    case,
                    prepared.out_tensors,
                    cuda,
                    case_ref_dir,
                    false,
                    "[ws=0] ",
                    io,
                    gpa,
                    report_arena,
                );
                if (!s0.all_passed) summary = s0;
            }
        }
    }

    return .{
        .op_name = op_name,
        .family = family_name,
        .case_id = case.id,
        .shape_str = shape_str,
        .tolerance = summary.tol_summary,
        .max_diff_str = summary.max_diff_summary,
        .passed = summary.all_passed,
        .skipped = false,
        .cached = false,
        .error_detail = summary.err_detail,
        .rerun_cmd = rerun_cmd,
        .heatmap = summary.fail_heatmap,
    };
}

fn writeVerifyResultJson(
    io: std.Io,
    path: []const u8,
    op_label: []const u8,
    family_label: []const u8,
    gpu_stamp: ?[]const u8,
    reports: []const tui_report.TestCaseReport,
) !void {
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var fbuf: [32 * 1024]u8 = undefined;
    var fw = file.writer(io, &fbuf);
    const w = &fw.interface;

    try w.writeAll("{\"op\":");
    try dump_json.writeJsonString(w, op_label);
    try w.writeAll(",\"family\":");
    try dump_json.writeJsonString(w, family_label);
    try w.writeAll(",\"gpu_stamp\":");
    if (gpu_stamp) |gs| {
        try dump_json.writeJsonString(w, gs);
    } else {
        try w.writeAll("null");
    }
    try w.writeAll(",\"cases\":[");

    for (reports, 0..) |r, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"op_name\":");
        try dump_json.writeJsonString(w, r.op_name);
        try w.writeAll(",\"family\":");
        try dump_json.writeJsonString(w, r.family);
        try w.writeAll(",\"case_id\":");
        try dump_json.writeJsonString(w, r.case_id);
        try w.writeAll(",\"shape_str\":");
        try dump_json.writeJsonString(w, r.shape_str);
        try w.writeAll(",\"tolerance\":");
        try dump_json.writeJsonString(w, r.tolerance);
        try w.writeAll(",\"max_diff_str\":");
        try dump_json.writeJsonString(w, r.max_diff_str);
        try w.print(",\"passed\":{},\"skipped\":{},\"error_detail\":", .{ r.passed, r.skipped });
        if (r.error_detail) |ed| {
            try dump_json.writeJsonString(w, ed);
        } else {
            try w.writeAll("null");
        }
        try w.writeAll(",\"rerun_cmd\":");
        if (r.rerun_cmd) |rc| {
            try dump_json.writeJsonString(w, rc);
        } else {
            try w.writeAll("null");
        }
        try w.writeAll(",\"heatmap\":");
        if (r.heatmap) |hm| {
            const mv: f64 = if (std.math.isFinite(hm.max_val)) @floatCast(hm.max_val) else 0.0;
            try w.print("{{\"width\":{d},\"height\":{d},\"max_val\":{d},\"values\":[", .{ hm.width, hm.height, mv });
            for (hm.values, 0..) |v, vi| {
                if (vi > 0) try w.writeByte(',');
                if (std.math.isFinite(v)) {
                    try w.print("{d}", .{v});
                } else {
                    try w.print("{d}", .{std.math.floatMax(f32)});
                }
            }
            try w.writeAll("]}");
        } else {
            try w.writeAll("null");
        }
        try w.writeByte('}');
    }
    try w.writeAll("]}\n");
    try w.flush();
}

fn runVerify(init: std.process.Init, args: []const []const u8) !u8 {
    @setEvalBranchQuota(100_000);
    const gpa = init.gpa;
    const io = init.io;

    var op_filter: ?[]const u8 = null;
    var substr_filter: ?[]const u8 = null;
    var cubins_dir: ?[]const u8 = null;
    var refs_dir: ?[]const u8 = null;
    var lock_file: ?[]const u8 = null;
    var gpu_stamp: ?[]const u8 = null;
    var out_result: ?[]const u8 = null;
    var light = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--light")) {
            light = true;
        } else if (parseOptValue(args, &i, "--op")) |v| {
            op_filter = v;
        } else if (parseOptValue(args, &i, "--filter")) |v| {
            substr_filter = v;
        } else if (parseOptValue(args, &i, "--cubins")) |v| {
            cubins_dir = v;
        } else if (parseOptValue(args, &i, "--refs")) |v| {
            refs_dir = v;
        } else if (parseOptValue(args, &i, "--lock-file")) |v| {
            lock_file = v;
        } else if (parseOptValue(args, &i, "--gpu-stamp")) |v| {
            gpu_stamp = v;
        } else if (parseOptValue(args, &i, "--out-result")) |v| {
            out_result = v;
        } else if (parseOptValue(args, &i, "--cases")) |_| {
            // Optional compatibility flag; ref_cache_key is computed identically from Zig specs.
        } else {
            return error.InvalidArguments;
        }
    }

    const cubins = cubins_dir orelse return error.MissingCubinsDir;
    const refs = refs_dir orelse return error.MissingRefsDir;

    var lock = try GpuLock.acquire(io, lock_file);
    defer lock.release(io);

    var cuda = try CudaRuntime.init(0);
    defer cuda.deinit();

    const cubins_z = try gpa.dupeSentinel(u8, cubins, 0);
    defer gpa.free(cubins_z);
    if (zig_set_cubin_dir(cubins_z.ptr) != 0) return error.SetCubinDirFailed;

    const dev = try host.runtime.device.getInfo(0);

    var report_arena = std.heap.ArenaAllocator.init(gpa);
    defer report_arena.deinit();
    var reports: std.ArrayList(tui_report.TestCaseReport) = .empty;
    defer reports.deinit(gpa);

    var matched_op = (op_filter == null);
    var first_op_name: []const u8 = "all";
    var first_family_name: []const u8 = "all";

    inline for (host.all_ops) |entry| {
        const fam = comptime cases.familyForOp(entry.name);
        const run_this_op = if (op_filter) |want| std.mem.eql(u8, entry.name, want) else true;
        if (run_this_op) {
            matched_op = true;
            if (op_filter != null) {
                first_op_name = entry.name;
                first_family_name = fam;
            }
            const op_cases = cases.casesForOp(entry.name);
            for (op_cases) |case| {
                if (!matchesFilter(substr_filter, entry.name, fam, case.id)) continue;
                const rep = try verifyOneCase(
                    entry.Op,
                    entry.name,
                    fam,
                    case,
                    &cuda,
                    dev,
                    refs,
                    io,
                    gpa,
                    report_arena.allocator(),
                );
                try reports.append(gpa, rep);
            }
        }
    }

    if (!matched_op) return error.UnknownOp;

    var any_failed = false;
    for (reports.items) |r| {
        if (!r.skipped and !r.passed) {
            any_failed = true;
            break;
        }
    }

    if (out_result) |out_path| {
        try writeVerifyResultJson(io, out_path, first_op_name, first_family_name, gpu_stamp, reports.items);
        if (any_failed) {
            for (reports.items) |r| {
                if (!r.skipped and !r.passed) {
                    std.debug.print(
                        "FAIL {s}/{s} ({s}): {s}\n  rerun: {s}\n",
                        .{ r.op_name, r.case_id, r.shape_str, r.error_detail orelse "failed", r.rerun_cmd orelse "" },
                    );
                }
            }
        }
    } else {
        try tui_report.renderTestSummary(gpa, io, init.environ_map, reports.items, .{ .light = light });
    }

    return if (any_failed) 1 else 0;
}

// ============================================================================
// Subcommand 2: `report-tests`
// ============================================================================

fn jsonStrField(obj: std.json.ObjectMap, name: []const u8) ?[]const u8 {
    const val = obj.get(name) orelse return null;
    return switch (val) {
        .string => |s| s,
        else => null,
    };
}

fn jsonBoolField(obj: std.json.ObjectMap, name: []const u8, fallback: bool) bool {
    const val = obj.get(name) orelse return fallback;
    return switch (val) {
        .bool => |b| b,
        else => fallback,
    };
}

fn jsonNumF64(val: std.json.Value) ?f64 {
    return switch (val) {
        .float => |f| f,
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}

fn runReportTests(init: std.process.Init, args: []const []const u8) !u8 {
    const gpa = init.gpa;
    const io = init.io;

    var result_paths: std.ArrayList([]const u8) = .empty;
    defer result_paths.deinit(gpa);
    var light = false;
    var fresh_since_ns: ?i96 = null;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--light")) {
            light = true;
        } else if (std.mem.eql(u8, a, "--results")) {
            while (i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "--")) {
                i += 1;
                try result_paths.append(gpa, args[i]);
            }
        } else if (std.mem.startsWith(u8, a, "--results=")) {
            try result_paths.append(gpa, a["--results=".len..]);
        } else if (parseOptValue(args, &i, "--fresh-since")) |v| {
            fresh_since_ns = try std.fmt.parseInt(i96, v, 10);
        } else if (!std.mem.startsWith(u8, a, "--")) {
            try result_paths.append(gpa, a);
        } else {
            return error.InvalidArguments;
        }
    }

    var report_arena = std.heap.ArenaAllocator.init(gpa);
    defer report_arena.deinit();
    const ra = report_arena.allocator();

    var reports: std.ArrayList(tui_report.TestCaseReport) = .empty;
    defer reports.deinit(gpa);

    for (result_paths.items) |path| {
        var is_cached = false;
        if (fresh_since_ns) |cutoff| {
            if (std.Io.Dir.cwd().openFile(io, path, .{})) |f| {
                defer f.close(io);
                if (f.stat(io)) |st| {
                    is_cached = st.mtime.nanoseconds < cutoff;
                } else |_| {}
            } else |_| {}
        }

        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 * 1024 * 1024));
        defer gpa.free(bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const root = parsed.value.object;
        const top_op = jsonStrField(root, "op") orelse "unknown";
        const top_fam = jsonStrField(root, "family") orelse "unknown";
        const cases_val = root.get("cases") orelse continue;
        if (cases_val != .array) continue;

        for (cases_val.array.items) |item| {
            if (item != .object) continue;
            const obj = item.object;
            var hm_opt: ?ref_compare.Heatmap2D = null;
            if (obj.get("heatmap")) |hv| {
                if (hv == .object) {
                    const ho = hv.object;
                    const w_val = ho.get("width");
                    const h_val = ho.get("height");
                    const m_val = ho.get("max_val");
                    const vs_val = ho.get("values");
                    if (w_val != null and h_val != null and m_val != null and vs_val != null and
                        w_val.? == .integer and h_val.? == .integer and vs_val.? == .array)
                    {
                        const vals = try ra.alloc(f32, vs_val.?.array.items.len);
                        for (vs_val.?.array.items, 0..) |ev, vi| {
                            vals[vi] = @floatCast(jsonNumF64(ev) orelse 0.0);
                        }
                        hm_opt = .{
                            .width = @intCast(w_val.?.integer),
                            .height = @intCast(h_val.?.integer),
                            .max_val = @floatCast(jsonNumF64(m_val.?) orelse 0.0),
                            .values = vals,
                        };
                    }
                }
            }

            try reports.append(gpa, .{
                .op_name = try ra.dupe(u8, jsonStrField(obj, "op_name") orelse top_op),
                .family = try ra.dupe(u8, jsonStrField(obj, "family") orelse top_fam),
                .case_id = try ra.dupe(u8, jsonStrField(obj, "case_id") orelse "unknown"),
                .shape_str = try ra.dupe(u8, jsonStrField(obj, "shape_str") orelse "-"),
                .tolerance = try ra.dupe(u8, jsonStrField(obj, "tolerance") orelse "-"),
                .max_diff_str = try ra.dupe(u8, jsonStrField(obj, "max_diff_str") orelse "-"),
                .passed = jsonBoolField(obj, "passed", false),
                .skipped = jsonBoolField(obj, "skipped", false),
                .cached = is_cached,
                .error_detail = if (jsonStrField(obj, "error_detail")) |s| try ra.dupe(u8, s) else null,
                .rerun_cmd = if (jsonStrField(obj, "rerun_cmd")) |s| try ra.dupe(u8, s) else null,
                .heatmap = hm_opt,
            });
        }
    }

    try tui_report.renderTestSummary(gpa, io, init.environ_map, reports.items, .{ .light = light });

    for (reports.items) |r| {
        if (!r.skipped and !r.passed) return 1;
    }
    return 0;
}

// ============================================================================
// Subcommand 3: `bench`
// ============================================================================

const bench_warmup_iters: usize = 3;
const bench_timed_trials: usize = 15;

const L2Flusher = struct {
    mod: CUmodule = null,
    func: CUfunction = null,
    buf: CUdeviceptr = 0,
    sink: CUdeviceptr = 0,
    num_vec4: u64 = 0,
    grid_x: u32 = 256,

    fn init(gpa: std.mem.Allocator, cuda: *const CudaRuntime, cubins_dir: []const u8, sol: sol_bench.SolCalibration) !L2Flusher {
        const cubin_path = try std.fs.path.joinZ(gpa, &.{ cubins_dir, "sol_bw.cubin" });
        defer gpa.free(cubin_path);

        var mod: CUmodule = null;
        if (cuda.cuModuleLoad(&mod, cubin_path.ptr) != CUDA_SUCCESS) return .{};
        errdefer _ = cuda.cuModuleUnload(mod);

        var func: CUfunction = null;
        if (cuda.cuModuleGetFunction(&func, mod, "sol_l2_flush") != CUDA_SUCCESS) {
            _ = cuda.cuModuleUnload(mod);
            return .{};
        }

        const min_bytes: u64 = 128 * 1024 * 1024;
        const l2_bytes: u64 = 2 * @as(u64, sol.l2_cache_bytes);
        const total_bytes: u64 = @max(min_bytes, l2_bytes);
        const num_vec4: u64 = total_bytes / 16;
        const actual_bytes: usize = @intCast(num_vec4 * 16);
        const grid_x: u32 = @max(sol.sm_count * 8, 256);

        const buf = try cuda.allocDevice(actual_bytes);
        errdefer cuda.freeDevice(buf);
        const sink = try cuda.allocDevice(@as(usize, grid_x) * @sizeOf(u32));
        errdefer cuda.freeDevice(sink);

        // Prime physical DRAM pages with non-zero bytes, then run one clean read
        // pass so subsequent flushes leave only clean lines in L2.
        if (cuda.cuMemsetD8(buf, 0x5A, actual_bytes) != CUDA_SUCCESS) return error.CudaMemsetFailed;
        try cuda.sync();

        var fl: L2Flusher = .{
            .mod = mod,
            .func = func,
            .buf = buf,
            .sink = sink,
            .num_vec4 = num_vec4,
            .grid_x = grid_x,
        };
        try fl.flush(cuda, null);
        try cuda.sync();
        return fl;
    }

    fn flush(self: *const L2Flusher, cuda: *const CudaRuntime, stream: CUstream) !void {
        const func = self.func orelse return;
        var buf_arg: u64 = self.buf;
        var sink_arg: u64 = self.sink;
        var n_arg: u64 = self.num_vec4;
        var params = [_]?*anyopaque{
            @ptrCast(&buf_arg),
            @ptrCast(&sink_arg),
            @ptrCast(&n_arg),
        };
        if (cuda.cuLaunchKernel(func, self.grid_x, 1, 1, 256, 1, 1, 0, stream, &params, null) != CUDA_SUCCESS) {
            return error.CudaLaunchFailed;
        }
    }

    fn deinit(self: *L2Flusher, cuda: *const CudaRuntime) void {
        cuda.freeDevice(self.sink);
        self.sink = 0;
        cuda.freeDevice(self.buf);
        self.buf = 0;
        if (self.mod != null) {
            _ = cuda.cuModuleUnload(self.mod);
            self.mod = null;
        }
        self.func = null;
    }
};

const ResolvedTimingBackend = enum {
    cupti_graph,
    cupti_stream,
    graph,
    event,

    fn label(self: ResolvedTimingBackend) []const u8 {
        return switch (self) {
            .cupti_graph => "cupti+graph",
            .cupti_stream => "cupti+stream",
            .graph => "graph",
            .event => "event",
        };
    }

    fn usesCupti(self: ResolvedTimingBackend) bool {
        return self == .cupti_graph or self == .cupti_stream;
    }

    fn usesGraph(self: ResolvedTimingBackend) bool {
        return self == .cupti_graph or self == .graph;
    }
};

const CapturedGraph = struct {
    graph: CUgraph = null,
    exec: CUgraphExec = null,

    fn destroy(self: *CapturedGraph, cuda: *const CudaRuntime) void {
        if (self.exec != null) {
            if (cuda.cuGraphExecDestroy) |fn_d| _ = fn_d(self.exec);
            self.exec = null;
        }
        if (self.graph != null) {
            if (cuda.cuGraphDestroy) |fn_d| _ = fn_d(self.graph);
            self.graph = null;
        }
    }
};

fn tryInstantiateCapturedGraph(
    cuda: *const CudaRuntime,
    stream: CUstream,
    capture_err: ?anyerror,
) ?CapturedGraph {
    const fn_end = cuda.cuStreamEndCapture orelse return null;
    const fn_inst = cuda.cuGraphInstantiateWithFlags orelse return null;

    var graph: CUgraph = null;
    const end_rc = fn_end(stream, &graph);
    if (capture_err != null or end_rc != CUDA_SUCCESS or graph == null) {
        if (graph != null) {
            if (cuda.cuGraphDestroy) |fn_d| _ = fn_d(graph);
        }
        return null;
    }

    var exec: CUgraphExec = null;
    if (fn_inst(&exec, graph, 0) != CUDA_SUCCESS or exec == null) {
        if (cuda.cuGraphDestroy) |fn_d| _ = fn_d(graph);
        return null;
    }
    return .{ .graph = graph, .exec = exec };
}

fn captureTrialGraph(
    cuda: *const CudaRuntime,
    stream: CUstream,
    flusher: ?*const L2Flusher,
    fn_op: FnTvmFfi,
    ffi_args: [*]const bind.TVMFFIAny,
    nargs: i32,
    ev_start: ?CUevent,
    ev_stop: ?CUevent,
    repeat_count: u32,
) ?CapturedGraph {
    const fn_begin = cuda.cuStreamBeginCapture orelse return null;
    if (fn_begin(stream, CU_STREAM_CAPTURE_MODE_GLOBAL) != CUDA_SUCCESS) return null;

    var cap_err: ?anyerror = null;
    if (flusher) |fl| {
        fl.flush(cuda, stream) catch |e| {
            cap_err = e;
        };
    }
    if (cap_err == null and ev_start != null) {
        const fn_rec = cuda.cuEventRecordWithFlags orelse {
            cap_err = error.MissingEventRecordWithFlags;
            return tryInstantiateCapturedGraph(cuda, stream, cap_err);
        };
        if (fn_rec(ev_start.?, stream, CU_EVENT_RECORD_EXTERNAL) != CUDA_SUCCESS) {
            cap_err = error.CudaEventFailed;
        }
    }
    if (cap_err == null) {
        var res = bind.TVMFFIAny{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
        for (0..repeat_count) |_| {
            if (fn_op(null, ffi_args, nargs, &res) != 0) {
                cap_err = error.BenchLaunchFailed;
                break;
            }
        }
    }
    if (cap_err == null and ev_stop != null) {
        if (cuda.cuEventRecordWithFlags.?(ev_stop.?, stream, CU_EVENT_RECORD_EXTERNAL) != CUDA_SUCCESS) {
            cap_err = error.CudaEventFailed;
        }
    }
    return tryInstantiateCapturedGraph(cuda, stream, cap_err);
}

fn quantileSorted(sorted: []const f64, q: f64) f64 {
    if (sorted.len == 0) return 0.0;
    if (sorted.len == 1) return sorted[0];
    const pos = std.math.clamp(q, 0.0, 1.0) * @as(f64, @floatFromInt(sorted.len - 1));
    const lo: usize = @intFromFloat(@floor(pos));
    const hi: usize = @min(lo + 1, sorted.len - 1);
    const frac = pos - @as(f64, @floatFromInt(lo));
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

fn isUnsupportedError(err: anyerror) bool {
    return err == error.UnsupportedOnArch or err == error.UnsupportedRecipe;
}

fn lastErrorIsUnsupported() bool {
    const msg = std.mem.span(zig_last_error());
    return std.mem.indexOf(u8, msg, "Unsupported") != null;
}

fn cubinHashLessThan(_: void, a: tui_report.CubinHash, b: tui_report.CubinHash) bool {
    return std.mem.lessThan(u8, a.name, b.name);
}

fn hashCubinsDir(
    arena: std.mem.Allocator,
    io: std.Io,
    cubins_dir: []const u8,
) ![]tui_report.CubinHash {
    var dir = std.Io.Dir.cwd().openDir(io, cubins_dir, .{ .iterate = true }) catch return &.{};
    defer dir.close(io);

    var list: std.ArrayList(tui_report.CubinHash) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".cubin")) continue;
        const stem = entry.name[0 .. entry.name.len - ".cubin".len];
        const contents = dir.readFileAlloc(io, entry.name, arena, .limited(256 * 1024 * 1024)) catch continue;
        defer arena.free(contents);
        try list.append(arena, .{
            .name = try arena.dupe(u8, stem),
            .sha256 = hash_keys.sha256Hex(contents),
        });
    }
    std.mem.sortUnstable(tui_report.CubinHash, list.items, {}, cubinHashLessThan);
    return list.toOwnedSlice(arena);
}

fn detectGitRev(arena: std.mem.Allocator, io: std.Io) []const u8 {
    const res = std.process.run(arena, io, .{
        .argv = &.{ "git", "rev-parse", "--short=8", "HEAD" },
    }) catch return "";
    if (res.term != .exited or res.term.exited != 0) return "";
    return std.mem.trim(u8, res.stdout, " \t\r\n");
}

fn benchOneCase(
    comptime Op: type,
    comptime op_name: [:0]const u8,
    comptime family_name: []const u8,
    case: kc.KernelCase(Op.Params),
    cuda: *const CudaRuntime,
    dev: tl.DeviceInfo,
    sol: sol_bench.SolCalibration,
    flusher: ?*const L2Flusher,
    timing: ResolvedTimingBackend,
    cupti: ?*const cupti_timer.CuptiTimer,
    clocks: *bench_clock.Recorder,
    bench_stream: CUstream,
    start_ev: CUevent,
    stop_ev: CUevent,
    graph_fallbacks: *u64,
    skip_unsupported: bool,
    gpa: std.mem.Allocator,
    report_arena: std.mem.Allocator,
) !?tui_report.BenchCaseReport {
    var mem = CaseMem.init(gpa, cuda);
    defer mem.deinit();

    var prepared = prepareOpCase(Op, op_name, case, dev, &mem) catch |err| {
        if (skip_unsupported and (isUnsupportedError(err) or lastErrorIsUnsupported())) return null;
        return err;
    };
    const fn_op = try resolveTvmOp(op_name);
    var res = bind.TVMFFIAny{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
    const stream: CUstream = if (timing == .event) null else bench_stream;
    prepared.ffi_args[prepared.ffi_args.len - 1].payload = .{ .v_ptr = stream };

    for (0..bench_warmup_iters) |_| {
        if (fn_op(null, &prepared.ffi_args, @intCast(prepared.ffi_args.len), &res) != 0) {
            if (skip_unsupported and lastErrorIsUnsupported()) return null;
            std.debug.print("bench warmup failed for {s}/{s}: {s}\n", .{ op_name, case.id, std.mem.span(zig_last_error()) });
            return error.BenchLaunchFailed;
        }
    }
    try cuda.syncStream(stream);

    const trials_us = try report_arena.alloc(f64, bench_timed_trials);
    var kernel_sum_samples: [bench_timed_trials]f64 = @splat(0.0);
    var kernel_sum_opt: ?f64 = null;
    var kernel_count: u32 = 0;

    if (timing.usesCupti()) {
        const timer = cupti.?;
        var graph: CapturedGraph = .{};
        defer graph.destroy(cuda);

        var using_graph = false;
        if (timing == .cupti_graph) {
            if (captureTrialGraph(cuda, stream, flusher, fn_op, &prepared.ffi_args, @intCast(prepared.ffi_args.len), null, null, 1)) |g| {
                graph = g;
                using_graph = true;
                if (cuda.cuGraphLaunch.?(graph.exec, stream) != CUDA_SUCCESS) return error.CudaGraphLaunchFailed;
                try cuda.syncStream(stream);
            } else {
                graph_fallbacks.* += 1;
            }
        }
        timer.drain();

        for (trials_us, 0..) |*slot, ti| {
            if (using_graph) {
                if (cuda.cuGraphLaunch.?(graph.exec, stream) != CUDA_SUCCESS) return error.CudaGraphLaunchFailed;
            } else {
                if (flusher) |fl| try fl.flush(cuda, stream);
                if (fn_op(null, &prepared.ffi_args, @intCast(prepared.ffi_args.len), &res) != 0) {
                    std.debug.print("bench trial failed for {s}/{s}: {s}\n", .{ op_name, case.id, std.mem.span(zig_last_error()) });
                    return error.BenchLaunchFailed;
                }
            }
            try cuda.syncStream(stream);
            const summary = try timer.flushTrial();
            if (summary.dropped != 0) {
                std.debug.print("CUPTI dropped {d} record(s) for {s}/{s}\n", .{ summary.dropped, op_name, case.id });
                return error.CuptiDroppedRecords;
            }
            if (summary.record_count == 0 or summary.span_ns == 0) {
                std.debug.print("CUPTI captured 0 timed record(s) for {s}/{s}\n", .{ op_name, case.id });
                return error.CuptiNoRecords;
            }
            slot.* = @as(f64, @floatFromInt(summary.span_ns)) / 1000.0;
            kernel_sum_samples[ti] = @as(f64, @floatFromInt(summary.kernel_sum_ns)) / 1000.0;
            if (summary.kernel_count > 0) kernel_count = summary.kernel_count;
            clocks.record();
        }
        std.mem.sort(f64, &kernel_sum_samples, {}, std.sort.asc(f64));
        kernel_sum_opt = quantileSorted(&kernel_sum_samples, 0.50);
    } else if (timing == .graph and cuda.supportsExternalGraphEvents()) {
        var repeat_count: u32 = 1;
        if (flusher == null) {
            // Probe one warm execution to pick replay count K amortizing event-node overhead.
            if (cuda.cuEventRecord(start_ev, stream) != CUDA_SUCCESS) return error.CudaEventFailed;
            if (fn_op(null, &prepared.ffi_args, @intCast(prepared.ffi_args.len), &res) != 0) return error.BenchLaunchFailed;
            if (cuda.cuEventRecord(stop_ev, stream) != CUDA_SUCCESS) return error.CudaEventFailed;
            try cuda.syncStream(stream);
            var probe_ms: f32 = 0.0;
            if (cuda.cuEventElapsedTime(&probe_ms, start_ev, stop_ev) != CUDA_SUCCESS) return error.CudaEventFailed;
            repeat_count = cupti_timer.chooseWarmReplayCount(@as(f64, @floatCast(probe_ms)) * 1000.0);
        }

        if (captureTrialGraph(cuda, stream, flusher, fn_op, &prepared.ffi_args, @intCast(prepared.ffi_args.len), start_ev, stop_ev, repeat_count)) |captured| {
            var graph = captured;
            defer graph.destroy(cuda);

            // Warmup one instantiated graph execution before collecting samples.
            if (cuda.cuGraphLaunch.?(graph.exec, stream) != CUDA_SUCCESS) return error.CudaGraphLaunchFailed;
            try cuda.syncStream(stream);

            const denom: f64 = @floatFromInt(repeat_count);
            for (trials_us) |*slot| {
                if (cuda.cuGraphLaunch.?(graph.exec, stream) != CUDA_SUCCESS) return error.CudaGraphLaunchFailed;
                try cuda.syncStream(stream);
                var elapsed_ms: f32 = 0.0;
                if (cuda.cuEventElapsedTime(&elapsed_ms, start_ev, stop_ev) != CUDA_SUCCESS) return error.CudaEventFailed;
                slot.* = (@as(f64, @floatCast(elapsed_ms)) * 1000.0) / denom;
                clocks.record();
            }
        } else {
            graph_fallbacks.* += 1;
            for (trials_us) |*slot| {
                if (flusher) |fl| try fl.flush(cuda, stream);
                if (cuda.cuEventRecord(start_ev, stream) != CUDA_SUCCESS) return error.CudaEventFailed;
                if (fn_op(null, &prepared.ffi_args, @intCast(prepared.ffi_args.len), &res) != 0) {
                    std.debug.print("bench trial failed for {s}/{s}: {s}\n", .{ op_name, case.id, std.mem.span(zig_last_error()) });
                    return error.BenchLaunchFailed;
                }
                if (cuda.cuEventRecord(stop_ev, stream) != CUDA_SUCCESS) return error.CudaEventFailed;
                if (cuda.cuEventSynchronize(stop_ev) != CUDA_SUCCESS) return error.CudaEventFailed;
                var elapsed_ms: f32 = 0.0;
                if (cuda.cuEventElapsedTime(&elapsed_ms, start_ev, stop_ev) != CUDA_SUCCESS) return error.CudaEventFailed;
                slot.* = @as(f64, @floatCast(elapsed_ms)) * 1000.0;
                clocks.record();
            }
        }
    } else {
        for (trials_us) |*slot| {
            if (flusher) |fl| try fl.flush(cuda, stream);
            if (cuda.cuEventRecord(start_ev, stream) != CUDA_SUCCESS) return error.CudaEventFailed;
            if (fn_op(null, &prepared.ffi_args, @intCast(prepared.ffi_args.len), &res) != 0) {
                std.debug.print("bench trial failed for {s}/{s}: {s}\n", .{ op_name, case.id, std.mem.span(zig_last_error()) });
                return error.BenchLaunchFailed;
            }
            if (cuda.cuEventRecord(stop_ev, stream) != CUDA_SUCCESS) return error.CudaEventFailed;
            if (cuda.cuEventSynchronize(stop_ev) != CUDA_SUCCESS) return error.CudaEventFailed;
            var elapsed_ms: f32 = 0.0;
            if (cuda.cuEventElapsedTime(&elapsed_ms, start_ev, stop_ev) != CUDA_SUCCESS) return error.CudaEventFailed;
            slot.* = @as(f64, @floatCast(elapsed_ms)) * 1000.0;
            clocks.record();
        }
    }

    var sorted: [bench_timed_trials]f64 = undefined;
    @memcpy(&sorted, trials_us);
    std.mem.sort(f64, &sorted, {}, std.sort.asc(f64));
    const median_us = quantileSorted(&sorted, 0.50);
    const p95_us = quantileSorted(&sorted, 0.95);

    const work = bind.workCountsForOp(Op, prepared.params);
    const use_fp16_accum = dev.sm_arch == 89 and
        if (comptime @hasField(Op.Params, "fast_accum")) prepared.params.fast_accum else false;
    const roof = sol_bench.evaluateRooflineForOp(sol, work, median_us, use_fp16_accum);
    const is_compute = roof.regime == .bf16_tc or roof.regime == .fp8_tc or roof.regime == .mxfp8_tc;
    const achieved_str = if (is_compute)
        try std.fmt.allocPrint(report_arena, "{d:.1} TF", .{roof.achieved_tflops})
    else
        try std.fmt.allocPrint(report_arena, "{d:.1} GB/s", .{roof.achieved_gbps});

    return .{
        .op_name = op_name,
        .family = family_name,
        .case_id = case.id,
        .dynamic_group = case.dynamic_group,
        .shape_str = try formatCaseShape(Op, report_arena, case),
        .dynamic_extent = firstDynamicExtent(Op, case),
        .median_us = median_us,
        .p95_us = p95_us,
        .trials_us = trials_us,
        .sm_clock = clocks.finishCase(),
        .achieved_str = achieved_str,
        .achieved_tflops = roof.achieved_tflops,
        .achieved_gbps = roof.achieved_gbps,
        .arithmetic_intensity = roof.arithmetic_intensity,
        .regime = roof.regime,
        .pct_sol = roof.pct_sol,
        .suspect = roof.suspect,
        .flop_count = work.flop_count,
        .read_bytes = work.read_bytes,
        .write_bytes = work.write_bytes,
        .compute_unit = @tagName(work.compute_unit),
        .t_mem_us = roof.t_mem_us,
        .t_compute_us = roof.t_compute_us,
        .t_sol_us = roof.t_sol_us,
        .kernel_sum_us = kernel_sum_opt,
        .kernel_count = kernel_count,
        .num_regs = 0,
        .smem_bytes = 0,
        .delta_pct = null,
    };
}

fn runBench(init: std.process.Init, args: []const []const u8) !u8 {
    @setEvalBranchQuota(100_000);
    const gpa = init.gpa;
    const io = init.io;

    var op_filter: ?[]const u8 = null;
    var substr_filter: ?[]const u8 = null;
    var cubins_dir: ?[]const u8 = null;
    var lock_file: ?[]const u8 = null;
    var git_rev_opt: ?[]const u8 = null;
    var env_label: []const u8 = "local";
    var timing_mode: cupti_timer.TimingMode = .auto;
    var opts: tui_report.ReportOptions = .{};
    var warm_l2 = false;
    var skip_unsupported = false;
    var skip_sol_microbench = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--light")) {
            opts.light = true;
        } else if (std.mem.eql(u8, a, "--fullscreen")) {
            opts.fullscreen = true;
        } else if (std.mem.eql(u8, a, "--warm-l2")) {
            warm_l2 = true;
        } else if (std.mem.eql(u8, a, "--skip-unsupported")) {
            skip_unsupported = true;
        } else if (std.mem.eql(u8, a, "--skip-sol-microbench")) {
            skip_sol_microbench = true;
        } else if (parseOptValue(args, &i, "--op")) |v| {
            op_filter = v;
        } else if (parseOptValue(args, &i, "--filter")) |v| {
            substr_filter = v;
        } else if (parseOptValue(args, &i, "--cubins")) |v| {
            cubins_dir = v;
        } else if (parseOptValue(args, &i, "--lock-file")) |v| {
            lock_file = v;
        } else if (parseOptValue(args, &i, "--jsonl")) |v| {
            opts.jsonl_path = v;
        } else if (parseOptValue(args, &i, "--compare")) |v| {
            opts.compare_path = v;
        } else if (parseOptValue(args, &i, "--save-png")) |v| {
            opts.save_png_dir = v;
        } else if (parseOptValue(args, &i, "--trace")) |v| {
            opts.trace_path = v;
        } else if (parseOptValue(args, &i, "--git-rev")) |v| {
            git_rev_opt = v;
        } else if (parseOptValue(args, &i, "--env")) |v| {
            env_label = v;
        } else if (parseOptValue(args, &i, "--timing")) |v| {
            timing_mode = try cupti_timer.TimingMode.parse(v);
        } else {
            return error.InvalidArguments;
        }
    }

    const cubins = cubins_dir orelse return error.MissingCubinsDir;

    var lock = try GpuLock.acquire(io, lock_file);
    defer lock.release(io);

    const sol = try sol_bench.measureSolWithOptions(gpa, cubins, 0, skip_sol_microbench);

    var cuda = try CudaRuntime.init(0);
    defer cuda.deinit();

    const cubins_z = try gpa.dupeSentinel(u8, cubins, 0);
    defer gpa.free(cubins_z);
    if (zig_set_cubin_dir(cubins_z.ptr) != 0) return error.SetCubinDirFailed;

    const dev = try host.runtime.device.getInfo(0);

    var flusher: L2Flusher = if (warm_l2) .{} else try L2Flusher.init(gpa, &cuda, cubins, sol);
    defer flusher.deinit(&cuda);

    var cupti_opt: ?cupti_timer.CuptiTimer = null;
    defer if (cupti_opt) |*ct| ct.deinit();

    const has_graph = cuda.supportsGraph();
    const has_ext_graph = cuda.supportsExternalGraphEvents();
    const resolved_timing: ResolvedTimingBackend = switch (timing_mode) {
        .auto => blk: {
            cupti_opt = try cupti_timer.CuptiTimer.tryInit();
            if (cupti_opt != null) break :blk if (has_graph) .cupti_graph else .cupti_stream;
            if (has_ext_graph) break :blk .graph;
            break :blk .event;
        },
        .cupti => blk: {
            cupti_opt = (try cupti_timer.CuptiTimer.tryInit()) orelse {
                std.debug.print("error: --timing=cupti requested but libcupti.so could not be initialized\n", .{});
                return error.CuptiUnavailable;
            };
            break :blk if (has_graph) .cupti_graph else .cupti_stream;
        },
        .graph => blk: {
            if (!has_ext_graph) {
                std.debug.print("error: --timing=graph requested but CUDA Graph external event APIs are unavailable\n", .{});
                return error.CudaGraphUnavailable;
            }
            break :blk .graph;
        },
        .event => .event,
    };

    var bench_stream: CUstream = null;
    if (resolved_timing != .event) {
        const fn_create = cuda.cuStreamCreate orelse return error.CudaDriverSymbolMissing;
        if (fn_create(&bench_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) return error.CudaStreamCreateFailed;
    }
    defer if (bench_stream != null) {
        if (cuda.cuStreamDestroy) |fn_d| _ = fn_d(bench_stream);
    };

    var start_ev: CUevent = null;
    var stop_ev: CUevent = null;
    if (cuda.cuEventCreate(&start_ev, CU_EVENT_DEFAULT) != CUDA_SUCCESS) return error.CudaEventFailed;
    defer _ = cuda.cuEventDestroy(start_ev);
    if (cuda.cuEventCreate(&stop_ev, CU_EVENT_DEFAULT) != CUDA_SUCCESS) return error.CudaEventFailed;
    defer _ = cuda.cuEventDestroy(stop_ev);

    var total_cases: u64 = 0;
    inline for (host.all_ops) |entry| {
        const fam = comptime cases.familyForOp(entry.name);
        if (op_filter == null or std.mem.eql(u8, entry.name, op_filter.?)) {
            for (cases.casesForOp(entry.name)) |case| {
                if (!case.benchmark) continue;
                if (dev.sm_arch < case.min_sm_arch or dev.sm_arch > case.max_sm_arch) continue;
                if (!matchesFilter(substr_filter, entry.name, fam, case.id)) continue;
                total_cases += 1;
            }
        }
    }

    var report_arena = std.heap.ArenaAllocator.init(gpa);
    defer report_arena.deinit();

    const cubin_hashes = if (opts.jsonl_path != null)
        try hashCubinsDir(report_arena.allocator(), io, cubins)
    else
        &.{};
    const now_s: i64 = @intCast(@divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));
    opts.run_meta = .{
        .schema_version = 2,
        .git_rev = git_rev_opt orelse detectGitRev(report_arena.allocator(), io),
        .env = env_label,
        .timestamp_unix_s = now_s,
        .timing_backend = resolved_timing.label(),
        .l2_mode = if (warm_l2) "warm" else "cold",
        .cubin_hashes = cubin_hashes,
    };

    var rows: std.ArrayList(tui_report.BenchCaseReport) = .empty;
    defer rows.deinit(gpa);
    var clocks = try bench_clock.Recorder.init(gpa, cuda.lib, cuda.device, @intCast(total_cases * bench_timed_trials));
    defer clocks.deinit(gpa);

    {
        var progress = try tui_report.BenchProgress.init(gpa, io, init.environ_map, total_cases, opts.light);
        defer progress.deinit();

        var done: u64 = 0;
        var skipped_unsupported: u64 = 0;
        var graph_fallbacks: u64 = 0;
        inline for (host.all_ops) |entry| {
            const fam = comptime cases.familyForOp(entry.name);
            if (op_filter == null or std.mem.eql(u8, entry.name, op_filter.?)) {
                for (cases.casesForOp(entry.name)) |case| {
                    if (!case.benchmark) continue;
                    if (dev.sm_arch < case.min_sm_arch or dev.sm_arch > case.max_sm_arch) continue;
                    if (!matchesFilter(substr_filter, entry.name, fam, case.id)) continue;

                    try progress.update(done, case.id);
                    const maybe_row = try benchOneCase(
                        entry.Op,
                        entry.name,
                        fam,
                        case,
                        &cuda,
                        dev,
                        sol,
                        if (warm_l2) null else &flusher,
                        resolved_timing,
                        if (cupti_opt) |*ct| ct else null,
                        &clocks,
                        bench_stream,
                        start_ev,
                        stop_ev,
                        &graph_fallbacks,
                        skip_unsupported,
                        gpa,
                        report_arena.allocator(),
                    );
                    if (maybe_row) |row| {
                        try rows.append(gpa, row);
                    } else {
                        skipped_unsupported += 1;
                    }
                    done += 1;
                }
            }
        }

        try progress.finish();
        if (graph_fallbacks > 0) {
            std.debug.print("note: fell back from CUDA Graph capture on {d} case(s)\n", .{graph_fallbacks});
        }
        if (skipped_unsupported > 0) {
            std.debug.print("note: skipped {d} unsupported benchmark case(s) on sm_{d}\n", .{ skipped_unsupported, dev.sm_arch });
        }
    }

    opts.run_meta.sm_clock = clocks.runSummary();

    const baselines: []tui_report.BaselineEntry = if (opts.compare_path) |cp|
        try tui_report.loadCompareJsonl(gpa, io, cp)
    else
        &.{};
    defer if (opts.compare_path != null) tui_report.freeBaselines(gpa, baselines);

    for (rows.items) |*r| {
        for (baselines) |b| {
            if (std.mem.eql(u8, b.case_id, r.case_id)) {
                if (b.median_us > 0.0 and r.median_us > 0.0) {
                    r.delta_pct = ((b.median_us - r.median_us) / b.median_us) * 100.0;
                }
                break;
            }
        }
    }

    try tui_report.renderBenchReport(gpa, io, init.environ_map, sol, rows.items, baselines, opts);
    return 0;
}

// ============================================================================
// CLI Entrypoint
// ============================================================================

fn parseOptValue(args: []const []const u8, idx: *usize, prefix: []const u8) ?[]const u8 {
    const arg = args[idx.*];
    if (std.mem.startsWith(u8, arg, prefix)) {
        if (arg.len > prefix.len and arg[prefix.len] == '=') {
            return arg[prefix.len + 1 ..];
        }
        if (arg.len == prefix.len and idx.* + 1 < args.len) {
            idx.* += 1;
            return args[idx.*];
        }
    }
    return null;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 2) return error.MissingSubcommand;

    const sub = args[1];
    const rest = args[2..];

    const rc: u8 = if (std.mem.eql(u8, sub, "verify"))
        try runVerify(init, rest)
    else if (std.mem.eql(u8, sub, "report-tests"))
        try runReportTests(init, rest)
    else if (std.mem.eql(u8, sub, "bench"))
        try runBench(init, rest)
    else if (std.mem.eql(u8, sub, "timestamp")) blk: {
        var out_buf: [64]u8 = undefined;
        var out_w = std.Io.File.stdout().writer(init.io, &out_buf);
        try out_w.interface.print("{d}\n", .{std.Io.Clock.real.now(init.io).nanoseconds});
        try out_w.interface.flush();
        break :blk 0;
    } else return error.UnknownSubcommand;

    if (rc != 0) std.process.exit(rc);
}
