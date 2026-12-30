//! Dynamic CUDA Driver API loader (`libcuda.so.1`) and kernel launch wrappers.
//! Performs zero GPU memory allocation by design; callers own all device buffers.

const std = @import("std");
const dt = @import("device_table.zig");

extern "c" fn dlopen(filename: ?[*:0]const u8, flags: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;

pub const CUresult = i32;
pub const CUdevice = i32;
pub const CUcontext = ?*anyopaque;
pub const CUmodule = ?*anyopaque;
pub const CUfunction = ?*anyopaque;
pub const CUstream = ?*anyopaque;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_INVALID_CONTEXT: CUresult = 201;

// CUdevice_attribute constants (cuda.h)
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: i32 = 38;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: i32 = 97;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: i32 = 81;

// CUfunction_attribute constants
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;

// CUlaunchAttributeID constants (cuda.h)
pub const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: i32 = 4;
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: i32 = 6;

pub const CUlaunchAttribute = extern struct {
    id: i32,
    pad: [4]u8 = .{ 0, 0, 0, 0 },
    value: extern union {
        cluster_dim: extern struct { x: u32, y: u32, z: u32 },
        programmatic_stream_serialization_allowed: i32,
        pad: [64]u8,
    } align(8),
};

pub const CUlaunchConfig = extern struct {
    grid_dim_x: u32,
    grid_dim_y: u32,
    grid_dim_z: u32,
    block_dim_x: u32,
    block_dim_y: u32,
    block_dim_z: u32,
    shared_mem_bytes: u32,
    stream: CUstream,
    attrs: ?[*]CUlaunchAttribute,
    num_attrs: u32,
};

pub const CUtensorMap = @import("configs").kernel_abi.TensorMap;

comptime {
    if (@alignOf(CUlaunchAttribute) != 8 or @offsetOf(CUlaunchAttribute, "value") != 8 or @sizeOf(CUlaunchAttribute) != 72)
        @compileError("CUlaunchAttribute layout mismatch");
    if (@sizeOf(CUtensorMap) != 128 or @alignOf(CUtensorMap) != 64)
        @compileError("CUtensorMap layout mismatch");
    if (CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION != 4 or CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION != 6)
        @compileError("CUlaunchAttributeID constant mismatch");
}

const FnCuInit = *const fn (u32) callconv(.c) CUresult;
const FnCuDeviceGetAttribute = *const fn (*i32, i32, CUdevice) callconv(.c) CUresult;
const FnCuDeviceGetName = *const fn ([*]u8, i32, CUdevice) callconv(.c) CUresult;
const FnCuDevicePrimaryCtxRetain = *const fn (*CUcontext, CUdevice) callconv(.c) CUresult;
const FnCuCtxPushCurrent = *const fn (CUcontext) callconv(.c) CUresult;
const FnCuCtxPopCurrent = *const fn (*CUcontext) callconv(.c) CUresult;
const FnCuModuleLoad = *const fn (*CUmodule, [*:0]const u8) callconv(.c) CUresult;
const FnCuModuleLoadData = *const fn (*CUmodule, *const anyopaque) callconv(.c) CUresult;
const FnCuModuleUnload = *const fn (CUmodule) callconv(.c) CUresult;
const FnCuModuleGetFunction = *const fn (*CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult;
const FnCuModuleGetGlobal = *const fn (*u64, *usize, CUmodule, [*:0]const u8) callconv(.c) CUresult;
const FnCuFuncSetAttribute = *const fn (CUfunction, i32, i32) callconv(.c) CUresult;
const FnCuOccupancy = *const fn (*i32, CUfunction, i32, usize) callconv(.c) CUresult;
const FnCuLaunchKernel = *const fn (CUfunction, u32, u32, u32, u32, u32, u32, u32, CUstream, ?[*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult;
const FnCuLaunchKernelEx = *const fn (*const CUlaunchConfig, CUfunction, ?[*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult;
const FnCuMemsetD32Async = *const fn (u64, u32, usize, CUstream) callconv(.c) CUresult;
const FnCuMemsetD8Async = *const fn (u64, u8, usize, CUstream) callconv(.c) CUresult;
const FnCuTensorMapEncodeTiled = *const fn (
    *CUtensorMap,
    i32, // tensorDataType
    u32, // tensorRank
    ?*anyopaque, // globalAddress
    [*]const u64, // globalDim
    [*]const u64, // globalStrides
    [*]const u32, // boxDim
    [*]const u32, // elementStrides
    i32, // interleave
    i32, // swizzle
    i32, // l2Promotion
    i32, // oobFill
) callconv(.c) CUresult;

pub const Driver = struct {
    cuInit: FnCuInit,
    cuDeviceGetAttribute: FnCuDeviceGetAttribute,
    cuDeviceGetName: ?FnCuDeviceGetName,
    cuDevicePrimaryCtxRetain: FnCuDevicePrimaryCtxRetain,
    cuCtxPushCurrent: FnCuCtxPushCurrent,
    cuCtxPopCurrent: FnCuCtxPopCurrent,
    cuModuleLoad: FnCuModuleLoad,
    cuModuleLoadData: FnCuModuleLoadData,
    cuModuleUnload: ?FnCuModuleUnload,
    cuModuleGetFunction: FnCuModuleGetFunction,
    cuModuleGetGlobal: FnCuModuleGetGlobal,
    cuFuncSetAttribute: FnCuFuncSetAttribute,
    cuOccupancyMaxActiveBlocksPerMultiprocessor: FnCuOccupancy,
    cuLaunchKernel: FnCuLaunchKernel,
    cuLaunchKernelEx: ?FnCuLaunchKernelEx,
    cuMemsetD32Async: FnCuMemsetD32Async,
    cuMemsetD8Async: FnCuMemsetD8Async,
    cuTensorMapEncodeTiled: ?FnCuTensorMapEncodeTiled,
};

var init_state: std.atomic.Value(u32) = .init(0); // 0=uninit, 1=loading, 2=ready, 3=failed
var g_driver: Driver = undefined;

fn sym(comptime T: type, lib: ?*anyopaque, name: [*:0]const u8) ?T {
    const p = dlsym(lib, name) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn get() !*const Driver {
    const s = init_state.load(.acquire);
    if (s == 2) return &g_driver;
    if (s == 3) return error.CudaDriverUnavailable;

    while (init_state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
        const cur = init_state.load(.acquire);
        if (cur == 2) return &g_driver;
        if (cur == 3) return error.CudaDriverUnavailable;
        std.atomic.spinLoopHint();
    }

    const lib = dlopen("libcuda.so.1", 1) orelse dlopen("libcuda.so", 1) orelse {
        init_state.store(3, .release);
        return error.CudaDriverUnavailable;
    };

    const drv = Driver{
        .cuInit = sym(FnCuInit, lib, "cuInit") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuDeviceGetAttribute = sym(FnCuDeviceGetAttribute, lib, "cuDeviceGetAttribute") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuDeviceGetName = sym(FnCuDeviceGetName, lib, "cuDeviceGetName"),
        .cuDevicePrimaryCtxRetain = sym(FnCuDevicePrimaryCtxRetain, lib, "cuDevicePrimaryCtxRetain") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuCtxPushCurrent = sym(FnCuCtxPushCurrent, lib, "cuCtxPushCurrent_v2") orelse sym(FnCuCtxPushCurrent, lib, "cuCtxPushCurrent") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuCtxPopCurrent = sym(FnCuCtxPopCurrent, lib, "cuCtxPopCurrent_v2") orelse sym(FnCuCtxPopCurrent, lib, "cuCtxPopCurrent") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuModuleLoad = sym(FnCuModuleLoad, lib, "cuModuleLoad") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuModuleLoadData = sym(FnCuModuleLoadData, lib, "cuModuleLoadData") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuModuleUnload = sym(FnCuModuleUnload, lib, "cuModuleUnload"),
        .cuModuleGetFunction = sym(FnCuModuleGetFunction, lib, "cuModuleGetFunction") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuModuleGetGlobal = sym(FnCuModuleGetGlobal, lib, "cuModuleGetGlobal_v2") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuFuncSetAttribute = sym(FnCuFuncSetAttribute, lib, "cuFuncSetAttribute") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuOccupancyMaxActiveBlocksPerMultiprocessor = sym(FnCuOccupancy, lib, "cuOccupancyMaxActiveBlocksPerMultiprocessor") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuLaunchKernel = sym(FnCuLaunchKernel, lib, "cuLaunchKernel") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuLaunchKernelEx = sym(FnCuLaunchKernelEx, lib, "cuLaunchKernelEx"),
        .cuMemsetD32Async = sym(FnCuMemsetD32Async, lib, "cuMemsetD32Async_v2") orelse sym(FnCuMemsetD32Async, lib, "cuMemsetD32Async") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuMemsetD8Async = sym(FnCuMemsetD8Async, lib, "cuMemsetD8Async_v2") orelse sym(FnCuMemsetD8Async, lib, "cuMemsetD8Async") orelse {
            init_state.store(3, .release);
            return error.CudaDriverSymbolMissing;
        },
        .cuTensorMapEncodeTiled = sym(FnCuTensorMapEncodeTiled, lib, "cuTensorMapEncodeTiled"),
    };

    if (drv.cuInit(0) != CUDA_SUCCESS) {
        init_state.store(3, .release);
        return error.CudaInitFailed;
    }
    g_driver = drv;
    init_state.store(2, .release);
    return &g_driver;
}

/// Zero-cost typed CUDA function handle bound to its host-device ABI struct `Args`.
pub fn Function(comptime Args: type) type {
    return struct {
        raw: CUfunction,

        pub const Abi = Args;

        pub fn launch(self: @This(), cfg: dt.LaunchConfig, stream: CUstream, args: Args) !void {
            const field_names = @typeInfo(Args).@"struct".field_names;
            var params: [field_names.len]?*anyopaque = undefined;
            inline for (field_names, 0..) |fname, i| {
                params[i] = @ptrCast(@constCast(&@field(args, fname)));
            }
            try @This().launchRaw(self.raw, cfg, &params, stream);
        }

        const launchRaw = @import("driver.zig").launch;
    };
}

pub fn launch(
    func: CUfunction,
    cfg: dt.LaunchConfig,
    params: ?[*]?*anyopaque,
    stream: CUstream,
) !void {
    if (cfg.grid[0] == 0 or cfg.grid[1] == 0 or cfg.grid[2] == 0) return;
    std.debug.assert(cfg.block[0] > 0);
    std.debug.assert(cfg.block[1] > 0);
    std.debug.assert(cfg.block[2] > 0);
    std.debug.assert(cfg.cluster[0] > 0);
    std.debug.assert(cfg.cluster[1] > 0);
    std.debug.assert(cfg.cluster[2] > 0);
    const drv = try get();
    const use_cluster = cfg.cluster[0] > 1 or cfg.cluster[1] > 1 or cfg.cluster[2] > 1;
    if (use_cluster) {
        std.debug.assert(cfg.grid[0] % cfg.cluster[0] == 0);
        std.debug.assert(cfg.grid[1] % cfg.cluster[1] == 0);
        std.debug.assert(cfg.grid[2] % cfg.cluster[2] == 0);
    }
    if (!use_cluster and !cfg.pdl) {
        const rc = drv.cuLaunchKernel(
            func,
            cfg.grid[0],
            cfg.grid[1],
            cfg.grid[2],
            cfg.block[0],
            cfg.block[1],
            cfg.block[2],
            cfg.shared_bytes,
            stream,
            params,
            null,
        );
        if (rc == CUDA_ERROR_INVALID_CONTEXT) return error.CudaInvalidContext;
        if (rc != CUDA_SUCCESS) return error.CudaLaunchFailed;
        return;
    }

    const launch_ex = drv.cuLaunchKernelEx orelse return error.CudaLaunchExUnavailable;
    var attrs: [2]CUlaunchAttribute = undefined;
    var n_attrs: u32 = 0;
    if (use_cluster) {
        std.debug.assert(n_attrs < attrs.len);
        attrs[n_attrs] = .{
            .id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
            .value = .{ .cluster_dim = .{ .x = cfg.cluster[0], .y = cfg.cluster[1], .z = cfg.cluster[2] } },
        };
        n_attrs += 1;
    }
    if (cfg.pdl) {
        std.debug.assert(n_attrs < attrs.len);
        attrs[n_attrs] = .{
            .id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            .value = .{ .programmatic_stream_serialization_allowed = 1 },
        };
        n_attrs += 1;
    }
    std.debug.assert(n_attrs == @as(u32, @intFromBool(use_cluster)) + @as(u32, @intFromBool(cfg.pdl)));
    const ex_cfg = CUlaunchConfig{
        .grid_dim_x = cfg.grid[0],
        .grid_dim_y = cfg.grid[1],
        .grid_dim_z = cfg.grid[2],
        .block_dim_x = cfg.block[0],
        .block_dim_y = cfg.block[1],
        .block_dim_z = cfg.block[2],
        .shared_mem_bytes = cfg.shared_bytes,
        .stream = stream,
        .attrs = if (n_attrs > 0) &attrs else null,
        .num_attrs = n_attrs,
    };
    const rc = launch_ex(&ex_cfg, func, params, null);
    if (rc == CUDA_ERROR_INVALID_CONTEXT) return error.CudaInvalidContext;
    if (rc != CUDA_SUCCESS) return error.CudaLaunchFailed;
}

pub fn memsetD32Async(dst: u64, val: u32, count: usize, stream: CUstream) !void {
    if (count == 0) return;
    const drv = try get();
    const rc = drv.cuMemsetD32Async(dst, val, count, stream);
    if (rc == CUDA_ERROR_INVALID_CONTEXT) return error.CudaInvalidContext;
    if (rc != CUDA_SUCCESS) return error.CudaMemsetFailed;
}

pub fn memsetD8Async(dst: u64, val: u8, count: usize, stream: CUstream) !void {
    if (count == 0) return;
    const drv = try get();
    const rc = drv.cuMemsetD8Async(dst, val, count, stream);
    if (rc == CUDA_ERROR_INVALID_CONTEXT) return error.CudaInvalidContext;
    if (rc != CUDA_SUCCESS) return error.CudaMemsetFailed;
}

pub fn occupancyMaxActiveBlocks(func: CUfunction, block_size: u32, dynamic_smem: usize) u32 {
    const drv = get() catch return 1;
    var blocks: i32 = 0;
    if (drv.cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, func, @intCast(block_size), dynamic_smem) != CUDA_SUCCESS) {
        return 1;
    }
    return if (blocks > 0) @intCast(blocks) else 1;
}
