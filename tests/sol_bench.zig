//! Host Speed-of-Light (SoL) GPU calibration and input-size-dependent roofline solver.
//!
//! Measures live GPU ceilings on the target device:
//! 1. Read bandwidth (`sol_read_bw` from `sol_bw.cubin`)
//! 2. Write bandwidth (`sol_write_bw` from `sol_bw.cubin`)
//! 3. Copy bandwidth (`sol_copy_bw` from `sol_bw.cubin`)
//! 4. Random-value `8192 x 8192 x 8192` BF16 GEMM (`libcublasLt.so` + `randn`)
//! 5. Random-value `8192 x 8192 x 8192` FP8 E4M3 GEMM (`libcublasLt.so` + `randn`, `sm >= 89`)
//!
//! Then evaluates every benchmark case's true SoL minimum time and limiting regime
//! directly from its `WorkCounts` and measured ceilings.

const std = @import("std");
const tl = @import("host").tensor_layout;

extern "c" fn dlopen(filename: ?[*:0]const u8, flags: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
extern "c" fn dlclose(handle: ?*anyopaque) c_int;

const RTLD_LAZY: c_int = 1;

pub const SolCalibration = struct {
    device_name: [128]u8 = @splat(0),
    device_name_len: usize = 0,
    sm_arch: u32 = 0,
    sm_count: u32 = 0,
    l2_cache_bytes: u32 = 0,
    driver_version: i32 = 0,
    read_bw_gbps: f64 = 0.0,
    write_bw_gbps: f64 = 0.0,
    copy_bw_gbps: f64 = 0.0,
    bf16_gemm_tflops: f64 = 0.0,
    fp8_gemm_tflops: f64 = 0.0,
    mxfp8_gemm_tflops: f64 = 0.0,

    pub fn deviceName(self: *const SolCalibration) []const u8 {
        return self.device_name[0..@min(self.device_name_len, self.device_name.len)];
    }
};

pub const RooflineRegime = enum {
    read_bw,
    write_bw,
    copy_bw,
    bf16_tc,
    fp8_tc,
    mxfp8_tc,

    pub fn label(self: RooflineRegime) []const u8 {
        return switch (self) {
            .read_bw => "read_bw",
            .write_bw => "write_bw",
            .copy_bw => "copy_bw",
            .bf16_tc => "bf16_tc",
            .fp8_tc => "fp8_tc",
            .mxfp8_tc => "mxfp8_tc",
        };
    }
};

pub const RooflineEval = struct {
    t_mem_us: f64,
    t_compute_us: f64,
    t_sol_us: f64,
    pct_sol: f64,
    regime: RooflineRegime,
    achieved_gbps: f64,
    achieved_tflops: f64,
    arithmetic_intensity: f64,
    suspect: bool,
};

/// Evaluates the true input-size-dependent roofline time, `% SoL`, and limiting regime
/// from measured hardware ceilings (`sol`), op `WorkCounts` (`work`), and measured latency.
pub fn evaluateRoofline(
    sol: SolCalibration,
    work: tl.WorkCounts,
    measured_us: f64,
) RooflineEval {
    const r: f64 = @floatFromInt(work.read_bytes);
    const w: f64 = @floatFromInt(work.write_bytes);
    const paired: f64 = @min(r, w);

    const t_copy_s: f64 = if (paired > 0.0 and sol.copy_bw_gbps > 0.0)
        (2.0 * paired) / (sol.copy_bw_gbps * 1e9)
    else
        0.0;
    const t_read_s: f64 = if ((r - paired) > 0.0 and sol.read_bw_gbps > 0.0)
        (r - paired) / (sol.read_bw_gbps * 1e9)
    else
        0.0;
    const t_write_s: f64 = if ((w - paired) > 0.0 and sol.write_bw_gbps > 0.0)
        (w - paired) / (sol.write_bw_gbps * 1e9)
    else
        0.0;
    const t_mem_s: f64 = t_copy_s + t_read_s + t_write_s;

    const gemm_tflops: f64 = switch (work.compute_unit) {
        .none => 0.0,
        .bf16_tensor_core => sol.bf16_gemm_tflops,
        .fp8_tensor_core => sol.fp8_gemm_tflops,
        .mxfp8_tensor_core => sol.mxfp8_gemm_tflops,
    };
    const flops: f64 = @floatFromInt(work.flop_count);
    const t_compute_s: f64 = if (work.compute_unit != .none and gemm_tflops > 0.0)
        flops / (gemm_tflops * 1e12)
    else
        0.0;

    const t_mem_us: f64 = t_mem_s * 1e6;
    const t_compute_us: f64 = t_compute_s * 1e6;
    const t_sol_us: f64 = @max(t_mem_us, t_compute_us);
    const pct_sol: f64 = if (measured_us > 0.0) (t_sol_us / measured_us) * 100.0 else 0.0;

    const regime: RooflineRegime = if (t_compute_us >= t_mem_us and t_compute_us > 0.0)
        switch (work.compute_unit) {
            .bf16_tensor_core => .bf16_tc,
            .fp8_tensor_core => .fp8_tc,
            .mxfp8_tensor_core => .mxfp8_tc,
            .none => .copy_bw,
        }
    else if (t_copy_s >= t_read_s and t_copy_s >= t_write_s and t_copy_s > 0.0)
        .copy_bw
    else if (t_read_s >= t_write_s and t_read_s > 0.0)
        .read_bw
    else if (t_write_s > 0.0)
        .write_bw
    else if (r > 0.0 and w == 0.0)
        .read_bw
    else if (w > 0.0 and r == 0.0)
        .write_bw
    else
        .copy_bw;

    const total_bytes: f64 = @floatFromInt(work.totalBytes());
    const measured_s: f64 = measured_us * 1e-6;
    const achieved_gbps: f64 = if (measured_s > 0.0) (total_bytes / measured_s) / 1e9 else 0.0;
    const achieved_tflops: f64 = if (measured_s > 0.0) (flops / measured_s) / 1e12 else 0.0;
    const arithmetic_intensity: f64 = if (total_bytes > 0.0) flops / total_bytes else 0.0;

    return .{
        .t_mem_us = t_mem_us,
        .t_compute_us = t_compute_us,
        .t_sol_us = t_sol_us,
        .pct_sol = pct_sol,
        .regime = regime,
        .achieved_gbps = achieved_gbps,
        .achieved_tflops = achieved_tflops,
        .arithmetic_intensity = arithmetic_intensity,
        .suspect = pct_sol > 105.0,
    };
}

// ============================================================================
// Dynamic CUDA Driver API bindings (`libcuda.so.1`)
// ============================================================================

const CUresult = i32;
const CUdevice = i32;
const CUcontext = ?*anyopaque;
const CUmodule = ?*anyopaque;
const CUfunction = ?*anyopaque;
const CUstream = ?*anyopaque;
const CUevent = ?*anyopaque;
const CUdeviceptr = u64;

const CUDA_SUCCESS: CUresult = 0;
const CU_EVENT_DEFAULT: u32 = 0;

const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: i32 = 38;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

const FnCuInit = *const fn (u32) callconv(.c) CUresult;
const FnCuDriverGetVersion = *const fn (*i32) callconv(.c) CUresult;
const FnCuDeviceGet = *const fn (*CUdevice, i32) callconv(.c) CUresult;
const FnCuDeviceGetName = *const fn ([*]u8, i32, CUdevice) callconv(.c) CUresult;
const FnCuDeviceGetAttribute = *const fn (*i32, i32, CUdevice) callconv(.c) CUresult;
const FnCuDevicePrimaryCtxRetain = *const fn (*CUcontext, CUdevice) callconv(.c) CUresult;
const FnCuCtxPushCurrent = *const fn (CUcontext) callconv(.c) CUresult;
const FnCuCtxPopCurrent = *const fn (*CUcontext) callconv(.c) CUresult;
const FnCuMemAlloc = *const fn (*CUdeviceptr, usize) callconv(.c) CUresult;
const FnCuMemFree = *const fn (CUdeviceptr) callconv(.c) CUresult;
const FnCuMemcpyHtoD = *const fn (CUdeviceptr, *const anyopaque, usize) callconv(.c) CUresult;
const FnCuMemsetD32 = *const fn (CUdeviceptr, u32, usize) callconv(.c) CUresult;
const FnCuEventCreate = *const fn (*CUevent, u32) callconv(.c) CUresult;
const FnCuEventRecord = *const fn (CUevent, CUstream) callconv(.c) CUresult;
const FnCuEventSynchronize = *const fn (CUevent) callconv(.c) CUresult;
const FnCuEventElapsedTime = *const fn (*f32, CUevent, CUevent) callconv(.c) CUresult;
const FnCuEventDestroy = *const fn (CUevent) callconv(.c) CUresult;
const FnCuStreamSynchronize = *const fn (CUstream) callconv(.c) CUresult;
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

const CudaApi = struct {
    lib: *anyopaque,
    cuInit: FnCuInit,
    cuDriverGetVersion: FnCuDriverGetVersion,
    cuDeviceGet: FnCuDeviceGet,
    cuDeviceGetName: FnCuDeviceGetName,
    cuDeviceGetAttribute: FnCuDeviceGetAttribute,
    cuDevicePrimaryCtxRetain: FnCuDevicePrimaryCtxRetain,
    cuCtxPushCurrent: FnCuCtxPushCurrent,
    cuCtxPopCurrent: FnCuCtxPopCurrent,
    cuMemAlloc: FnCuMemAlloc,
    cuMemFree: FnCuMemFree,
    cuMemcpyHtoD: FnCuMemcpyHtoD,
    cuMemsetD32: FnCuMemsetD32,
    cuEventCreate: FnCuEventCreate,
    cuEventRecord: FnCuEventRecord,
    cuEventSynchronize: FnCuEventSynchronize,
    cuEventElapsedTime: FnCuEventElapsedTime,
    cuEventDestroy: FnCuEventDestroy,
    cuStreamSynchronize: FnCuStreamSynchronize,
    cuModuleLoad: FnCuModuleLoad,
    cuModuleUnload: FnCuModuleUnload,
    cuModuleGetFunction: FnCuModuleGetFunction,
    cuLaunchKernel: FnCuLaunchKernel,

    fn load() !CudaApi {
        const lib = dlopen("libcuda.so.1", RTLD_LAZY) orelse
            dlopen("libcuda.so", RTLD_LAZY) orelse
            return error.CudaDriverUnavailable;
        errdefer _ = dlclose(lib);

        return .{
            .lib = lib,
            .cuInit = loadSym(FnCuInit, lib, "cuInit") orelse return error.CudaDriverSymbolMissing,
            .cuDriverGetVersion = loadSym(FnCuDriverGetVersion, lib, "cuDriverGetVersion") orelse return error.CudaDriverSymbolMissing,
            .cuDeviceGet = loadSym(FnCuDeviceGet, lib, "cuDeviceGet") orelse return error.CudaDriverSymbolMissing,
            .cuDeviceGetName = loadSym(FnCuDeviceGetName, lib, "cuDeviceGetName") orelse return error.CudaDriverSymbolMissing,
            .cuDeviceGetAttribute = loadSym(FnCuDeviceGetAttribute, lib, "cuDeviceGetAttribute") orelse return error.CudaDriverSymbolMissing,
            .cuDevicePrimaryCtxRetain = loadSym(FnCuDevicePrimaryCtxRetain, lib, "cuDevicePrimaryCtxRetain") orelse return error.CudaDriverSymbolMissing,
            .cuCtxPushCurrent = loadSym(FnCuCtxPushCurrent, lib, "cuCtxPushCurrent_v2") orelse
                loadSym(FnCuCtxPushCurrent, lib, "cuCtxPushCurrent") orelse return error.CudaDriverSymbolMissing,
            .cuCtxPopCurrent = loadSym(FnCuCtxPopCurrent, lib, "cuCtxPopCurrent_v2") orelse
                loadSym(FnCuCtxPopCurrent, lib, "cuCtxPopCurrent") orelse return error.CudaDriverSymbolMissing,
            .cuMemAlloc = loadSym(FnCuMemAlloc, lib, "cuMemAlloc_v2") orelse
                loadSym(FnCuMemAlloc, lib, "cuMemAlloc") orelse return error.CudaDriverSymbolMissing,
            .cuMemFree = loadSym(FnCuMemFree, lib, "cuMemFree_v2") orelse
                loadSym(FnCuMemFree, lib, "cuMemFree") orelse return error.CudaDriverSymbolMissing,
            .cuMemcpyHtoD = loadSym(FnCuMemcpyHtoD, lib, "cuMemcpyHtoD_v2") orelse
                loadSym(FnCuMemcpyHtoD, lib, "cuMemcpyHtoD") orelse return error.CudaDriverSymbolMissing,
            .cuMemsetD32 = loadSym(FnCuMemsetD32, lib, "cuMemsetD32_v2") orelse
                loadSym(FnCuMemsetD32, lib, "cuMemsetD32") orelse return error.CudaDriverSymbolMissing,
            .cuEventCreate = loadSym(FnCuEventCreate, lib, "cuEventCreate") orelse return error.CudaDriverSymbolMissing,
            .cuEventRecord = loadSym(FnCuEventRecord, lib, "cuEventRecord") orelse return error.CudaDriverSymbolMissing,
            .cuEventSynchronize = loadSym(FnCuEventSynchronize, lib, "cuEventSynchronize") orelse return error.CudaDriverSymbolMissing,
            .cuEventElapsedTime = loadSym(FnCuEventElapsedTime, lib, "cuEventElapsedTime_v2") orelse
                loadSym(FnCuEventElapsedTime, lib, "cuEventElapsedTime") orelse return error.CudaDriverSymbolMissing,
            .cuEventDestroy = loadSym(FnCuEventDestroy, lib, "cuEventDestroy_v2") orelse
                loadSym(FnCuEventDestroy, lib, "cuEventDestroy") orelse return error.CudaDriverSymbolMissing,
            .cuStreamSynchronize = loadSym(FnCuStreamSynchronize, lib, "cuStreamSynchronize") orelse return error.CudaDriverSymbolMissing,
            .cuModuleLoad = loadSym(FnCuModuleLoad, lib, "cuModuleLoad") orelse return error.CudaDriverSymbolMissing,
            .cuModuleUnload = loadSym(FnCuModuleUnload, lib, "cuModuleUnload") orelse return error.CudaDriverSymbolMissing,
            .cuModuleGetFunction = loadSym(FnCuModuleGetFunction, lib, "cuModuleGetFunction") orelse return error.CudaDriverSymbolMissing,
            .cuLaunchKernel = loadSym(FnCuLaunchKernel, lib, "cuLaunchKernel") orelse return error.CudaDriverSymbolMissing,
        };
    }

    fn deinit(_: *const CudaApi) void {
        // Never dlclose libcuda.so.1; the CUDA driver keeps process-global state.
    }
};

// ============================================================================
// Dynamic cuBLASLt API bindings (`libcublasLt.so`, verified against cublasLt.h)
// ============================================================================

const CublasStatus = i32;
const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;

// cudaDataType_t (library_types.h)
const CUDA_R_32F: i32 = 0;
const CUDA_R_16BF: i32 = 14;
const CUDA_R_8F_E4M3: i32 = 28;

// cublasComputeType_t (cublas_api.h)
const CUBLAS_COMPUTE_32F: i32 = 68;

// cublasOperation_t (cublas_api.h)
const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;

// cublasLtMatmulDescAttributes_t (cublasLt.h)
const CUBLASLT_MATMUL_DESC_TRANSA: i32 = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: i32 = 4;
const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: i32 = 17;
const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: i32 = 18;
const CUBLASLT_MATMUL_DESC_FAST_ACCUM: i32 = 25;

// cublasLtMatmulPreferenceAttributes_t (cublasLt.h)
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: i32 = 1;

const CublasLtHandle = ?*anyopaque;
const CublasLtMatmulDesc = ?*anyopaque;
const CublasLtMatrixLayout = ?*anyopaque;
const CublasLtMatmulPreference = ?*anyopaque;

const CublasLtMatmulAlgo = extern struct {
    data: [8]u64 = @splat(0),
};

const CublasLtMatmulHeuristicResult = extern struct {
    algo: CublasLtMatmulAlgo = .{},
    workspace_size: usize = 0,
    state: CublasStatus = 0,
    waves_count: f32 = 0.0,
    reserved: [4]i32 = @splat(0),
};

const FnCublasLtCreate = *const fn (*CublasLtHandle) callconv(.c) CublasStatus;
const FnCublasLtDestroy = *const fn (CublasLtHandle) callconv(.c) CublasStatus;
const FnCublasLtMatmulDescCreate = *const fn (*CublasLtMatmulDesc, i32, i32) callconv(.c) CublasStatus;
const FnCublasLtMatmulDescDestroy = *const fn (CublasLtMatmulDesc) callconv(.c) CublasStatus;
const FnCublasLtMatmulDescSetAttribute = *const fn (CublasLtMatmulDesc, i32, *const anyopaque, usize) callconv(.c) CublasStatus;
const FnCublasLtMatrixLayoutCreate = *const fn (*CublasLtMatrixLayout, i32, u64, u64, i64) callconv(.c) CublasStatus;
const FnCublasLtMatrixLayoutDestroy = *const fn (CublasLtMatrixLayout) callconv(.c) CublasStatus;
const FnCublasLtMatmulPreferenceCreate = *const fn (*CublasLtMatmulPreference) callconv(.c) CublasStatus;
const FnCublasLtMatmulPreferenceDestroy = *const fn (CublasLtMatmulPreference) callconv(.c) CublasStatus;
const FnCublasLtMatmulPreferenceSetAttribute = *const fn (CublasLtMatmulPreference, i32, *const anyopaque, usize) callconv(.c) CublasStatus;
const FnCublasLtMatmulAlgoGetHeuristic = *const fn (
    CublasLtHandle,
    CublasLtMatmulDesc,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatmulPreference,
    i32,
    [*]CublasLtMatmulHeuristicResult,
    *i32,
) callconv(.c) CublasStatus;
const FnCublasLtMatmul = *const fn (
    CublasLtHandle,
    CublasLtMatmulDesc,
    *const anyopaque,
    ?*const anyopaque,
    CublasLtMatrixLayout,
    ?*const anyopaque,
    CublasLtMatrixLayout,
    *const anyopaque,
    ?*const anyopaque,
    CublasLtMatrixLayout,
    ?*anyopaque,
    CublasLtMatrixLayout,
    *const CublasLtMatmulAlgo,
    ?*anyopaque,
    usize,
    CUstream,
) callconv(.c) CublasStatus;

const CublasLtApi = struct {
    lib: *anyopaque,
    create: FnCublasLtCreate,
    destroy: FnCublasLtDestroy,
    matmulDescCreate: FnCublasLtMatmulDescCreate,
    matmulDescDestroy: FnCublasLtMatmulDescDestroy,
    matmulDescSetAttribute: FnCublasLtMatmulDescSetAttribute,
    matrixLayoutCreate: FnCublasLtMatrixLayoutCreate,
    matrixLayoutDestroy: FnCublasLtMatrixLayoutDestroy,
    matmulPreferenceCreate: FnCublasLtMatmulPreferenceCreate,
    matmulPreferenceDestroy: FnCublasLtMatmulPreferenceDestroy,
    matmulPreferenceSetAttribute: FnCublasLtMatmulPreferenceSetAttribute,
    matmulAlgoGetHeuristic: FnCublasLtMatmulAlgoGetHeuristic,
    matmul: FnCublasLtMatmul,

    fn tryLoad() ?CublasLtApi {
        const candidates = [_][*:0]const u8{
            "libcublasLt.so",
            "libcublasLt.so.13",
            "libcublasLt.so.12",
            "/opt/cuda/lib64/libcublasLt.so",
            "/usr/local/cuda/lib64/libcublasLt.so",
        };
        var handle: ?*anyopaque = null;
        for (candidates) |name| {
            handle = dlopen(name, RTLD_LAZY);
            if (handle != null) break;
        }
        const lib = handle orelse return null;
        const api: CublasLtApi = .{
            .lib = lib,
            .create = loadSym(FnCublasLtCreate, lib, "cublasLtCreate") orelse {
                _ = dlclose(lib);
                return null;
            },
            .destroy = loadSym(FnCublasLtDestroy, lib, "cublasLtDestroy") orelse {
                _ = dlclose(lib);
                return null;
            },
            .matmulDescCreate = loadSym(FnCublasLtMatmulDescCreate, lib, "cublasLtMatmulDescCreate") orelse {
                _ = dlclose(lib);
                return null;
            },
            .matmulDescDestroy = loadSym(FnCublasLtMatmulDescDestroy, lib, "cublasLtMatmulDescDestroy") orelse {
                _ = dlclose(lib);
                return null;
            },
            .matmulDescSetAttribute = loadSym(FnCublasLtMatmulDescSetAttribute, lib, "cublasLtMatmulDescSetAttribute") orelse {
                _ = dlclose(lib);
                return null;
            },
            .matrixLayoutCreate = loadSym(FnCublasLtMatrixLayoutCreate, lib, "cublasLtMatrixLayoutCreate") orelse {
                _ = dlclose(lib);
                return null;
            },
            .matrixLayoutDestroy = loadSym(FnCublasLtMatrixLayoutDestroy, lib, "cublasLtMatrixLayoutDestroy") orelse {
                _ = dlclose(lib);
                return null;
            },
            .matmulPreferenceCreate = loadSym(FnCublasLtMatmulPreferenceCreate, lib, "cublasLtMatmulPreferenceCreate") orelse {
                _ = dlclose(lib);
                return null;
            },
            .matmulPreferenceDestroy = loadSym(FnCublasLtMatmulPreferenceDestroy, lib, "cublasLtMatmulPreferenceDestroy") orelse {
                _ = dlclose(lib);
                return null;
            },
            .matmulPreferenceSetAttribute = loadSym(FnCublasLtMatmulPreferenceSetAttribute, lib, "cublasLtMatmulPreferenceSetAttribute") orelse {
                _ = dlclose(lib);
                return null;
            },
            .matmulAlgoGetHeuristic = loadSym(FnCublasLtMatmulAlgoGetHeuristic, lib, "cublasLtMatmulAlgoGetHeuristic") orelse {
                _ = dlclose(lib);
                return null;
            },
            .matmul = loadSym(FnCublasLtMatmul, lib, "cublasLtMatmul") orelse {
                _ = dlclose(lib);
                return null;
            },
        };
        return api;
    }

    fn deinit(_: *const CublasLtApi) void {
        // Never dlclose libcublasLt.so; cuBLASLt retains internal CUDA context state.
    }
};

fn loadSym(comptime T: type, lib: *anyopaque, name: [*:0]const u8) ?T {
    const ptr = dlsym(lib, name) orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn medianF64(values: []f64) f64 {
    if (values.len == 0) return 0.0;
    std.mem.sort(f64, values, {}, std.sort.asc(f64));
    const mid = values.len / 2;
    if ((values.len & 1) == 1) return values[mid];
    return 0.5 * (values[mid - 1] + values[mid]);
}

const bw_warmup: usize = 3;
const bw_trials: usize = 10;
const gemm_warmup: usize = 2;
const gemm_trials: usize = 8;
// 4096^3 has arithmetic intensity 683 FLOP/B (BF16) and 1365 FLOP/B (FP8), well past the
// Tensor Core ridge point, without sustaining multi-hundred-ms power throttling during SoL calibration.
const gemm_dim: u64 = 4096;

fn timeKernelMedianMs(
    cuda: *const CudaApi,
    func: CUfunction,
    grid_x: u32,
    block_x: u32,
    params: [*]?*anyopaque,
    start_ev: CUevent,
    stop_ev: CUevent,
) !f64 {
    for (0..bw_warmup) |_| {
        if (cuda.cuLaunchKernel(func, grid_x, 1, 1, block_x, 1, 1, 0, null, params, null) != CUDA_SUCCESS) {
            return error.CudaLaunchFailed;
        }
    }
    if (cuda.cuStreamSynchronize(null) != CUDA_SUCCESS) return error.CudaSyncFailed;

    var samples: [bw_trials]f64 = undefined;
    for (&samples) |*slot| {
        if (cuda.cuEventRecord(start_ev, null) != CUDA_SUCCESS) return error.CudaEventFailed;
        if (cuda.cuLaunchKernel(func, grid_x, 1, 1, block_x, 1, 1, 0, null, params, null) != CUDA_SUCCESS) {
            return error.CudaLaunchFailed;
        }
        if (cuda.cuEventRecord(stop_ev, null) != CUDA_SUCCESS) return error.CudaEventFailed;
        if (cuda.cuEventSynchronize(stop_ev) != CUDA_SUCCESS) return error.CudaEventFailed;
        var elapsed_ms: f32 = 0.0;
        if (cuda.cuEventElapsedTime(&elapsed_ms, start_ev, stop_ev) != CUDA_SUCCESS) return error.CudaEventFailed;
        slot.* = @floatCast(elapsed_ms);
    }
    return medianF64(&samples);
}

fn fillRandomOrPattern(
    cuda: *const CudaApi,
    randn_fn: ?CUfunction,
    buf: CUdeviceptr,
    count: u64,
    seed_tag: u32,
    std_dev: f32,
    fallback_pattern: u32,
    elem_bytes: usize,
) void {
    if (randn_fn) |func| {
        var out_arg: u64 = buf;
        var count_arg: u64 = count;
        var k0_arg: u32 = 0x9E37_79B9 ^ seed_tag;
        var k1_arg: u32 = 0xBB67_AE85 ^ (seed_tag *% 2654435761);
        var n0_arg: u32 = 0x1357_9BDF ^ seed_tag;
        var n1_arg: u32 = 0x2468_ACE0;
        var mean_arg: f32 = 0.0;
        var std_arg: f32 = std_dev;
        var params = [_]?*anyopaque{
            @ptrCast(&out_arg),
            @ptrCast(&count_arg),
            @ptrCast(&k0_arg),
            @ptrCast(&k1_arg),
            @ptrCast(&n0_arg),
            @ptrCast(&n1_arg),
            @ptrCast(&mean_arg),
            @ptrCast(&std_arg),
        };
        const quads = (count + 3) / 4;
        const grid_x: u32 = @intCast((quads + 255) / 256);
        if (cuda.cuLaunchKernel(func, grid_x, 1, 1, 256, 1, 1, 0, null, &params, null) == CUDA_SUCCESS) {
            _ = cuda.cuStreamSynchronize(null);
            return;
        }
    }
    const words = (count * elem_bytes) / 4;
    if (words > 0) {
        _ = cuda.cuMemsetD32(buf, fallback_pattern, words);
        _ = cuda.cuStreamSynchronize(null);
    }
}

fn measureCublasLtGemmTflops(
    cuda: *const CudaApi,
    lt: *const CublasLtApi,
    handle: CublasLtHandle,
    randn_fn: ?CUfunction,
    start_ev: CUevent,
    stop_ev: CUevent,
    is_fp8: bool,
) f64 {
    const m: u64 = gemm_dim;
    const n: u64 = gemm_dim;
    const k: u64 = gemm_dim;
    const elem_a_bytes: usize = if (is_fp8) 1 else 2;
    const elem_d_bytes: usize = 2; // BF16 output for both BF16 and FP8 GEMM
    const a_bytes: usize = @intCast(m * k * elem_a_bytes);
    const b_bytes: usize = @intCast(n * k * elem_a_bytes);
    const d_bytes: usize = @intCast(m * n * elem_d_bytes);
    const workspace_bytes: usize = 32 * 1024 * 1024;

    var d_a: CUdeviceptr = 0;
    var d_b: CUdeviceptr = 0;
    var d_d: CUdeviceptr = 0;
    var d_ws: CUdeviceptr = 0;
    var d_scale_a: CUdeviceptr = 0;
    var d_scale_b: CUdeviceptr = 0;

    if (cuda.cuMemAlloc(&d_a, a_bytes) != CUDA_SUCCESS) return 0.0;
    defer _ = cuda.cuMemFree(d_a);
    if (cuda.cuMemAlloc(&d_b, b_bytes) != CUDA_SUCCESS) return 0.0;
    defer _ = cuda.cuMemFree(d_b);
    if (cuda.cuMemAlloc(&d_d, d_bytes) != CUDA_SUCCESS) return 0.0;
    defer _ = cuda.cuMemFree(d_d);
    if (cuda.cuMemAlloc(&d_ws, workspace_bytes) != CUDA_SUCCESS) return 0.0;
    defer _ = cuda.cuMemFree(d_ws);

    if (is_fp8) {
        if (cuda.cuMemAlloc(&d_scale_a, @sizeOf(f32)) != CUDA_SUCCESS) return 0.0;
        if (cuda.cuMemAlloc(&d_scale_b, @sizeOf(f32)) != CUDA_SUCCESS) {
            _ = cuda.cuMemFree(d_scale_a);
            return 0.0;
        }
        const one: f32 = 1.0;
        _ = cuda.cuMemcpyHtoD(d_scale_a, &one, @sizeOf(f32));
        _ = cuda.cuMemcpyHtoD(d_scale_b, &one, @sizeOf(f32));
    }
    defer if (d_scale_a != 0) {
        _ = cuda.cuMemFree(d_scale_a);
    };
    defer if (d_scale_b != 0) {
        _ = cuda.cuMemFree(d_scale_b);
    };

    const inv_sqrt_k: f32 = if (is_fp8) 1.0 else @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(k))));
    const fallback_word: u32 = if (is_fp8) 0x3838_3838 else 0x3C00_3C00;
    fillRandomOrPattern(cuda, randn_fn, d_a, m * k, 1, inv_sqrt_k, fallback_word, elem_a_bytes);
    fillRandomOrPattern(cuda, randn_fn, d_b, n * k, 2, inv_sqrt_k, fallback_word, elem_a_bytes);

    var matmul_desc: CublasLtMatmulDesc = null;
    if (lt.matmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return 0.0;
    defer _ = lt.matmulDescDestroy(matmul_desc);

    // TN column-major layout (A is KxM transposed, B is KxN non-transposed, D is MxN).
    // Required by cuBLASLt for FP8 tensor core paths and optimal for BF16 as well.
    var transa: i32 = CUBLAS_OP_T;
    var transb: i32 = CUBLAS_OP_N;
    if (lt.matmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, @sizeOf(i32)) != CUBLAS_STATUS_SUCCESS) return 0.0;
    if (lt.matmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, @sizeOf(i32)) != CUBLAS_STATUS_SUCCESS) return 0.0;

    if (is_fp8) {
        const scale_a_ptr: ?*const anyopaque = @ptrFromInt(d_scale_a);
        const scale_b_ptr: ?*const anyopaque = @ptrFromInt(d_scale_b);
        if (lt.matmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, @ptrCast(&scale_a_ptr), @sizeOf(?*const anyopaque)) != CUBLAS_STATUS_SUCCESS) return 0.0;
        if (lt.matmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, @ptrCast(&scale_b_ptr), @sizeOf(?*const anyopaque)) != CUBLAS_STATUS_SUCCESS) return 0.0;
        var fast_accum: i8 = 1;
        _ = lt.matmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, @sizeOf(i8));
    }

    const input_dtype: i32 = if (is_fp8) CUDA_R_8F_E4M3 else CUDA_R_16BF;
    var a_desc: CublasLtMatrixLayout = null;
    var b_desc: CublasLtMatrixLayout = null;
    var d_desc: CublasLtMatrixLayout = null;
    if (lt.matrixLayoutCreate(&a_desc, input_dtype, k, m, @intCast(k)) != CUBLAS_STATUS_SUCCESS) return 0.0;
    defer _ = lt.matrixLayoutDestroy(a_desc);
    if (lt.matrixLayoutCreate(&b_desc, input_dtype, k, n, @intCast(k)) != CUBLAS_STATUS_SUCCESS) return 0.0;
    defer _ = lt.matrixLayoutDestroy(b_desc);
    if (lt.matrixLayoutCreate(&d_desc, CUDA_R_16BF, m, n, @intCast(m)) != CUBLAS_STATUS_SUCCESS) return 0.0;
    defer _ = lt.matrixLayoutDestroy(d_desc);

    var pref: CublasLtMatmulPreference = null;
    if (lt.matmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return 0.0;
    defer _ = lt.matmulPreferenceDestroy(pref);
    var max_ws: u64 = workspace_bytes;
    _ = lt.matmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, @sizeOf(u64));

    var results: [6]CublasLtMatmulHeuristicResult = @splat(.{});
    var returned: i32 = 0;
    var heur_rc = lt.matmulAlgoGetHeuristic(
        handle,
        matmul_desc,
        a_desc,
        b_desc,
        d_desc,
        d_desc,
        pref,
        @intCast(results.len),
        &results,
        &returned,
    );
    if (is_fp8 and (heur_rc != CUBLAS_STATUS_SUCCESS or returned == 0)) {
        var fast_accum: i8 = 0;
        _ = lt.matmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, @sizeOf(i8));
        heur_rc = lt.matmulAlgoGetHeuristic(
            handle,
            matmul_desc,
            a_desc,
            b_desc,
            d_desc,
            d_desc,
            pref,
            @intCast(results.len),
            &results,
            &returned,
        );
    }
    if (heur_rc != CUBLAS_STATUS_SUCCESS or returned <= 0) return 0.0;

    const alpha: f32 = 1.0;
    const beta: f32 = 0.0;
    const a_ptr: ?*const anyopaque = @ptrFromInt(d_a);
    const b_ptr: ?*const anyopaque = @ptrFromInt(d_b);
    const d_ptr: ?*anyopaque = @ptrFromInt(d_d);
    const ws_ptr: ?*anyopaque = @ptrFromInt(d_ws);

    // Benchmark all returned heuristics (1 warmup + 2 probe runs) and select the fastest valid algorithm.
    var chosen: ?*const CublasLtMatmulAlgo = null;
    var best_probe_ms: f64 = std.math.inf(f64);
    const count: usize = @intCast(@min(returned, @as(i32, @intCast(results.len))));
    for (results[0..count]) |*r| {
        if (r.state != CUBLAS_STATUS_SUCCESS or r.workspace_size > workspace_bytes) continue;
        if (lt.matmul(handle, matmul_desc, &alpha, a_ptr, a_desc, b_ptr, b_desc, &beta, d_ptr, d_desc, d_ptr, d_desc, &r.algo, ws_ptr, workspace_bytes, null) != CUBLAS_STATUS_SUCCESS) continue;
        var probe_min: f64 = std.math.inf(f64);
        var ok = true;
        for (0..2) |_| {
            if (cuda.cuEventRecord(start_ev, null) != CUDA_SUCCESS) {
                ok = false;
                break;
            }
            if (lt.matmul(handle, matmul_desc, &alpha, a_ptr, a_desc, b_ptr, b_desc, &beta, d_ptr, d_desc, d_ptr, d_desc, &r.algo, ws_ptr, workspace_bytes, null) != CUBLAS_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            if (cuda.cuEventRecord(stop_ev, null) != CUDA_SUCCESS or cuda.cuEventSynchronize(stop_ev) != CUDA_SUCCESS) {
                ok = false;
                break;
            }
            var ms: f32 = 0.0;
            if (cuda.cuEventElapsedTime(&ms, start_ev, stop_ev) != CUDA_SUCCESS) {
                ok = false;
                break;
            }
            probe_min = @min(probe_min, @as(f64, @floatCast(ms)));
        }
        if (ok and probe_min < best_probe_ms) {
            best_probe_ms = probe_min;
            chosen = &r.algo;
        }
    }
    const algo = chosen orelse return 0.0;

    for (0..gemm_warmup) |_| {
        const rc = lt.matmul(handle, matmul_desc, &alpha, a_ptr, a_desc, b_ptr, b_desc, &beta, d_ptr, d_desc, d_ptr, d_desc, algo, ws_ptr, workspace_bytes, null);
        if (rc != CUBLAS_STATUS_SUCCESS) return 0.0;
    }
    if (cuda.cuStreamSynchronize(null) != CUDA_SUCCESS) return 0.0;

    var samples: [gemm_trials]f64 = undefined;
    for (&samples) |*slot| {
        if (cuda.cuEventRecord(start_ev, null) != CUDA_SUCCESS) return 0.0;
        const rc = lt.matmul(handle, matmul_desc, &alpha, a_ptr, a_desc, b_ptr, b_desc, &beta, d_ptr, d_desc, d_ptr, d_desc, algo, ws_ptr, workspace_bytes, null);
        if (rc != CUBLAS_STATUS_SUCCESS) return 0.0;
        if (cuda.cuEventRecord(stop_ev, null) != CUDA_SUCCESS) return 0.0;
        if (cuda.cuEventSynchronize(stop_ev) != CUDA_SUCCESS) return 0.0;
        var elapsed_ms: f32 = 0.0;
        if (cuda.cuEventElapsedTime(&elapsed_ms, start_ev, stop_ev) != CUDA_SUCCESS) return 0.0;
        slot.* = @floatCast(elapsed_ms);
    }

    const median_ms = medianF64(&samples);
    if (median_ms <= 0.0) return 0.0;
    const flops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
    return (flops / (median_ms * 1e-3)) / 1e12;
}

/// Runs live GPU Speed-of-Light bandwidth (`sol_bw.cubin`) and random-value GEMM
/// (`libcublasLt.so`) calibration on `device_id`.
pub fn measureSol(
    gpa: std.mem.Allocator,
    cubin_dir: []const u8,
    device_id: i32,
) !SolCalibration {
    const cuda = try CudaApi.load();
    defer cuda.deinit();

    if (cuda.cuInit(0) != CUDA_SUCCESS) return error.CudaInitFailed;

    var dev: CUdevice = 0;
    if (cuda.cuDeviceGet(&dev, device_id) != CUDA_SUCCESS) return error.CudaDeviceNotFound;

    var ctx: CUcontext = null;
    if (cuda.cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS) return error.CudaContextFailed;
    if (cuda.cuCtxPushCurrent(ctx) != CUDA_SUCCESS) return error.CudaContextFailed;
    defer {
        var popped: CUcontext = null;
        _ = cuda.cuCtxPopCurrent(&popped);
    }

    var cal: SolCalibration = .{};
    if (cuda.cuDeviceGetName(&cal.device_name, @intCast(cal.device_name.len), dev) == CUDA_SUCCESS) {
        cal.device_name_len = std.mem.indexOfScalar(u8, &cal.device_name, 0) orelse cal.device_name.len;
    }
    var major: i32 = 0;
    var minor: i32 = 0;
    var sm_count: i32 = 0;
    var l2_bytes: i32 = 0;
    _ = cuda.cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    _ = cuda.cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    _ = cuda.cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    _ = cuda.cuDeviceGetAttribute(&l2_bytes, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev);
    _ = cuda.cuDriverGetVersion(&cal.driver_version);

    cal.sm_arch = @intCast(@max(major, 0) * 10 + @max(minor, 0));
    cal.sm_count = @intCast(@max(sm_count, 1));
    cal.l2_cache_bytes = @intCast(@max(l2_bytes, 0));

    var start_ev: CUevent = null;
    var stop_ev: CUevent = null;
    if (cuda.cuEventCreate(&start_ev, CU_EVENT_DEFAULT) != CUDA_SUCCESS) return error.CudaEventFailed;
    defer _ = cuda.cuEventDestroy(start_ev);
    if (cuda.cuEventCreate(&stop_ev, CU_EVENT_DEFAULT) != CUDA_SUCCESS) return error.CudaEventFailed;
    defer _ = cuda.cuEventDestroy(stop_ev);

    // ------------------------------------------------------------------------
    // 1. Bandwidth microbenchmarks (`sol_read_bw`, `sol_write_bw`, `sol_copy_bw`)
    // ------------------------------------------------------------------------
    const sol_cubin_path = try std.fs.path.joinZ(gpa, &.{ cubin_dir, "sol_bw.cubin" });
    defer gpa.free(sol_cubin_path);

    var sol_mod: CUmodule = null;
    if (cuda.cuModuleLoad(&sol_mod, sol_cubin_path.ptr) == CUDA_SUCCESS) {
        defer _ = cuda.cuModuleUnload(sol_mod);

        var fn_read: CUfunction = null;
        var fn_write: CUfunction = null;
        var fn_copy: CUfunction = null;
        const have_bw = (cuda.cuModuleGetFunction(&fn_read, sol_mod, "sol_read_bw") == CUDA_SUCCESS) and
            (cuda.cuModuleGetFunction(&fn_write, sol_mod, "sol_write_bw") == CUDA_SUCCESS) and
            (cuda.cuModuleGetFunction(&fn_copy, sol_mod, "sol_copy_bw") == CUDA_SUCCESS);

        if (have_bw) {
            const min_bytes: u64 = 256 * 1024 * 1024;
            const l2_scaled: u64 = 4 * @as(u64, cal.l2_cache_bytes);
            const target_bytes: u64 = @max(min_bytes, l2_scaled);
            const num_vec4: u64 = target_bytes / 16;
            const actual_bytes: u64 = num_vec4 * 16;
            // Single-pass contiguous CTA launch avoids GDDR6 partition camping on non-power-of-2 SM counts.
            const grid_x: u32 = @intCast(@min((num_vec4 + 1023) / 1024, 65535));

            var buf_a: CUdeviceptr = 0;
            var buf_b: CUdeviceptr = 0;
            var sink: CUdeviceptr = 0;
            if (cuda.cuMemAlloc(&buf_a, @intCast(actual_bytes)) == CUDA_SUCCESS) {
                defer _ = cuda.cuMemFree(buf_a);
                if (cuda.cuMemAlloc(&buf_b, @intCast(actual_bytes)) == CUDA_SUCCESS) {
                    defer _ = cuda.cuMemFree(buf_b);
                    if (cuda.cuMemAlloc(&sink, @as(usize, grid_x) * @sizeOf(u32)) == CUDA_SUCCESS) {
                        defer _ = cuda.cuMemFree(sink);

                        // Prime buffers with non-zero bytes so pages are resident in DRAM.
                        var dst_init: u64 = buf_a;
                        var n_arg: u64 = num_vec4;
                        var val_arg: u32 = 0x3F80_0000;
                        var write_params = [_]?*anyopaque{
                            @ptrCast(&dst_init),
                            @ptrCast(&n_arg),
                            @ptrCast(&val_arg),
                        };
                        _ = cuda.cuLaunchKernel(fn_write, grid_x, 1, 1, 256, 1, 1, 0, null, &write_params, null);
                        dst_init = buf_b;
                        _ = cuda.cuLaunchKernel(fn_write, grid_x, 1, 1, 256, 1, 1, 0, null, &write_params, null);
                        _ = cuda.cuStreamSynchronize(null);

                        // Read BW
                        var src_arg: u64 = buf_a;
                        var sink_arg: u64 = sink;
                        var read_params = [_]?*anyopaque{
                            @ptrCast(&src_arg),
                            @ptrCast(&sink_arg),
                            @ptrCast(&n_arg),
                        };
                        if (timeKernelMedianMs(&cuda, fn_read, grid_x, 256, &read_params, start_ev, stop_ev)) |ms| {
                            if (ms > 0.0) cal.read_bw_gbps = (@as(f64, @floatFromInt(actual_bytes)) / (ms * 1e-3)) / 1e9;
                        } else |_| {}

                        // Write BW
                        dst_init = buf_b;
                        if (timeKernelMedianMs(&cuda, fn_write, grid_x, 256, &write_params, start_ev, stop_ev)) |ms| {
                            if (ms > 0.0) cal.write_bw_gbps = (@as(f64, @floatFromInt(actual_bytes)) / (ms * 1e-3)) / 1e9;
                        } else |_| {}

                        // Copy BW (reads buf_a and writes buf_b => 2 * actual_bytes)
                        var copy_src: u64 = buf_a;
                        var copy_dst: u64 = buf_b;
                        var copy_params = [_]?*anyopaque{
                            @ptrCast(&copy_src),
                            @ptrCast(&copy_dst),
                            @ptrCast(&n_arg),
                        };
                        if (timeKernelMedianMs(&cuda, fn_copy, grid_x, 256, &copy_params, start_ev, stop_ev)) |ms| {
                            if (ms > 0.0) cal.copy_bw_gbps = (2.0 * @as(f64, @floatFromInt(actual_bytes)) / (ms * 1e-3)) / 1e9;
                        } else |_| {}
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. Random-value dense GEMMs via `libcublasLt.so` (graceful 0.0 fallback)
    // ------------------------------------------------------------------------
    if (CublasLtApi.tryLoad()) |lt| {
        defer lt.deinit();
        var handle: CublasLtHandle = null;
        if (lt.create(&handle) == CUBLAS_STATUS_SUCCESS) {
            defer _ = lt.destroy(handle);

            // Optionally load randn cubin (`randn_sm80.cubin` or `randn.cubin`) so
            // GEMM operands have realistic Gaussian bit entropy and power draw.
            var randn_mod: CUmodule = null;
            var randn_bf16: ?CUfunction = null;
            var randn_fp8: ?CUfunction = null;

            const randn_names = [_][]const u8{ "randn_sm80.cubin", "randn.cubin" };
            for (randn_names) |fname| {
                const p = try std.fs.path.joinZ(gpa, &.{ cubin_dir, fname });
                defer gpa.free(p);
                if (cuda.cuModuleLoad(&randn_mod, p.ptr) == CUDA_SUCCESS) break;
            }
            defer if (randn_mod != null) {
                _ = cuda.cuModuleUnload(randn_mod);
            };
            if (randn_mod != null) {
                var f_bf16: CUfunction = null;
                if (cuda.cuModuleGetFunction(&f_bf16, randn_mod, "randn_bf16") == CUDA_SUCCESS) {
                    randn_bf16 = f_bf16;
                }
                var f_fp8: CUfunction = null;
                if (cuda.cuModuleGetFunction(&f_fp8, randn_mod, "randn_fp8_e4m3") == CUDA_SUCCESS) {
                    randn_fp8 = f_fp8;
                }
            }

            cal.bf16_gemm_tflops = measureCublasLtGemmTflops(&cuda, &lt, handle, randn_bf16, start_ev, stop_ev, false);
            if (cal.sm_arch >= 89) {
                cal.fp8_gemm_tflops = measureCublasLtGemmTflops(&cuda, &lt, handle, randn_fp8, start_ev, stop_ev, true);
                cal.mxfp8_gemm_tflops = cal.fp8_gemm_tflops;
            }
        }
    }

    return cal;
}

test "evaluateRoofline classifies compute, read, write, copy, and suspect regimes" {
    const sol: SolCalibration = .{
        .sm_arch = 89,
        .sm_count = 142,
        .l2_cache_bytes = 96 * 1024 * 1024,
        .read_bw_gbps = 900.0,
        .write_bw_gbps = 800.0,
        .copy_bw_gbps = 850.0,
        .bf16_gemm_tflops = 300.0,
        .fp8_gemm_tflops = 600.0,
        .mxfp8_gemm_tflops = 600.0,
    };

    // Large FP8 GEMM: compute-bound
    const big_gemm = evaluateRoofline(sol, .{
        .flop_count = 2 * 4096 * 12288 * 4096,
        .read_bytes = 4096 * 4096 + 12288 * 4096,
        .write_bytes = 4096 * 12288 * 2,
        .compute_unit = .fp8_tensor_core,
    }, 1000.0);
    try std.testing.expectEqual(RooflineRegime.fp8_tc, big_gemm.regime);
    try std.testing.expect(big_gemm.t_compute_us > big_gemm.t_mem_us);
    try std.testing.expect(!big_gemm.suspect);

    // Decode FP8 GEMM (m=4): read-bandwidth-bound
    const decode_gemm = evaluateRoofline(sol, .{
        .flop_count = 2 * 4 * 12288 * 4096,
        .read_bytes = 4 * 4096 + 12288 * 4096,
        .write_bytes = 4 * 12288 * 2,
        .compute_unit = .fp8_tensor_core,
    }, 100.0);
    try std.testing.expectEqual(RooflineRegime.read_bw, decode_gemm.regime);
    try std.testing.expect(decode_gemm.t_mem_us > decode_gemm.t_compute_us);

    // Pure-write randn: write-bandwidth-bound
    const randn_work = evaluateRoofline(sol, .{
        .flop_count = 0,
        .read_bytes = 0,
        .write_bytes = 64 * 1024 * 1024,
        .compute_unit = .none,
    }, 100.0);
    try std.testing.expectEqual(RooflineRegime.write_bw, randn_work.regime);
    try std.testing.expectApproxEqRel(@as(f64, 83.88608), randn_work.pct_sol, 1e-4);

    // Balanced copy: copy-bandwidth-bound + suspect when faster than SoL
    const copy_fast = evaluateRoofline(sol, .{
        .flop_count = 0,
        .read_bytes = 32 * 1024 * 1024,
        .write_bytes = 32 * 1024 * 1024,
        .compute_unit = .none,
    }, 50.0);
    try std.testing.expectEqual(RooflineRegime.copy_bw, copy_fast.regime);
    try std.testing.expect(copy_fast.suspect);
}
