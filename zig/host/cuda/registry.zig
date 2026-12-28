//! Per-device lazy CUmodule and CUfunction cache indexed by comptime IDs.
//! Discovers `cubin/` relative to `libzigfa.so` via `dladdr`, with `zig_set_cubin_dir` override.

const std = @import("std");
const driver = @import("driver.zig");
const device = @import("device.zig");
const types = @import("../select/types.zig");

const DlInfo = extern struct {
    dli_fname: ?[*:0]const u8,
    dli_fbase: ?*anyopaque,
    dli_sname: ?[*:0]const u8,
    dli_saddr: ?*anyopaque,
};

extern "c" fn dladdr(addr: ?*const anyopaque, info: *DlInfo) callconv(.c) c_int;
extern "c" fn access(path: [*:0]const u8, mode: c_int) callconv(.c) c_int;

const F_OK: c_int = 0;
const max_path_len = 4096;

var dir_lock: std.atomic.Value(u32) = .init(0);
var dir_ready: std.atomic.Value(u32) = .init(0);
var cubin_dir_buf: [max_path_len]u8 = undefined;
var cubin_dir_len: usize = 0;

fn lockSpin(l: *std.atomic.Value(u32)) void {
    while (l.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}

fn unlockSpin(l: *std.atomic.Value(u32)) void {
    l.store(0, .release);
}

fn anchorSymbol() callconv(.c) void {}

fn trySetCandidateDir(base: []const u8, suffix: []const u8) bool {
    var tmp: [max_path_len]u8 = undefined;
    const total = base.len + suffix.len;
    if (total + 1 >= tmp.len) return false;
    @memcpy(tmp[0..base.len], base);
    @memcpy(tmp[base.len..total], suffix);
    tmp[total] = 0;
    if (access(@ptrCast(&tmp), F_OK) == 0) {
        @memcpy(cubin_dir_buf[0..total], tmp[0..total]);
        cubin_dir_buf[total] = 0;
        cubin_dir_len = total;
        return true;
    }
    return false;
}

pub fn setCubinDir(path: [*:0]const u8) c_int {
    const slice = std.mem.span(path);
    if (slice.len == 0 or slice.len + 1 >= cubin_dir_buf.len) return -1;
    lockSpin(&dir_lock);
    defer unlockSpin(&dir_lock);
    @memcpy(cubin_dir_buf[0..slice.len], slice);
    cubin_dir_buf[slice.len] = 0;
    cubin_dir_len = slice.len;
    dir_ready.store(1, .release);
    return 0;
}

fn getCubinDir() ![]const u8 {
    if (dir_ready.load(.acquire) == 1) return cubin_dir_buf[0..cubin_dir_len];

    lockSpin(&dir_lock);
    defer unlockSpin(&dir_lock);
    if (dir_ready.load(.acquire) == 1) return cubin_dir_buf[0..cubin_dir_len];

    var info: DlInfo = .{ .dli_fname = null, .dli_fbase = null, .dli_sname = null, .dli_saddr = null };
    if (dladdr(@ptrCast(&anchorSymbol), &info) != 0 and info.dli_fname != null) {
        const fname = std.mem.span(info.dli_fname.?);
        if (std.mem.lastIndexOfScalar(u8, fname, '/')) |slash| {
            const lib_dir = fname[0..slash];
            // Check `<so_dir>/cubin`, `<so_dir>/../cubin`, `<so_dir>/../zig-out/cubin`
            if (trySetCandidateDir(lib_dir, "/cubin")) {
                dir_ready.store(1, .release);
                return cubin_dir_buf[0..cubin_dir_len];
            }
            if (std.mem.lastIndexOfScalar(u8, lib_dir, '/')) |parent_slash| {
                const parent_dir = lib_dir[0..parent_slash];
                if (trySetCandidateDir(parent_dir, "/cubin") or trySetCandidateDir(parent_dir, "/zig-out/cubin")) {
                    dir_ready.store(1, .release);
                    return cubin_dir_buf[0..cubin_dir_len];
                }
            }
        }
    }
    return error.CubinDirNotFound;
}

const attn_func_slots = types.attn_module_count * types.AttnKernelKind.count;

const DeviceCache = struct {
    mu: std.atomic.Value(u32) = .init(0),
    attn_mods: [types.attn_module_count]driver.CUmodule = @splat(null),
    attn_funcs: [attn_func_slots]std.atomic.Value(usize) = @splat(.init(0)),
    ops_mods: [types.ops_module_count]driver.CUmodule = @splat(null),
    smem: [types.ops_kernel_count]std.atomic.Value(u32) = @splat(.init(0)),
    ops_funcs: [types.ops_kernel_count]std.atomic.Value(usize) = @splat(.init(0)),
};

var caches: [device.max_devices]DeviceCache = @splat(.{});

fn loadModuleFile(drv: *const driver.Driver, device_id: i32, module_name: [:0]const u8) !driver.CUmodule {
    const dir = try getCubinDir();
    var path_buf: [max_path_len]u8 = undefined;
    const path = std.fmt.bufPrint(path_buf[0 .. max_path_len - 1], "{s}/{s}.cubin", .{ dir, module_name }) catch return error.PathTooLong;
    path_buf[path.len] = 0;

    var ctx: driver.CUcontext = null;
    if (drv.cuDevicePrimaryCtxRetain(&ctx, device_id) != driver.CUDA_SUCCESS) return error.CudaContextFailed;
    if (drv.cuCtxPushCurrent(ctx) != driver.CUDA_SUCCESS) return error.CudaContextFailed;
    var popped: driver.CUcontext = null;
    defer _ = drv.cuCtxPopCurrent(&popped);

    var mod: driver.CUmodule = null;
    if (drv.cuModuleLoad(&mod, @ptrCast(&path_buf)) != driver.CUDA_SUCCESS or mod == null) {
        return error.CubinLoadFailed;
    }
    return mod;
}

pub fn getAttnFunction(device_id: i32, mod_idx: u16, kind: types.AttnKernelKind) !driver.CUfunction {
    if (device_id < 0 or device_id >= device.max_devices) return error.InvalidDevice;
    if (mod_idx >= types.attn_module_count) return error.InvalidModuleId;
    const slot_idx: usize = @as(usize, mod_idx) * types.AttnKernelKind.count + @backingInt(kind);
    const cache = &caches[@intCast(device_id)];

    const cached = cache.attn_funcs[slot_idx].load(.acquire);
    if (cached != 0) return @ptrFromInt(cached);

    lockSpin(&cache.mu);
    defer unlockSpin(&cache.mu);

    const again = cache.attn_funcs[slot_idx].load(.acquire);
    if (again != 0) return @ptrFromInt(again);

    const drv = try driver.get();
    const entry = types.attn_modules[mod_idx];
    if (cache.attn_mods[mod_idx] == null) {
        cache.attn_mods[mod_idx] = try loadModuleFile(drv, device_id, entry.name);
    }

    var ctx: driver.CUcontext = null;
    if (drv.cuDevicePrimaryCtxRetain(&ctx, device_id) != driver.CUDA_SUCCESS) return error.CudaContextFailed;
    if (drv.cuCtxPushCurrent(ctx) != driver.CUDA_SUCCESS) return error.CudaContextFailed;
    var popped: driver.CUcontext = null;
    defer _ = drv.cuCtxPopCurrent(&popped);

    var func: driver.CUfunction = null;
    if (drv.cuModuleGetFunction(&func, cache.attn_mods[mod_idx], kind.symbolName()) != driver.CUDA_SUCCESS or func == null) {
        return error.KernelSymbolNotFound;
    }
    if (kind.usesDynamicSmem() and entry.launch.shared_bytes > 0) {
        if (drv.cuFuncSetAttribute(func, driver.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, @intCast(entry.launch.shared_bytes)) != driver.CUDA_SUCCESS) {
            return error.CudaSetSmemFailed;
        }
    }
    cache.attn_funcs[slot_idx].store(@intFromPtr(func), .release);
    return func;
}

/// Grow the opt-in limit under the device lock in the function's owning context.
/// A smaller concurrent launch must never lower another launch's limit.
fn getOpsFunctionRaw(device_id: i32, kernel_id: u16, requested: u32) !driver.CUfunction {
    if (device_id < 0 or device_id >= device.max_devices) return error.InvalidDevice;
    if (kernel_id >= types.ops_kernel_count) return error.InvalidKernelId;
    const cache = &caches[@intCast(device_id)];

    const k_entry = types.ops_kernels[kernel_id];
    const required = @max(k_entry.launch.shared_bytes, if (requested > 49152) requested else 0);
    const limit = &cache.smem[kernel_id];
    const cached = cache.ops_funcs[kernel_id].load(.acquire);
    if (cached != 0 and limit.load(.acquire) >= required) return @ptrFromInt(cached);

    lockSpin(&cache.mu);
    defer unlockSpin(&cache.mu);

    const again = cache.ops_funcs[kernel_id].load(.monotonic);
    if (again != 0 and limit.load(.monotonic) >= required) return @ptrFromInt(again);

    const drv = try driver.get();
    const m_idx = k_entry.module_idx;
    if (cache.ops_mods[m_idx] == null) {
        cache.ops_mods[m_idx] = try loadModuleFile(drv, device_id, types.ops_modules[m_idx].name);
    }

    var ctx: driver.CUcontext = null;
    if (drv.cuDevicePrimaryCtxRetain(&ctx, device_id) != driver.CUDA_SUCCESS) return error.CudaContextFailed;
    if (drv.cuCtxPushCurrent(ctx) != driver.CUDA_SUCCESS) return error.CudaContextFailed;
    var popped: driver.CUcontext = null;
    defer _ = drv.cuCtxPopCurrent(&popped);

    var func: driver.CUfunction = @ptrFromInt(again);
    if (func == null and (drv.cuModuleGetFunction(&func, cache.ops_mods[m_idx], k_entry.name.ptr) != driver.CUDA_SUCCESS or func == null))
        return error.KernelSymbolNotFound;
    if (required > 0) {
        if (drv.cuFuncSetAttribute(func, driver.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, @intCast(required)) != driver.CUDA_SUCCESS)
            return error.CudaSetSmemFailed;
        limit.store(required, .release);
    }
    cache.ops_funcs[kernel_id].store(@intFromPtr(func), .release);
    return func;
}

pub fn getFunction(device_id: i32, kernel: anytype) !driver.Function(@TypeOf(kernel).Abi) {
    return getFunctionWithSmem(device_id, kernel, 0);
}

pub fn getFunctionWithSmem(device_id: i32, kernel: anytype, requested: u32) !driver.Function(@TypeOf(kernel).Abi) {
    const K = @TypeOf(kernel);
    comptime std.debug.assert(K == types.Kernel(K.Abi));
    if (kernel.id >= types.ops_kernel_count) return error.InvalidKernelId;
    std.debug.assert(types.ops_kernels[kernel.id].abi == K.abi_kind);
    return .{ .raw = try getOpsFunctionRaw(device_id, kernel.id, requested) };
}

pub fn launch(
    device_id: i32,
    kernel: anytype,
    cfg: types.LaunchConfig,
    stream: driver.CUstream,
    args: @TypeOf(kernel).Abi,
) !void {
    const func = try getFunction(device_id, kernel);
    try func.launch(cfg, stream, args);
}

pub fn launchWithSmem(
    device_id: i32,
    kernel: anytype,
    cfg: types.LaunchConfig,
    stream: driver.CUstream,
    args: @TypeOf(kernel).Abi,
) !void {
    const func = try getFunctionWithSmem(device_id, kernel, cfg.shared_bytes);
    try func.launch(cfg, stream, args);
}
