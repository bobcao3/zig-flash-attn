//! Per-device lazy CUmodule and CUfunction cache indexed by comptime IDs.
//! Discovers `cubin/` relative to `libzigfa.so` via `dladdr`, with `zig_set_cubin_dir` override.

const std = @import("std");
const configs = @import("configs");
const driver = @import("driver.zig");
const device = @import("device.zig");
const dt = @import("device_table.zig");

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

fn copyCubinDir(out: *[max_path_len]u8) ![]const u8 {
    lockSpin(&dir_lock);
    defer unlockSpin(&dir_lock);

    if (dir_ready.load(.monotonic) == 1) {
        @memcpy(out[0..cubin_dir_len], cubin_dir_buf[0..cubin_dir_len]);
        return out[0..cubin_dir_len];
    }

    var info: DlInfo = .{ .dli_fname = null, .dli_fbase = null, .dli_sname = null, .dli_saddr = null };
    if (dladdr(@ptrCast(&anchorSymbol), &info) != 0 and info.dli_fname != null) {
        const fname = std.mem.span(info.dli_fname.?);
        if (std.mem.lastIndexOfScalar(u8, fname, '/')) |slash| {
            const lib_dir = fname[0..slash];
            // Check `<so_dir>/cubin`, `<so_dir>/../cubin`, `<so_dir>/../zig-out/cubin`
            if (trySetCandidateDir(lib_dir, "/cubin")) {
                dir_ready.store(1, .release);
                @memcpy(out[0..cubin_dir_len], cubin_dir_buf[0..cubin_dir_len]);
                return out[0..cubin_dir_len];
            }
            if (std.mem.lastIndexOfScalar(u8, lib_dir, '/')) |parent_slash| {
                const parent_dir = lib_dir[0..parent_slash];
                if (trySetCandidateDir(parent_dir, "/cubin") or trySetCandidateDir(parent_dir, "/zig-out/cubin")) {
                    dir_ready.store(1, .release);
                    @memcpy(out[0..cubin_dir_len], cubin_dir_buf[0..cubin_dir_len]);
                    return out[0..cubin_dir_len];
                }
            }
        }
    }
    return error.CubinDirNotFound;
}

const DeviceCache = struct {
    mu: std.atomic.Value(u32) = .init(0),
    primary_ctx: driver.CUcontext = null,
    device_mods: [dt.device_module_count]driver.CUmodule = @splat(null),
    smem: [dt.device_kernel_count]std.atomic.Value(u32) = @splat(.init(0)),
    device_funcs: [dt.device_kernel_count]std.atomic.Value(usize) = @splat(.init(0)),
};

var caches: [device.max_devices]DeviceCache = @splat(.{});

fn ensurePrimaryCtx(cache: *DeviceCache, drv: *const driver.Driver, device_id: i32) !driver.CUcontext {
    if (cache.primary_ctx) |ctx| return ctx;
    var ctx: driver.CUcontext = null;
    if (drv.cuDevicePrimaryCtxRetain(&ctx, device_id) != driver.CUDA_SUCCESS or ctx == null) {
        return error.CudaContextFailed;
    }
    cache.primary_ctx = ctx;
    return ctx;
}

/// Returns the cached primary CUDA context for `device_id`, retaining it at most once.
/// Used as a retry fallback when a PyTorch autograd worker thread invokes a CUDA driver
/// entry point before binding a primary context.
pub fn primaryContext(device_id: i32) !driver.CUcontext {
    if (device_id < 0 or device_id >= device.max_devices) return error.InvalidDevice;
    const cache = &caches[@intCast(device_id)];
    lockSpin(&cache.mu);
    defer unlockSpin(&cache.mu);
    const drv = try driver.get();
    return ensurePrimaryCtx(cache, drv, device_id);
}

pub fn kernelsManifestAllows(content: []const u8, module_name: []const u8) bool {
    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        var toks = std.mem.tokenizeAny(u8, line, " \t");
        const name = toks.next() orelse continue;
        if (std.mem.eql(u8, name, module_name)) return true;
    }
    return false;
}

pub fn opsManifestAllows(content: []const u8, module_name: []const u8) bool {
    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (!std.mem.startsWith(u8, line, "# targets ")) continue;
        var toks = std.mem.tokenizeAny(u8, line, " \t");
        _ = toks.next() orelse continue; // "#"
        _ = toks.next() orelse continue; // "targets"
        const name = toks.next() orelse continue;
        if (std.mem.eql(u8, name, module_name)) {
            return toks.next() != null;
        }
    }
    return false;
}

extern "c" fn ferror(stream: *std.c.FILE) c_int;

fn readOptionalFileC(path_z: [*:0]const u8) !?[]u8 {
    std.c._errno().* = 0;
    const fp = std.c.fopen(path_z, "rb") orelse {
        const err_no: std.c.E = @fromBackingInt(@intCast(std.c._errno().*));
        if (err_no == .NOENT or err_no == .NOTDIR) return null;
        return error.CubinLoadFailed;
    };
    defer _ = std.c.fclose(fp);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(std.heap.c_allocator);
    var chunk: [4096]u8 = undefined;
    const max_manifest_bytes = 8 * 1024 * 1024;
    while (true) {
        const n = std.c.fread(&chunk, 1, chunk.len, fp);
        if (n > 0) {
            if (buf.items.len + n > max_manifest_bytes) return error.CubinLoadFailed;
            try buf.appendSlice(std.heap.c_allocator, chunk[0..n]);
        }
        if (n < chunk.len) {
            if (ferror(fp) != 0) return error.CubinLoadFailed;
            break;
        }
    }
    return try buf.toOwnedSlice(std.heap.c_allocator);
}

fn openManagedManifest(dir: []const u8, filename: []const u8) !?[]u8 {
    var path_buf: [max_path_len]u8 = undefined;
    // Wheel layout: `<cubin_dir>/<manifest>`
    const direct = std.fmt.bufPrint(path_buf[0 .. max_path_len - 1], "{s}/{s}", .{ dir, filename }) catch return error.PathTooLong;
    path_buf[direct.len] = 0;
    if (try readOptionalFileC(@ptrCast(&path_buf))) |data| return data;

    // Install prefix layout: `<cubin_dir>/../<manifest>`
    const trimmed = std.mem.trimEnd(u8, dir, "/");
    const parent = std.fs.path.dirname(trimmed);
    const parent_path = if (parent) |p|
        std.fmt.bufPrint(path_buf[0 .. max_path_len - 1], "{s}/{s}", .{ p, filename }) catch return error.PathTooLong
    else
        std.fmt.bufPrint(path_buf[0 .. max_path_len - 1], "{s}", .{filename}) catch return error.PathTooLong;
    path_buf[parent_path.len] = 0;
    return readOptionalFileC(@ptrCast(&path_buf));
}

pub fn checkManifestAllowsPath(dir: []const u8, module_name: []const u8, is_attn: bool) !void {
    const filename = if (is_attn) "kernels.manifest" else "ops.manifest";
    const data = try openManagedManifest(dir, filename) orelse return;
    defer std.heap.c_allocator.free(data);
    const allowed = if (is_attn)
        kernelsManifestAllows(data, module_name)
    else
        opsManifestAllows(data, module_name);
    if (!allowed) return error.CubinLoadFailed;
}

fn loadModuleFile(drv: *const driver.Driver, module_entry: dt.DeviceModuleEntry) !driver.CUmodule {
    var dir_buf: [max_path_len]u8 = undefined;
    const dir = try copyCubinDir(&dir_buf);
    try checkManifestAllowsPath(dir, module_entry.name, module_entry.is_attn);
    var path_buf: [max_path_len]u8 = undefined;
    const path = std.fmt.bufPrint(path_buf[0 .. max_path_len - 1], "{s}/{s}.cubin", .{ dir, module_entry.name }) catch return error.PathTooLong;
    path_buf[path.len] = 0;

    var mod: driver.CUmodule = null;
    if (drv.cuModuleLoad(&mod, @ptrCast(&path_buf)) != driver.CUDA_SUCCESS or mod == null) {
        return error.CubinLoadFailed;
    }
    if (module_entry.has_profiling_zones) {
        const CUDA_ERROR_NOT_FOUND: driver.CUresult = 500;
        var ptr: u64 = 0;
        var size: usize = 0;
        const rc = drv.cuModuleGetGlobal(&ptr, &size, mod, "profile_zones");
        const has_zones = switch (rc) {
            driver.CUDA_SUCCESS => true,
            CUDA_ERROR_NOT_FOUND => false,
            else => {
                if (drv.cuModuleUnload) |unload| _ = unload(mod);
                return error.ProfilingAbiCheckFailed;
            },
        };
        if (has_zones != configs.profiling) {
            if (drv.cuModuleUnload) |unload| _ = unload(mod);
            return error.ProfilingAbiMismatch;
        }
    }
    return mod;
}

/// Grow the opt-in limit under the device lock in the function's owning context.
/// A smaller concurrent launch must never lower another launch's limit.
pub fn getFunction(device_id: i32, kernel_id: u16, requested: u32) !driver.CUfunction {
    if (device_id < 0 or device_id >= device.max_devices) return error.InvalidDevice;
    if (kernel_id >= dt.device_kernel_count) return error.InvalidKernelId;
    const cache = &caches[@intCast(device_id)];

    const k_entry = dt.device_kernels[kernel_id];
    const required = @max(k_entry.launch.shared_bytes, if (requested > 49152) requested else 0);
    const limit = &cache.smem[kernel_id];
    const cached = cache.device_funcs[kernel_id].load(.acquire);
    if (cached != 0 and limit.load(.acquire) >= required) return @ptrFromInt(cached);

    lockSpin(&cache.mu);
    defer unlockSpin(&cache.mu);

    const again = cache.device_funcs[kernel_id].load(.monotonic);
    if (again != 0 and limit.load(.monotonic) >= required) return @ptrFromInt(again);

    const drv = try driver.get();
    const ctx = try ensurePrimaryCtx(cache, drv, device_id);
    if (drv.cuCtxPushCurrent(ctx) != driver.CUDA_SUCCESS) return error.CudaContextFailed;
    var popped: driver.CUcontext = null;
    defer _ = drv.cuCtxPopCurrent(&popped);

    const m_idx = k_entry.module_idx;
    std.debug.assert(m_idx < dt.device_modules.len);
    if (cache.device_mods[m_idx] == null) {
        cache.device_mods[m_idx] = try loadModuleFile(drv, dt.device_modules[m_idx]);
    }
    std.debug.assert(cache.device_mods[m_idx] != null);

    var func: driver.CUfunction = @ptrFromInt(again);
    if (func == null and (drv.cuModuleGetFunction(&func, cache.device_mods[m_idx], k_entry.name.ptr) != driver.CUDA_SUCCESS or func == null))
        return error.KernelSymbolNotFound;
    if (required > 0) {
        if (drv.cuFuncSetAttribute(func, driver.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, @intCast(required)) != driver.CUDA_SUCCESS)
            return error.CudaSetSmemFailed;
        std.debug.assert(required >= limit.load(.monotonic));
        limit.store(required, .release);
    }
    cache.device_funcs[kernel_id].store(@intFromPtr(func), .release);
    return func;
}
