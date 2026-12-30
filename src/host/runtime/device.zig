//! Per-device lazy cached DeviceInfo queried once via cuDeviceGetAttribute.

const std = @import("std");
const driver = @import("driver.zig");
const dt = @import("device_table.zig");

pub const max_devices = 16;

const Slot = struct {
    state: std.atomic.Value(u32) = .init(0), // 0=uninit, 1=loading, 2=ready
    info: dt.DeviceInfo = undefined,
};

var slots: [max_devices]Slot = @splat(.{});

pub fn getInfo(device_id: i32) !dt.DeviceInfo {
    if (device_id < 0 or device_id >= max_devices) return error.InvalidDevice;
    const slot = &slots[@intCast(device_id)];
    if (slot.state.load(.acquire) == 2) return slot.info;

    while (slot.state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
        if (slot.state.load(.acquire) == 2) return slot.info;
        std.atomic.spinLoopHint();
    }

    const drv = driver.get() catch |err| {
        slot.state.store(0, .release);
        return err;
    };

    var major: i32 = 0;
    var minor: i32 = 0;
    var sm_count: i32 = 0;
    var max_smem_optin: i32 = 0;
    var max_smem_sm: i32 = 0;
    var l2_bytes: i32 = 0;

    if (drv.cuDeviceGetAttribute(&major, driver.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_id) != driver.CUDA_SUCCESS or
        drv.cuDeviceGetAttribute(&minor, driver.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_id) != driver.CUDA_SUCCESS or
        drv.cuDeviceGetAttribute(&sm_count, driver.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device_id) != driver.CUDA_SUCCESS or
        drv.cuDeviceGetAttribute(&max_smem_optin, driver.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device_id) != driver.CUDA_SUCCESS or
        drv.cuDeviceGetAttribute(&max_smem_sm, driver.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, device_id) != driver.CUDA_SUCCESS or
        drv.cuDeviceGetAttribute(&l2_bytes, driver.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, device_id) != driver.CUDA_SUCCESS)
    {
        slot.state.store(0, .release);
        return error.CudaDeviceQueryFailed;
    }

    if (major <= 0 or major > 1000 or minor < 0 or minor > 99 or sm_count <= 0 or max_smem_optin <= 0 or max_smem_sm < max_smem_optin or l2_bytes < 0) {
        slot.state.store(0, .release);
        return error.CudaDeviceQueryFailed;
    }

    const sm_arch: u32 = @intCast(major * 10 + minor);
    const has_tma = if (dt.SmGen.fromSmArch(sm_arch)) |gen| gen.resources().has_tma else false;
    var fp8_f32_full_rate = true;
    if (sm_arch == 89) {
        if (drv.cuDeviceGetName) |get_name| {
            var name_buf: [256]u8 = @splat(0);
            if (get_name(&name_buf, name_buf.len, device_id) == driver.CUDA_SUCCESS) {
                const name = std.mem.sliceTo(&name_buf, 0);
                if (std.mem.indexOf(u8, name, "GeForce") != null) {
                    fp8_f32_full_rate = false;
                }
            }
        }
    }
    slot.info = .{
        .device_id = device_id,
        .cc_major = @intCast(major),
        .cc_minor = @intCast(minor),
        .sm_arch = sm_arch,
        .sm_count = @intCast(sm_count),
        .max_shared_mem_optin = @intCast(max_smem_optin),
        .max_shared_mem_per_sm = @intCast(max_smem_sm),
        .l2_cache_bytes = @intCast(l2_bytes),
        .has_tma = has_tma,
        .fp8_f32_full_rate = fp8_f32_full_rate,
    };
    slot.state.store(2, .release);
    return slot.info;
}
