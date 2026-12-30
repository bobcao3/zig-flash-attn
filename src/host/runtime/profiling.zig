//! Caller-owned per-device attention warp-zone profiling capture buffer registry.
//!
//! Default buffer address is `0` (disabled / no-op in `src/attn/profile.zig`).
//! Callers own all GPU memory; this module never allocates or frees CUDA buffers.

const std = @import("std");
const device = @import("device.zig");

pub const required_alignment: u64 = 16;

var buffers: [device.max_devices]std.atomic.Value(u64) = @splat(.init(0));

/// Returns the caller-owned profiling capture buffer device pointer for `device_id` (`0` if unset).
pub fn get(device_id: i32) u64 {
    if (device_id < 0 or device_id >= device.max_devices) return 0;
    return buffers[@intCast(device_id)].load(.acquire);
}

/// Sets the caller-owned profiling capture buffer device pointer (`0` disables capture).
pub fn set(device_id: i32, ptr: u64) !void {
    if (device_id < 0 or device_id >= device.max_devices) return error.InvalidDevice;
    if (ptr != 0 and (ptr % required_alignment) != 0) return error.AlignmentRequired;
    buffers[@intCast(device_id)].store(ptr, .release);
}
