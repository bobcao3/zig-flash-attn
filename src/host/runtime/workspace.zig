//! Explicit cuBLAS-style scratch workspace registry for `libzigfa.so`.
//!
//! Default workspace capacity is 0 bytes on every device and stream. Callers own
//! all GPU memory; this module never allocates or frees CUDA buffers.
//!
//! Lookup precedence for `(device_id, stream)`:
//! 1. If `stream != null` and an explicit per-stream binding exists for `(device_id, stream)`,
//!    use that binding (even if its capacity is 0 bytes).
//! 2. Otherwise use the per-device default binding for `device_id` (default `{ 0, 0 }`).

const std = @import("std");
const device = @import("device.zig");
const driver = @import("driver.zig");
const tl = @import("layout");

pub const max_stream_slots = 32;
pub const required_alignment: u64 = 16;

pub const Slice = struct {
    ptr: u64 = 0,
    bytes: u64 = 0,
};

const StreamBinding = struct {
    active: bool = false,
    stream: driver.CUstream = null,
    slice: Slice = .{},
};

const DeviceWorkspace = struct {
    lock: std.atomic.Value(u32) = .init(0),
    default: Slice = .{},
    stream_count: u32 = 0,
    streams: [max_stream_slots]StreamBinding = @splat(.{}),

    fn acquire(self: *DeviceWorkspace) void {
        while (self.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn release(self: *DeviceWorkspace) void {
        self.lock.store(0, .release);
    }

    fn assertInvariants(self: *const DeviceWorkspace) void {
        std.debug.assert(self.stream_count <= max_stream_slots);
        if (self.default.bytes > 0) {
            std.debug.assert(self.default.ptr != 0);
            std.debug.assert(self.default.ptr % required_alignment == 0);
        }
        var active: u32 = 0;
        for (self.streams) |entry| {
            if (entry.active) {
                std.debug.assert(entry.stream != null);
                if (entry.slice.bytes > 0) {
                    std.debug.assert(entry.slice.ptr != 0);
                    std.debug.assert(entry.slice.ptr % required_alignment == 0);
                }
                active += 1;
            }
        }
        std.debug.assert(active == self.stream_count);
    }
};

var device_slots: [device.max_devices]DeviceWorkspace = @splat(.{});

fn validateDevice(device_id: i32) !*DeviceWorkspace {
    if (device_id < 0 or device_id >= device.max_devices) return error.InvalidDevice;
    return &device_slots[@intCast(device_id)];
}

fn validateSlice(ptr: u64, bytes: u64) !Slice {
    if (bytes == 0) return .{ .ptr = 0, .bytes = 0 };
    if (ptr == 0) return error.NullPointer;
    if ((ptr % required_alignment) != 0) return error.AlignmentRequired;
    _ = std.math.add(u64, ptr, bytes) catch return error.AddressOverflow;
    return .{ .ptr = ptr, .bytes = bytes };
}

/// Returns the effective explicit workspace slice for `(device_id, stream)`.
/// Returns `{ .ptr = 0, .bytes = 0 }` when unset or for out-of-range devices.
pub fn get(device_id: i32, stream: driver.CUstream) Slice {
    if (device_id < 0 or device_id >= device.max_devices) return .{};
    const slot = &device_slots[@intCast(device_id)];
    slot.acquire();
    defer slot.release();

    if (stream != null and slot.stream_count > 0) {
        for (slot.streams) |entry| {
            if (entry.active and entry.stream == stream) return entry.slice;
        }
    }
    return slot.default;
}

/// Sets the per-device default workspace (`bytes == 0` clears to 0 bytes).
pub fn set(device_id: i32, ptr: u64, bytes: u64) !void {
    const slot = try validateDevice(device_id);
    const slice = try validateSlice(ptr, bytes);
    slot.acquire();
    defer slot.release();
    slot.default = slice;
}

/// Sets a per-stream workspace override (`stream == null` updates the device default).
pub fn setForStream(device_id: i32, stream: driver.CUstream, ptr: u64, bytes: u64) !void {
    if (stream == null) return set(device_id, ptr, bytes);
    const slot = try validateDevice(device_id);
    const slice = try validateSlice(ptr, bytes);
    slot.acquire();
    defer slot.release();

    var free_idx: ?usize = null;
    for (&slot.streams, 0..) |*entry, i| {
        if (entry.active and entry.stream == stream) {
            entry.slice = slice;
            return;
        }
        if (!entry.active and free_idx == null) free_idx = i;
    }
    const idx = free_idx orelse return error.WorkspaceStreamTableFull;
    std.debug.assert(slot.stream_count < slot.streams.len);
    slot.streams[idx] = .{
        .active = true,
        .stream = stream,
        .slice = slice,
    };
    slot.stream_count += 1;
    slot.assertInvariants();
}

/// Removes a per-stream workspace override so `stream` falls back to the device default.
/// If `stream == null`, clears the device default to 0 bytes.
pub fn clearForStream(device_id: i32, stream: driver.CUstream) !void {
    if (stream == null) return set(device_id, 0, 0);
    const slot = try validateDevice(device_id);
    slot.acquire();
    defer slot.release();

    for (&slot.streams) |*entry| {
        if (entry.active and entry.stream == stream) {
            std.debug.assert(slot.stream_count > 0);
            entry.* = .{};
            slot.stream_count -= 1;
            slot.assertInvariants();
            return;
        }
    }
    slot.assertInvariants();
}

/// Resets all device and stream workspace bindings on `device_id` to 0 bytes (test helper).
pub fn resetDevice(device_id: i32) void {
    if (device_id < 0 or device_id >= device.max_devices) return;
    const slot = &device_slots[@intCast(device_id)];
    slot.acquire();
    defer slot.release();
    slot.default = .{};
    slot.stream_count = 0;
    slot.streams = @splat(.{});
}

/// Validates an explicitly passed workspace `MutTensor` for `(device_id)`:
/// CUDA resident, matching device, contiguous, non-null when non-empty, and 16-byte aligned.
pub fn validateExplicit(device_id: i32, w: tl.MutTensor) !Slice {
    if (!w.dl.isCuda()) return error.ExpectedCudaTensor;
    if (w.dl.device.device_id != device_id) return error.DeviceMismatch;
    const nbytes = try w.dl.checkedNbytes();
    if (!w.dl.isContiguous()) return error.ExpectedContiguous;
    if (nbytes == 0) return .{};
    if (w.dl.data == null) return error.NullPointer;
    const addr = try w.dl.checkedAddr();
    return try validateSlice(addr, nbytes);
}

/// Resolves the workspace available to a kernel launch: an explicitly passed `MutTensor`
/// overrides the host-configured workspace; otherwise uses `get(device_id, stream)`.
pub fn resolve(device_id: i32, stream: driver.CUstream, explicit: ?tl.MutTensor) !Slice {
    if (explicit) |w| return validateExplicit(device_id, w);
    return get(device_id, stream);
}
