//! Optional post-trial SM clock telemetry via dynamic NVML (`libnvidia-ml.so.1`).
//! Never adjusts SoL ceilings for boost; never hard-links NVML.
const std = @import("std");

/// NVML `nvmlClocksEventReason*` / `nvmlClocksThrottleReason*` bitmask constants (`nvml.h`).
pub const ThrottleReasons = struct {
    pub const none: u64 = 0x0000_0000_0000_0000;
    pub const gpu_idle: u64 = 0x0000_0000_0000_0001;
    pub const app_clocks: u64 = 0x0000_0000_0000_0002;
    pub const sw_power_cap: u64 = 0x0000_0000_0000_0004;
    pub const hw_slowdown: u64 = 0x0000_0000_0000_0008;
    pub const sync_boost: u64 = 0x0000_0000_0000_0010;
    pub const sw_thermal_slowdown: u64 = 0x0000_0000_0000_0020;
    pub const hw_thermal_slowdown: u64 = 0x0000_0000_0000_0040;
    pub const hw_power_brake_slowdown: u64 = 0x0000_0000_0000_0080;
    pub const display_clock_setting: u64 = 0x0000_0000_0000_0100;

    /// Power and thermal throttling events that actively depress SM clocks.
    /// Excludes benign post-sync `gpu_idle` and intentional `app_clocks`.
    pub const active_mask: u64 =
        sw_power_cap |
        hw_slowdown |
        sw_thermal_slowdown |
        hw_thermal_slowdown |
        hw_power_brake_slowdown;
};

pub fn activeThrottleReasons(raw_reasons: u64) u64 {
    return raw_reasons & ThrottleReasons.active_mask;
}

pub fn formatThrottleReasons(buf: []u8, raw_reasons: u64) []const u8 {
    const active = activeThrottleReasons(raw_reasons);
    if (active == 0) return "";
    const entries = [_]struct { bit: u64, tag: []const u8 }{
        .{ .bit = ThrottleReasons.sw_power_cap, .tag = "sw_pwr" },
        .{ .bit = ThrottleReasons.hw_slowdown, .tag = "hw_slow" },
        .{ .bit = ThrottleReasons.sw_thermal_slowdown, .tag = "sw_therm" },
        .{ .bit = ThrottleReasons.hw_thermal_slowdown, .tag = "hw_therm" },
        .{ .bit = ThrottleReasons.hw_power_brake_slowdown, .tag = "hw_pwr_brake" },
    };
    var pos: usize = 0;
    for (entries) |entry| {
        if ((active & entry.bit) == 0) continue;
        const need = entry.tag.len + @as(usize, if (pos > 0) 1 else 0);
        if (pos + need > buf.len) break;
        if (pos > 0) {
            buf[pos] = ',';
            pos += 1;
        }
        @memcpy(buf[pos .. pos + entry.tag.len], entry.tag);
        pos += entry.tag.len;
    }
    return buf[0..pos];
}

const Sample = struct {
    mhz: u32,
    throttle_reasons: ?u64 = null,
};

pub const Summary = struct {
    min_mhz: u32,
    max_mhz: u32,
    median_mhz: f64,
    sample_count: usize,
    drift_pct: f64,
    drifted: bool,
    throttle_reasons: ?u64 = null,
    baseline_mhz: ?u32 = null,

    pub fn activeThrottle(self: Summary) u64 {
        return activeThrottleReasons(self.throttle_reasons orelse 0);
    }

    pub fn throttled(self: Summary) bool {
        return self.activeThrottle() != 0;
    }

    pub fn writeField(w: *std.Io.Writer, summary: ?Summary) !void {
        const value = summary orelse return;
        try w.writeAll(",\"sm_clock\":");
        try std.json.Stringify.value(value, .{ .emit_null_optional_fields = false }, w);
    }
};

// A multi-bin boost shift or thermal droop matters even if the median is unchanged.
// Normalize peak-to-trough span by the fastest observed clock, independent of sample order.
// 2.0% ignores 1-2 boost-bin wobble (15-30 MHz at 2.5+ GHz) while flagging 3%+ thermal
// droop and dual boost-bin jumps (e.g. 2600 vs 2800 MHz = 7.14%).
pub const drift_threshold_pct: f64 = 2.0;

fn summarize(samples: []Sample) ?Summary {
    std.mem.sortUnstable(Sample, samples, {}, struct {
        fn lessThan(_: void, a: Sample, b: Sample) bool {
            return a.mhz < b.mhz;
        }
    }.lessThan);
    var first: usize = 0;
    while (first < samples.len and samples[first].mhz == 0) first += 1;
    const valid = samples[first..];
    if (valid.len == 0) return null;

    var reasons: ?u64 = null;
    for (valid) |s| {
        if (s.throttle_reasons) |mask| reasons = (reasons orelse 0) | mask;
    }
    const min = valid[0].mhz;
    const max = valid[valid.len - 1].mhz;
    const lo: f64 = @floatFromInt(valid[(valid.len - 1) / 2].mhz);
    const hi: f64 = @floatFromInt(valid[valid.len / 2].mhz);
    const drift = 100.0 * @as(f64, @floatFromInt(max - min)) / @as(f64, @floatFromInt(max));
    std.debug.assert(min > 0);
    std.debug.assert(min <= max);
    std.debug.assert(drift >= 0.0 and drift <= 100.0);
    return .{
        .min_mhz = min,
        .max_mhz = max,
        .median_mhz = (lo + hi) / 2.0,
        .sample_count = valid.len,
        .drift_pct = drift,
        .drifted = drift >= drift_threshold_pct,
        .throttle_reasons = reasons,
    };
}

extern "c" fn dlopen(filename: ?[*:0]const u8, flags: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
extern "c" fn dlclose(handle: ?*anyopaque) c_int;

fn symbol(comptime F: type, lib: *anyopaque, name: [*:0]const u8) ?*const F {
    return @ptrCast(@alignCast(dlsym(lib, name) orelse return null));
}

const Device = *opaque {};
const GetClock = fn (Device, c_uint, *c_uint) callconv(.c) c_int;
const GetReasons = fn (Device, *u64) callconv(.c) c_int;
const Lifecycle = fn () callconv(.c) c_int;
const ByPci = fn ([*:0]const u8, *Device) callconv(.c) c_int;
const ByIndex = fn (c_uint, *Device) callconv(.c) c_int;
const CudaPci = fn ([*]u8, c_int, c_int) callconv(.c) c_int;

fn findDevice(lib: *anyopaque, cuda: *anyopaque, dev: c_int) ?Device {
    var handle: Device = undefined;
    if (symbol(CudaPci, cuda, "cuDeviceGetPCIBusId")) |pci| {
        var id: [32:0]u8 = @splat(0);
        if (pci(&id, @intCast(id.len), dev) == 0 and id[0] != 0) {
            id[id.len - 1] = 0;
            const by_pci = symbol(ByPci, lib, "nvmlDeviceGetHandleByPciBusId_v2") orelse
                symbol(ByPci, lib, "nvmlDeviceGetHandleByPciBusId");
            if (by_pci) |lookup_pci| {
                if (lookup_pci(&id, &handle) == 0) return handle;
            }
        }
    }

    // CUDA_VISIBLE_DEVICES can reorder or hide GPUs. Enumerate physical indices
    // only as a fallback and always verify reverse mapping back to `dev`.
    const count = symbol(fn (*c_uint) callconv(.c) c_int, lib, "nvmlDeviceGetCount_v2") orelse
        symbol(fn (*c_uint) callconv(.c) c_int, lib, "nvmlDeviceGetCount") orelse return null;
    const by_index = symbol(ByIndex, lib, "nvmlDeviceGetHandleByIndex_v2") orelse
        symbol(ByIndex, lib, "nvmlDeviceGetHandleByIndex") orelse return null;
    var n: c_uint = 0;
    if (count(&n) != 0) return null;

    // nvmlPciInfo_t from nvml.h, for nvmlDeviceGetPciInfo_v3.
    const PciInfo = extern struct {
        bus_id_legacy: [16]u8,
        domain: c_uint,
        bus: c_uint,
        device: c_uint,
        pci_device_id: c_uint,
        pci_subsystem_id: c_uint,
        bus_id: [32]u8,
    };
    const info = symbol(fn (Device, *PciInfo) callconv(.c) c_int, lib, "nvmlDeviceGetPciInfo_v3") orelse return null;
    const lookup = symbol(fn (*c_int, [*]const u8) callconv(.c) c_int, cuda, "cuDeviceGetByPCIBusId") orelse return null;
    for (0..n) |i| {
        var pci: PciInfo = undefined;
        var mapped: c_int = undefined;
        if (by_index(@intCast(i), &handle) != 0 or info(handle, &pci) != 0) continue;
        if (lookup(&mapped, &pci.bus_id) == 0 and mapped == dev) return handle;
    }
    return null;
}

const Nvml = struct {
    lib: *anyopaque,
    device: Device,
    shutdown: *const Lifecycle,
    clock: *const GetClock,
    reasons: ?*const GetReasons,

    fn open(cuda: *anyopaque, dev: c_int) error{Unavailable}!Nvml {
        const candidates = [_][*:0]const u8{
            "libnvidia-ml.so.1",
            "libnvidia-ml.so",
        };
        return openFromCandidates(&candidates, cuda, dev);
    }

    fn openFromCandidates(
        candidates: []const [*:0]const u8,
        cuda: *anyopaque,
        dev: c_int,
    ) error{Unavailable}!Nvml {
        const RTLD_LAZY = 1;
        for (candidates) |path| {
            const lib = dlopen(path, RTLD_LAZY) orelse continue;
            const init_fn = symbol(Lifecycle, lib, "nvmlInit_v2") orelse
                symbol(Lifecycle, lib, "nvmlInit") orelse {
                _ = dlclose(lib);
                continue;
            };
            const shutdown_fn = symbol(Lifecycle, lib, "nvmlShutdown") orelse {
                _ = dlclose(lib);
                continue;
            };
            const clock_fn = symbol(GetClock, lib, "nvmlDeviceGetClockInfo") orelse {
                _ = dlclose(lib);
                continue;
            };
            if (init_fn() != 0) {
                _ = dlclose(lib);
                continue;
            }
            const device = findDevice(lib, cuda, dev) orelse {
                _ = shutdown_fn();
                _ = dlclose(lib);
                continue;
            };
            return .{
                .lib = lib,
                .device = device,
                .shutdown = shutdown_fn,
                .clock = clock_fn,
                .reasons = symbol(GetReasons, lib, "nvmlDeviceGetCurrentClocksEventReasons") orelse
                    symbol(GetReasons, lib, "nvmlDeviceGetCurrentClocksThrottleReasons"),
            };
        }
        return error.Unavailable;
    }

    fn close(self: Nvml) void {
        _ = self.shutdown();
        _ = dlclose(self.lib);
    }

    fn readMhz(self: Nvml) u32 {
        const NVML_CLOCK_SM = 1;
        var mhz: c_uint = 0;
        return if (self.clock(self.device, NVML_CLOCK_SM, &mhz) == 0) mhz else 0;
    }
};

pub const Recorder = struct {
    nvml: ?Nvml = null,
    baseline_mhz: ?u32 = null,
    samples: std.ArrayList(Sample) = .empty,
    case_start: usize = 0,

    pub fn init(gpa: std.mem.Allocator, cuda: *anyopaque, dev: c_int, capacity: usize) !Recorder {
        const nvml = Nvml.open(cuda, dev) catch return .{};
        errdefer nvml.close();
        const baseline = nvml.readMhz();
        return .{
            .nvml = nvml,
            .baseline_mhz = if (baseline != 0) baseline else null,
            .samples = try .initCapacity(gpa, capacity),
        };
    }

    pub fn deinit(self: *Recorder, gpa: std.mem.Allocator) void {
        self.samples.deinit(gpa);
        if (self.nvml) |nvml| nvml.close();
    }

    pub fn record(self: *Recorder) void {
        const nvml = self.nvml orelse return;
        const mhz = nvml.readMhz();
        var sample: Sample = .{ .mhz = mhz };
        if (mhz != 0) {
            if (nvml.reasons) |read| {
                var mask: u64 = 0;
                if (read(nvml.device, &mask) == 0) sample.throttle_reasons = mask;
            }
        }
        self.samples.appendAssumeCapacity(sample);
    }

    pub fn finishCase(self: *Recorder) ?Summary {
        const trials = self.samples.items[self.case_start..];
        self.case_start = self.samples.items.len;
        return summarize(trials);
    }

    pub fn runSummary(self: *Recorder) ?Summary {
        var result = summarize(self.samples.items) orelse return null;
        // Startup may be idle. Keep it separate from the timed sample distribution.
        result.baseline_mhz = self.baseline_mhz;
        return result;
    }
};

test "unavailable telemetry, missing library, and zero MHz readings do not imply stable clocks" {
    const missing = [_][*:0]const u8{"libnvidia-ml-nonexistent.so.999"};
    var dummy_cuda: u8 = 0;
    try std.testing.expectError(error.Unavailable, Nvml.openFromCandidates(&missing, @ptrCast(&dummy_cuda), 0));

    var disabled: Recorder = .{};
    defer disabled.deinit(std.testing.allocator);
    disabled.record();
    try std.testing.expectEqual(null, disabled.finishCase());
    try std.testing.expectEqual(null, disabled.runSummary());

    var samples = [_]Sample{
        .{ .mhz = 0, .throttle_reasons = ThrottleReasons.hw_thermal_slowdown },
        .{ .mhz = 0 },
        .{ .mhz = 2510 },
    };
    try std.testing.expectEqual(null, summarize(samples[0..2]));
    const one = summarize(&samples).?;
    try std.testing.expectEqual(1, one.sample_count);
    try std.testing.expectEqual(2510, one.min_mhz);
    try std.testing.expectEqual(2510, one.max_mhz);
    try std.testing.expectEqual(2510.0, one.median_mhz);
    try std.testing.expectEqual(0.0, one.drift_pct);
    try std.testing.expect(!one.drifted);
    try std.testing.expect(!one.throttled());
    try std.testing.expectEqual(null, one.throttle_reasons);
}

test "SM drift threshold catches boost-bin shifts and thermal droop while ignoring 1-bin wobble" {
    const Example = struct { mhz: [3]u32, median: f64, pct: f64, flagged: bool };
    for ([_]Example{
        .{ .mhz = .{ 2400, 2400, 2400 }, .median = 2400.0, .pct = 0.0, .flagged = false },
        .{ .mhz = .{ 2505, 2520, 2505 }, .median = 2505.0, .pct = 0.595238095, .flagged = false },
        .{ .mhz = .{ 1961, 2000, 0 }, .median = 1980.5, .pct = 1.95, .flagged = false },
        .{ .mhz = .{ 1960, 2000, 1980 }, .median = 1980.0, .pct = 2.0, .flagged = true },
        .{ .mhz = .{ 2600, 2800, 2600 }, .median = 2600.0, .pct = 7.142857143, .flagged = true },
        .{ .mhz = .{ 2500, 2450, 2000 }, .median = 2450.0, .pct = 20.0, .flagged = true },
    }) |example| {
        var samples: [3]Sample = undefined;
        for (&samples, example.mhz) |*s, mhz| s.* = .{ .mhz = mhz };
        const result = summarize(&samples).?;
        try std.testing.expectEqual(example.median, result.median_mhz);
        try std.testing.expectApproxEqAbs(example.pct, result.drift_pct, 1e-6);
        try std.testing.expectEqual(example.flagged, result.drifted);
    }
}

test "active throttle filtering ignores post-sync idle and formats power/thermal reasons" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqual(@as(u64, 0), activeThrottleReasons(ThrottleReasons.gpu_idle | ThrottleReasons.app_clocks | ThrottleReasons.display_clock_setting));
    try std.testing.expectEqualStrings("", formatThrottleReasons(&buf, ThrottleReasons.gpu_idle | ThrottleReasons.app_clocks));

    const combined = ThrottleReasons.gpu_idle | ThrottleReasons.sw_power_cap | ThrottleReasons.hw_thermal_slowdown;
    try std.testing.expectEqual(ThrottleReasons.sw_power_cap | ThrottleReasons.hw_thermal_slowdown, activeThrottleReasons(combined));
    try std.testing.expectEqualStrings("sw_pwr,hw_therm", formatThrottleReasons(&buf, combined));
}

test "two individually stable cases drift across a sweep and failed clock reads skip throttle queries" {
    const State = struct {
        mhz: u32,
        fail_clock: bool = false,
        reasons: ?u64 = null,
        reasons_calls: usize = 0,
    };
    const Sensor = struct {
        fn clock(device: Device, domain: c_uint, mhz: *c_uint) callconv(.c) c_int {
            if (domain != 1) return 2; // NVML_CLOCK_SM
            const st: *const State = @ptrCast(@alignCast(device));
            if (st.fail_clock) return 3;
            mhz.* = st.mhz;
            return 0;
        }

        fn reasons(device: Device, mask: *u64) callconv(.c) c_int {
            const st: *State = @ptrCast(@alignCast(device));
            st.reasons_calls += 1;
            mask.* = st.reasons orelse return 3;
            return 0;
        }
    };
    var state: State = .{ .mhz = 2800, .reasons = ThrottleReasons.gpu_idle };
    var storage: [5]Sample = undefined;
    var recorder: Recorder = .{
        .baseline_mhz = 300,
        .samples = .initBuffer(&storage),
        .nvml = .{
            .device = @ptrCast(&state),
            .clock = Sensor.clock,
            .reasons = Sensor.reasons,
            .lib = undefined,
            .shutdown = undefined,
        },
    };
    recorder.record();
    state.reasons = null;
    recorder.record();
    const fast = recorder.finishCase().?;
    try std.testing.expect(!fast.drifted);
    try std.testing.expect(!fast.throttled());
    try std.testing.expectEqual(ThrottleReasons.gpu_idle, fast.throttle_reasons.?);

    // Failed clock query must not invoke throttle query or contaminate throttle bits.
    const calls_before = state.reasons_calls;
    state = .{ .mhz = 2600, .fail_clock = true, .reasons = ThrottleReasons.hw_power_brake_slowdown, .reasons_calls = calls_before };
    recorder.record();
    try std.testing.expectEqual(calls_before, state.reasons_calls);

    state.fail_clock = false;
    state.reasons = ThrottleReasons.sw_power_cap;
    recorder.record();
    state.reasons = ThrottleReasons.sw_thermal_slowdown;
    recorder.record();
    const slow = recorder.finishCase().?;
    try std.testing.expect(!slow.drifted);
    try std.testing.expect(slow.throttled());
    try std.testing.expectEqual(ThrottleReasons.sw_power_cap | ThrottleReasons.sw_thermal_slowdown, slow.activeThrottle());

    const run = recorder.runSummary().?;
    try std.testing.expect(run.drifted);
    try std.testing.expect(run.throttled());
    try std.testing.expectEqual(4, run.sample_count);
    try std.testing.expectEqual(300, run.baseline_mhz.?);
    try std.testing.expectEqual(2600, run.min_mhz);
    try std.testing.expectEqual(2800, run.max_mhz);
    try std.testing.expectEqual(2700.0, run.median_mhz);
    try std.testing.expectEqual(ThrottleReasons.sw_power_cap | ThrottleReasons.sw_thermal_slowdown, run.activeThrottle());
}
