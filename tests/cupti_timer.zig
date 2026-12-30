//! Dynamic CUPTI Activity API timer (`libcupti.so` loaded via `dlopen`, zero
//! hard link dependency) plus pure-CPU record parsing and trial summarization.
//!
//! ABI note: byte offsets below are verified identical across
//! `CUpti_ActivityKernel7..13` (CUDA 11.4 through CUDA 13.5) and
//! `CUpti_ActivityMemset..5`:
//! - Kernel (`kind` 3 or 10): `start` @ 16 (`u64`), `end` @ 24 (`u64`),
//!   `streamId` @ 48 (`u32`), `name` @ 104 (`[*:0]const u8`), `graphId` @ 156 (`u32`).
//! - Memset (`kind` 2): `start` @ 16 (`u64`), `end` @ 24 (`u64`),
//!   `streamId` @ 40 (`u32`).

const std = @import("std");

extern "c" fn dlopen(filename: ?[*:0]const u8, flags: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;

const RTLD_LAZY: c_int = 1;

pub const TimingMode = enum {
    auto,
    cupti,
    graph,
    event,

    pub fn parse(raw: []const u8) !TimingMode {
        if (std.mem.eql(u8, raw, "auto")) return .auto;
        if (std.mem.eql(u8, raw, "cupti")) return .cupti;
        if (std.mem.eql(u8, raw, "graph")) return .graph;
        if (std.mem.eql(u8, raw, "event")) return .event;
        return error.InvalidTimingMode;
    }
};

pub const flush_kernel_name = "sol_l2_flush";

// CUPTI enum/status constants (stable across CUDA 11-13)
pub const CUPTI_SUCCESS: c_int = 0;
pub const CUPTI_ERROR_MAX_LIMIT_REACHED: c_int = 12;
pub const CUPTI_ACTIVITY_KIND_MEMSET: c_int = 2;
pub const CUPTI_ACTIVITY_KIND_KERNEL: c_int = 3;
pub const CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: c_int = 10;
pub const CUPTI_ACTIVITY_FLAG_FLUSH_FORCED: u32 = 1;

// Verified packed struct byte offsets (CUDA 11.4 - 13.5)
pub const kernel_min_bytes: usize = 160;
pub const kernel_off_kind: usize = 0;
pub const kernel_off_start: usize = 16;
pub const kernel_off_end: usize = 24;
pub const kernel_off_stream_id: usize = 48;
pub const kernel_off_name: usize = 104;
pub const kernel_off_graph_id: usize = 156;

pub const memset_min_bytes: usize = 48;
pub const memset_off_start: usize = 16;
pub const memset_off_end: usize = 24;
pub const memset_off_stream_id: usize = 40;

pub const ActivitySample = struct {
    start_ns: u64,
    end_ns: u64,
    stream_id: u32,
    graph_id: u32 = 0,
    is_kernel: bool,
    is_flush: bool,
};

pub const TrialSummary = struct {
    span_ns: u64 = 0,
    kernel_sum_ns: u64 = 0,
    kernel_count: u32 = 0,
    record_count: u32 = 0,
    dropped: usize = 0,
};

pub const RawActivityRecord = struct {
    start_ns: u64,
    end_ns: u64,
    stream_id: u32,
    graph_id: u32 = 0,
    name_addr: usize = 0,
    is_kernel: bool,
};

pub fn isSupportedCuptiVersion(version: u32) bool {
    // CUDA 11.4-12.9u1 report sequential versions 15..28 (allow up to 35 for 12.x);
    // CUDA 13.x encodes xxyyzz (130000..139999).
    return (version >= 15 and version <= 35) or (version >= 130000 and version < 140000);
}

/// Pure bounded binary decoder for CUPTI kernel/memset records.
/// Performs no pointer dereferences and is safe on untrusted byte slices.
pub fn parseActivityRecordRaw(raw: []const u8) ?RawActivityRecord {
    if (raw.len < 4) return null;
    const kind: u32 = std.mem.readInt(u32, raw[kernel_off_kind..][0..4], .little);
    if (kind == CUPTI_ACTIVITY_KIND_KERNEL or kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
        if (raw.len < kernel_min_bytes) return null;
        const start_ns = std.mem.readInt(u64, raw[kernel_off_start..][0..8], .little);
        const end_ns = std.mem.readInt(u64, raw[kernel_off_end..][0..8], .little);
        if (end_ns < start_ns or (start_ns == 0 and end_ns == 0)) return null;
        const stream_id = std.mem.readInt(u32, raw[kernel_off_stream_id..][0..4], .little);
        const graph_id = std.mem.readInt(u32, raw[kernel_off_graph_id..][0..4], .little);
        const name_addr = std.mem.readInt(usize, raw[kernel_off_name..][0..@sizeOf(usize)], .little);
        return .{
            .start_ns = start_ns,
            .end_ns = end_ns,
            .stream_id = stream_id,
            .graph_id = graph_id,
            .name_addr = name_addr,
            .is_kernel = true,
        };
    }
    if (kind == CUPTI_ACTIVITY_KIND_MEMSET) {
        if (raw.len < memset_min_bytes) return null;
        const start_ns = std.mem.readInt(u64, raw[memset_off_start..][0..8], .little);
        const end_ns = std.mem.readInt(u64, raw[memset_off_end..][0..8], .little);
        if (end_ns < start_ns or (start_ns == 0 and end_ns == 0)) return null;
        const stream_id = std.mem.readInt(u32, raw[memset_off_stream_id..][0..4], .little);
        return .{
            .start_ns = start_ns,
            .end_ns = end_ns,
            .stream_id = stream_id,
            .graph_id = 0,
            .name_addr = 0,
            .is_kernel = false,
        };
    }
    return null;
}

/// Decodes a vendor CUPTI callback record and resolves the trusted kernel name pointer.
pub fn parseActivityRecord(raw: []const u8) ?ActivitySample {
    const rec = parseActivityRecordRaw(raw) orelse return null;
    const is_flush = if (rec.is_kernel and rec.name_addr != 0) blk: {
        const name_ptr: [*:0]const u8 = @ptrFromInt(rec.name_addr);
        break :blk std.mem.eql(u8, std.mem.span(name_ptr), flush_kernel_name);
    } else false;
    return .{
        .start_ns = rec.start_ns,
        .end_ns = rec.end_ns,
        .stream_id = rec.stream_id,
        .graph_id = rec.graph_id,
        .is_kernel = rec.is_kernel,
        .is_flush = is_flush,
    };
}

/// Summarizes one trial's GPU activity records into end-to-end span (`max(end) - min(start)`)
/// and sum of individual op kernel durations, excluding `sol_l2_flush`.
pub fn summarizeTrialRecords(samples: []const ActivitySample, dropped: usize) TrialSummary {
    var min_start: u64 = std.math.maxInt(u64);
    var max_end: u64 = 0;
    var kernel_sum_ns: u64 = 0;
    var kernel_count: u32 = 0;
    var record_count: u32 = 0;

    for (samples) |s| {
        if (s.is_flush) continue;
        if (s.end_ns < s.start_ns) continue;
        min_start = @min(min_start, s.start_ns);
        max_end = @max(max_end, s.end_ns);
        record_count += 1;
        if (s.is_kernel) {
            kernel_sum_ns += (s.end_ns - s.start_ns);
            kernel_count += 1;
        }
    }

    if (record_count == 0) return .{ .dropped = dropped };
    return .{
        .span_ns = max_end - min_start,
        .kernel_sum_ns = kernel_sum_ns,
        .kernel_count = kernel_count,
        .record_count = record_count,
        .dropped = dropped,
    };
}

/// Picks a graph replay count for warm-L2 event timing so fixed event-fence overhead
/// is amortized over >= 200 us of real kernel work (clamped to [1, 64]).
pub fn chooseWarmReplayCount(single_probe_us: f64) u32 {
    if (!std.math.isFinite(single_probe_us) or single_probe_us <= 0.0) return 32;
    const raw = @ceil(200.0 / single_probe_us);
    const count: u32 = if (raw >= 64.0) 64 else if (raw <= 1.0) 1 else @intFromFloat(raw);
    std.debug.assert(count >= 1);
    std.debug.assert(count <= 64);
    return count;
}

// ============================================================================
// Dynamic CUPTI loader & process-global callback buffer collector
// ============================================================================

const FnCuptiGetVersion = *const fn (*u32) callconv(.c) c_int;
const FnCuptiActivityEnable = *const fn (c_int) callconv(.c) c_int;
const FnCuptiActivityDisable = *const fn (c_int) callconv(.c) c_int;
const FnCuptiActivityFlushAll = *const fn (u32) callconv(.c) c_int;
const FnCuptiActivityGetNextRecord = *const fn ([*]u8, usize, *?*anyopaque) callconv(.c) c_int;
const FnCuptiActivityGetNumDroppedRecords = *const fn (?*anyopaque, u32, *usize) callconv(.c) c_int;
const FnBufferRequested = *const fn (*?[*]align(8) u8, *usize, *usize) callconv(.c) void;
const FnBufferCompleted = *const fn (?*anyopaque, u32, ?[*]align(8) u8, usize, usize) callconv(.c) void;
const FnCuptiActivityRegisterCallbacks = *const fn (FnBufferRequested, FnBufferCompleted) callconv(.c) c_int;

const cupti_buf_bytes: usize = 256 * 1024;
const cupti_buf_align: std.mem.Alignment = .@"8";

var g_lock: std.atomic.Value(u32) = .init(0);
var g_get_next_record: ?FnCuptiActivityGetNextRecord = null;
var g_samples: std.ArrayList(ActivitySample) = .empty;
var g_collect_enabled: bool = false;
var g_collection_failed: bool = false;
var g_callbacks_registered: bool = false;

fn lockSpin() void {
    while (g_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}

fn unlockSpin() void {
    g_lock.store(0, .release);
}

fn bufferRequested(
    buffer: *?[*]align(8) u8,
    size: *usize,
    max_num_records: *usize,
) callconv(.c) void {
    const slice = std.heap.c_allocator.alignedAlloc(u8, cupti_buf_align, cupti_buf_bytes) catch {
        lockSpin();
        if (g_collect_enabled) g_collection_failed = true;
        unlockSpin();
        buffer.* = null;
        size.* = 0;
        max_num_records.* = 0;
        return;
    };
    buffer.* = slice.ptr;
    size.* = slice.len;
    max_num_records.* = 0;
}

fn bufferCompleted(
    _: ?*anyopaque,
    _: u32,
    buffer_opt: ?[*]align(8) u8,
    size: usize,
    valid_size: usize,
) callconv(.c) void {
    const buf = buffer_opt orelse return;
    defer std.heap.c_allocator.free(buf[0..size]);

    const get_next = g_get_next_record orelse return;
    lockSpin();
    defer unlockSpin();
    if (!g_collect_enabled) return;
    if (valid_size == 0) return;
    if (valid_size > size) {
        g_collection_failed = true;
        return;
    }

    const buf_start = @intFromPtr(buf);
    const buf_end = buf_start + valid_size;
    var rec_ptr: ?*anyopaque = null;
    while (true) {
        const rc = get_next(buf, valid_size, &rec_ptr);
        if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        if (rc != CUPTI_SUCCESS) {
            g_collection_failed = true;
            break;
        }
        const ptr = rec_ptr orelse {
            g_collection_failed = true;
            break;
        };
        const rec_addr = @intFromPtr(ptr);
        if (rec_addr < buf_start or rec_addr >= buf_end) {
            g_collection_failed = true;
            break;
        }
        const raw: [*]const u8 = @ptrCast(ptr);
        if (parseActivityRecord(raw[0 .. buf_end - rec_addr])) |sample| {
            g_samples.append(std.heap.c_allocator, sample) catch {
                g_collection_failed = true;
                break;
            };
        }
    }
}

fn loadSym(comptime T: type, lib: *anyopaque, name: [*:0]const u8) ?T {
    const ptr = dlsym(lib, name) orelse return null;
    return @ptrCast(@alignCast(ptr));
}

pub const CuptiTimer = struct {
    api_version: u32,
    activity_enable: FnCuptiActivityEnable,
    activity_disable: FnCuptiActivityDisable,
    activity_flush_all: FnCuptiActivityFlushAll,
    get_num_dropped: ?FnCuptiActivityGetNumDroppedRecords,
    memset_enabled: bool,

    pub fn tryInit() !?CuptiTimer {
        const candidates = [_][*:0]const u8{
            "libcupti.so",
            "libcupti.so.13",
            "libcupti.so.12",
            "/opt/cuda/targets/x86_64-linux/lib/libcupti.so",
            "/opt/cuda/lib64/libcupti.so",
            "/usr/local/cuda/lib64/libcupti.so",
            "/usr/local/cuda/targets/x86_64-linux/lib/libcupti.so",
        };
        for (candidates) |path| {
            const lib = dlopen(path, RTLD_LAZY) orelse continue;
            const get_version = loadSym(FnCuptiGetVersion, lib, "cuptiGetVersion") orelse continue;
            const register_cb = loadSym(FnCuptiActivityRegisterCallbacks, lib, "cuptiActivityRegisterCallbacks") orelse continue;
            const enable_fn = loadSym(FnCuptiActivityEnable, lib, "cuptiActivityEnable") orelse continue;
            const disable_fn = loadSym(FnCuptiActivityDisable, lib, "cuptiActivityDisable") orelse continue;
            const flush_fn = loadSym(FnCuptiActivityFlushAll, lib, "cuptiActivityFlushAll") orelse continue;
            const next_fn = loadSym(FnCuptiActivityGetNextRecord, lib, "cuptiActivityGetNextRecord") orelse continue;
            const dropped_fn = loadSym(FnCuptiActivityGetNumDroppedRecords, lib, "cuptiActivityGetNumDroppedRecords");

            var version: u32 = 0;
            if (get_version(&version) != CUPTI_SUCCESS or !isSupportedCuptiVersion(version)) {
                continue;
            }

            g_get_next_record = next_fn;
            if (!g_callbacks_registered) {
                if (register_cb(bufferRequested, bufferCompleted) != CUPTI_SUCCESS) continue;
                g_callbacks_registered = true;
            }

            if (enable_fn(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) != CUPTI_SUCCESS) continue;
            const memset_ok = enable_fn(CUPTI_ACTIVITY_KIND_MEMSET) == CUPTI_SUCCESS;

            lockSpin();
            g_samples.clearRetainingCapacity();
            g_collection_failed = false;
            g_collect_enabled = true;
            unlockSpin();

            return .{
                .api_version = version,
                .activity_enable = enable_fn,
                .activity_disable = disable_fn,
                .activity_flush_all = flush_fn,
                .get_num_dropped = dropped_fn,
                .memset_enabled = memset_ok,
            };
        }
        return null;
    }

    /// Discards any pending warmup records before starting a timed trial.
    pub fn drain(self: *const CuptiTimer) void {
        lockSpin();
        g_collect_enabled = false;
        g_collection_failed = false;
        g_samples.clearRetainingCapacity();
        unlockSpin();
        _ = self.activity_flush_all(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
        lockSpin();
        g_samples.clearRetainingCapacity();
        g_collection_failed = false;
        g_collect_enabled = true;
        unlockSpin();
    }

    /// Flushes all completed GPU activity records from the just-synchronized trial.
    pub fn flushTrial(self: *const CuptiTimer) !TrialSummary {
        if (self.activity_flush_all(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED) != CUPTI_SUCCESS) {
            return error.CuptiFlushFailed;
        }
        var dropped: usize = 0;
        if (self.get_num_dropped) |fn_dropped| {
            if (fn_dropped(null, 0, &dropped) != CUPTI_SUCCESS) {
                lockSpin();
                g_samples.clearRetainingCapacity();
                g_collection_failed = false;
                unlockSpin();
                return error.CuptiDroppedQueryFailed;
            }
        }
        lockSpin();
        defer {
            g_samples.clearRetainingCapacity();
            g_collection_failed = false;
            unlockSpin();
        }
        if (g_collection_failed) return error.CuptiCollectionFailed;
        return summarizeTrialRecords(g_samples.items, dropped);
    }

    pub fn deinit(self: *CuptiTimer) void {
        lockSpin();
        g_collect_enabled = false;
        unlockSpin();
        _ = self.activity_disable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
        if (self.memset_enabled) {
            _ = self.activity_disable(CUPTI_ACTIVITY_KIND_MEMSET);
        }
        _ = self.activity_flush_all(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
        lockSpin();
        g_samples.deinit(std.heap.c_allocator);
        g_samples = .empty;
        unlockSpin();
        // Never dlclose libcupti.so; CUPTI retains process-global worker/atexit state.
    }
};

// ============================================================================
// Pure-CPU unit tests
// ============================================================================

test "TimingMode parses all CLI values and rejects unknown" {
    try std.testing.expectEqual(TimingMode.auto, try TimingMode.parse("auto"));
    try std.testing.expectEqual(TimingMode.cupti, try TimingMode.parse("cupti"));
    try std.testing.expectEqual(TimingMode.graph, try TimingMode.parse("graph"));
    try std.testing.expectEqual(TimingMode.event, try TimingMode.parse("event"));
    try std.testing.expectError(error.InvalidTimingMode, TimingMode.parse("invalid"));
}

test "isSupportedCuptiVersion accepts CUDA 11.4-12.x and 13.x boundaries only" {
    try std.testing.expect(!isSupportedCuptiVersion(14));
    try std.testing.expect(isSupportedCuptiVersion(15));
    try std.testing.expect(isSupportedCuptiVersion(28));
    try std.testing.expect(isSupportedCuptiVersion(35));
    try std.testing.expect(!isSupportedCuptiVersion(36));
    try std.testing.expect(!isSupportedCuptiVersion(129999));
    try std.testing.expect(isSupportedCuptiVersion(130000));
    try std.testing.expect(isSupportedCuptiVersion(130501));
    try std.testing.expect(isSupportedCuptiVersion(139999));
    try std.testing.expect(!isSupportedCuptiVersion(140000));
}

test "parseActivityRecord decodes independent CUPTI Kernel7..13 and Memset..5 byte layouts and rejects malformed records" {
    // Independent literal byte offsets from CUpti_ActivityKernel7..13 (kind=0, start=16, end=24, stream=48, name=104, graph=156)
    // and CUpti_ActivityMemset..5 (kind=0, start=16, end=24, stream=40) rather than sharing decoder constants.
    var kbuf: [160]u8 align(8) = @splat(0);
    const flush_name: [*:0]const u8 = "sol_l2_flush";
    std.mem.writeInt(u32, kbuf[0..4], 10, .little); // CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL
    std.mem.writeInt(u64, kbuf[16..24], 1_000, .little);
    std.mem.writeInt(u64, kbuf[24..32], 263_000, .little);
    std.mem.writeInt(u32, kbuf[48..52], 13, .little);
    std.mem.writeInt(usize, kbuf[104..][0..@sizeOf(usize)], @intFromPtr(flush_name), .little);
    std.mem.writeInt(u32, kbuf[156..160], 7, .little);

    const k_flush = parseActivityRecord(&kbuf).?;
    try std.testing.expect(k_flush.is_kernel);
    try std.testing.expect(k_flush.is_flush);
    try std.testing.expectEqual(@as(u64, 1_000), k_flush.start_ns);
    try std.testing.expectEqual(@as(u64, 263_000), k_flush.end_ns);
    try std.testing.expectEqual(@as(u32, 13), k_flush.stream_id);
    try std.testing.expectEqual(@as(u32, 7), k_flush.graph_id);

    const op_name: [*:0]const u8 = "axpby_bf16";
    std.mem.writeInt(usize, kbuf[104..][0..@sizeOf(usize)], @intFromPtr(op_name), .little);
    const k_op = parseActivityRecord(&kbuf).?;
    try std.testing.expect(k_op.is_kernel);
    try std.testing.expect(!k_op.is_flush);

    // Null kernel name pointer stays safe and is not classified as flush.
    std.mem.writeInt(usize, kbuf[104..][0..@sizeOf(usize)], 0, .little);
    const k_null = parseActivityRecord(&kbuf).?;
    try std.testing.expect(k_null.is_kernel);
    try std.testing.expect(!k_null.is_flush);

    // Inverted timestamps (end < start), zero timestamps, and unknown kinds return null.
    std.mem.writeInt(u64, kbuf[16..24], 500, .little);
    std.mem.writeInt(u64, kbuf[24..32], 400, .little);
    try std.testing.expectEqual(@as(?ActivitySample, null), parseActivityRecord(&kbuf));
    std.mem.writeInt(u64, kbuf[16..24], 0, .little);
    std.mem.writeInt(u64, kbuf[24..32], 0, .little);
    try std.testing.expectEqual(@as(?ActivitySample, null), parseActivityRecord(&kbuf));
    std.mem.writeInt(u32, kbuf[0..4], 99, .little);
    std.mem.writeInt(u64, kbuf[16..24], 10, .little);
    std.mem.writeInt(u64, kbuf[24..32], 20, .little);
    try std.testing.expectEqual(@as(?ActivitySample, null), parseActivityRecord(&kbuf));

    var mbuf: [48]u8 align(8) = @splat(0);
    std.mem.writeInt(u32, mbuf[0..4], 2, .little); // CUPTI_ACTIVITY_KIND_MEMSET
    std.mem.writeInt(u64, mbuf[16..24], 500, .little);
    std.mem.writeInt(u64, mbuf[24..32], 900, .little);
    std.mem.writeInt(u32, mbuf[40..44], 13, .little);
    const m = parseActivityRecord(&mbuf).?;
    try std.testing.expect(!m.is_kernel);
    try std.testing.expect(!m.is_flush);
    try std.testing.expectEqual(@as(u32, 13), m.stream_id);
    try std.testing.expectEqual(@as(u64, 400), m.end_ns - m.start_ns);

    // Non-concurrent CUPTI_ACTIVITY_KIND_KERNEL (kind = 3) also parses cleanly.
    std.mem.writeInt(u32, kbuf[0..4], 3, .little);
    std.mem.writeInt(u64, kbuf[16..24], 100, .little);
    std.mem.writeInt(u64, kbuf[24..32], 350, .little);
    std.mem.writeInt(usize, kbuf[104..][0..@sizeOf(usize)], @intFromPtr(op_name), .little);
    const k3 = parseActivityRecord(&kbuf).?;
    try std.testing.expect(k3.is_kernel and !k3.is_flush);
    try std.testing.expectEqual(@as(u64, 250), k3.end_ns - k3.start_ns);

    // Truncated record buffers (< 4 bytes, < kernel_min_bytes, < memset_min_bytes) return null cleanly.
    try std.testing.expectEqual(@as(?ActivitySample, null), parseActivityRecord(kbuf[0..0]));
    try std.testing.expectEqual(@as(?ActivitySample, null), parseActivityRecord(kbuf[0..3]));
    try std.testing.expectEqual(@as(?ActivitySample, null), parseActivityRecord(kbuf[0 .. kernel_min_bytes - 1]));
    try std.testing.expectEqual(@as(?ActivitySample, null), parseActivityRecord(mbuf[0 .. memset_min_bytes - 1]));
}

test "summarizeTrialRecords excludes flush and separates span from kernel sum; flushTrial propagates operational failures" {
    const samples = [_]ActivitySample{
        .{ .start_ns = 0, .end_ns = 260_000, .stream_id = 13, .is_kernel = true, .is_flush = true },
        .{ .start_ns = 261_000, .end_ns = 262_000, .stream_id = 13, .is_kernel = false, .is_flush = false },
        .{ .start_ns = 263_000, .end_ns = 270_000, .stream_id = 13, .is_kernel = true, .is_flush = false },
        .{ .start_ns = 271_500, .end_ns = 276_000, .stream_id = 13, .is_kernel = true, .is_flush = false },
    };
    const sum = summarizeTrialRecords(&samples, 0);
    try std.testing.expectEqual(@as(u32, 3), sum.record_count);
    try std.testing.expectEqual(@as(u32, 2), sum.kernel_count);
    try std.testing.expectEqual(@as(u64, 15_000), sum.span_ns); // 276_000 - 261_000
    try std.testing.expectEqual(@as(u64, 11_500), sum.kernel_sum_ns); // 7_000 + 4_500
    try std.testing.expectEqual(@as(usize, 0), sum.dropped);

    const flush_only = samples[0..1];
    const empty = summarizeTrialRecords(flush_only, 2);
    try std.testing.expectEqual(@as(u32, 0), empty.record_count);
    try std.testing.expectEqual(@as(usize, 2), empty.dropped);

    // Operational failure injection on flushTrial: dropped-record query error and callback collection failure.
    const Stubs = struct {
        fn okEnable(_: c_int) callconv(.c) c_int {
            return CUPTI_SUCCESS;
        }
        fn okFlush(_: u32) callconv(.c) c_int {
            return CUPTI_SUCCESS;
        }
        fn okDropped(_: ?*anyopaque, _: u32, out: *usize) callconv(.c) c_int {
            out.* = 0;
            return CUPTI_SUCCESS;
        }
        fn failDropped(_: ?*anyopaque, _: u32, _: *usize) callconv(.c) c_int {
            return 1;
        }
    };
    var timer: CuptiTimer = .{
        .api_version = 28,
        .activity_enable = Stubs.okEnable,
        .activity_disable = Stubs.okEnable,
        .activity_flush_all = Stubs.okFlush,
        .get_num_dropped = Stubs.failDropped,
        .memset_enabled = true,
    };
    try std.testing.expectError(error.CuptiDroppedQueryFailed, timer.flushTrial());

    timer.get_num_dropped = Stubs.okDropped;
    lockSpin();
    g_collection_failed = true;
    unlockSpin();
    try std.testing.expectError(error.CuptiCollectionFailed, timer.flushTrial());
    // Subsequent clean trial succeeds after failure flag resets.
    const clean = try timer.flushTrial();
    try std.testing.expectEqual(@as(u32, 0), clean.record_count);
}

fn fuzzParseActivityRecordRaw(_: void, smith: *std.testing.Smith) !void {
    var buf: [256]u8 align(8) = undefined;
    const len = smith.slice(&buf);
    const slice = buf[0..len];

    // Independent oracle over raw little-endian bytes (no mutation/zeroing of pointer field).
    const got = parseActivityRecordRaw(slice);
    if (len < 4) {
        try std.testing.expectEqual(@as(?RawActivityRecord, null), got);
        return;
    }
    const kind = std.mem.readInt(u32, slice[0..4], .little);
    if (kind == 3 or kind == 10) {
        if (len < 160) {
            try std.testing.expectEqual(@as(?RawActivityRecord, null), got);
            return;
        }
        const s = std.mem.readInt(u64, slice[16..24], .little);
        const e = std.mem.readInt(u64, slice[24..32], .little);
        if (e < s or (s == 0 and e == 0)) {
            try std.testing.expectEqual(@as(?RawActivityRecord, null), got);
        } else {
            const rec = got.?;
            try std.testing.expect(rec.is_kernel);
            try std.testing.expectEqual(s, rec.start_ns);
            try std.testing.expectEqual(e, rec.end_ns);
            try std.testing.expectEqual(std.mem.readInt(u32, slice[48..52], .little), rec.stream_id);
            try std.testing.expectEqual(std.mem.readInt(u32, slice[156..160], .little), rec.graph_id);
            try std.testing.expectEqual(std.mem.readInt(usize, slice[104..][0..@sizeOf(usize)], .little), rec.name_addr);
        }
    } else if (kind == 2) {
        if (len < 48) {
            try std.testing.expectEqual(@as(?RawActivityRecord, null), got);
            return;
        }
        const s = std.mem.readInt(u64, slice[16..24], .little);
        const e = std.mem.readInt(u64, slice[24..32], .little);
        if (e < s or (s == 0 and e == 0)) {
            try std.testing.expectEqual(@as(?RawActivityRecord, null), got);
        } else {
            const rec = got.?;
            try std.testing.expect(!rec.is_kernel);
            try std.testing.expectEqual(s, rec.start_ns);
            try std.testing.expectEqual(e, rec.end_ns);
            try std.testing.expectEqual(std.mem.readInt(u32, slice[40..44], .little), rec.stream_id);
        }
    } else {
        try std.testing.expectEqual(@as(?RawActivityRecord, null), got);
    }
}

test "fuzz parseActivityRecordRaw bounded binary decoding against independent oracle" {
    try std.testing.fuzz({}, fuzzParseActivityRecordRaw, .{});
}
