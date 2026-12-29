const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");

const thread = hw_base.thread;

pub const enabled = configs.profiling;

pub const Zone = enum(u7) {
    tile,
    load_q,
    scores,
    softmax,
    output,
    store,
    qk_mma,
    pv_mma,
    setup,
    locate,
    get_next_work,
    combine,
    wait_k,
    wait_v,
    wait_scores,
    wait_probabilities,
    wait_row_scale,
    wait_output,
    rescale,
    wait_correction,
    wait_turn,
};

pub const chunk_records = 32;
pub const tick_bits = 24;
pub const header_offset = 64;
pub const layout_version = 1;

pub const Control = extern struct {
    next_chunk: u32,
    capacity: u32,
    dropped: u32,
    format: u32,
};

pub const Origin = bitpack struct(u32) {
    sm: u8,
    warp: u5,
    count: u6,
    shift: u4,
    spare: u9 = 0,
};

pub const Header = extern struct {
    clock: u64,
    globaltimer: u64,
    cta: u32,
    origin: Origin,
};

pub const Record = bitpack struct(u32) {
    ticks: u24,
    end: bool,
    zone: u7,
};

pub const Sink = enum { lanes, global };

pub const Options = struct {
    sink: Sink = .lanes,
    shift: u4 = 0,
};

pub fn recordsOffset(capacity: u32) u64 {
    const headers_end = header_offset + @sizeOf(Header) * (@as(u64, capacity) + 1);
    return std.mem.alignForward(u64, headers_end, chunk_records * @sizeOf(u32));
}

pub fn zoneNames(comptime ZoneEnum: type) []const u8 {
    comptime var text: []const u8 = "";
    inline for (@typeInfo(ZoneEnum).@"enum".field_names) |name| text = text ++ name ++ "\n";
    return text;
}

fn ZoneTable(comptime ZoneEnum: type) type {
    return struct {
        const names = zoneNames(ZoneEnum)[0..].*;
    };
}

/// Exports the names of `ZoneEnum` as `profile_zones`, one name per line, so that the host can label
/// the records of the kernels in this module.
pub fn exportZones(comptime ZoneEnum: type) void {
    if (enabled) @export(&ZoneTable(ZoneEnum).names, .{ .name = "profile_zones" });
}

/// Records the begin and end of the zones of one warp into the profiling buffer at `address`. All
/// 32 lanes of the warp call `begin`, `end` and `finish` together. When `address == 0` or the
/// `profiling` build option is false, recording is a no-op.
pub fn Recorder(comptime ZoneEnum: type, comptime options: Options) type {
    comptime {
        std.debug.assert(@typeInfo(ZoneEnum).@"enum".tag_type == u7);
        std.debug.assert(@as(u32, options.shift) + tick_bits <= 32);
    }
    if (!enabled) return struct {
        const Self = @This();

        pub fn init(address: u64) Self {
            _ = address;
            return .{};
        }

        pub inline fn begin(self: *Self, comptime zone: ZoneEnum) void {
            _ = self;
            _ = zone;
        }

        pub inline fn end(self: *Self, comptime zone: ZoneEnum) void {
            _ = self;
            _ = zone;
        }

        pub inline fn finish(self: *Self) void {
            _ = self;
        }
    };
    return struct {
        const Self = @This();
        const tick_mask = (1 << tick_bits) - 1;

        control: ?*addrspace(.global) Control,
        cursor: [*]addrspace(.global) u32,
        capacity: u32,
        chunk: u32,
        next: u32,
        count: u32,
        lane: u32,
        slot: u32,

        pub fn init(address: u64) Self {
            if (address == 0) {
                return .{
                    .control = null,
                    .cursor = undefined,
                    .capacity = 0,
                    .chunk = 0,
                    .next = 0,
                    .count = 0,
                    .lane = 0,
                    .slot = 0,
                };
            }
            const control: *addrspace(.global) Control = @ptrFromInt(address);
            const lane = thread.lane();
            var first: u32 = 0;
            if (lane == 0) first = nvptx.atom(.gpu, .monotonic, .add, &control.next_chunk, 2);
            first = nvptx.shflSync(.idx, u32, first, 0, comptime .fromWidth(.idx, 32), .all);
            var self: Self = .{
                .control = control,
                .cursor = undefined,
                .capacity = control.capacity,
                .chunk = undefined,
                .next = first + 1,
                .count = 0,
                .lane = lane,
                .slot = 0,
            };
            self.use(first);
            return self;
        }

        pub inline fn begin(self: *Self, comptime zone: ZoneEnum) void {
            self.mark(zone, false);
        }

        pub inline fn end(self: *Self, comptime zone: ZoneEnum) void {
            self.mark(zone, true);
        }

        pub inline fn finish(self: *Self) void {
            if (self.control == null) return;
            if (self.count != 0) self.close();
        }

        inline fn mark(self: *Self, comptime zone: ZoneEnum, comptime ends: bool) void {
            @setEvalBranchQuota(100_000);
            if (self.control == null) return;
            if (comptime std.debug.runtime_safety) std.debug.assert(nvptx.activemask() == 0xffff_ffff);
            const event: u32 = comptime @bitCast(Record{
                .ticks = 0,
                .end = ends,
                .zone = @backingInt(zone),
            });
            const ticks: u32 = @truncate(nvptx.clock64() >> options.shift);
            const word = event | (ticks & tick_mask);
            switch (options.sink) {
                .lanes => if (self.lane == self.count) {
                    self.slot = word;
                },
                .global => if (self.lane == 0) {
                    self.cursor[self.count] = word;
                },
            }
            self.count += 1;
            if (self.count == chunk_records) {
                self.close();
                self.claim();
            }
        }

        inline fn close(self: *Self) void {
            const control = self.control orelse return;
            if (options.sink == .lanes and self.lane < self.count) self.cursor[self.lane] = self.slot;
            if (self.lane != 0) return;
            const headers: [*]addrspace(.global) Header =
                @ptrFromInt(@intFromPtr(control) + header_offset);
            headers[self.chunk] = .{
                .clock = nvptx.clock64(),
                .globaltimer = nvptx.globaltimer(),
                .cta = @workGroupId(0) + nvptx.nctaid(0) *
                    (@workGroupId(1) + nvptx.nctaid(1) * @workGroupId(2)),
                .origin = .{
                    .sm = @truncate(nvptx.smid()),
                    .warp = @intCast(thread.warp()),
                    .count = @intCast(self.count),
                    .shift = options.shift,
                },
            };
            if (self.chunk == self.capacity) {
                _ = nvptx.atom(.gpu, .monotonic, .add, &control.dropped, self.count);
            }
        }

        inline fn claim(self: *Self) void {
            const control = self.control orelse return;
            const claimed = nvptx.shflSync(.idx, u32, self.next, 0, comptime .fromWidth(.idx, 32), .all);
            if (self.lane == 0) {
                self.next = nvptx.atom(.gpu, .monotonic, .add, &control.next_chunk, 1);
            }
            self.use(claimed);
            self.count = 0;
        }

        inline fn use(self: *Self, claimed: u32) void {
            const control = self.control orelse return;
            self.chunk = @min(claimed, self.capacity);
            const records = @intFromPtr(control) + recordsOffset(self.capacity);
            self.cursor = @ptrFromInt(records + @as(u64, self.chunk) * chunk_records * @sizeOf(u32));
        }
    };
}
