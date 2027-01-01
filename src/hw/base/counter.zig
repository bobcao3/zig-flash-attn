//! Global counters and flags shared by thread blocks. Callers retain the
//! barriers that order each block's writes to partial sums (PTX ISA §8.9).
const std = @import("std");
const nvptx = std.nvptx;

/// One thread per block increments a zero-initialized counter. Only the final
/// block resets it. The next launch must wait for all reads of the partials.
pub inline fn finishArrival(counter: *allowzero addrspace(.global) u32, first: u32, last: u32, result: anytype) void {
    const arrived = nvptx.atom(.gpu, .acq_rel, .add, counter, 1);
    if (comptime @TypeOf(result.*) == bool) {
        result.* = arrived == last - first;
        if (result.*) counter.* = 0;
    } else {
        const is_last = arrived == last - first;
        result.* = @intFromBool(is_last);
        if (is_last) counter.* = 0;
    }
}

/// SM90 reduces a group of partial sums without resetting the counter.
pub inline fn lastGroup(counter: *addrspace(.global) u32, splits: u32) bool {
    return nvptx.atom(.gpu, .acq_rel, .add, counter, 1) == splits - 1;
}

/// Split KV uses explicit GPU fences before the increment and before reading
/// partial results. Broadcast the old count through the block's shared memory.
pub inline fn recordSplit(counter: *addrspace(.global) u32, arrived: *addrspace(.shared) u32) void {
    arrived.* = nvptx.atom(.gpu, .monotonic, .add, counter, 1);
}

/// Zero means unclaimed, one means a writer is active, two means its data is
/// visible to readers that acquire the flag (PTX ISA §8.9, §9.7.15.5).
pub const Flag = enum(u32) {
    unclaimed,
    writing,
    ready,

    pub inline fn claim(flag: *addrspace(.global) u32) Flag {
        return @fromBackingInt(nvptx.atomCas(.gpu, .monotonic, flag, @backingInt(Flag.unclaimed), @backingInt(Flag.writing)));
    }

    pub inline fn publish(flag: *addrspace(.global) u32) void {
        const old = nvptx.atom(.gpu, .release, .exch, flag, @backingInt(Flag.ready));
        if (comptime std.debug.runtime_safety) std.debug.assert(old == @backingInt(Flag.writing));
    }

    pub inline fn wait(flag: *addrspace(.global) u32) void {
        while (nvptx.atom(.gpu, .acquire, .@"or", flag, 0) != @backingInt(Flag.ready)) {}
    }
};

/// Each block already owns its first tile, so ticket zero starts after the grid.
pub inline fn nextTile(counter: *addrspace(.global) u32) u32 {
    return nvptx.nctaid(0) + nvptx.atom(.gpu, .monotonic, .add, counter, 1);
}

pub const TileCountSemaphore = bitpack struct(u64) {
    fetched_tiles: u32,
    finished_ctas: u32,

    fn add(semaphore: *addrspace(.global) u64, increment: TileCountSemaphore) TileCountSemaphore {
        const previous = nvptx.atom(.gpu, .monotonic, .add, semaphore, @backingInt(increment));
        return @fromBackingInt(previous);
    }

    pub inline fn fetch(semaphore: *addrspace(.global) u64) u32 {
        const previous = add(semaphore, .{ .fetched_tiles = 1, .finished_ctas = 0 });
        return previous.fetched_tiles;
    }

    pub inline fn finish(comptime BlockTable: type, params: anytype) void {
        const m128 = &BlockTable.at(params.block_table_m128).tile_count_semaphore;
        const m64 = &BlockTable.at(params.block_table_m64).tile_count_semaphore;
        nvptx.fence(.seq_cst, .gpu);
        const finished = add(m128, .{ .fetched_tiles = 0, .finished_ctas = 1 }).finished_ctas;
        if (finished + 1 < nvptx.nctaid(0)) return;
        nvptx.fence(.seq_cst, .gpu);
        m128.* = 0;
        m64.* = 0;
        BlockTable.at(params.block_table_m192).tile_count_semaphore = 0;
        BlockTable.at(params.block_table_m256).tile_count_semaphore = 0;
    }
};

pub fn clearSplitCounters(
    split_counters: [*]allowzero addrspace(.global) u32,
    split_counter_count: u32,
    lane_id: u32,
    stride: u32,
) void {
    if (split_counter_count == 0) return;
    const addr = @intFromPtr(split_counters);
    if ((addr & 15) == 0) {
        const vec_count = split_counter_count / 4;
        const vecs: [*]addrspace(.global) @Vector(4, u32) = @ptrFromInt(addr);
        const zero: @Vector(4, u32) = @splat(0);
        var i = lane_id;
        while (i < vec_count) : (i += stride) {
            nvptx.cache.store(.{ .operator = .write_back }, &vecs[i], zero);
        }
        const tail = vec_count * 4 + lane_id;
        if (tail < split_counter_count) split_counters[tail] = 0;
    } else {
        var counter = lane_id;
        while (counter < split_counter_count) : (counter += stride) {
            split_counters[counter] = 0;
        }
    }
}

pub fn clearGridChunks(zeros: anytype, chunks: u32, comptime auxiliary_threads: u32) void {
    if (chunks == 0) return;
    const total_chunks: u64 = chunks;
    const n0: u64 = nvptx.nctaid(0);
    const n1: u64 = nvptx.nctaid(1);
    const n2: u64 = nvptx.nctaid(2);
    const blocks: u64 = n0 * n1 * n2;
    const block: u64 = @as(u64, @workGroupId(0)) +
        n0 * (@as(u64, @workGroupId(1)) + n1 * @as(u64, @workGroupId(2)));
    const stride: u64 = blocks * auxiliary_threads;
    var index: u64 = block * auxiliary_threads + @workItemId(0);
    while (index < total_chunks) {
        zeros[index] = @splat(0);
        if (total_chunks - index <= stride) break;
        index += stride;
    }
}

pub const ProfileCounters = extern struct {
    next_chunk: u32,
    capacity: u32,
    dropped: u32,
    format: u32,

    pub inline fn reserve(self: *addrspace(.global) ProfileCounters, lane: u32, next: *u32, comptime count: u32) void {
        if (lane == 0) next.* = nvptx.atom(.gpu, .monotonic, .add, &self.next_chunk, count);
    }

    pub inline fn recordDropped(self: *addrspace(.global) ProfileCounters, chunk: u32, limit: u32, count: u32) void {
        if (chunk == limit) _ = nvptx.atom(.gpu, .monotonic, .add, &self.dropped, count);
    }
};

pub inline fn countClass(shared: anytype, index: u32) void {
    if (index < shared.class_ends.len) _ = nvptx.atom(.cta, .monotonic, .add, &shared.class_ends[index], 1);
}

pub inline fn countExpert(bins: anytype, index: u32, limit: u32) void {
    if (index < limit) nvptx.red(.cta, .monotonic, .add, &bins[index], 1);
}

/// Each warp contributes one byte of the packed count for an expert.
pub inline fn countWarp(bin: *addrspace(.shared) u32, totals: anytype, expert: u32, n: u6, shift: u5, comptime sum: bool) void {
    nvptx.red(.cta, .monotonic, .add, bin, @as(u32, n) << shift);
    if (comptime sum) nvptx.red(.cta, .monotonic, .add, &totals[expert], n);
}

/// PTX ISA §9.7.15.11. One lane adds the number of matching lanes per row.
pub inline fn countRow(count: *addrspace(.global) u32, peers: u32) void {
    nvptx.red(.gpu, .monotonic, .add, count, @popCount(peers));
}
