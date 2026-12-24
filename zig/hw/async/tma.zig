const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const fragments = hw_base.fragments;
const smem = hw_base.smem;
const thread = hw_base.thread;

const Chunk = fragments.Chunk;
const Sm80FwdTiling = configs.Sm80FwdTiling;

pub const TensorMap = extern struct {
    bytes: [128]u8 align(64),
};

pub fn Layout(comptime row_chunks: comptime_int) type {
    return SwizzledLayout(row_chunks, configs.swizzleBytes(row_chunks));
}

pub fn SwizzledLayout(
    comptime row_chunks: comptime_int,
    comptime swizzle_bytes: comptime_int,
) type {
    const box_chunk_count = configs.boxChunks(row_chunks, swizzle_bytes);
    return struct {
        pub const swizzle_columns = if (swizzle_bytes == 0) 1 else box_chunk_count;

        pub fn Tile(comptime rows: comptime_int) type {
            return [rows * row_chunks]Chunk;
        }

        pub fn Addresses(comptime rows: comptime_int) type {
            return smem.TileAddresses(@This(), rows);
        }

        fn rowCount(comptime Pointer: type) comptime_int {
            return @typeInfo(@typeInfo(Pointer).pointer.child).array.len / row_chunks;
        }

        pub fn chunkIndex(comptime rows: comptime_int, row: u32, column: u32) u32 {
            if (swizzle_bytes == 0) return row * row_chunks + column;
            const box = column / box_chunk_count * rows * box_chunk_count;
            const swizzled = smem.swizzledColumn(swizzle_bytes, column, row) % box_chunk_count;
            return box + row * box_chunk_count + swizzled;
        }

        pub fn chunk(tile: anytype, row: u32, column: u32, _: u32) *addrspace(.shared) Chunk {
            return &tile[chunkIndex(rowCount(@TypeOf(tile)), row, column)];
        }

        pub fn clearRows(
            tile: anytype,
            first_cleared: u32,
            comptime participants: u32,
            participant: u32,
        ) void {
            const chunks = rowCount(@TypeOf(tile)) * row_chunks;
            var index = first_cleared * row_chunks + participant;
            while (index < chunks) : (index += participants) {
                chunk(tile, index / row_chunks, index % row_chunks, 0).* = @splat(0);
            }
        }

        pub fn copyTile(
            destination: anytype,
            map: *const TensorMap,
            barrier: *addrspace(.shared) nvptx.Mbarrier,
            head: u32,
            row: u32,
            batch: u32,
        ) void {
            const rows = rowCount(@TypeOf(destination));
            const box_columns = box_chunk_count * Sm80FwdTiling.chunk_elements;
            copyBoxes(.{ .columns = box_columns, .rows = rows, .count = row_chunks /
                box_chunk_count }, destination, map, barrier, .{ 0, head, row, batch });
        }
    };
}

pub fn stageReduceRow(
    comptime chunks: u32,
    staging: anytype,
    row: anytype,
    values: anytype,
    comptime first_column: u32,
) void {
    inline for (0..chunks) |quad| {
        const column = first_column + quad * 4;
        const staged_row: u32 = if (@typeInfo(@TypeOf(row)) == .@"fn") row() else row;
        staging[staged_row * chunks + (quad ^ (staged_row % 8))] = @bitCast(@Vector(4, f32){
            values.*[column],
            values.*[column + 1],
            values.*[column + 2],
            values.*[column + 3],
        });
    }
}

pub fn clearBoxRows(
    comptime box_columns: u32,
    comptime rows: u32,
    comptime box_count: u32,
    tile: anytype,
    first_cleared: u32,
) void {
    const box_chunks = box_columns / Sm80FwdTiling.chunk_elements;
    var chunk = first_cleared * box_chunks + thread.lane();
    while (chunk < rows * box_chunks) : (chunk += 32) {
        inline for (0..box_count) |box| tile[box * rows * box_chunks + chunk] = @splat(0);
    }
}

pub const Boxes = struct {
    columns: u32,
    rows: u32,
    box_rows: ?u32 = null,
    count: u32,
};

pub fn copyBoxes(
    comptime boxes: Boxes,
    tile: anytype,
    map: *const TensorMap,
    barrier: anytype,
    coordinates: [4]u32,
) void {
    const box_columns = boxes.columns;
    const rows = boxes.rows;
    const box_rows = boxes.box_rows orelse rows;
    const box_count = boxes.count;
    const first_column, const head, const row, const batch = coordinates;
    inline for (0..box_count) |box_index| {
        inline for (0..rows / box_rows) |part_index| {
            const box: u32 = box_index;
            const part: u32 = part_index;
            const destination = &tile[
                (box * rows + part * box_rows) *
                    (box_columns / Sm80FwdTiling.chunk_elements)
            ];
            const column = first_column + box * box_columns;
            if (@TypeOf(barrier) == u32) {
                copyBoxCtaGroup(
                    map,
                    destination,
                    barrier,
                    column,
                    head,
                    row + part * box_rows,
                    batch,
                );
            } else {
                copyBox(map, destination, barrier, column, head, row + part * box_rows, batch);
            }
        }
    }
}

pub fn copyBox(
    map: *const TensorMap,
    destination: *addrspace(.shared) Chunk,
    barrier: *addrspace(.shared) nvptx.Mbarrier,
    column: u32,
    head: u32,
    row: u32,
    batch: u32,
) void {
    asm volatile ("cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes " ++
            "[%[destination]], [%[map], {%[column], %[head], %[row], %[batch]}], [%[barrier]];"
        :
        : [destination] "r" (destination),
          [map] "l" (map),
          [column] "r" (column),
          [head] "r" (head),
          [row] "r" (row),
          [barrier] "r" (barrier),
          [batch] "r" (batch),
        : .{ .memory = true });
}

pub fn prefetchMaps(maps: anytype) void {
    const Maps = @TypeOf(maps);
    inline for (@typeInfo(Maps).@"struct".field_names) |name| {
        if (@FieldType(Maps, name) == *const TensorMap) {
            nvptx.cache.prefetchTensormap(@field(maps, name));
        }
    }
}

pub fn reduceBox(
    map: *const TensorMap,
    source: *addrspace(.shared) Chunk,
    column: u32,
    head: u32,
    row: u32,
    batch: u32,
) void {
    asm volatile ("cp.reduce.async.bulk.tensor.4d.global.shared::cta.add.tile.bulk_group " ++
            "[%[map], {%[column], %[head], %[row], %[batch]}], [%[source]];"
        :
        : [source] "r" (source),
          [map] "l" (map),
          [column] "r" (column),
          [head] "r" (head),
          [row] "r" (row),
          [batch] "r" (batch),
        : .{ .memory = true });
}

pub fn reduceInterleavedBox(
    map: *const TensorMap,
    source: *addrspace(.shared) Chunk,
    column: u32,
    row: u32,
    head: u32,
) void {
    asm volatile ("cp.reduce.async.bulk.tensor.5d.global.shared::cta.add.tile.bulk_group " ++
            "[%[map], {%[column], %[zero], %[row], %[zero], %[head]}], [%[source]];"
        :
        : [source] "r" (source),
          [map] "l" (map),
          [column] "r" (column),
          [zero] "r" (@as(u32, 0)),
          [row] "r" (row),
          [head] "r" (head),
        : .{ .memory = true });
}

pub fn InterleavedReduceStaging(comptime rows: u32, comptime box_columns: u32) type {
    return struct {
        const box_bytes = rows * box_columns * 4;

        pub fn chunks(base: u32, row: u32, lane: u32) [4]u32 {
            const row_address = base + row * box_columns * 4 + (lane % 2) * 8;
            const swizzle_offset = (((lane % 4) / 2) ^ (row % 8)) * 16;
            var addresses: [4]u32 = undefined;
            inline for (0..4) |chunk| addresses[chunk] =
                row_address + (@as(u32, chunk * 32) ^ swizzle_offset);
            return addresses;
        }

        pub fn store(
            comptime columns: u32,
            addresses: [4]u32,
            offset: u32,
            accumulator: anytype,
        ) void {
            inline for (0..columns / 8) |tile| {
                const box_offset = tile * 8 / box_columns * box_bytes;
                inline for (0..2) |half| {
                    const destination: *addrspace(.shared) @Vector(2, f32) = @ptrFromInt(
                        addresses[tile % 4] + offset + box_offset + half * 8 * box_columns * 4,
                    );
                    destination.* = .{
                        accumulator[tile * 4 + half * 2], accumulator[tile * 4 + half * 2 + 1],
                    };
                }
            }
        }

        pub fn reduce(
            map: *const TensorMap,
            staging: anytype,
            comptime first_box: u32,
            comptime count: u32,
            comptime column_box: u32,
            row: u32,
            head: u32,
        ) void {
            inline for (first_box..first_box + count) |box| {
                reduceInterleavedBox(
                    map,
                    &staging[box][0],
                    (column_box + box) * box_columns,
                    row,
                    head,
                );
            }
            commitBulkGroup();
        }
    };
}

pub fn storeBox(
    map: *const TensorMap,
    source: *addrspace(.shared) Chunk,
    column: u32,
    head: u32,
    row: u32,
    batch: u32,
) void {
    asm volatile ("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group " ++
            "[%[map], {%[column], %[head], %[row], %[batch]}], [%[source]];"
        :
        : [source] "r" (source),
          [map] "l" (map),
          [column] "r" (column),
          [head] "r" (head),
          [row] "r" (row),
          [batch] "r" (batch),
        : .{ .memory = true });
}

pub fn copyPeer(destination: u32, source: anytype, comptime bytes: u32, barrier: u32) void {
    asm volatile (std.fmt.comptimePrint(
            "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes " ++
                "[%[destination]], [%[source]], {d}, [%[barrier]];",
            .{bytes},
        )
        :
        : [destination] "r" (destination),
          [source] "r" (source),
          [barrier] "r" (barrier),
        : .{ .memory = true });
}

pub fn waitBulkReadsPending(comptime pending: u32) void {
    nvptx.cp_async_bulk.waitGroup(pending, true);
}

pub const commitBulkGroup = nvptx.cp_async_bulk.commitGroup;

pub fn waitBulkReads() void {
    nvptx.cp_async_bulk.waitGroup(0, true);
}

pub fn copyBoxCtaGroup(
    map: *const TensorMap,
    destination: *addrspace(.shared) Chunk,
    barrier: u32,
    column: u32,
    head: u32,
    row: u32,
    batch: u32,
) void {
    asm volatile ("cp.async.bulk.tensor.4d.cta_group::2.shared::cluster.global" ++
            ".mbarrier::complete_tx::bytes " ++
            "[%[destination]], [%[map], {%[column], %[head], %[row], %[batch]}], [%[barrier]];"
        :
        : [destination] "r" (destination),
          [map] "l" (map),
          [column] "r" (column),
          [head] "r" (head),
          [row] "r" (row),
          [barrier] "r" (barrier),
          [batch] "r" (batch),
        : .{ .memory = true });
}
