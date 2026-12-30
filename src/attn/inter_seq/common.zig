const std = @import("std");
const nvptx = std.nvptx;
const configurations = @import("configs");
const hw_base = @import("hw_base");
const BlockInfo = @import("../BlockInfo.zig");
const applyMask = @import("../mask.zig").applyMask;
const inter_sequence = @import("table.zig");
const profile = @import("../profile.zig");
const FastDivmodDivisor = @import("../fast_divmod.zig").FastDivmodDivisor;
const WorkTileInfo = @import("../scheduler/tile_scheduler.zig").WorkTileInfo;

const fragments = hw_base.fragments;
const thread = hw_base.thread;
const warp = hw_base.warp;
const Accumulator = fragments.Accumulator;
const BlockTable = inter_sequence.BlockTable;
const Zone = profile.Zone;
const persistent = configurations.inter_sequence_persistent;
const split_limits = configurations.inter_sequence_splits;
const cta_threads = persistent.cta_warps * nvptx.warp_size;

pub const Params = struct {
    q: u64 = 0,
    k: u64 = 0,
    v: u64 = 0,
    o: u64 = 0,
    lse: u64 = 0,
    q_row_stride: u64 = 0,
    q_head_stride: u64 = 0,
    k_row_stride: u64 = 0,
    k_head_stride: u64 = 0,
    v_row_stride: u64 = 0,
    v_head_stride: u64 = 0,
    o_row_stride: u64 = 0,
    o_head_stride: u64 = 0,
    lse_head_stride: u64 = 0,
    cu_seqlens_q: u64 = 0,
    cu_seqlens_k: u64 = 0,
    visibility_bits: u64 = 0,
    window_sizes: u64 = 0,
    window_size_left: i32 = 0,
    window_size_right: i32 = 0,
    softmax_scale_log2: f32 = 0,
    num_sequences: u32 = 0,
    num_head: u32 = 0,
    qhead_per_kvhead: u32 = 0,
    block_table_m64: u64 = 0,
    block_table_m128: u64 = 0,
    block_table_m192: u64 = 0,
    block_table_m256: u64 = 0,
    sequence_records: u64 = 0,
    section_heads: u32 = 0,
    table_capacity: u32 = 0,
    o_accum: u64 = 0,
    o_accum_splits: u32 = 0,
    num_sm: u32 = 0,
    profiling_buf: u64 = 0,
};

pub const Args = struct {};
pub const names = names: {
    const fields = std.meta.fieldNames(Params);
    std.debug.assert(std.mem.eql(u8, fields[fields.len - 1], "profiling_buf"));
    break :names fields[0 .. fields.len - 1];
};
pub const Trace = profile.Recorder(Zone, .{});

pub const TileCountSemaphore = bitpack struct(u64) {
    fetched_tiles: u32,
    finished_ctas: u32,

    fn add(semaphore: *addrspace(.global) u64, increment: TileCountSemaphore) TileCountSemaphore {
        const previous = nvptx.atom(.gpu, .monotonic, .add, semaphore, @backingInt(increment));
        return @fromBackingInt(previous);
    }

    pub fn finishCta(params: Params) void {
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

pub const NextWork = struct {
    leader: bool,
    tile_idx: *addrspace(.shared) u32,

    pub fn prefetch(
        next: NextWork,
        params: Params,
        comptime scheduler: *addrspace(.shared) const TileScheduler,
        comptime queue: TileScheduler.Queue,
    ) void {
        if (!next.leader) return;
        const table = if (queue == .cta) scheduler.cta_table else params.block_table_m64;
        const semaphore = &BlockTable.at(table).tile_count_semaphore;
        const increment: TileCountSemaphore = .{ .fetched_tiles = 1, .finished_ctas = 0 };
        const fetched = TileCountSemaphore.add(semaphore, increment).fetched_tiles;
        next.tile_idx.* = @min(fetched, scheduler.tileCount(queue));
    }
};

pub const Work = struct {
    tile: WorkTileInfo,
    summary: BlockTable.Summary,
    split_idx: u32 = 0,
    num_splits: u32 = 1,
    split_block: u32 = 0,

    pub fn splitNBlocks(work: Work, block_m: u32, n_block_size: u32) [2]u32 {
        const work_unit = BlockTable.work_unit;
        const units = work.summary.block_work / (block_m / work_unit);
        const n_blocks = (units * work_unit + n_block_size - 1) / n_block_size;
        const first = n_blocks * work.split_idx / work.num_splits;
        if (work.split_idx + 1 == work.num_splits) return .{ first, std.math.maxInt(u32) };
        return .{ first, n_blocks * (work.split_idx + 1) / work.num_splits - first };
    }
};

const BlockRange = struct {
    first: u32,
    end: u32,
    heads: u32,
    section_tiles: FastDivmodDivisor,
    section_heads: FastDivmodDivisor,

    fn init(first: u32, end: u32, heads: u32, section_heads: u32) BlockRange {
        return .{
            .first = first,
            .end = end,
            .heads = heads,
            .section_tiles = .init((end - first) * section_heads),
            .section_heads = .init(section_heads),
        };
    }

    fn tileCount(range: BlockRange) u32 {
        return (range.end - range.first) * range.heads;
    }

    fn locate(
        range: BlockRange,
        params: Params,
        table: u64,
        block_m: u32,
        packing: u32,
        tile_idx: u32,
    ) Work {
        const heads = range.section_heads.divisor;
        const section_tiles = (range.end - range.first) * heads;
        const section = range.section_tiles.divide(tile_idx);
        const local = range.first * heads + tile_idx - section * section_tiles;
        const block = range.section_heads.divide(local);
        const entry = BlockTable.entries(table)[block];
        const summary = BlockTable.summaries(table, params.table_capacity)[block];
        const blocks = (summary.rows * packing + block_m - 1) / block_m;
        const within = local - entry.first_block * heads;
        return .{
            .tile = .{
                .block = blocks - 1 - within / heads,
                .head = within % heads + section * heads,
                .batch = entry.sequence,
            },
            .summary = summary,
        };
    }
};

pub const TileScheduler = struct {
    cta_blocks: BlockRange,
    cta_table: u64,
    block_m: u32,
    first_split_tile: u32,
    num_split_blocks: u32,
    num_splits: u32,
    halved_tiles: u32,
    qhead_per_kvhead: FastDivmodDivisor,
    packing: FastDivmodDivisor,

    pub const Queue = enum { cta, warp_group };
    pub const cta_block_m = persistent.cta_warps * 16;
    pub const warp_group_block_m = configurations.warps_per_warp_group * 16;

    pub fn init(
        params: Params,
        comptime packs: bool,
        comptime block_m: u32,
        comptime has_warp_group_queue: bool,
    ) TileScheduler {
        return initForCtas(params, packs, block_m, has_warp_group_queue, nvptx.nctaid(0));
    }

    /// Plans the tiles for `ctas` CTAs that run at once.
    pub fn initForCtas(
        params: Params,
        comptime packs: bool,
        comptime block_m: u32,
        comptime has_warp_group_queue: bool,
        ctas: u32,
    ) TileScheduler {
        const cta_table = switch (block_m) {
            64 => params.block_table_m64,
            128 => params.block_table_m128,
            192 => params.block_table_m192,
            256 => params.block_table_m256,
            else => @compileError("no block table has this many rows"),
        };
        const cta_table_blocks = BlockTable.at(cta_table).blocks;
        const packing = if (packs) params.qhead_per_kvhead else 1;
        const heads = params.num_head / packing;
        const section_heads = @max(1, params.section_heads / packing);
        var scheduler: TileScheduler = .{
            .cta_blocks = .init(0, cta_table_blocks, heads, section_heads),
            .cta_table = cta_table,
            .block_m = block_m,
            .qhead_per_kvhead = .init(params.qhead_per_kvhead),
            .packing = .init(packing),
            .first_split_tile = 0,
            .num_split_blocks = 0,
            .num_splits = 1,
            .halved_tiles = 0,
        };
        scheduler.planSplits(params, ctas);
        if (has_warp_group_queue and scheduler.num_split_blocks == 0) {
            const range = scheduler.cta_blocks;
            const cta_tiles = range.tileCount();
            const last_wave = cta_tiles % ctas;
            if (last_wave > 0 and 2 * last_wave <= ctas) {
                const section_tiles = range.end * section_heads;
                const block = ((cta_tiles - last_wave) % section_tiles) / section_heads;
                const rows = BlockTable.summaries(cta_table, params.table_capacity)[block].rows;
                if (2 * rows * packing > block_m) scheduler.halved_tiles = last_wave;
            }
        }
        return scheduler;
    }

    fn planSplits(scheduler: *TileScheduler, params: Params, ctas: u32) void {
        const range = scheduler.cta_blocks;
        if (range.end == 0 or params.o_accum_splits == 0) return;
        const section_heads = range.section_heads.divisor;
        const section_tiles = range.end * section_heads;
        const last_section = range.tileCount() - section_tiles;
        const summaries = BlockTable.summaries(scheduler.cta_table, params.table_capacity);
        var low: u32 = 0;
        var high = range.end;
        while (low < high) {
            const stride = (high - low + nvptx.warp_size - 1) / nvptx.warp_size;
            const probe = low + thread.lane() * stride;
            const tested = probe < high;
            const short = tested and summaries[probe].block_work < split_limits.min_block_work;
            const found = nvptx.voteBallotSync(short, .all);
            if (found != 0) {
                const lane: u32 = @ctz(found);
                high = low + lane * stride;
                if (lane > 0) low += (lane - 1) * stride + 1;
            } else {
                const last: u32 = 31 - @clz(nvptx.voteBallotSync(tested, .all));
                low += last * stride + 1;
            }
        }
        const long_end = last_section + low * section_heads;
        const first = long_end / ctas * ctas;
        const num_split_blocks = long_end - first;
        if (num_split_blocks == 0) return;
        const remaining = scheduler.ctaWorkBefore(params, range.tileCount()) -
            scheduler.ctaWorkBefore(params, first);
        const summary = summaries[(first % section_tiles) / section_heads];
        if (2 * summary.rows * scheduler.packing.divisor < scheduler.block_m) return;
        if (remaining >= @as(u64, ctas) * summary.block_work) return;
        var num_splits: u32 = 1;
        var rounds: u32 = 1;
        var count: u32 = 2;
        const max_splits = @min(split_limits.max_splits, params.o_accum_splits / num_split_blocks);
        while (count <= max_splits) {
            const count_rounds = (num_split_blocks * count + ctas - 1) / ctas;
            if (count_rounds <= 2 and count_rounds * num_splits < rounds * count) {
                num_splits = count;
                rounds = count_rounds;
            }
            count += 1;
        }
        if (num_splits < 2) return;
        scheduler.first_split_tile = first;
        scheduler.num_split_blocks = num_split_blocks;
        scheduler.num_splits = num_splits;
    }

    fn ctaWorkBefore(scheduler: TileScheduler, params: Params, tile_idx: u32) u64 {
        const range = scheduler.cta_blocks;
        const table = scheduler.cta_table;
        const capacity = params.table_capacity;
        const heads = range.section_heads.divisor;
        const section_tiles = range.end * heads;
        const section = tile_idx / section_tiles;
        const local = tile_idx - section * section_tiles;
        const block = local / heads;
        const within = local - block * heads;
        const section_work = BlockTable.workBefore(table, capacity, range.end);
        const blocks_work = section * section_work + BlockTable.workBefore(table, capacity, block);
        var work = @as(u64, heads) * blocks_work;
        if (block < range.end) {
            work += within * BlockTable.summaries(table, capacity)[block].block_work;
        }
        return work;
    }

    pub fn tileCount(scheduler: TileScheduler, comptime queue: Queue) u32 {
        return switch (queue) {
            .cta => scheduler.cta_blocks.tileCount() - scheduler.halved_tiles +
                (scheduler.num_splits - 1) * scheduler.num_split_blocks,
            .warp_group => 2 * scheduler.halved_tiles,
        };
    }

    pub fn locate(
        scheduler: TileScheduler,
        params: Params,
        comptime queue: Queue,
        tile_idx: u32,
    ) ?Work {
        const packing = scheduler.packing.divisor;
        if (queue == .cta) {
            const first_split_tile = scheduler.first_split_tile;
            if (tile_idx < first_split_tile) return scheduler.ctaWork(params, tile_idx);
            const split_tile = tile_idx - first_split_tile;
            if (split_tile < scheduler.num_splits * scheduler.num_split_blocks) {
                const split_block = split_tile / scheduler.num_splits;
                var work = scheduler.ctaWork(params, first_split_tile + split_block);
                work.split_idx = split_tile - split_block * scheduler.num_splits;
                work.num_splits = scheduler.num_splits;
                work.split_block = split_block;
                return work;
            }
            const whole_tile = tile_idx - (scheduler.num_splits - 1) * scheduler.num_split_blocks;
            return scheduler.ctaWork(params, whole_tile);
        }
        const cta_tile = scheduler.cta_blocks.tileCount() - scheduler.halved_tiles + tile_idx / 2;
        var work = scheduler.ctaWork(params, cta_tile);
        work.tile.block = 2 * work.tile.block + tile_idx % 2;
        if (work.tile.block * warp_group_block_m >= work.summary.rows * packing) return null;
        return work;
    }

    fn ctaWork(scheduler: TileScheduler, params: Params, tile_idx: u32) Work {
        const packing = scheduler.packing.divisor;
        const table = scheduler.cta_table;
        return scheduler.cta_blocks.locate(params, table, scheduler.block_m, packing, tile_idx);
    }
};

pub fn NBlockCursor(comptime n_block_size: u32) type {
    return struct {
        sequence: u32,
        next_run: u32,
        search_from: u32,
        run_first_key: u32,
        block_info: BlockInfo,
        col_limit_bounds: BlockInfo.ColLimitBounds,
        n_block: u32,
        n_block_max: u32,
        n_block_budget: u32,

        const Cursor = @This();
        const SequenceRecord = inter_sequence.SequenceRecord;

        pub fn init(params: Params, work: Work, first_row: u32, row_count: u32) Cursor {
            var cursor: Cursor = .{
                .sequence = work.tile.batch,
                .next_run = 0,
                .search_from = 0,
                .run_first_key = 0,
                .block_info = .{
                    .first_row = first_row,
                    .row_count = row_count,
                    .seqlen_q = work.summary.rows,
                    .seqlen_k = 0,
                    .window_size_left = BlockInfo.window_size_unbounded,
                    .window_size_right = BlockInfo.window_size_unbounded,
                },
                .col_limit_bounds = undefined,
                .n_block = 0,
                .n_block_max = 0,
                .n_block_budget = std.math.maxInt(u32),
            };
            cursor.findRun(params);
            return cursor;
        }

        pub fn valid(cursor: *const Cursor) bool {
            return cursor.n_block < cursor.n_block_max;
        }

        pub fn advance(cursor: *Cursor, params: Params) void {
            cursor.n_block += 1;
            if (cursor.n_block == cursor.n_block_max) cursor.findRun(params);
        }

        pub fn skip(cursor: *Cursor, params: Params, count: u32) void {
            var left = count;
            while (left > 0 and cursor.valid()) {
                const step = @min(left, cursor.n_block_max - cursor.n_block);
                cursor.n_block += step - 1;
                cursor.advance(params);
                left -= step;
            }
        }

        pub fn limit(cursor: *Cursor, n_blocks: u32) void {
            const taken = @min(cursor.n_block_max - cursor.n_block, n_blocks);
            cursor.n_block_max = cursor.n_block + taken;
            cursor.n_block_budget = n_blocks - taken;
        }

        fn findRun(cursor: *Cursor, params: Params) void {
            if (cursor.n_block_budget == 0) {
                cursor.n_block_max = cursor.n_block;
                return;
            }
            const record = SequenceRecord.at(params.sequence_records, cursor.sequence);
            const last_run = SequenceRecord.max_key_runs - 1;
            const key_run_count = record.key_run_count;
            const record_window = record.window;
            var run = record.key_runs[@min(cursor.next_run, last_run)];
            while (cursor.next_run < key_run_count) {
                cursor.next_run += 1;
                const window: inter_sequence.Window = if (run.banded) record_window else .unbounded;
                if (cursor.setRun(run.first_key, run.first_key + run.keys, window)) return;
                run = record.key_runs[@min(cursor.next_run, last_run)];
            }
            if (cursor.next_run == key_run_count) {
                cursor.next_run += 1;
                cursor.search_from = record.resume_from;
            }
            if (cursor.search_from < params.num_sequences) {
                const cu_k: [*]addrspace(.global) const i32 = @ptrFromInt(params.cu_seqlens_k);
                const runs: inter_sequence.SequenceRuns = .init(
                    params.visibility_bits,
                    params.window_sizes,
                    .{ .left = params.window_size_left, .right = params.window_size_right },
                    @ptrFromInt(params.cu_seqlens_q),
                    cu_k,
                    params.num_sequences,
                    cursor.sequence,
                );
                while (runs.next(cursor.search_from)) |found| {
                    cursor.search_from = found.end;
                    const first_key: u32 = @intCast(cu_k[found.first]);
                    const end_key: u32 = @intCast(cu_k[found.end]);
                    if (cursor.setRun(first_key, end_key, runs.windowOf(found))) return;
                }
                cursor.search_from = params.num_sequences;
            }
            cursor.n_block = 0;
            cursor.n_block_max = 0;
        }

        fn setRun(
            cursor: *Cursor,
            first_key: u32,
            end_key: u32,
            window: inter_sequence.Window,
        ) bool {
            cursor.block_info.seqlen_k = end_key - first_key;
            cursor.block_info.window_size_left = window.left;
            cursor.block_info.window_size_right = window.right;
            const n_block_min, const n_block_max = cursor.block_info.nBlockMinMax(n_block_size);
            if (n_block_max <= n_block_min) return false;
            const taken = @min(n_block_max - n_block_min, cursor.n_block_budget);
            cursor.n_block_budget -= taken;
            cursor.run_first_key = first_key;
            cursor.n_block = n_block_min;
            cursor.n_block_max = n_block_min + taken;
            cursor.col_limit_bounds = cursor.block_info.colLimitBounds();
            return true;
        }

        pub fn firstKey(cursor: *const Cursor) u32 {
            return cursor.run_first_key + cursor.n_block * n_block_size;
        }

        pub fn keysLeft(cursor: *const Cursor) u32 {
            return cursor.block_info.seqlen_k - cursor.n_block * n_block_size;
        }

        pub fn needsMask(cursor: *const Cursor) bool {
            const bounds = cursor.col_limit_bounds;
            return cursor.block_info.needsMask(bounds, cursor.n_block, n_block_size);
        }
    };
}

pub fn QueryRows(
    comptime packs: bool,
    comptime scheduler: *addrspace(.shared) const TileScheduler,
) type {
    return struct {
        first_query: u32,
        first_row: u32,
        head: u32,
        count: u32,

        const Rows = @This();

        pub fn init(work: Work, block_m: u32) Rows {
            const packing = if (packs) scheduler.packing.divisor else 1;
            const first_row = work.tile.block * block_m;
            return .{
                .first_query = work.summary.first_query,
                .first_row = first_row,
                .head = work.tile.head * packing,
                .count = @min(block_m, work.summary.rows * packing - first_row),
            };
        }

        pub fn tokenCount(rows: Rows) u32 {
            return rows.token(rows.count - 1) + 1 - rows.token(0);
        }

        pub fn token(rows: Rows, row: u32) u32 {
            if (!packs) return rows.first_row + row;
            return scheduler.packing.divide(rows.first_row + row);
        }

        pub fn headOf(rows: Rows, row: u32) u32 {
            if (!packs) return rows.head;
            const packing = scheduler.packing;
            const packed_row = rows.first_row + row;
            return rows.head + packed_row - packing.divide(packed_row) * packing.divisor;
        }

        pub fn offset(rows: Rows, row: u32, row_stride: u64, head_stride: u64) u64 {
            const query: u64 = rows.first_query + rows.token(row);
            return query * row_stride + rows.headOf(row) * head_stride;
        }
    };
}

pub fn maskScores(
    scores: anytype,
    block_info: BlockInfo,
    first_column: u32,
    rows: anytype,
    row: u32,
) void {
    const tokens: @Vector(2, i32) = .{
        @intCast(rows.token(row)),
        @intCast(rows.token(row + 8)),
    };
    const limits: BlockInfo.ColLimits = .{
        .col_limit_left = .{
            block_info.colLimitLeft(tokens[0]),
            block_info.colLimitLeft(tokens[1]),
        },
        .col_limit_right = .{
            block_info.colLimitRight(tokens[0]),
            block_info.colLimitRight(tokens[1]),
        },
    };
    applyMask(scores, first_column, limits, -std.math.inf(f32));
}

pub fn storeHalfRows(
    comptime head_dim: u32,
    params: Params,
    softmax: anytype,
    output: anytype,
    rows: anytype,
    first_row: u32,
    hdim_half: u32,
) void {
    const finalized = softmax.finalize(params.softmax_scale_log2);
    const lane = thread.lane();
    const quad = lane % 4;
    const aligned16 = (params.o & 15) == 0 and (output.len % 4) == 0;
    inline for (.{ 0, 1 }) |row_half| {
        const row = first_row + lane / 4 + row_half * 8;
        const in_range = row < rows.count;
        const offset = if (in_range) rows.offset(row, params.o_row_stride, params.o_head_stride) else 0;
        if (aligned16) {
            const o_chunks: [*]addrspace(.global) @Vector(4, u32) = @ptrFromInt(params.o);
            inline for (0..output.len / 4) |group| {
                var p: [4]u32 = undefined;
                inline for (0..4) |k| {
                    const fragment = output[group * 4 + k];
                    p[k] = @backingInt(nvptx.Bf16x2.fromF32(
                        fragment[row_half * 2] * finalized.row_scale[row_half],
                        fragment[row_half * 2 + 1] * finalized.row_scale[row_half],
                    ));
                }
                const d0 = if ((quad & 1) == 0) p[1] else p[0];
                const e0 = warp.shuffleXor(d0, 1);
                const a0 = if ((quad & 1) == 0) p[0] else e0;
                const a1 = if ((quad & 1) == 0) e0 else p[1];
                const d2 = if ((quad & 1) == 0) p[3] else p[2];
                const e2 = warp.shuffleXor(d2, 1);
                const a2 = if ((quad & 1) == 0) p[2] else e2;
                const a3 = if ((quad & 1) == 0) e2 else p[3];
                const s0 = if ((quad & 2) == 0) a2 else a0;
                const s1 = if ((quad & 2) == 0) a3 else a1;
                const r0 = warp.shuffleXor(s0, 2);
                const r1 = warp.shuffleXor(s1, 2);
                const chunk: @Vector(4, u32) = if ((quad & 2) == 0)
                    .{ a0, a1, r0, r1 }
                else
                    .{ r0, r1, a2, a3 };
                if (in_range) {
                    const column = hdim_half * (head_dim / 2) + group * 32 + quad * 8;
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &o_chunks[(offset + column) / 8], chunk);
                }
            }
        } else if (in_range) {
            const o: [*]addrspace(.global) u32 = @ptrFromInt(params.o);
            inline for (output, 0..) |fragment, n_tile| {
                const column = hdim_half * (head_dim / 2) + n_tile * 8 + quad * 2;
                nvptx.cache.store(
                    .{ .operator = .cache_streaming },
                    &o[(offset + column) / 2],
                    @backingInt(nvptx.Bf16x2.fromF32(
                        fragment[row_half * 2] * finalized.row_scale[row_half],
                        fragment[row_half * 2 + 1] * finalized.row_scale[row_half],
                    )),
                );
            }
        }
        if (in_range and hdim_half == 0 and quad == 0) {
            const lse: [*]addrspace(.global) f32 = @ptrFromInt(params.lse);
            const index = rows.headOf(row) * params.lse_head_stride +
                rows.first_query + rows.token(row);
            lse[index] = finalized.lse[row_half];
        }
    }
}

pub fn combineSplits(
    params: Params,
    softmax: anytype,
    output: anytype,
    work: Work,
    trace: *Trace,
    comptime arrived_splits: *addrspace(.shared) u32,
) bool {
    trace.begin(.combine);
    defer trace.end(.combine);
    const OAccum = [output.len + 1][cta_threads]Accumulator;
    const o_accum: [*]addrspace(.global) OAccum = @ptrFromInt(params.o_accum);
    const first_split = work.split_block * work.num_splits;
    const own = &o_accum[first_split + work.split_idx];
    const id = thread.id();
    const caching: nvptx.cache.StoreCaching = .{ .operator = .cache_global_level };
    inline for (output.*, 0..) |fragment, chunk| {
        nvptx.cache.store(caching, &own[chunk][id], fragment);
    }
    const state: Accumulator = .{
        softmax.row_max[0], softmax.row_max[1], softmax.rest_sum[0], softmax.rest_sum[1],
    };
    nvptx.cache.store(caching, &own[output.len][id], state);
    nvptx.fence(.seq_cst, .gpu);
    nvptx.barrierSyncAligned(.work_group, null);
    if (id == 0) {
        const split_counters: [*]addrspace(.global) u32 = @ptrFromInt(params.o_accum +
            @as(u64, params.o_accum_splits) * @sizeOf(OAccum));
        arrived_splits.* = nvptx.atom(.gpu, .monotonic, .add, &split_counters[work.split_block], 1);
    }
    nvptx.barrierSyncAligned(.work_group, null);
    if (arrived_splits.* + 1 < work.num_splits) return false;
    nvptx.fence(.seq_cst, .gpu);
    const loading: nvptx.cache.LoadCaching = .{ .operator = .cache_global_level };
    softmax.* = .init();
    output.* = @splat(@splat(0));
    for (0..work.num_splits) |split_idx| {
        const other = &o_accum[first_split + split_idx];
        const other_state = nvptx.cache.load(loading, &other[output.len][id]);
        const own_scale, const other_scale = softmax.combine(.{
            .row_max = .{ other_state[0], other_state[1] },
            .rest_sum = .{ other_state[2], other_state[3] },
        }, params.softmax_scale_log2);
        inline for (output, 0..) |*fragment, chunk| {
            const vector = nvptx.cache.load(loading, &other[chunk][id]);
            fragment.* = fragment.* * own_scale + vector * other_scale;
        }
    }
    return true;
}
