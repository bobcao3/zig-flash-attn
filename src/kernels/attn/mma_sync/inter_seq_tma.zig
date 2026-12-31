const std = @import("std");
const nvptx = std.nvptx;
const configurations = @import("configs");
const hw_base = @import("hw_base");
const hw_async = @import("hw_async");
const attn = @import("attn");

const fragments = hw_base.fragments;
const smem = hw_base.smem;
const elect = hw_base.elect;
const thread = hw_base.thread;
const tma = hw_async.tma;
const mbarrier = hw_async.mbarrier;
const cluster = hw_async.cluster;
const Ring = hw_async.ring.Ring;
const inter_seq = @import("attn_inter_seq");
const forward = inter_seq.common;
const tma_args = inter_seq.tma_args;
const BlockInfo = attn.BlockInfo;
const SchedulingMode = configurations.SchedulingMode;

const Chunk = fragments.Chunk;
const Accumulator = fragments.Accumulator;
const Mbarrier = nvptx.Mbarrier;
const Params = forward.Params;
const Work = forward.Work;
const Trace = forward.Trace;
const TileScheduler = forward.TileScheduler;
const layout = configurations.inter_sequence_sm120;
const block_m = layout.block_m;
const block_n = layout.block_n;
const slot_rows = layout.slot_rows;
const consumer_warps = layout.consumer_warps;
const consumer_threads = consumer_warps * nvptx.warp_size;
const chunk_elements = configurations.Sm80FwdTiling.chunk_elements;
const consumer_barrier: nvptx.NamedBarrier = @fromBackingInt(1);

pub const Args = tma_args.Args;
pub const names = tma_args.names;
const Published = tma_args.Published;

extern var shared_storage: [0]u8 align(smem.alignment) addrspace(.shared);
var producer_tile_idx: u32 addrspace(.shared) = undefined;
var arrived_splits: u32 addrspace(.shared) = undefined;
var cancel_response: @Vector(4, u32) align(16) addrspace(.shared) = undefined;
var cancel_full: Mbarrier addrspace(.shared) = undefined;
var tile_scheduler: TileScheduler addrspace(.shared) = undefined;

pub fn Kernel(comptime head_dim: u32, comptime packs: bool, comptime scheduling: SchedulingMode) type {
    const row_chunks = head_dim / chunk_elements;
    const Rows = tma.Layout(row_chunks);
    const Slot = Rows.Tile(slot_rows);
    const slot_bytes = @sizeOf(Slot);
    const slots = layout.slots(head_dim);
    const Online = fragments.Softmax(block_n);
    const Query = [head_dim / 16]@Vector(4, u32);
    const Output = [row_chunks]Accumulator;
    const Cursor = forward.NBlockCursor(block_n);
    const Rows64 = forward.QueryRows(packs, &tile_scheduler);
    const PairRing = Ring(slots / 2);
    const pairs = slots / 2;
    const work_slots = layout.workSlots(head_dim);
    const WorkRing = Ring(work_slots);

    comptime {
        std.debug.assert(slot_bytes == layout.slotBytes(head_dim));
        std.debug.assert(slots % 2 == 0);
        std.debug.assert(block_m == 2 * slot_rows and block_n == slot_rows);
        std.debug.assert(Rows.swizzle_columns == layout.box_columns / chunk_elements);
    }

    return struct {
        pub const threads = layout.threads();
        pub const shared_bytes = slots * slot_bytes;
        pub const max_registers = configurations.maxRegistersPerThread(threads);
        const clc = scheduling == .clc;
        const no_tile = std.math.maxInt(u32);

        comptime {
            const producer_registers = layout.producer_registers * layout.producer_warps;
            const consumer_registers = layout.consumer_registers * consumer_warps;
            const total_registers = (producer_registers + consumer_registers) * nvptx.warp_size;
            std.debug.assert(total_registers <= threads * max_registers);
            std.debug.assert(total_registers <= 64_512);
        }

        const SavedCursor = struct {
            next_run: u32,
            search_from: u32,
            n_block_budget: u32,
            seqlen_k: u32,
            window_size_left: i32,
            window_size_right: i32,
            mid_end: u32,
            n_block_max: u32,
        };

        var full: [pairs]Mbarrier addrspace(.shared) = undefined;
        var empty: [pairs]Mbarrier addrspace(.shared) = undefined;
        var work_full: [work_slots]Mbarrier addrspace(.shared) = undefined;
        var work_empty: [work_slots]Mbarrier addrspace(.shared) = undefined;
        var published: [work_slots]Published addrspace(.shared) = undefined;
        var warp_cursor: [if (layout.overlapsScores(head_dim)) 0 else consumer_warps]SavedCursor addrspace(.shared) = undefined;

        fn slot(index: u32) *addrspace(.shared) Slot {
            const tiles: [*]addrspace(.shared) Slot = @ptrCast(@alignCast(&shared_storage));
            return &tiles[index];
        }

        pub fn run(params: Params, args: Args) void {
            var trace: Trace = .init(params.profiling_buf);
            defer trace.finish();
            trace.begin(.setup);
            const producer_warp = consumer_warps;
            const producer = thread.warp() >= producer_warp;
            if (thread.warp() == producer_warp and elect.oneSync()) {
                for (&full, &empty) |*full_slot, *empty_slot| {
                    full_slot.init(1);
                    empty_slot.init(consumer_warps);
                }
                for (&work_full, &work_empty) |*full_slot, *empty_slot| {
                    full_slot.init(1);
                    empty_slot.init(consumer_warps);
                }
                cancel_full.init(1);
                mbarrier.pipelineInitFence();
                tma.prefetchMaps(args);
            }
            nvptx.barWarpSync(.all);
            nvptx.griddepcontrol(.wait);
            nvptx.griddepcontrol(.launch_dependents);
            if (thread.warp() == producer_warp) {
                const ctas = if (clc) params.num_sm else nvptx.nctaid(0);
                const scheduler: TileScheduler = .initForCtas(params, packs, block_m, false, ctas);
                if (thread.lane() == 0) tile_scheduler = scheduler;
            }
            nvptx.barrierSyncAligned(.work_group, null);
            trace.end(.setup);
            if (producer) {
                asm volatile (std.fmt.comptimePrint(
                        "setmaxnreg.dec.sync.aligned.u32 {d};",
                        .{layout.producer_registers},
                    ));
                if (thread.warp() == producer_warp and thread.lane() == 0) produce(params, args);
                if (!clc) nvptx.barWarpSync(.all);
            } else {
                asm volatile (std.fmt.comptimePrint(
                        "setmaxnreg.inc.sync.aligned.u32 {d};",
                        .{layout.consumer_registers},
                    ));
                consume(params, &trace);
            }
            if (!clc) {
                nvptx.barrierSyncAligned(.work_group, null);
                if (thread.id() == 0) forward.TileCountSemaphore.finishCta(params);
            }
        }

        fn issuePair(
            ring: *PairRing,
            map0: *const tma.TensorMap,
            head0: u32,
            row0: u32,
            map1: *const tma.TensorMap,
            head1: u32,
            row1: u32,
        ) void {
            const pair = ring.*;
            mbarrier.wait(.cta, &empty[pair.index], pair.phase ^ 1);
            _ = full[pair.index].arriveExpectTx(2 * slot_bytes);
            Rows.copyTile(slot(pair.index * 2), map0, &full[pair.index], head0, row0, 0);
            Rows.copyTile(slot(pair.index * 2 + 1), map1, &full[pair.index], head1, row1, 0);
            ring.advance();
        }

        fn publish(works: *WorkRing, located: ?Work) void {
            mbarrier.wait(.cta, &work_empty[works.index], works.phase ^ 1);
            published[works.index] = .{ .work = located orelse undefined, .valid = located != null };
            _ = work_full[works.index].arrive();
            works.advance();
        }

        /// Issues the loads of the consumers in the order in which they take them: for each
        /// work tile, the two halves of the query tile, then the key and value tile of each key
        /// block. One thread runs it.
        fn produce(params: Params, args: Args) void {
            const scheduler = &tile_scheduler;
            const tile_count = scheduler.tileCount(.cta);
            const q_half_tokens = if (packs) scheduler.packing.divide(slot_rows) else slot_rows;
            var ring: PairRing = .{};
            var works: WorkRing = .{};
            var tiles: TileSource = .{};
            while (true) {
                const tile_idx = tiles.next(params, tile_count);
                const located = if (tile_idx < tile_count)
                    scheduler.locate(params, .cta, tile_idx)
                else
                    null;
                publish(&works, located);
                const work = located orelse return;
                const rows: Rows64 = .init(work, block_m);
                const kv_head = scheduler.qhead_per_kvhead.divide(rows.head);
                const q_token = rows.first_query + rows.token(0);
                issuePair(&ring, args.q, rows.head, q_token, args.q, rows.head, q_token + q_half_tokens);
                var cursor: Cursor = .init(params, work, rows.token(0), rows.tokenCount());
                if (work.num_splits > 1) {
                    const first_n_block, const n_blocks = work.splitNBlocks(block_m, block_n);
                    cursor.skip(params, first_n_block);
                    cursor.limit(n_blocks);
                }
                while (cursor.valid()) {
                    const first_key = cursor.firstKey();
                    issuePair(&ring, args.k, kv_head, first_key, args.v, kv_head, first_key);
                    cursor.advance(params);
                }
                tiles.finishTile();
            }
        }

        /// Hands out the tile indices of one CTA. With CLC, the CTA first takes its own ctaid and
        /// then the ctaid of each CTA of the grid that it cancels before that CTA starts (PTX ISA
        /// 9.7.15.18). The request for a tile leaves when the loads of the previous tile are
        /// issued, and no request may follow one that failed.
        const TileSource = struct {
            requests: u32 = 0,

            fn request(tiles: *TileSource) void {
                if (tiles.requests > 0) nvptx.fenceProxyAsync(.shared);
                _ = cancel_full.arriveExpectTx(@sizeOf(@TypeOf(cancel_response)));
                cluster.tryCancel(&cancel_response, &cancel_full, false);
                tiles.requests += 1;
            }

            fn take(tiles: *TileSource, params: Params) u32 {
                if (!clc) {
                    const fetch: forward.NextWork = .{
                        .leader = true,
                        .tile_idx = &producer_tile_idx,
                    };
                    fetch.prefetch(params, &tile_scheduler, .cta);
                    return producer_tile_idx;
                }
                if (tiles.requests == 0) return @workGroupId(0);
                mbarrier.wait(.cta, &cancel_full, tiles.requests - 1);
                return cluster.firstCtaid(&cancel_response, 0);
            }

            /// Returns the next tile index below `tile_count`, or an index at or past it when no
            /// tile is left. The grid launches CTAs past the tile count, which only the device
            /// knows, and their indices are skipped.
            fn next(tiles: *TileSource, params: Params, tile_count: u32) u32 {
                var tile_idx = tiles.take(params);
                while (clc and tile_idx >= tile_count and tile_idx != no_tile) {
                    tiles.request();
                    tile_idx = tiles.take(params);
                }
                return tile_idx;
            }

            fn finishTile(tiles: *TileSource) void {
                if (clc) tiles.request();
            }
        };

        fn releasePair(pair_index: u32) void {
            if (thread.lane() == 0) _ = empty[pair_index].arrive();
        }

        fn consume(params: Params, trace: *Trace) void {
            var position: PairRing = .{};
            var works: WorkRing = .{};
            while (true) {
                trace.begin(.get_next_work);
                mbarrier.wait(.cta, &work_full[works.index], works.phase);
                const entry = published[works.index];
                if (comptime layout.overlapsScores(head_dim)) {
                    nvptx.barWarpSync(.all);
                    if (thread.lane() == 0) _ = work_empty[works.index].arrive();
                    works.advance();
                }
                trace.end(.get_next_work);
                if (!entry.valid) {
                    if (comptime !layout.overlapsScores(head_dim)) {
                        nvptx.barWarpSync(.all);
                        if (thread.lane() == 0) _ = work_empty[works.index].arrive();
                    }
                    break;
                }
                trace.begin(.tile);
                process(params, entry.work, works.index, &position, trace);
                trace.end(.tile);
                if (comptime !layout.overlapsScores(head_dim)) {
                    nvptx.barWarpSync(.all);
                    if (thread.lane() == 0) _ = work_empty[works.index].arrive();
                    works.advance();
                }
            }
        }

        const Lanes = struct {
            k: XorAddresses,
            v: XorAddresses,

            fn init() Lanes {
                const lane = thread.lane();
                return .{
                    .k = .init(lane % 8 + lane / 16 * 8, (lane / 8) % 2),
                    .v = .init(lane % 8 + ((lane / 8) % 2) * 8, lane / 16),
                };
            }
        };

        /// Locates the chunks of a slot for a thread whose own column is 0 or 1. Within a box of
        /// `Rows.swizzle_columns` chunks, the swizzle stores chunk c of row r at c ^ (r % 8), so
        /// the even column offsets of a row follow from the thread's own chunk by an XOR.
        const XorAddresses = struct {
            base: u32,

            fn init(row: u32, column: u32) XorAddresses {
                return .{ .base = Rows.chunkIndex(slot_rows, row, column) * @sizeOf(Chunk) };
            }

            fn chunk(
                addresses: XorAddresses,
                tile: *addrspace(.shared) Slot,
                comptime row: u32,
                comptime column: u32,
            ) *addrspace(.shared) Chunk {
                comptime std.debug.assert(row % 8 == 0 and column % 2 == 0);
                const key = column % Rows.swizzle_columns;
                const offset = comptime Rows.chunkIndex(slot_rows, row, column - key) *
                    @sizeOf(Chunk);
                const bytes: [*]addrspace(.shared) u8 = @ptrCast(tile);
                return @ptrCast(@alignCast(bytes + (addresses.base ^ (key * @sizeOf(Chunk))) +
                    offset));
            }
        };

        fn loadQuery(tile: *addrspace(.shared) Slot, first_row: u32) Query {
            const lane = thread.lane();
            const addresses: XorAddresses = .init(first_row + lane % 16, lane / 16);
            var query: Query = undefined;
            inline for (&query, 0..) |*fragment, k_step| {
                fragment.* = nvptx.ldmatrix(.x4, false, addresses.chunk(tile, 0, k_step * 2));
            }
            return query;
        }

        inline fn qkScores(
            query: Query,
            k_tile: *addrspace(.shared) Slot,
            k_addresses: XorAddresses,
        ) Online.Scores {
            @setEvalBranchQuota(100_000);
            var scores: Online.Scores = @splat(@splat(0));
            inline for (query, 0..) |fragment, k_step| {
                inline for (0..block_n / 16) |j| {
                    const b = nvptx.ldmatrix(
                        .x4,
                        false,
                        k_addresses.chunk(k_tile, j * 16, k_step * 2),
                    );
                    scores[2 * j] = nvptx.mmaSync(
                        fragments.mma_m16n8k16,
                        fragment,
                        @Vector(2, u32){ b[0], b[1] },
                        scores[2 * j],
                    );
                    scores[2 * j + 1] = nvptx.mmaSync(
                        fragments.mma_m16n8k16,
                        fragment,
                        @Vector(2, u32){ b[2], b[3] },
                        scores[2 * j + 1],
                    );
                }
            }
            return scores;
        }

        inline fn accumulateOutput(
            output: *Output,
            step: Online.Step,
            v_tile: *addrspace(.shared) Slot,
            v_addresses: XorAddresses,
        ) void {
            @setEvalBranchQuota(100_000);
            if (step.should_rescale) {
                inline for (output) |*fragment| fragment.* *= step.row_scale;
            }
            inline for (0..block_n / 16) |k_step| {
                inline for (0..row_chunks / 2) |column_pair| {
                    const b = nvptx.ldmatrix(
                        .x4,
                        true,
                        v_addresses.chunk(v_tile, k_step * 16, column_pair * 2),
                    );
                    const probabilities = step.probabilities[k_step];
                    output[2 * column_pair] = nvptx.mmaSync(
                        fragments.mma_m16n8k16,
                        probabilities,
                        @Vector(2, u32){ b[0], b[1] },
                        output[2 * column_pair],
                    );
                    output[2 * column_pair + 1] = nvptx.mmaSync(
                        fragments.mma_m16n8k16,
                        probabilities,
                        @Vector(2, u32){ b[2], b[3] },
                        output[2 * column_pair + 1],
                    );
                }
            }
        }

        /// The scores of one key tile before masking, so that a warp multiplies the next key tile
        /// before it runs the softmax of this one.
        const Scored = struct {
            scores: Online.Scores,
            computes: bool,
            masked: bool,
            block_info: BlockInfo,
            first_column: u32,

            fn init(
                cursor: *const Cursor,
                rows: Rows64,
                query: Query,
                pair: PairRing,
                lanes: Lanes,
                has_rows: bool,
            ) Scored {
                mbarrier.wait(.cta, &full[pair.index], pair.phase);
                const masked = cursor.needsMask();
                var scored: Scored = .{
                    .scores = undefined,
                    .computes = has_rows and (!masked or sees(cursor, rows)),
                    .masked = masked,
                    .block_info = cursor.block_info,
                    .first_column = cursor.n_block * block_n,
                };
                if (scored.computes) scored.scores = qkScores(query, slot(pair.index * 2), lanes.k);
                return scored;
            }
        };

        fn seesBlock(block_info: BlockInfo, n_block: u32, rows: Rows64) bool {
            const row = thread.warp() * 16;
            const first_key: i32 = @intCast(n_block * block_n);
            const last_row = @min(row + 15, rows.count - 1);
            const col_limit_left = block_info.colLimitLeft(@intCast(rows.token(row)));
            const col_limit_right = block_info.colLimitRight(@intCast(rows.token(last_row)));
            return col_limit_left < first_key + block_n and col_limit_right > first_key and
                col_limit_left < col_limit_right;
        }

        fn sees(cursor: *const Cursor, rows: Rows64) bool {
            return seesBlock(cursor.block_info, cursor.n_block, rows);
        }

        inline fn blockMax(row_max: fragments.RowPair, scores: Online.Scores) fragments.RowPair {
            const s0 = scores[0];
            const s1 = scores[1];
            var m0 = @max(fragments.RowPair{ s0[0], s0[2] }, fragments.RowPair{ s0[1], s0[3] });
            var m1 = @max(fragments.RowPair{ s1[0], s1[2] }, fragments.RowPair{ s1[1], s1[3] });
            inline for (1..block_n / 16) |pair| {
                const a = scores[2 * pair];
                const b = scores[2 * pair + 1];
                m0 = @max(m0, @max(fragments.RowPair{ a[0], a[2] }, fragments.RowPair{ a[1], a[3] }));
                m1 = @max(m1, @max(fragments.RowPair{ b[0], b[2] }, fragments.RowPair{ b[1], b[3] }));
            }
            return fragments.quadAllreduce(.max, @max(row_max, @max(m0, m1)));
        }

        inline fn expPack(
            left_s: Accumulator,
            right_s: Accumulator,
            scale: Accumulator,
            offsets: Accumulator,
            sum: *fragments.RowPair,
        ) @Vector(4, u32) {
            const left = fragments.exp2(@mulAdd(Accumulator, left_s, scale, -offsets));
            const right = fragments.exp2(@mulAdd(Accumulator, right_s, scale, -offsets));
            sum.* += fragments.RowPair{ left[0] + left[1], left[2] + left[3] };
            sum.* += fragments.RowPair{ right[0] + right[1], right[2] + right[3] };
            return .{
                @backingInt(nvptx.Bf16x2.fromF32(left[0], left[1])),
                @backingInt(nvptx.Bf16x2.fromF32(left[2], left[3])),
                @backingInt(nvptx.Bf16x2.fromF32(right[0], right[1])),
                @backingInt(nvptx.Bf16x2.fromF32(right[2], right[3])),
            };
        }

        inline fn accumulateKStepRange(
            output: *Output,
            probabilities: @Vector(4, u32),
            v_tile: *addrspace(.shared) Slot,
            v_addresses: XorAddresses,
            comptime k_step: u32,
            comptime pair_begin: u32,
            comptime pair_end: u32,
        ) void {
            inline for (pair_begin..pair_end) |column_pair| {
                const b = nvptx.ldmatrix(
                    .x4,
                    true,
                    v_addresses.chunk(v_tile, k_step * 16, column_pair * 2),
                );
                output[2 * column_pair] = nvptx.mmaSync(
                    fragments.mma_m16n8k16,
                    probabilities,
                    @Vector(2, u32){ b[0], b[1] },
                    output[2 * column_pair],
                );
                output[2 * column_pair + 1] = nvptx.mmaSync(
                    fragments.mma_m16n8k16,
                    probabilities,
                    @Vector(2, u32){ b[2], b[3] },
                    output[2 * column_pair + 1],
                );
            }
        }

        fn stepMasked(
            params: Params,
            block_info: BlockInfo,
            n_block: u32,
            rows: Rows64,
            query: Query,
            lanes: Lanes,
            softmax: *Online,
            output: *Output,
            position: *PairRing,
            trace: *Trace,
        ) void {
            const pair = position.*;
            const k_index = pair.index * 2;
            const v_index = k_index + 1;
            trace.begin(.scores);
            trace.begin(.wait_k);
            mbarrier.wait(.cta, &full[pair.index], pair.phase);
            trace.end(.wait_k);
            if (seesBlock(block_info, n_block, rows)) {
                trace.begin(.qk_mma);
                var scores = qkScores(query, slot(k_index), lanes.k);
                trace.end(.qk_mma);
                const first_column = n_block * block_n;
                const row = thread.warp() * 16 + thread.lane() / 4;
                forward.maskScores(&scores, block_info, first_column, rows, row);
                trace.end(.scores);
                trace.begin(.softmax);
                const step = Online.orderedStep(softmax, .in_branch, scores, params.softmax_scale_log2);
                trace.end(.softmax);
                trace.begin(.output);
                trace.begin(.pv_mma);
                accumulateOutput(output, step, slot(v_index), lanes.v);
                trace.end(.pv_mma);
                trace.end(.output);
            } else {
                trace.end(.scores);
            }
            releasePair(pair.index);
            position.advance();
        }

        inline fn qkScoresPrefetched(
            query: Query,
            k_tile: *addrspace(.shared) Slot,
            k_addresses: XorAddresses,
            b0: @Vector(4, u32),
            b1: @Vector(4, u32),
            comptime gate_k_step: ?u32,
            prev_probs: Online.Probabilities,
            rest_sum: fragments.RowPair,
        ) Online.Scores {
            @setEvalBranchQuota(100_000);
            var scores: Online.Scores = @splat(@splat(0));
            var k_addr = k_addresses;
            inline for (query, 0..) |fragment, k_step| {
                // Split k_addr.base's PTX virtual register live range at gate_k_step so ptxas
                // finishes prior expPack earlier and reduces consumer peak registers (R220 -> R218).
                if (gate_k_step) |gk| {
                    if (k_step == gk) {
                        var base = k_addr.base;
                        asm volatile (""
                            : [base] "+r" (base),
                            : [p00] "r" (prev_probs[0][0]),
                              [p01] "r" (prev_probs[0][1]),
                              [p02] "r" (prev_probs[0][2]),
                              [p03] "r" (prev_probs[0][3]),
                              [p10] "r" (prev_probs[1][0]),
                              [p11] "r" (prev_probs[1][1]),
                              [p12] "r" (prev_probs[1][2]),
                              [p13] "r" (prev_probs[1][3]),
                              [p20] "r" (prev_probs[2][0]),
                              [p21] "r" (prev_probs[2][1]),
                              [p22] "r" (prev_probs[2][2]),
                              [p23] "r" (prev_probs[2][3]),
                              [p30] "r" (prev_probs[3][0]),
                              [p31] "r" (prev_probs[3][1]),
                              [p32] "r" (prev_probs[3][2]),
                              [p33] "r" (prev_probs[3][3]),
                              [r0] "f" (rest_sum[0]),
                              [r1] "f" (rest_sum[1]),
                        );
                        k_addr.base = base;
                    }
                }
                inline for (0..block_n / 16) |j| {
                    const b = if (k_step == 0 and j == 0)
                        b0
                    else if (k_step == 0 and j == 1)
                        b1
                    else
                        nvptx.ldmatrix(
                            .x4,
                            false,
                            k_addr.chunk(k_tile, j * 16, k_step * 2),
                        );
                    scores[2 * j] = nvptx.mmaSync(
                        fragments.mma_m16n8k16,
                        fragment,
                        @Vector(2, u32){ b[0], b[1] },
                        scores[2 * j],
                    );
                    scores[2 * j + 1] = nvptx.mmaSync(
                        fragments.mma_m16n8k16,
                        fragment,
                        @Vector(2, u32){ b[2], b[3] },
                        scores[2 * j + 1],
                    );
                }
            }
            return scores;
        }

        inline fn finishSlowRaise(
            comptime has_more: bool,
            comptime pre_pairs: u32,
            scale_log2: f32,
            more: bool,
            is_lane0: bool,
            lanes: Lanes,
            softmax: *Online,
            output: *Output,
            prev_v_idx: u32,
            pf_pair: u32,
            pf_phase: u32,
            v_tile: *addrspace(.shared) Slot,
            tail_b0: @Vector(4, u32),
            tail_b1: @Vector(4, u32),
            scores: Online.Scores,
            max: fragments.RowPair,
            scaled_max: fragments.RowPair,
            previous_scaled_max: fragments.RowPair,
            exponent: fragments.RowPair,
            raise_max: @Vector(2, bool),
            prev_probs: *Online.Probabilities,
            k_b0: *@Vector(4, u32),
            k_b1: *@Vector(4, u32),
        ) void {
            const minus_inf: fragments.RowPair = @splat(-std.math.inf(f32));
            const tail_pairs = pre_pairs + 2;
            const pairs_per_k = row_chunks / 2;
            output[2 * pre_pairs] = nvptx.mmaSync(
                fragments.mma_m16n8k16,
                prev_probs[0],
                @Vector(2, u32){ tail_b0[0], tail_b0[1] },
                output[2 * pre_pairs],
            );
            output[2 * pre_pairs + 1] = nvptx.mmaSync(
                fragments.mma_m16n8k16,
                prev_probs[0],
                @Vector(2, u32){ tail_b0[2], tail_b0[3] },
                output[2 * pre_pairs + 1],
            );
            output[2 * (pre_pairs + 1)] = nvptx.mmaSync(
                fragments.mma_m16n8k16,
                prev_probs[0],
                @Vector(2, u32){ tail_b1[0], tail_b1[1] },
                output[2 * (pre_pairs + 1)],
            );
            output[2 * (pre_pairs + 1) + 1] = nvptx.mmaSync(
                fragments.mma_m16n8k16,
                prev_probs[0],
                @Vector(2, u32){ tail_b1[2], tail_b1[3] },
                output[2 * (pre_pairs + 1) + 1],
            );
            accumulateKStepRange(output, prev_probs[0], v_tile, lanes.v, 0, tail_pairs, pairs_per_k);
            inline for (1..block_n / 16) |k_step| {
                accumulateKStepRange(output, prev_probs[k_step], v_tile, lanes.v, k_step, 0, pairs_per_k);
            }
            if (is_lane0) _ = empty[prev_v_idx].arrive();
            const offset = @select(f32, raise_max, scaled_max, previous_scaled_max);
            const row_max = @select(f32, raise_max, max, softmax.row_max);
            const row_scale = @select(
                f32,
                raise_max,
                fragments.exp2(exponent),
                @as(fragments.RowPair, @splat(1)),
            );
            const should_rescale = nvptx.voteSync(.any, @reduce(
                .Or,
                raise_max & (softmax.row_max != minus_inf),
            ), .all);
            // Rescale output BEFORE exponentialsAfter so ptxas finishes PV and frees prev_probs
            // + LDSM registers before allocating the 32-reg exponentialsAfter temporaries.
            if (should_rescale) {
                const row_scale4: Accumulator = .{
                    row_scale[0], row_scale[0], row_scale[1], row_scale[1],
                };
                inline for (output) |*fragment| fragment.* *= row_scale4;
            }
            const decision: Online.Raise = .{
                .row_max = row_max,
                .row_scale = row_scale,
                .offset = offset,
                .should_rescale = should_rescale,
                .raised = true,
            };
            const exponentiated = Online.exponentialsAfter(
                softmax,
                true,
                decision,
                scores,
                scale_log2,
            );
            prev_probs.* = Online.pack(exponentiated.values);
            if (has_more or more) {
                mbarrier.wait(.cta, &full[pf_pair], pf_phase);
                const next_k_tile = slot(pf_pair * 2);
                k_b0.* = nvptx.ldmatrix(.x4, false, lanes.k.chunk(next_k_tile, 0, 0));
                k_b1.* = nvptx.ldmatrix(.x4, false, lanes.k.chunk(next_k_tile, 16, 0));
            }
        }

        inline fn finishFastStep(
            comptime pre_pairs: u32,
            scale_log2: f32,
            is_lane0: bool,
            lanes: Lanes,
            softmax: *Online,
            previous_scaled_max: fragments.RowPair,
            output: *Output,
            prev_v_idx: u32,
            pf_pair: u32,
            v_tile: *addrspace(.shared) Slot,
            tail_b0: @Vector(4, u32),
            tail_b1: @Vector(4, u32),
            scores: Online.Scores,
            prev_probs: *Online.Probabilities,
            k_b0: *@Vector(4, u32),
            k_b1: *@Vector(4, u32),
        ) void {
            const scale4: Accumulator = @splat(scale_log2);
            const half_pairs = row_chunks / 4;
            const tail_pairs = half_pairs + 2;
            const pairs_per_k = row_chunks / 2;
            const offsets: Accumulator = .{
                previous_scaled_max[0], previous_scaled_max[0],
                previous_scaled_max[1], previous_scaled_max[1],
            };
            var rest_sum = softmax.rest_sum;

            output[2 * pre_pairs] = nvptx.mmaSync(
                fragments.mma_m16n8k16,
                prev_probs[0],
                @Vector(2, u32){ tail_b0[0], tail_b0[1] },
                output[2 * pre_pairs],
            );
            output[2 * pre_pairs + 1] = nvptx.mmaSync(
                fragments.mma_m16n8k16,
                prev_probs[0],
                @Vector(2, u32){ tail_b0[2], tail_b0[3] },
                output[2 * pre_pairs + 1],
            );
            output[2 * (pre_pairs + 1)] = nvptx.mmaSync(
                fragments.mma_m16n8k16,
                prev_probs[0],
                @Vector(2, u32){ tail_b1[0], tail_b1[1] },
                output[2 * (pre_pairs + 1)],
            );
            output[2 * (pre_pairs + 1) + 1] = nvptx.mmaSync(
                fragments.mma_m16n8k16,
                prev_probs[0],
                @Vector(2, u32){ tail_b1[2], tail_b1[3] },
                output[2 * (pre_pairs + 1) + 1],
            );
            accumulateKStepRange(output, prev_probs[0], v_tile, lanes.v, 0, pre_pairs + 2, pairs_per_k);
            prev_probs[0] = expPack(scores[0], scores[1], scale4, offsets, &rest_sum);

            accumulateKStepRange(output, prev_probs[1], v_tile, lanes.v, 1, 0, half_pairs);
            const next_probs1 = expPack(scores[2], scores[3], scale4, offsets, &rest_sum);
            accumulateKStepRange(output, prev_probs[1], v_tile, lanes.v, 1, half_pairs, pairs_per_k);
            prev_probs[1] = next_probs1;

            accumulateKStepRange(output, prev_probs[2], v_tile, lanes.v, 2, 0, half_pairs);
            const next_probs2 = expPack(scores[4], scores[5], scale4, offsets, &rest_sum);
            accumulateKStepRange(output, prev_probs[2], v_tile, lanes.v, 2, half_pairs, tail_pairs);
            const next_probs3 = expPack(scores[6], scores[7], scale4, offsets, &rest_sum);
            accumulateKStepRange(output, prev_probs[2], v_tile, lanes.v, 2, tail_pairs, pairs_per_k);
            prev_probs[2] = next_probs2;

            accumulateKStepRange(output, prev_probs[3], v_tile, lanes.v, 3, 0, pairs_per_k);
            if (is_lane0) _ = empty[prev_v_idx].arrive();
            const next_k_tile = slot(pf_pair * 2);
            k_b0.* = nvptx.ldmatrix(.x4, false, lanes.k.chunk(next_k_tile, 0, 0));
            k_b1.* = nvptx.ldmatrix(.x4, false, lanes.k.chunk(next_k_tile, 16, 0));

            softmax.rest_sum = rest_sum;
            prev_probs[3] = next_probs3;
        }

        fn runUnmasked(
            params: Params,
            count: u32,
            query: Query,
            lanes: Lanes,
            softmax: *Online,
            output: *Output,
            position: *PairRing,
            trace: *Trace,
        ) void {
            @setEvalBranchQuota(100_000);
            comptime std.debug.assert(row_chunks / 2 >= 6 and block_n / 16 == 4 and pairs == 3);
            const scale_log2 = params.softmax_scale_log2;
            const scale: fragments.RowPair = @splat(scale_log2);
            const minus_inf: fragments.RowPair = @splat(-std.math.inf(f32));
            const threshold: fragments.RowPair = @splat(-fragments.rescale_threshold);
            const pre_pairs = row_chunks / 4;
            const is_lane0 = thread.lane() == 0;

            // Prologue: score and softmax the first unmasked block; rescale prior output eagerly.
            var prev_v = position.*;
            position.advance();
            var prev_probs: Online.Probabilities = undefined;
            {
                trace.begin(.scores);
                trace.begin(.wait_k);
                mbarrier.wait(.cta, &full[prev_v.index], prev_v.phase);
                trace.end(.wait_k);
                trace.begin(.qk_mma);
                const s0 = qkScores(query, slot(prev_v.index * 2), lanes.k);
                trace.end(.qk_mma);
                trace.end(.scores);
                trace.begin(.softmax);
                const step0 = Online.orderedStep(softmax, .in_branch, s0, scale_log2);
                trace.end(.softmax);
                if (step0.should_rescale) {
                    inline for (output) |*fragment| fragment.* *= step0.row_scale;
                }
                prev_probs = step0.probabilities;
            }

            // Steady-state 3x-unrolled loop matching PairRing(3): ring indices (idx0, idx1, idx2)
            // and their SMEM tile/mbarrier pointers are 100% loop-invariant across every 3-block
            // stride, eliminating all mod-3 ring arithmetic and amortizing the loop back-edge 3x.
            var rem = count - 1;
            var k_b0: @Vector(4, u32) = undefined;
            var k_b1: @Vector(4, u32) = undefined;
            if (rem > 0) {
                const cur0 = position.*;
                mbarrier.wait(.cta, &full[cur0.index], cur0.phase);
                const k1_tile = slot(cur0.index * 2);
                k_b0 = nvptx.ldmatrix(.x4, false, lanes.k.chunk(k1_tile, 0, 0));
                k_b1 = nvptx.ldmatrix(.x4, false, lanes.k.chunk(k1_tile, 16, 0));
            }
            outer: while (rem >= 3) {
                const idx0 = position.index;
                const idx1 = position.next().index;
                const idx2 = prev_v.index;
                const flip0: u32 = @intFromBool(idx0 == pairs - 1);
                const flip1: u32 = @intFromBool(idx1 == pairs - 1);
                const flip2: u32 = @intFromBool(idx2 == pairs - 1);
                var p0 = position.phase;
                const k_tile0 = slot(idx0 * 2);
                const k_tile1 = slot(idx1 * 2);
                const k_tile2 = slot(idx2 * 2);
                const v_tile0 = slot(idx2 * 2 + 1);
                const v_tile1 = slot(idx0 * 2 + 1);
                const v_tile2 = slot(idx1 * 2 + 1);
                while (rem >= 3) {
                    const p1 = p0 ^ flip0;
                    const p2 = p1 ^ flip1;
                    const p3 = p2 ^ flip2;
                    const previous_scaled_max = softmax.row_max * scale;

                    // --- Sub-iteration 0: prev=idx2, cur=(idx0,p0), pf=(idx1,p1) ---
                    trace.begin(.scores);
                    trace.begin(.qk_mma);
                    const scores0 = qkScoresPrefetched(query, k_tile0, lanes.k, k_b0, k_b1, null, prev_probs, softmax.rest_sum);
                    trace.end(.qk_mma);
                    trace.end(.scores);

                    trace.begin(.output);
                    trace.begin(.pv_mma);
                    accumulateKStepRange(output, prev_probs[0], v_tile0, lanes.v, 0, 0, pre_pairs);
                    const max0 = blockMax(softmax.row_max, scores0);
                    const scaled_max0 =
                        @select(f32, max0 != minus_inf, max0 * scale, @as(fragments.RowPair, @splat(0)));
                    const exponent0 = previous_scaled_max - scaled_max0;
                    const raise_max0 = exponent0 < threshold;
                    const new_max0 = raise_max0 & (max0 != minus_inf);

                    var pf_parity0 = mbarrier.phaseParity(p1);
                    asm volatile (""
                        : [p] "+r" (pf_parity0),
                        : [dep] "f" (max0[0]),
                    );
                    const next_ready0 = full[idx1].tryWaitPhase(pf_parity0, null, null);
                    const slow0 = nvptx.voteSync(.any, @reduce(.Or, new_max0) or !next_ready0, .all);
                    const tail0_b0 = nvptx.ldmatrix(.x4, true, lanes.v.chunk(v_tile0, 0, pre_pairs * 2));
                    const tail0_b1 = nvptx.ldmatrix(.x4, true, lanes.v.chunk(v_tile0, 0, (pre_pairs + 1) * 2));

                    if (slow0) {
                        @branchHint(.unlikely);
                        if (nvptx.voteSync(.any, @reduce(.Or, new_max0), .all)) {
                            finishSlowRaise(
                                true,
                                pre_pairs,
                                scale_log2,
                                true,
                                is_lane0,
                                lanes,
                                softmax,
                                output,
                                idx2,
                                idx1,
                                p1,
                                v_tile0,
                                tail0_b0,
                                tail0_b1,
                                scores0,
                                max0,
                                scaled_max0,
                                previous_scaled_max,
                                exponent0,
                                raise_max0,
                                &prev_probs,
                                &k_b0,
                                &k_b1,
                            );
                            trace.end(.pv_mma);
                            trace.end(.output);
                            prev_v = .{ .index = idx0, .phase = p0 };
                            position.* = .{ .index = idx1, .phase = p1 };
                            rem -= 1;
                            continue :outer;
                        }
                        mbarrier.wait(.cta, &full[idx1], p1);
                    }

                    finishFastStep(
                        pre_pairs,
                        scale_log2,
                        is_lane0,
                        lanes,
                        softmax,
                        previous_scaled_max,
                        output,
                        idx2,
                        idx1,
                        v_tile0,
                        tail0_b0,
                        tail0_b1,
                        scores0,
                        &prev_probs,
                        &k_b0,
                        &k_b1,
                    );
                    trace.end(.pv_mma);
                    trace.end(.output);

                    // --- Sub-iteration 1: prev=idx0, cur=(idx1,p1), pf=(idx2,p2) ---
                    trace.begin(.scores);
                    trace.begin(.qk_mma);
                    const scores1 = qkScoresPrefetched(query, k_tile1, lanes.k, k_b0, k_b1, 4, prev_probs, softmax.rest_sum);
                    trace.end(.qk_mma);
                    trace.end(.scores);

                    trace.begin(.output);
                    trace.begin(.pv_mma);
                    accumulateKStepRange(output, prev_probs[0], v_tile1, lanes.v, 0, 0, pre_pairs);
                    const max1 = blockMax(softmax.row_max, scores1);
                    const scaled_max1 =
                        @select(f32, max1 != minus_inf, max1 * scale, @as(fragments.RowPair, @splat(0)));
                    const exponent1 = previous_scaled_max - scaled_max1;
                    const raise_max1 = exponent1 < threshold;
                    const new_max1 = raise_max1 & (max1 != minus_inf);

                    var pf_parity1 = mbarrier.phaseParity(p2);
                    asm volatile (""
                        : [p] "+r" (pf_parity1),
                        : [dep] "f" (max1[0]),
                    );
                    const next_ready1 = full[idx2].tryWaitPhase(pf_parity1, null, null);
                    const slow1 = nvptx.voteSync(.any, @reduce(.Or, new_max1) or !next_ready1, .all);
                    const tail1_b0 = nvptx.ldmatrix(.x4, true, lanes.v.chunk(v_tile1, 0, pre_pairs * 2));
                    const tail1_b1 = nvptx.ldmatrix(.x4, true, lanes.v.chunk(v_tile1, 0, (pre_pairs + 1) * 2));

                    if (slow1) {
                        @branchHint(.unlikely);
                        if (nvptx.voteSync(.any, @reduce(.Or, new_max1), .all)) {
                            finishSlowRaise(
                                true,
                                pre_pairs,
                                scale_log2,
                                true,
                                is_lane0,
                                lanes,
                                softmax,
                                output,
                                idx0,
                                idx2,
                                p2,
                                v_tile1,
                                tail1_b0,
                                tail1_b1,
                                scores1,
                                max1,
                                scaled_max1,
                                previous_scaled_max,
                                exponent1,
                                raise_max1,
                                &prev_probs,
                                &k_b0,
                                &k_b1,
                            );
                            trace.end(.pv_mma);
                            trace.end(.output);
                            prev_v = .{ .index = idx1, .phase = p1 };
                            position.* = .{ .index = idx2, .phase = p2 };
                            rem -= 2;
                            continue :outer;
                        }
                        mbarrier.wait(.cta, &full[idx2], p2);
                    }

                    finishFastStep(
                        pre_pairs,
                        scale_log2,
                        is_lane0,
                        lanes,
                        softmax,
                        previous_scaled_max,
                        output,
                        idx0,
                        idx2,
                        v_tile1,
                        tail1_b0,
                        tail1_b1,
                        scores1,
                        &prev_probs,
                        &k_b0,
                        &k_b1,
                    );
                    trace.end(.pv_mma);
                    trace.end(.output);

                    // --- Sub-iteration 2: prev=idx1, cur=(idx2,p2), pf=more2?(idx0,p3):(idx2,p2) ---
                    const more2 = rem > 3;
                    const pf_pair2 = if (more2) idx0 else idx2;
                    const pf_phase2 = if (more2) p3 else p2;
                    trace.begin(.scores);
                    trace.begin(.qk_mma);
                    const scores2 = qkScoresPrefetched(query, k_tile2, lanes.k, k_b0, k_b1, 4, prev_probs, softmax.rest_sum);
                    trace.end(.qk_mma);
                    trace.end(.scores);

                    trace.begin(.output);
                    trace.begin(.pv_mma);
                    accumulateKStepRange(output, prev_probs[0], v_tile2, lanes.v, 0, 0, pre_pairs);
                    const max2 = blockMax(softmax.row_max, scores2);
                    const scaled_max2 =
                        @select(f32, max2 != minus_inf, max2 * scale, @as(fragments.RowPair, @splat(0)));
                    const exponent2 = previous_scaled_max - scaled_max2;
                    const raise_max2 = exponent2 < threshold;
                    const new_max2 = raise_max2 & (max2 != minus_inf);

                    var pf_parity2 = mbarrier.phaseParity(pf_phase2);
                    asm volatile (""
                        : [p] "+r" (pf_parity2),
                        : [dep] "f" (max2[0]),
                    );
                    const next_ready2 = full[pf_pair2].tryWaitPhase(pf_parity2, null, null);
                    const slow2 = nvptx.voteSync(.any, @reduce(.Or, new_max2) or !next_ready2, .all);
                    const tail2_b0 = nvptx.ldmatrix(.x4, true, lanes.v.chunk(v_tile2, 0, pre_pairs * 2));
                    const tail2_b1 = nvptx.ldmatrix(.x4, true, lanes.v.chunk(v_tile2, 0, (pre_pairs + 1) * 2));

                    if (slow2) {
                        @branchHint(.unlikely);
                        if (nvptx.voteSync(.any, @reduce(.Or, new_max2), .all)) {
                            finishSlowRaise(
                                false,
                                pre_pairs,
                                scale_log2,
                                more2,
                                is_lane0,
                                lanes,
                                softmax,
                                output,
                                idx1,
                                pf_pair2,
                                pf_phase2,
                                v_tile2,
                                tail2_b0,
                                tail2_b1,
                                scores2,
                                max2,
                                scaled_max2,
                                previous_scaled_max,
                                exponent2,
                                raise_max2,
                                &prev_probs,
                                &k_b0,
                                &k_b1,
                            );
                            trace.end(.pv_mma);
                            trace.end(.output);
                            prev_v = .{ .index = idx2, .phase = p2 };
                            position.* = .{ .index = idx0, .phase = p3 };
                            rem -= 3;
                            continue :outer;
                        }
                        mbarrier.wait(.cta, &full[pf_pair2], pf_phase2);
                    }

                    finishFastStep(
                        pre_pairs,
                        scale_log2,
                        is_lane0,
                        lanes,
                        softmax,
                        previous_scaled_max,
                        output,
                        idx1,
                        pf_pair2,
                        v_tile2,
                        tail2_b0,
                        tail2_b1,
                        scores2,
                        &prev_probs,
                        &k_b0,
                        &k_b1,
                    );
                    trace.end(.pv_mma);
                    trace.end(.output);
                    p0 = p3;
                    rem -= 3;
                }
                prev_v = .{ .index = idx2, .phase = p0 ^ flip2 };
                position.* = .{ .index = idx0, .phase = p0 };
                break :outer;
            }
            while (rem > 0) {
                const cur = position.*;
                const more = rem > 1;
                const next_p = cur.next();
                const pf = if (more) next_p else cur;
                const v_tile = slot(prev_v.index * 2 + 1);
                const previous_scaled_max = softmax.row_max * scale;

                trace.begin(.scores);
                trace.begin(.qk_mma);
                const scores = qkScoresPrefetched(
                    query,
                    slot(cur.index * 2),
                    lanes.k,
                    k_b0,
                    k_b1,
                    null,
                    prev_probs,
                    softmax.rest_sum,
                );
                trace.end(.qk_mma);
                trace.end(.scores);

                trace.begin(.output);
                trace.begin(.pv_mma);
                accumulateKStepRange(output, prev_probs[0], v_tile, lanes.v, 0, 0, pre_pairs);
                const max = blockMax(softmax.row_max, scores);
                const scaled_max =
                    @select(f32, max != minus_inf, max * scale, @as(fragments.RowPair, @splat(0)));
                const exponent = previous_scaled_max - scaled_max;
                const raise_max = exponent < threshold;
                const new_max = raise_max & (max != minus_inf);

                var pf_parity = mbarrier.phaseParity(pf.phase);
                asm volatile (""
                    : [p] "+r" (pf_parity),
                    : [dep] "f" (max[0]),
                );
                const next_ready = full[pf.index].tryWaitPhase(pf_parity, null, null);
                const slow = nvptx.voteSync(.any, @reduce(.Or, new_max) or !next_ready, .all);
                const tail_b0 = nvptx.ldmatrix(.x4, true, lanes.v.chunk(v_tile, 0, pre_pairs * 2));
                const tail_b1 = nvptx.ldmatrix(.x4, true, lanes.v.chunk(v_tile, 0, (pre_pairs + 1) * 2));

                if (slow) {
                    @branchHint(.unlikely);
                    if (nvptx.voteSync(.any, @reduce(.Or, new_max), .all)) {
                        finishSlowRaise(
                            false,
                            pre_pairs,
                            scale_log2,
                            more,
                            is_lane0,
                            lanes,
                            softmax,
                            output,
                            prev_v.index,
                            pf.index,
                            pf.phase,
                            v_tile,
                            tail_b0,
                            tail_b1,
                            scores,
                            max,
                            scaled_max,
                            previous_scaled_max,
                            exponent,
                            raise_max,
                            &prev_probs,
                            &k_b0,
                            &k_b1,
                        );
                        trace.end(.pv_mma);
                        trace.end(.output);
                        prev_v = cur;
                        position.advance();
                        rem -= 1;
                        continue;
                    }
                    mbarrier.wait(.cta, &full[pf.index], pf.phase);
                }

                finishFastStep(
                    pre_pairs,
                    scale_log2,
                    is_lane0,
                    lanes,
                    softmax,
                    previous_scaled_max,
                    output,
                    prev_v.index,
                    pf.index,
                    v_tile,
                    tail_b0,
                    tail_b1,
                    scores,
                    &prev_probs,
                    &k_b0,
                    &k_b1,
                );
                trace.end(.pv_mma);
                trace.end(.output);
                prev_v = cur;
                position.advance();
                rem -= 1;
            }

            // Epilogue: V for the final unmasked block is already resident from its pair wait.
            const last_v_tile = slot(prev_v.index * 2 + 1);
            trace.begin(.output);
            trace.begin(.pv_mma);
            inline for (0..block_n / 16) |k_step| {
                accumulateKStepRange(
                    output,
                    prev_probs[k_step],
                    last_v_tile,
                    lanes.v,
                    k_step,
                    0,
                    row_chunks / 2,
                );
            }
            trace.end(.pv_mma);
            if (is_lane0) _ = empty[prev_v.index].arrive();
            trace.end(.output);
        }

        fn process(
            params: Params,
            work: Work,
            work_index: u32,
            position: *PairRing,
            trace: *Trace,
        ) void {
            const warp = thread.warp();
            const init_rows: Rows64 = .init(work, block_m);
            var cursor: Cursor = .init(params, work, init_rows.token(0), init_rows.tokenCount());
            if (work.num_splits > 1) {
                const first_n_block, const n_blocks = work.splitNBlocks(block_m, block_n);
                cursor.skip(params, first_n_block);
                cursor.limit(n_blocks);
            }
            const has_rows = warp * 16 < init_rows.count;
            trace.begin(.load_q);
            const q_pair = position.*;
            mbarrier.wait(.cta, &full[q_pair.index], q_pair.phase);
            const q_slot = q_pair.index * 2 + @intFromBool(warp >= consumer_warps / 2);
            const query: Query = if (has_rows and cursor.valid()) loadQuery(
                slot(q_slot),
                (warp % (consumer_warps / 2)) * 16,
            ) else undefined;
            nvptx.barWarpSync(.all);
            releasePair(q_pair.index);
            position.advance();
            trace.end(.load_q);
            const lanes: Lanes = .init();
            var softmax = Online.init();
            var output: Output = @splat(@splat(0));
            if (comptime layout.overlapsScores(head_dim)) {
                if (cursor.valid()) {
                    var current: Scored = .init(&cursor, init_rows, query, position.*, lanes, has_rows);
                    while (true) {
                        const v_pair = position.*;
                        position.advance();
                        cursor.advance(params);
                        const has_next = cursor.valid();
                        const upcoming: Scored = if (has_next)
                            .init(&cursor, init_rows, query, position.*, lanes, has_rows)
                        else
                            undefined;
                        if (current.computes) {
                            if (current.masked) {
                                const row = warp * 16 + thread.lane() / 4;
                                forward.maskScores(
                                    &current.scores,
                                    current.block_info,
                                    current.first_column,
                                    init_rows,
                                    row,
                                );
                            }
                            const step = Online.orderedStep(
                                &softmax,
                                .in_branch,
                                current.scores,
                                params.softmax_scale_log2,
                            );
                            accumulateOutput(&output, step, slot(v_pair.index * 2 + 1), lanes.v);
                        }
                        releasePair(v_pair.index);
                        if (!has_next) break;
                        current = upcoming;
                    }
                }
            } else {
                var done = false;
                while (!done and cursor.valid()) {
                    const n_start = cursor.n_block;
                    const n_end = cursor.n_block_max;
                    if (!has_rows) {
                        var rem = n_end - n_start;
                        while (rem > 0) : (rem -= 1) {
                            const pair = position.*;
                            mbarrier.wait(.cta, &full[pair.index], pair.phase);
                            releasePair(pair.index);
                            position.advance();
                        }
                    } else {
                        const unmasked_start, const unmasked_end =
                            cursor.block_info.unmaskedBlocks(cursor.col_limit_bounds, block_n);
                        const mid_begin = std.math.clamp(unmasked_start, n_start, n_end);
                        const mid_end = std.math.clamp(unmasked_end, mid_begin, n_end);
                        var n = n_start;
                        var mask_end = if (mid_begin < mid_end) mid_begin else n_end;
                        var unmasked_count = mid_end - mid_begin;
                        while (true) {
                            if (n < mask_end) {
                                const run_rows: Rows64 = .init(
                                    published[work_index].work,
                                    block_m,
                                );
                                while (n < mask_end) : (n += 1) {
                                    stepMasked(
                                        params,
                                        cursor.block_info,
                                        n,
                                        run_rows,
                                        query,
                                        lanes,
                                        &softmax,
                                        &output,
                                        position,
                                        trace,
                                    );
                                }
                            }
                            if (unmasked_count == 0) break;
                            const no_more_runs = cursor.n_block_budget == 0 or blk: {
                                const record = attn.inter_seq_table.SequenceRecord.at(
                                    params.sequence_records,
                                    cursor.sequence,
                                );
                                if (cursor.next_run < record.key_run_count) break :blk false;
                                const search_from = if (cursor.next_run == record.key_run_count)
                                    record.resume_from
                                else
                                    cursor.search_from;
                                break :blk search_from >= params.num_sequences;
                            };
                            const has_more = (mid_end < n_end) or !no_more_runs;
                            if (has_more) {
                                nvptx.barWarpSync(.all);
                                if (thread.lane() == 0) {
                                    warp_cursor[warp] = .{
                                        .next_run = cursor.next_run,
                                        .search_from = cursor.search_from,
                                        .n_block_budget = cursor.n_block_budget,
                                        .seqlen_k = cursor.block_info.seqlen_k,
                                        .window_size_left = cursor.block_info.window_size_left,
                                        .window_size_right = cursor.block_info.window_size_right,
                                        .mid_end = mid_end,
                                        .n_block_max = n_end,
                                    };
                                }
                                nvptx.barWarpSync(.all);
                            }
                            runUnmasked(
                                params,
                                unmasked_count,
                                query,
                                lanes,
                                &softmax,
                                &output,
                                position,
                                trace,
                            );
                            if (!has_more) {
                                done = true;
                                break;
                            }
                            const saved = warp_cursor[warp];
                            const saved_work = published[work_index].work;
                            const saved_rows: Rows64 = .init(saved_work, block_m);
                            cursor = .{
                                .sequence = saved_work.tile.batch,
                                .next_run = saved.next_run,
                                .search_from = saved.search_from,
                                .run_first_key = 0,
                                .block_info = .{
                                    .first_row = saved_rows.token(0),
                                    .row_count = saved_rows.tokenCount(),
                                    .seqlen_q = saved_work.summary.rows,
                                    .seqlen_k = saved.seqlen_k,
                                    .window_size_left = saved.window_size_left,
                                    .window_size_right = saved.window_size_right,
                                },
                                .col_limit_bounds = undefined,
                                .n_block = saved.mid_end,
                                .n_block_max = saved.n_block_max,
                                .n_block_budget = saved.n_block_budget,
                            };
                            n = saved.mid_end;
                            mask_end = saved.n_block_max;
                            unmasked_count = 0;
                        }
                        if (done) break;
                    }
                    cursor.n_block = cursor.n_block_max - 1;
                    cursor.advance(params);
                }
            }
            const out_work = if (comptime !layout.overlapsScores(head_dim))
                published[work_index].work
            else
                work;
            const out_rows: Rows64 = if (comptime !layout.overlapsScores(head_dim))
                .init(out_work, block_m)
            else
                init_rows;
            if (out_work.num_splits > 1) {
                if (!combineSplits(
                    params,
                    &softmax,
                    &output,
                    out_work.split_idx,
                    out_work.num_splits,
                    out_work.split_block,
                    trace,
                )) return;
            }
            trace.begin(.store);
            if (warp * 16 < out_rows.count) {
                storeOutput(params, softmax, output, out_rows, warp * 16);
            }
            trace.end(.store);
        }

        inline fn finalizeFast(softmax: Online, scale_log2: f32) Online.Finalized {
            const rest_sum = fragments.quadAllreduce(.sum, softmax.rest_sum);
            const non_empty_row = softmax.row_max != @as(fragments.RowPair, @splat(-std.math.inf(f32)));
            const scale: fragments.RowPair = @splat(scale_log2);
            const ln2: fragments.RowPair = @splat(std.math.ln2);
            const scaled_max = softmax.row_max * scale;
            const residual = @mulAdd(fragments.RowPair, softmax.row_max, scale, -scaled_max);
            const row_sum = fragments.exp2(residual) + rest_sum;
            const log2_sum: fragments.RowPair = .{
                fragments.log2Sum(residual[0], rest_sum[0], row_sum[0]),
                fragments.log2Sum(residual[1], rest_sum[1], row_sum[1]),
            };
            const log_sum_exp = (scaled_max + log2_sum) * ln2;
            const inv_sum: fragments.RowPair = .{
                nvptx.math.rcpApproxF32(true, row_sum[0]),
                nvptx.math.rcpApproxF32(true, row_sum[1]),
            };
            return .{
                .row_scale = @select(f32, non_empty_row, inv_sum, @as(fragments.RowPair, @splat(0))),
                .lse = @select(
                    f32,
                    non_empty_row,
                    log_sum_exp,
                    @as(fragments.RowPair, @splat(-std.math.inf(f32))),
                ),
            };
        }

        inline fn packOutputGroup(
            output: Output,
            comptime group: usize,
            comptime row_half: usize,
            row_scale: f32,
            quad: u32,
        ) @Vector(4, u32) {
            var p: [4]u32 = undefined;
            inline for (0..4) |k| {
                const fragment = output[group * 4 + k];
                p[k] = @backingInt(nvptx.Bf16x2.fromF32(
                    fragment[row_half * 2] * row_scale,
                    fragment[row_half * 2 + 1] * row_scale,
                ));
            }
            const d0 = if ((quad & 1) == 0) p[1] else p[0];
            const e0 = hw_base.warp.shuffleXor(d0, 1);
            const a0 = if ((quad & 1) == 0) p[0] else e0;
            const a1 = if ((quad & 1) == 0) e0 else p[1];
            const d2 = if ((quad & 1) == 0) p[3] else p[2];
            const e2 = hw_base.warp.shuffleXor(d2, 1);
            const a2 = if ((quad & 1) == 0) p[2] else e2;
            const a3 = if ((quad & 1) == 0) e2 else p[3];
            const s0 = if ((quad & 2) == 0) a2 else a0;
            const s1 = if ((quad & 2) == 0) a3 else a1;
            const r0 = hw_base.warp.shuffleXor(s0, 2);
            const r1 = hw_base.warp.shuffleXor(s1, 2);
            return if ((quad & 2) == 0)
                .{ a0, a1, r0, r1 }
            else
                .{ r0, r1, a2, a3 };
        }

        fn storeOutput(
            params: Params,
            softmax: Online,
            output: Output,
            rows: Rows64,
            first_row: u32,
        ) void {
            const finalized = finalizeFast(softmax, params.softmax_scale_log2);
            const lane = thread.lane();
            const quad = lane % 4;
            const aligned16 = (params.o & 15) == 0 and
                (params.o_row_stride & 7) == 0 and
                (params.o_head_stride & 7) == 0 and
                (output.len % 4) == 0;
            const full_warp = first_row + 16 <= rows.count;
            const lse: [*]addrspace(.global) f32 = @ptrFromInt(params.lse);

            if (aligned16 and full_warp) {
                const row0 = first_row + lane / 4;
                const row1 = row0 + 8;
                const off0 = rows.offset(row0, params.o_row_stride, params.o_head_stride);
                const ptr0 = params.o + (off0 + quad * 8) * 2;
                const ptr1 = if (!packs)
                    ptr0 + params.o_row_stride * 16
                else
                    params.o + (rows.offset(row1, params.o_row_stride, params.o_head_stride) + quad * 8) * 2;
                const chunks0: [*]addrspace(.global) @Vector(4, u32) = @ptrFromInt(ptr0);
                const chunks1: [*]addrspace(.global) @Vector(4, u32) = @ptrFromInt(ptr1);

                inline for (0..output.len / 4) |group| {
                    const c0 = packOutputGroup(output, group, 0, finalized.row_scale[0], quad);
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &chunks0[group * 4], c0);
                }
                inline for (0..output.len / 4) |group| {
                    const c1 = packOutputGroup(output, group, 1, finalized.row_scale[1], quad);
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &chunks1[group * 4], c1);
                }
                const idx0 = rows.headOf(row0) * params.lse_head_stride +
                    rows.first_query + rows.token(row0);
                const idx1 = if (!packs)
                    idx0 + 8
                else
                    rows.headOf(row1) * params.lse_head_stride +
                        rows.first_query + rows.token(row1);
                const lse0 = &lse[idx0];
                const lse1 = &lse[idx1];
                if (quad == 0) {
                    lse0.* = finalized.lse[0];
                    lse1.* = finalized.lse[1];
                }
            } else {
                @branchHint(.unlikely);
                inline for (.{ 0, 1 }) |row_half| {
                    const row = first_row + lane / 4 + row_half * 8;
                    const in_range = row < rows.count;
                    const offset = if (in_range) rows.offset(row, params.o_row_stride, params.o_head_stride) else 0;
                    if (aligned16) {
                        const row_ptr = params.o + (offset + quad * 8) * 2;
                        const out_chunks: [*]addrspace(.global) @Vector(4, u32) = @ptrFromInt(row_ptr);
                        inline for (0..output.len / 4) |group| {
                            const chunk = packOutputGroup(output, group, row_half, finalized.row_scale[row_half], quad);
                            if (in_range) {
                                nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &out_chunks[group * 4],
                                    chunk,
                                );
                            }
                        }
                    } else if (in_range) {
                        const o: [*]addrspace(.global) u32 = @ptrFromInt(params.o);
                        inline for (output, 0..) |fragment, n_tile| {
                            const column = n_tile * 8 + quad * 2;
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
                    if (in_range and quad == 0) {
                        const index = rows.headOf(row) * params.lse_head_stride +
                            rows.first_query + rows.token(row);
                        lse[index] = finalized.lse[row_half];
                    }
                }
            }
        }

        fn combineSplits(
            params: Params,
            softmax: *Online,
            output: *Output,
            split_idx_arg: u32,
            num_splits: u32,
            split_block: u32,
            trace: *Trace,
        ) bool {
            trace.begin(.combine);
            defer trace.end(.combine);
            const OAccum = [output.len + 1][threads]Accumulator;
            const o_accum: [*]addrspace(.global) OAccum = @ptrFromInt(params.o_accum);
            const first_split = split_block * num_splits;
            const own = &o_accum[first_split + split_idx_arg];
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
            nvptx.barrierSyncAligned(consumer_barrier, consumer_threads);
            if (id == 0) {
                const split_counters: [*]addrspace(.global) u32 = @ptrFromInt(params.o_accum +
                    @as(u64, params.o_accum_splits) * @sizeOf(OAccum));
                arrived_splits =
                    nvptx.atom(.gpu, .monotonic, .add, &split_counters[split_block], 1);
            }
            nvptx.barrierSyncAligned(consumer_barrier, consumer_threads);
            if (arrived_splits + 1 < num_splits) return false;
            nvptx.fence(.seq_cst, .gpu);
            const loading: nvptx.cache.LoadCaching = .{ .operator = .cache_global_level };
            softmax.* = .init();
            output.* = @splat(@splat(0));
            for (0..num_splits) |split_idx| {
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
    };
}
