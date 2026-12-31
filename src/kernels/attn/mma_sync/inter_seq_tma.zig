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

        const WarpState = struct {
            works: WorkRing,
            cursor: SavedCursor,
        };

        var full: [slots]Mbarrier addrspace(.shared) = undefined;
        var empty: [slots]Mbarrier addrspace(.shared) = undefined;
        var work_full: [work_slots]Mbarrier addrspace(.shared) = undefined;
        var work_empty: [work_slots]Mbarrier addrspace(.shared) = undefined;
        var published: [work_slots]Published addrspace(.shared) = undefined;
        var warp_state: [if (layout.overlapsScores(head_dim)) 0 else consumer_warps]WarpState addrspace(.shared) = undefined;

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
                nvptx.barWarpSync(.all);
            } else {
                asm volatile (std.fmt.comptimePrint(
                        "setmaxnreg.inc.sync.aligned.u32 {d};",
                        .{layout.consumer_registers},
                    ));
                consume(params, &trace);
            }
            nvptx.barrierSyncAligned(.work_group, null);
            if (!clc and thread.id() == 0) forward.TileCountSemaphore.finishCta(params);
        }

        fn issueSlot(index: u32, phase: u32, map: *const tma.TensorMap, head: u32, row: u32) void {
            mbarrier.wait(.cta, &empty[index], phase ^ 1);
            _ = full[index].arriveExpectTx(slot_bytes);
            Rows.copyTile(slot(index), map, &full[index], head, row, 0);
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
                issueSlot(ring.index * 2, ring.phase, args.q, rows.head, q_token);
                issueSlot(ring.index * 2 + 1, ring.phase, args.q, rows.head, q_token + q_half_tokens);
                ring.advance();
                var cursor: Cursor = .init(params, work, rows.token(0), rows.tokenCount());
                if (work.num_splits > 1) {
                    const first_n_block, const n_blocks = work.splitNBlocks(block_m, block_n);
                    cursor.skip(params, first_n_block);
                    cursor.limit(n_blocks);
                }
                while (cursor.valid()) {
                    const first_key = cursor.firstKey();
                    issueSlot(ring.index * 2, ring.phase, args.k, kv_head, first_key);
                    issueSlot(ring.index * 2 + 1, ring.phase, args.v, kv_head, first_key);
                    ring.advance();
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

        fn releaseSlot(index: u32) void {
            if (thread.lane() == 0) _ = empty[index].arrive();
        }

        fn consume(params: Params, trace: *Trace) void {
            var position: PairRing = .{};
            var works: WorkRing = .{};
            const warp = thread.warp();
            while (true) {
                trace.begin(.get_next_work);
                mbarrier.wait(.cta, &work_full[works.index], works.phase);
                const entry = published[works.index];
                if (comptime layout.overlapsScores(head_dim)) {
                    nvptx.barWarpSync(.all);
                    if (thread.lane() == 0) _ = work_empty[works.index].arrive();
                    works.advance();
                } else {
                    if (thread.lane() == 0) warp_state[warp].works = works;
                    nvptx.barWarpSync(.all);
                }
                trace.end(.get_next_work);
                if (!entry.valid) break;
                trace.begin(.tile);
                process(params, entry.work, &position, trace);
                trace.end(.tile);
                if (comptime !layout.overlapsScores(head_dim)) {
                    works = warp_state[warp].works;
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
                const k_index = pair.index * 2;
                mbarrier.wait(.cta, &full[k_index], pair.phase);
                const masked = cursor.needsMask();
                var scored: Scored = .{
                    .scores = undefined,
                    .computes = has_rows and (!masked or sees(cursor, rows)),
                    .masked = masked,
                    .block_info = cursor.block_info,
                    .first_column = cursor.n_block * block_n,
                };
                if (scored.computes) scored.scores = qkScores(query, slot(k_index), lanes.k);
                releaseSlot(k_index);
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
            var m0 = row_max;
            var m1 = row_max;
            inline for (0..block_n / 16) |pair| {
                const a = scores[2 * pair];
                const b = scores[2 * pair + 1];
                m0 = @max(m0, @max(fragments.RowPair{ a[0], a[2] }, fragments.RowPair{ a[1], a[3] }));
                m1 = @max(m1, @max(fragments.RowPair{ b[0], b[2] }, fragments.RowPair{ b[1], b[3] }));
            }
            return fragments.quadAllreduce(.max, @max(m0, m1));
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
            mbarrier.wait(.cta, &full[k_index], pair.phase);
            trace.end(.wait_k);
            if (seesBlock(block_info, n_block, rows)) {
                trace.begin(.qk_mma);
                var scores = qkScores(query, slot(k_index), lanes.k);
                trace.end(.qk_mma);
                const first_column = n_block * block_n;
                const row = thread.warp() * 16 + thread.lane() / 4;
                forward.maskScores(&scores, block_info, first_column, rows, row);
                releaseSlot(k_index);
                trace.end(.scores);
                trace.begin(.softmax);
                const step = softmax.orderedStep(.in_branch, scores, params.softmax_scale_log2);
                trace.end(.softmax);
                trace.begin(.output);
                trace.begin(.wait_v);
                mbarrier.wait(.cta, &full[v_index], pair.phase);
                trace.end(.wait_v);
                trace.begin(.pv_mma);
                accumulateOutput(output, step, slot(v_index), lanes.v);
                trace.end(.pv_mma);
                trace.end(.output);
            } else {
                releaseSlot(k_index);
                trace.end(.scores);
                trace.begin(.wait_v);
                mbarrier.wait(.cta, &full[v_index], pair.phase);
                trace.end(.wait_v);
            }
            releaseSlot(v_index);
            position.advance();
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
            comptime std.debug.assert(row_chunks / 2 >= 6 and block_n / 16 == 4);
            const scale_log2 = params.softmax_scale_log2;
            const scale: fragments.RowPair = @splat(scale_log2);
            const scale4: Accumulator = @splat(scale_log2);
            const minus_inf: fragments.RowPair = @splat(-std.math.inf(f32));
            const threshold: fragments.RowPair = @splat(-fragments.rescale_threshold);
            const half_pairs = row_chunks / 4;

            // Prologue: score and softmax the first unmasked block; defer its PV into the loop.
            var prev_v = position.*;
            position.advance();
            var prev_probs: Online.Probabilities = undefined;
            var prev_scale: fragments.RowPair = undefined;
            var prev_rescale: bool = false;
            {
                const k0 = prev_v.index * 2;
                trace.begin(.scores);
                trace.begin(.wait_k);
                mbarrier.wait(.cta, &full[k0], prev_v.phase);
                trace.end(.wait_k);
                trace.begin(.qk_mma);
                const s0 = qkScores(query, slot(k0), lanes.k);
                trace.end(.qk_mma);
                releaseSlot(k0);
                trace.end(.scores);
                trace.begin(.softmax);
                const step0 = softmax.orderedStep(.in_branch, s0, scale_log2);
                trace.end(.softmax);
                prev_probs = step0.probabilities;
                prev_scale = .{ step0.row_scale[0], step0.row_scale[2] };
                prev_rescale = step0.should_rescale;
            }

            // Steady-state loop: QK_i then PV_{i-1} overlapped with Softmax_i.
            var rem = count - 1;
            while (rem > 0) : (rem -= 1) {
                const cur = position.*;
                const k_index = cur.index * 2;
                trace.begin(.scores);
                trace.begin(.wait_k);
                mbarrier.wait(.cta, &full[k_index], cur.phase);
                trace.end(.wait_k);
                trace.begin(.qk_mma);
                const scores = qkScores(query, slot(k_index), lanes.k);
                trace.end(.qk_mma);
                releaseSlot(k_index);
                trace.end(.scores);

                const v_index = prev_v.index * 2 + 1;
                trace.begin(.output);
                trace.begin(.wait_v);
                mbarrier.wait(.cta, &full[v_index], prev_v.phase);
                trace.end(.wait_v);
                trace.begin(.pv_mma);
                const v_tile = slot(v_index);
                if (prev_rescale) {
                    const row_scale: Accumulator = .{
                        prev_scale[0], prev_scale[0], prev_scale[1], prev_scale[1],
                    };
                    inline for (output) |*fragment| fragment.* *= row_scale;
                }

                // k_step = 0 of PV_{i-1} interleaved with blockMax + raise of S_i.
                accumulateKStepRange(output, prev_probs[0], v_tile, lanes.v, 0, 0, half_pairs);
                const max = blockMax(softmax.row_max, scores);
                accumulateKStepRange(
                    output,
                    prev_probs[0],
                    v_tile,
                    lanes.v,
                    0,
                    half_pairs,
                    row_chunks / 2,
                );

                const scaled_max =
                    @select(f32, max != minus_inf, max * scale, @as(fragments.RowPair, @splat(0)));
                const previous_scaled_max = softmax.row_max * scale;
                const exponent = previous_scaled_max - scaled_max;
                const raise_max = exponent < threshold;
                const new_max = raise_max & (max != minus_inf);
                const raised = nvptx.voteSync(.any, @reduce(.Or, new_max), .all);
                const offset = @select(f32, raise_max, scaled_max, previous_scaled_max);

                if (raised) {
                    inline for (1..block_n / 16) |k_step| {
                        accumulateKStepRange(
                            output,
                            prev_probs[k_step],
                            v_tile,
                            lanes.v,
                            k_step,
                            0,
                            row_chunks / 2,
                        );
                    }
                    releaseSlot(v_index);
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
                    prev_probs = Online.pack(exponentiated.values);
                    prev_scale = .{ exponentiated.row_scale[0], exponentiated.row_scale[2] };
                    prev_rescale = exponentiated.should_rescale;
                } else {
                    const offsets: Accumulator = .{ offset[0], offset[0], offset[1], offset[1] };
                    var block_sum: fragments.RowPair = @splat(0);
                    var next_probs: Online.Probabilities = undefined;

                    // k_step = 1 of PV_{i-1} hides expPack for S_i[0..4].
                    accumulateKStepRange(output, prev_probs[1], v_tile, lanes.v, 1, 0, half_pairs);
                    next_probs[0] = expPack(scores[0], scores[1], scale4, offsets, &block_sum);
                    accumulateKStepRange(
                        output,
                        prev_probs[1],
                        v_tile,
                        lanes.v,
                        1,
                        half_pairs,
                        half_pairs + 2,
                    );
                    next_probs[1] = expPack(scores[2], scores[3], scale4, offsets, &block_sum);
                    accumulateKStepRange(
                        output,
                        prev_probs[1],
                        v_tile,
                        lanes.v,
                        1,
                        half_pairs + 2,
                        row_chunks / 2,
                    );

                    // k_step = 2 of PV_{i-1} hides expPack for S_i[4..8].
                    accumulateKStepRange(output, prev_probs[2], v_tile, lanes.v, 2, 0, half_pairs);
                    next_probs[2] = expPack(scores[4], scores[5], scale4, offsets, &block_sum);
                    accumulateKStepRange(
                        output,
                        prev_probs[2],
                        v_tile,
                        lanes.v,
                        2,
                        half_pairs,
                        half_pairs + 2,
                    );
                    next_probs[3] = expPack(scores[6], scores[7], scale4, offsets, &block_sum);
                    accumulateKStepRange(
                        output,
                        prev_probs[2],
                        v_tile,
                        lanes.v,
                        2,
                        half_pairs + 2,
                        row_chunks / 2,
                    );

                    // k_step = 3 of PV_{i-1}: pure HMMA/LDSM absorbs any remaining MUFU/F2FP tail.
                    accumulateKStepRange(
                        output,
                        prev_probs[3],
                        v_tile,
                        lanes.v,
                        3,
                        0,
                        row_chunks / 2,
                    );

                    releaseSlot(v_index);
                    softmax.rest_sum += block_sum;
                    prev_probs = next_probs;
                    prev_rescale = false;
                }
                trace.end(.pv_mma);
                trace.end(.output);
                prev_v = cur;
                position.advance();
            }

            // Epilogue: finish PV for the final unmasked block.
            const last_v = prev_v.index * 2 + 1;
            trace.begin(.output);
            trace.begin(.wait_v);
            mbarrier.wait(.cta, &full[last_v], prev_v.phase);
            trace.end(.wait_v);
            trace.begin(.pv_mma);
            const last_step: Online.Step = .{
                .row_scale = .{ prev_scale[0], prev_scale[0], prev_scale[1], prev_scale[1] },
                .should_rescale = prev_rescale,
                .probabilities = prev_probs,
            };
            accumulateOutput(output, last_step, slot(last_v), lanes.v);
            trace.end(.pv_mma);
            releaseSlot(last_v);
            trace.end(.output);
        }

        fn process(
            params: Params,
            work: Work,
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
            const q0_index = q_pair.index * 2;
            const q1_index = q0_index + 1;
            mbarrier.wait(.cta, &full[q0_index], q_pair.phase);
            mbarrier.wait(.cta, &full[q1_index], q_pair.phase);
            const q_slot = if (warp < consumer_warps / 2) q0_index else q1_index;
            const query: Query = if (has_rows and cursor.valid()) loadQuery(
                slot(q_slot),
                (warp % (consumer_warps / 2)) * 16,
            ) else undefined;
            nvptx.barWarpSync(.all);
            releaseSlot(q0_index);
            releaseSlot(q1_index);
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
                        const v_index = v_pair.index * 2 + 1;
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
                            const step = Online.step(&softmax, current.scores, params.softmax_scale_log2);
                            mbarrier.wait(.cta, &full[v_index], v_pair.phase);
                            accumulateOutput(&output, step, slot(v_index), lanes.v);
                        } else mbarrier.wait(.cta, &full[v_index], v_pair.phase);
                        releaseSlot(v_index);
                        if (!has_next) break;
                        current = upcoming;
                    }
                }
            } else {
                while (cursor.valid()) {
                    const n_start = cursor.n_block;
                    const n_end = cursor.n_block_max;
                    if (!has_rows) {
                        var rem = n_end - n_start;
                        while (rem > 0) : (rem -= 1) {
                            const pair = position.*;
                            const k_index = pair.index * 2;
                            mbarrier.wait(.cta, &full[k_index], pair.phase);
                            releaseSlot(k_index);
                            mbarrier.wait(.cta, &full[k_index + 1], pair.phase);
                            releaseSlot(k_index + 1);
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
                            while (n < mask_end) : (n += 1) {
                                const run_rows: Rows64 = .init(
                                    published[warp_state[warp].works.index].work,
                                    block_m,
                                );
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
                            if (unmasked_count == 0) break;
                            nvptx.barWarpSync(.all);
                            if (thread.lane() == 0) {
                                warp_state[warp].cursor = .{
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
                            const saved = warp_state[warp].cursor;
                            const saved_work = published[warp_state[warp].works.index].work;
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
                    }
                    cursor.n_block = cursor.n_block_max - 1;
                    cursor.advance(params);
                }
            }
            const out_work = if (comptime !layout.overlapsScores(head_dim))
                published[warp_state[warp].works.index].work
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
            forward.storeHalfRows(head_dim, params, softmax, output, out_rows, warp * 16, 0);
            trace.end(.store);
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
