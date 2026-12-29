const std = @import("std");
const nvptx = std.nvptx;
const configurations = @import("configs");
const hw_base = @import("hw_base");
const flash_bwd_preprocess = @import("preprocess.zig");
const BackwardParams = @import("../params/BackwardParams.zig");

const arch = hw_base.arch;
const bf16 = hw_base.bf16;
const fragments = hw_base.fragments;
const thread = hw_base.thread;
const Chunk = fragments.Chunk;
const Accumulator = fragments.Accumulator;
const chunk_elements = configurations.Sm80FwdTiling.chunk_elements;
const auxiliary_threads = flash_bwd_preprocess.auxiliary_threads;
const accumulator_elements = flash_bwd_preprocess.accumulator_elements;
const fragmentOrderedChunk = flash_bwd_preprocess.fragmentOrderedChunk;
const postprocess_rows = 16;
const vector_reductions = arch.sm >= 90;

const Row = [chunk_elements]f32;

/// Returns the floats of the 8-column chunk `column` of an accumulator row in column order. The
/// accumulator has the layout of `dq_accum`, in the fragment order when `fragment_order` is set.
fn loadAccumulatorRow(
    comptime head_dim: u32,
    comptime fragment_order: bool,
    input: [*]addrspace(.global) const Accumulator,
    head_offset: u64,
    row_offset: u64,
    column: u32,
) Row {
    const chunk = column * (chunk_elements / accumulator_elements);
    const source = (row_offset + head_offset) / accumulator_elements + chunk;
    const low = input[
        if (fragment_order) fragmentOrderedChunk(head_dim, head_offset, row_offset, chunk) else source
    ];
    const high = input[
        if (fragment_order) fragmentOrderedChunk(head_dim, head_offset, row_offset, chunk + 1) else source + 1
    ];
    return if (fragment_order)
        .{ low[0], high[0], low[1], high[1], low[2], high[2], low[3], high[3] }
    else
        .{ low[0], low[1], low[2], low[3], high[0], high[1], high[2], high[3] };
}

const Update = enum { store, reduce, compare_and_swap };

const exact_add_limit: f32 = 0x1p-100;

fn addAccumulator(
    comptime update: Update,
    address: *addrspace(.global) f32,
    values: Accumulator,
) void {
    if (update == .compare_and_swap) {
        // red.add.f32 flushes subnormal inputs and results to zero (PTX ISA 9.7.15.6), so the
        // kernel adds a value below `exact_add_limit` in magnitude with compare-and-swap. A flush
        // in the add of a larger value loses less than 2^-126, which is less than 2^-26 times
        // that value.
        if (vector_reductions) {
            var large = true;
            inline for (0..4) |index| large = large and @abs(values[index]) >= exact_add_limit;
            if (large) return fragments.reduceAdd(address, values);
        }
        const floats: [*]addrspace(.global) f32 = @ptrCast(address);
        const words: [*]addrspace(.global) u32 = @ptrCast(address);
        inline for (0..4) |index| {
            const value = values[index];
            if (@abs(value) >= exact_add_limit) {
                nvptx.red(.gpu, .monotonic, .add, &floats[index], value);
            } else if (value != 0) {
                var old = nvptx.atomCas(.gpu, .monotonic, &words[index], 0, 0);
                while (true) {
                    const new: u32 = @bitCast(@as(f32, @bitCast(old)) + value);
                    const seen = nvptx.atomCas(.gpu, .monotonic, &words[index], old, new);
                    if (seen == old) break;
                    old = seen;
                }
            }
        }
    } else if (update == .store) {
        const chunk: *addrspace(.global) Accumulator = @ptrCast(@alignCast(address));
        chunk.* = values;
    } else if (vector_reductions) {
        fragments.reduceAdd(address, values);
    } else {
        const words: [*]addrspace(.global) f32 = @ptrCast(address);
        inline for (0..4) |index| nvptx.red(.gpu, .monotonic, .add, &words[index], values[index]);
    }
}

/// Adds `values`, the chunk `column` of a row in column order, to an accumulator with the layout
/// that `loadAccumulatorRow` reads, or stores them there when `update` is `.store`.
fn addAccumulatorRow(
    comptime head_dim: u32,
    comptime fragment_order: bool,
    comptime update: Update,
    output: [*]addrspace(.global) f32,
    head_offset: u64,
    row_offset: u64,
    column: u32,
    values: Row,
) void {
    const chunk = column * (chunk_elements / accumulator_elements);
    if (fragment_order) {
        const even = fragmentOrderedChunk(head_dim, head_offset, row_offset, chunk) * accumulator_elements;
        const odd = fragmentOrderedChunk(head_dim, head_offset, row_offset, chunk + 1) * accumulator_elements;
        addAccumulator(update, &output[even], .{ values[0], values[2], values[4], values[6] });
        addAccumulator(update, &output[odd], .{ values[1], values[3], values[5], values[7] });
    } else {
        const first = row_offset + head_offset + chunk * accumulator_elements;
        addAccumulator(update, &output[first], values[0..4].*);
        addAccumulator(update, &output[first + accumulator_elements], values[4..8].*);
    }
}

fn joinRow(halves: [2]Accumulator) Row {
    const low: [4]f32 = halves[0];
    const high: [4]f32 = halves[1];
    return low ++ high;
}

pub fn FlashAttnBwdPostprocessConvertDq(comptime options: flash_bwd_preprocess.Options) type {
    const head_dim = options.head_dim;
    const row_chunks = options.rowChunks();
    const dq_accum_row_chunks = options.dqAccumRowChunks();
    const stage_pitch = row_chunks + (if (row_chunks % 2 == 0) @as(u32, 1) else 0);
    return struct {
        var tile_keys: [postprocess_rows]i32 addrspace(.shared) = undefined;
        const warp_rows = if (nvptx.warp_size % row_chunks == 0)
            nvptx.warp_size / row_chunks
        else
            0;
        const group_rows = if (warp_rows > 0) warp_rows else postprocess_rows;
        // Odd Accumulator (4-bank) row pitch eliminates 8-way SMEM bank conflicts across rows.
        const grad_row_pitch = row_chunks * 2 + 1;
        var tile_gradients: [postprocess_rows][grad_row_pitch]Accumulator addrspace(.shared) =
            undefined;
        var dq_stage: if (options.fragment_ordered_dq_accum)
            [postprocess_rows * stage_pitch]Chunk
        else
            [0]Chunk addrspace(.shared) = undefined;

        /// Converts the rows of `dq_accum` to `dq`. The main pass leaves out the dS of the pivot
        /// key of a row, which equals the negated `pivot_sum` of the row divided by
        /// `BackwardParams.pivot_sum_scale`. With a nonzero `pivot_sum`, the kernel adds that dS
        /// times the pivot key row to the values that it loads from `dq_accum` before it scales
        /// and converts them, and it adds that dS times the softmax scale times the query row to
        /// the row of `dk_accum` that belongs to the pivot key. The rows of a warp, or of a work
        /// group when rows span warps, that share a pivot key add the sum of their products to
        /// `dk_accum`. When `dk_states` is nonzero, `dk_states` holds one word per 8-column chunk
        /// of `dk_accum`, zero where `dk_accum` holds no sum yet. The first thread that claims a
        /// chunk stores its sum there. The other threads add their sums after that store.
        pub fn flashAttnBwdPostprocess(args_wire: anytype) void {
            const dq_accum = args_wire.dq_accum;
            const dq = args_wire.dq;
            const pivot_sum = args_wire.pivot_sum;
            const pivot_key = args_wire.pivot_key;
            const q = args_wire.q;
            const k = args_wire.k;
            const dk_accum = args_wire.dk_accum;
            const dk_states = args_wire.dk_states;
            const cu_seqlens_q = args_wire.cu_seqlens_q;
            const seqlen_q = args_wire.seqlen_q;
            const qhead_per_kvhead = args_wire.qhead_per_kvhead;
            const softmax_scale = args_wire.softmax_scale;
            const dq_accum_batch_stride = args_wire.dq_accum_batch_stride;
            const dq_accum_row_stride = args_wire.dq_accum_row_stride;
            const dq_accum_head_stride = args_wire.dq_accum_head_stride;
            const dq_batch_stride = args_wire.dq_batch_stride;
            const dq_row_stride = args_wire.dq_row_stride;
            const dq_head_stride = args_wire.dq_head_stride;
            const q_batch_stride = args_wire.q_batch_stride;
            const q_row_stride = args_wire.q_row_stride;
            const q_head_stride = args_wire.q_head_stride;
            const k_batch_stride = args_wire.k_batch_stride;
            const k_row_stride = args_wire.k_row_stride;
            const k_head_stride = args_wire.k_head_stride;
            const dk_accum_batch_stride = args_wire.dk_accum_batch_stride;
            const dk_accum_row_stride = args_wire.dk_accum_row_stride;
            const dk_accum_head_stride = args_wire.dk_accum_head_stride;
            const lse_batch_stride = args_wire.lse_batch_stride;
            const lse_head_stride = args_wire.lse_head_stride;
            const num_batch = args_wire.num_batch;

            if (options.pdl) {
                nvptx.griddepcontrol(.wait);
                nvptx.griddepcontrol(.launch_dependents);
            }
            const tile = flash_bwd_preprocess.rowTile(
                postprocess_rows,
                options.varlen_as_one_sequence,
                cu_seqlens_q,
                num_batch,
            ) orelse return;
            const batch = tile.batch;
            const block = tile.block;
            const head = tile.head;
            const sequence = flash_bwd_preprocess.rowSequence(
                options.varlen_as_one_sequence,
                cu_seqlens_q,
                num_batch,
                seqlen_q,
                batch,
            );
            const fragment_order = options.fragment_ordered_dq_accum;
            const input: [*]addrspace(.global) const Accumulator = @ptrFromInt(dq_accum);
            const output: [*]addrspace(.global) Chunk = @ptrFromInt(dq);
            const keys: [*]allowzero addrspace(.global) const i32 = @ptrFromInt(pivot_key);
            const sums: [*]allowzero addrspace(.global) const f32 = @ptrFromInt(pivot_sum);
            const key_words: [*]allowzero addrspace(.global) const Chunk = @ptrFromInt(k);
            const query_words: [*]allowzero addrspace(.global) const Chunk = @ptrFromInt(q);
            const key_gradients: [*]allowzero addrspace(.global) f32 = @ptrFromInt(dk_accum);
            const key_states: [*]allowzero addrspace(.global) u32 = @ptrFromInt(dk_states);
            const kv_head = head / qhead_per_kvhead;
            const key_head_offset = kv_head * dk_accum_head_stride;
            const scatters = pivot_sum != 0;
            const tid = thread.id();
            const lse_base = batch * lse_batch_stride + head * lse_head_stride + sequence.offset_q;

            var has_any_pivot = false;
            if (scatters) {
                var row_key: i32 = -1;
                if (tid < postprocess_rows) {
                    const r = block * postprocess_rows + tid;
                    if (r < sequence.seqlen_q) row_key = keys[lse_base + r];
                    tile_keys[tid] = row_key;
                }
                has_any_pivot = nvptx.barrierRedAligned(.@"or", .work_group, null, row_key >= 0);
            }

            const batch_offset = batch * dq_accum_batch_stride;
            const coalesced_fragment = fragment_order and
                cu_seqlens_q == 0 and
                dq_accum_row_stride == head_dim and
                (seqlen_q % 8 == 0 or num_batch == 1) and
                batch_offset % (8 * head_dim) == 0;

            if (coalesced_fragment) {
                const head_offset = head * dq_accum_head_stride;
                const block_row = block * postprocess_rows;
                const group_base_chunk =
                    (head_offset + batch_offset + @as(u64, block_row) * head_dim) /
                    accumulator_elements;
                const sub_row = tid % 8;
                const total_slots = (postprocess_rows / 8) * row_chunks;
                var slot: u32 = tid / 8;
                while (slot < total_slots) : (slot += auxiliary_threads / 8) {
                    const row_group = slot / row_chunks;
                    const column = slot % row_chunks;
                    const tile_row = row_group * 8 + sub_row;
                    const row = block_row + tile_row;
                    if (row < sequence.seqlen_q) {
                        const even_idx = group_base_chunk +
                            @as(u64, row_group) * 8 * dq_accum_row_chunks +
                            @as(u64, column) * 16 + sub_row;
                        const low = input[even_idx];
                        const high = input[even_idx + 8];
                        var values: Row = .{
                            low[0], high[0], low[1], high[1],
                            low[2], high[2], low[3], high[3],
                        };
                        if (has_any_pivot) {
                            const key = tile_keys[tile_row];
                            if (key >= 0) {
                                const index = lse_base + row;
                                const key_row: u64 = @intCast(key);
                                const pivot_ds = sums[index] * (-1.0 / BackwardParams.pivot_sum_scale);
                                const key_values = bf16.unpackChunk(key_words[
                                    (batch * k_batch_stride + key_row * k_row_stride +
                                        kv_head * k_head_stride) / chunk_elements + column
                                ]);
                                const query_values = bf16.unpackChunk(query_words[
                                    (batch * q_batch_stride + (sequence.offset_q + row) * q_row_stride +
                                        head * q_head_stride) / chunk_elements + column
                                ]);
                                const scaled_ds = pivot_ds * softmax_scale;
                                var key_gradient: Row = undefined;
                                inline for (&values, &key_gradient, key_values, query_values) |
                                    *value,
                                    *gradient,
                                    key_value,
                                    query_value,
                                | {
                                    value.* = @mulAdd(f32, pivot_ds, key_value, value.*);
                                    gradient.* = scaled_ds * query_value;
                                }
                                tile_gradients[tile_row][column * 2] = key_gradient[0..4].*;
                                tile_gradients[tile_row][column * 2 + 1] = key_gradient[4..8].*;
                            }
                        }
                        inline for (&values) |*value| value.* *= softmax_scale;
                        dq_stage[tile_row * stage_pitch + column] = bf16.packChunk(values);
                    }
                }
                nvptx.barrierSyncAligned(.work_group, null);
                var item: u32 = tid;
                while (item < postprocess_rows * row_chunks) : (item += auxiliary_threads) {
                    const tile_row = item / row_chunks;
                    const column = item % row_chunks;
                    const row = block_row + tile_row;
                    if (row < sequence.seqlen_q) {
                        const destination =
                            (batch * dq_batch_stride + (sequence.offset_q + row) * dq_row_stride +
                                head * dq_head_stride) / chunk_elements + column;
                        output[destination] = dq_stage[tile_row * stage_pitch + column];
                    }
                }
                if (!has_any_pivot) return;
            } else {
                var item: u32 = tid;
                while (item < postprocess_rows * row_chunks) : (item += auxiliary_threads) {
                    const tile_row = item / row_chunks;
                    const row = block * postprocess_rows + tile_row;
                    const column = item % row_chunks;
                    if (row < sequence.seqlen_q) {
                        const index = lse_base + row;
                        const row_offset = batch_offset +
                            (if (fragment_order) flash_bwd_preprocess.accumulatorRow(
                                options,
                                cu_seqlens_q,
                                num_batch,
                                sequence,
                                batch,
                                row,
                            ) else sequence.offset_q + row) * dq_accum_row_stride;
                        const head_offset = head * dq_accum_head_stride;
                        var values =
                            loadAccumulatorRow(head_dim, fragment_order, input, head_offset, row_offset, column);
                        if (has_any_pivot) {
                            const key = tile_keys[tile_row];
                            if (key >= 0) {
                                const key_row: u64 = @intCast(key);
                                const pivot_ds = sums[index] * (-1.0 / BackwardParams.pivot_sum_scale);
                                const key_values = bf16.unpackChunk(key_words[
                                    (batch * k_batch_stride + key_row * k_row_stride +
                                        kv_head * k_head_stride) / chunk_elements + column
                                ]);
                                const query_values = bf16.unpackChunk(query_words[
                                    (batch * q_batch_stride + (sequence.offset_q + row) * q_row_stride +
                                        head * q_head_stride) / chunk_elements + column
                                ]);
                                const scaled_ds = pivot_ds * softmax_scale;
                                var key_gradient: Row = undefined;
                                inline for (&values, &key_gradient, key_values, query_values) |
                                    *value,
                                    *gradient,
                                    key_value,
                                    query_value,
                                | {
                                    value.* = @mulAdd(f32, pivot_ds, key_value, value.*);
                                    gradient.* = scaled_ds * query_value;
                                }
                                tile_gradients[tile_row][column * 2] = key_gradient[0..4].*;
                                tile_gradients[tile_row][column * 2 + 1] = key_gradient[4..8].*;
                            }
                        }
                        inline for (&values) |*value| value.* *= softmax_scale;
                        const destination =
                            (batch * dq_batch_stride + (sequence.offset_q + row) * dq_row_stride +
                                head * dq_head_stride) / chunk_elements + column;
                        output[destination] = bf16.packChunk(values);
                    }
                }
                if (!has_any_pivot) return;
                if (warp_rows > 0) {
                    nvptx.barWarpSync(.all);
                } else {
                    nvptx.barrierSyncAligned(.work_group, null);
                }
            }

            if (dk_states != 0 and tid == 0) {
                const accum_rows_k = dk_accum_head_stride / head_dim;
                const flag_idx = (accum_rows_k - 1) * row_chunks + (row_chunks - 1);
                key_states[flag_idx] = 1;
            }
            const key_gradients_nz: [*]addrspace(.global) f32 = @ptrCast(key_gradients);
            var item: u32 = tid;
            while (item < postprocess_rows * row_chunks) : (item += auxiliary_threads) {
                const tile_row = item / row_chunks;
                const column = item % row_chunks;
                const key = tile_keys[tile_row];
                if (key < 0) continue;
                const first_row = if (warp_rows > 0) tile_row - tile_row % warp_rows else 0;
                var first = true;
                inline for (0..group_rows) |offset| {
                    const other = first_row + offset;
                    if (other < tile_row and tile_keys[other] == key) first = false;
                }
                if (first) {
                    var sum = joinRow(.{ tile_gradients[tile_row][column * 2], tile_gradients[tile_row][column * 2 + 1] });
                    inline for (0..group_rows) |offset| {
                        const other = first_row + offset;
                        if (other > tile_row and tile_keys[other] == key) {
                            const values = joinRow(.{ tile_gradients[other][column * 2], tile_gradients[other][column * 2 + 1] });
                            inline for (&sum, values) |*total, value| total.* += value;
                        }
                    }
                    const key_row: u64 = @intCast(key);
                    const key_row_offset =
                        batch * dk_accum_batch_stride + key_row * dk_accum_row_stride;
                    const flat_row = (key_row_offset + key_head_offset) / head_dim;
                    if (dk_states != 0) {
                        const state: *addrspace(.global) u32 = @ptrCast(&key_states[flat_row * row_chunks + column]);
                        if (nvptx.atomCas(.gpu, .monotonic, state, 0, 1) == 0) {
                            addAccumulatorRow(
                                head_dim,
                                fragment_order,
                                .store,
                                key_gradients_nz,
                                key_head_offset,
                                key_row_offset,
                                column,
                                sum,
                            );
                            _ = nvptx.atom(.gpu, .release, .exch, state, 2);
                            continue;
                        }
                        while (nvptx.atom(.gpu, .acquire, .@"or", state, 0) != 2) {}
                        addAccumulatorRow(
                            head_dim,
                            fragment_order,
                            .compare_and_swap,
                            key_gradients_nz,
                            key_head_offset,
                            key_row_offset,
                            column,
                            sum,
                        );
                    } else {
                        addAccumulatorRow(
                            head_dim,
                            fragment_order,
                            .reduce,
                            key_gradients_nz,
                            key_head_offset,
                            key_row_offset,
                            column,
                            sum,
                        );
                    }
                }
            }
        }
    };
}

pub fn FlashAttnBwdFixDk(comptime options: flash_bwd_preprocess.Options) type {
    const head_dim = options.head_dim;
    const row_chunks = options.rowChunks();
    return struct {
        /// Adds the 8-column chunks of the FP32 `dk_accum` whose words in `dk_states` are nonzero
        /// to the BF16 `dk`.
        /// `dk_accum` holds `accumulator_rows` rows per head, and its row r of a head belongs to
        /// the key `r % batch_rows` of the batch `r / batch_rows`.
        pub fn flashAttnBwdFixDk(args_wire: anytype) void {
            const dk_accum = args_wire.dk_accum;
            const dk_states = args_wire.dk_states;
            const dk = args_wire.dk;
            const rows = args_wire.rows;
            const accumulator_rows = args_wire.accumulator_rows;
            const batch_rows = args_wire.batch_rows;
            const dk_batch_stride = args_wire.dk_batch_stride;
            const dk_row_stride = args_wire.dk_row_stride;
            const dk_head_stride = args_wire.dk_head_stride;

            if (options.pdl) nvptx.griddepcontrol(.wait);
            const states: [*]addrspace(.global) const u32 = @ptrFromInt(dk_states);
            const flag_idx: u64 = (@as(u64, accumulator_rows) - 1) * row_chunks + (row_chunks - 1);
            if (states[flag_idx] == 0) return;
            if (options.pdl) nvptx.griddepcontrol(.launch_dependents);
            const input: [*]addrspace(.global) const Accumulator = @ptrFromInt(dk_accum);
            const output: [*]addrspace(.global) Chunk = @ptrFromInt(dk);
            const stride = nvptx.nctaid(0) * auxiliary_threads;
            var item: u64 = @workGroupId(0) * auxiliary_threads + thread.id();
            const total: u64 = @as(u64, rows) * row_chunks;
            while (item < total) : (item += stride) {
                if (item != flag_idx and states[item] != 0) {
                    const flat_row: u32 = @intCast(item / row_chunks);
                    const head = flat_row / accumulator_rows;
                    const row = flat_row % accumulator_rows;
                    const column: u32 = @intCast(item % row_chunks);
                    const corrections = loadAccumulatorRow(
                        head_dim,
                        options.fragment_ordered_dq_accum,
                        input,
                        @as(u64, head) * accumulator_rows * head_dim,
                        @as(u64, row) * head_dim,
                        column,
                    );
                    const destination = (row / batch_rows * dk_batch_stride +
                        (row % batch_rows) * dk_row_stride + head * dk_head_stride) /
                        chunk_elements + column;
                    var values = bf16.unpackChunk(output[destination]);
                    inline for (&values, corrections) |*value, correction| value.* += correction;
                    output[destination] = bf16.packChunk(values);
                }
            }
        }
    };
}
