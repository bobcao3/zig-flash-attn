//! The kernels compute `C = A B^T` of a row-major `[m, k]` A and a row-major `[n, k]` B with BF16
//! tensor cores and FP32 sums. A zero address means no bias or no residual. With `splits > 1`, the
//! last work group of a tile to finish adds the FP32 partial sums of the parts of k in their order.

const std = @import("std");
const nvptx = std.nvptx;
const cp_async = nvptx.cp_async;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const epilogue = @import("pointwise");
const configurations = configs.gemm_bf16_sm80;

const segments = @import("segments.zig");
const Chunk = bf16.Chunk;
const Activation = epilogue.Activation;
const Kind = configurations.Kind;
const Tiling = configurations.Tiling;
const FewRows = configurations.FewRows;

const Global = [*]addrspace(.global) const u16;
const Sums = @Vector(4, f32);

extern var shared_storage: [0]u8 align(128) addrspace(.shared);

pub const Position = struct {
    row_tile: u32,
    column_tile: u32,
};

/// Returns the tile of C of work group `tile`. The work groups visit the tiles in panels of `panel`
/// tile rows, or of `panel` tile columns when `by_columns` holds, so that concurrent work groups
/// share tiles of A and B in the L2 cache. Assumes a positive `panel`. Assumes that a `u32` holds
/// `panel * tiles_n`, or `panel * tiles_m` when `by_columns` holds.
pub inline fn rasterPosition(
    panel: u32,
    by_columns: bool,
    tile: u32,
    tiles_m: u32,
    tiles_n: u32,
) Position {
    const t = configs.tile_order.serpentineTile(tile, tiles_m, tiles_n, panel, by_columns);
    return .{ .row_tile = t.m, .column_tile = t.n };
}

const Operands = struct {
    a: Global,
    b_up: Global,
    b_gate: Global,
    a_stride: u32,
    b_stride: u32,
};

const Problem = struct {
    m: u32,
    columns: u32,
    k: u32,
    panel: u32,
    by_columns: u32,
    splits: u32,
    dp_tiles: u32,
    partials: u64,
    counters: u64,
};

const Output = struct {
    limit: f32 = 0,
    out: u64,
    bias_up: u64,
    bias_gate: u64,
    residual: u64 = 0,
    out_stride: u32,
    residual_stride: u32 = 0,
};

pub fn Entry(comptime kind: Kind, comptime Body: type) type {
    return struct {
        pub const kernel = switch (kind) {
            .store_bf16 => storeBf16,
            .store_f32 => storeF32,
            .gated => gated,
        };

        /// Assumes positive `m` and `n` and multiples of 8 for `k`, `n` and the strides. Assumes
        /// 16-byte aligned matrices (PTX ISA 6.4.1, 9.7.10.28.3.1) and output rows that do not
        /// overlap. Assumes an `Activation` in `activation` and a `panel` that `rasterPosition`
        /// accepts. Assumes `splits` from 1 to `configurations.max_splits`. Assumes room for the
        /// partial sums at `partials` and zeroed counters at `counters` when `splits > 1`.
        fn storeBf16(args_wire: anytype) void {
            const a = args_wire.a;
            const b = args_wire.b;
            const out = args_wire.out;
            const bias = args_wire.bias;
            const residual = args_wire.residual;
            const partials = args_wire.partials;
            const counters = args_wire.counters;
            const a_stride = args_wire.a_stride;
            const b_stride = args_wire.b_stride;
            const out_stride = args_wire.out_stride;
            const residual_stride = args_wire.res_stride;
            const m = args_wire.m;
            const n = args_wire.n;
            const k = args_wire.k;
            const panel = args_wire.panel;
            const by_columns = args_wire.by_columns;
            const splits = args_wire.splits;
            const dp_tiles = args_wire.dp_tiles;

            Body.run(
                .{ .a = a, .b_up = b, .b_gate = b, .a_stride = a_stride, .b_stride = b_stride },
                .{
                    .m = m,
                    .columns = n,
                    .k = k,
                    .panel = panel,
                    .by_columns = by_columns,
                    .splits = splits,
                    .dp_tiles = dp_tiles,
                    .partials = @intFromPtr(partials),
                    .counters = @intFromPtr(counters),
                },
                .{
                    .out = @intFromPtr(out),
                    .bias_up = @intFromPtr(bias),
                    .bias_gate = @intFromPtr(bias),
                    .residual = @intFromPtr(residual),
                    .out_stride = out_stride,
                    .residual_stride = residual_stride,
                },
            );
        }

        /// Assumes what `storeBf16` assumes, with a multiple of 4 for `out_stride`.
        fn storeF32(args_wire: anytype) void {
            const a = args_wire.a;
            const b = args_wire.b;
            const out = args_wire.out;
            const bias = args_wire.bias;
            const partials = args_wire.partials;
            const counters = args_wire.counters;
            const a_stride = args_wire.a_stride;
            const b_stride = args_wire.b_stride;
            const out_stride = args_wire.out_stride;
            const m = args_wire.m;
            const n = args_wire.n;
            const k = args_wire.k;
            const panel = args_wire.panel;
            const by_columns = args_wire.by_columns;
            const splits = args_wire.splits;
            const dp_tiles = args_wire.dp_tiles;

            Body.run(
                .{ .a = a, .b_up = b, .b_gate = b, .a_stride = a_stride, .b_stride = b_stride },
                .{
                    .m = m,
                    .columns = n,
                    .k = k,
                    .panel = panel,
                    .by_columns = by_columns,
                    .splits = splits,
                    .dp_tiles = dp_tiles,
                    .partials = @intFromPtr(partials),
                    .counters = @intFromPtr(counters),
                },
                .{ .out = @intFromPtr(out), .bias_up = @intFromPtr(bias), .bias_gate = @intFromPtr(bias), .out_stride = out_stride },
            );
        }

        /// Assumes what `storeBf16` assumes, with `f` in place of `n`.
        fn gated(args_wire: anytype) void {
            const a = args_wire.a;
            const gate_weight = args_wire.b;
            const up_weight = args_wire.b_up;
            const out = args_wire.out;
            const gate_bias = args_wire.bias;
            const up_bias = args_wire.bias_up;
            const residual = args_wire.residual;
            const partials = args_wire.partials;
            const counters = args_wire.counters;
            const a_stride = args_wire.a_stride;
            const b_stride = args_wire.b_stride;
            const out_stride = args_wire.out_stride;
            const residual_stride = args_wire.res_stride;
            const m = args_wire.m;
            const f = args_wire.n;
            const k = args_wire.k;
            const panel = args_wire.panel;
            const by_columns = args_wire.by_columns;
            const splits = args_wire.splits;
            const dp_tiles = args_wire.dp_tiles;

            Body.run(
                .{
                    .a = a,
                    .b_up = up_weight,
                    .b_gate = gate_weight,
                    .a_stride = a_stride,
                    .b_stride = b_stride,
                },
                .{
                    .m = m,
                    .columns = f,
                    .k = k,
                    .panel = panel,
                    .by_columns = by_columns,
                    .splits = splits,
                    .dp_tiles = dp_tiles,
                    .partials = @intFromPtr(partials),
                    .counters = @intFromPtr(counters),
                },
                .{
                    .out = @intFromPtr(out),
                    .bias_up = @intFromPtr(up_bias),
                    .bias_gate = @intFromPtr(gate_bias),
                    .residual = @intFromPtr(residual),
                    .out_stride = out_stride,
                    .residual_stride = residual_stride,
                },
            );
        }
    };
}

const mma_options: nvptx.matrix.MmaOptions = .{
    .shape = .m16n8k16,
    .accumulator = .f32,
    .element = .bf16,
};

inline fn biasedChunk(sums: [8]f32, bias: u64, column: u32) Chunk {
    if (bias == 0) return bf16.packChunk(sums);
    const biases: [*]addrspace(.global) const Chunk = @ptrFromInt(bias);
    const values = bf16.unpackChunk(biases[column / 8]);
    var biased: [8]f32 = undefined;
    inline for (&biased, sums, values) |*value, sum, bias_value| value.* = sum + bias_value;
    return bf16.packChunk(biased);
}

/// `values` holds the biased sums of `store_bf16`, or the biased up sums of `gated`.
inline fn storeChunk(
    comptime grouped: bool,
    comptime kind: Kind,
    comptime activation: Activation,
    output: Output,
    values: Chunk,
    gates: Chunk,
    row: u32,
    column: u32,
) void {
    var chunk = if (comptime grouped and kind == .gated) blk: {
        const glu = @import("glu");
        var v: Chunk = undefined;
        inline for (0..4) |i| {
            const u = bf16.unpack(values[i]);
            const g = bf16.unpack(gates[i]);
            v[i] = if (comptime activation == .silu) glu.swiglu2(u, g, output.limit) else glu.gegluTanh2(u, g);
        }
        break :blk v;
    } else if (kind == .gated)
        epilogue.gateChunk(activation, gates, values)
    else
        epilogue.activateChunk(activation, values);
    if (output.residual != 0) {
        const residual: [*]addrspace(.global) const Chunk = @ptrFromInt(output.residual);
        const index = (@as(u64, row) * output.residual_stride + column) / 8;
        chunk = epilogue.addChunk(chunk, residual[index]);
    }
    const out: [*]addrspace(.global) Chunk = @ptrFromInt(output.out);
    nvptx.cache.store(.{ .operator = .cache_streaming }, &out[(@as(u64, row) * output.out_stride + column) / 8], chunk);
}

pub fn Tiled(comptime kind: Kind, comptime activation: Activation, comptime tiling: Tiling) type {
    return TileBody(kind, activation, tiling, false);
}
pub fn TileBody(comptime kind: Kind, comptime activation: Activation, comptime tiling: Tiling, comptime grouped: bool) type {
    const row_chunks = tiling.tile_k / 8;
    const copy_rows = tiling.threads() / row_chunks;
    const half = tiling.tile_n / 2;
    if (row_chunks != 4 and row_chunks != 8) @compileError("tile_k must be 32 or 64");
    if (configurations.run_k % tiling.tile_k != 0) @compileError("tile_k must divide run_k");
    if (tiling.tile_m % copy_rows != 0 or tiling.tile_n % copy_rows != 0)
        @compileError("the copy passes must cover the tiles");
    if (tiling.warp_m % 16 != 0 or tiling.warp_n % 16 != 0)
        @compileError("warp tiles hold 16x16 matrices");
    if (half % tiling.warp_n != 0) @compileError("a warp tile lies in one half of the B tile");
    return struct {
        pub const threads = tiling.threads();
        /// A `gated` B tile holds the up rows of `half` columns of C, then their gate rows.
        const block_columns = if (kind == .gated) half else tiling.tile_n;
        const Tiles = struct {
            a: [tiling.stages][tiling.tile_m * row_chunks]Chunk,
            b: [tiling.stages][tiling.tile_n * row_chunks]Chunk,
        };
        const Staged = [tiling.tile_m][tiling.tile_n + configurations.staged_padding]u16;
        const Accumulators = [tiling.warp_m / 16][tiling.warp_n / 8]Sums;
        const warps_m = tiling.tile_m / tiling.warp_m;
        const warps_n = tiling.tile_n / tiling.warp_n;
        const k_steps = tiling.tile_k / 16;
        const a_passes = tiling.tile_m / copy_rows;
        const b_passes = tiling.tile_n / copy_rows;

        comptime {
            std.debug.assert(@sizeOf(Tiles) <= tiling.sharedBytes());
            std.debug.assert(@sizeOf(Staged) <= tiling.sharedBytes());
        }

        const tiles: *addrspace(.shared) Tiles = @ptrCast(&shared_storage);

        pub fn groupedKernel(args_wire: anytype) void {
            const a = args_wire.a;
            const gate = args_wire.gate;
            const up = args_wire.up;
            const offsets = args_wire.offsets;
            const out = args_wire.out;
            const gate_stride = args_wire.gate_stride;
            const up_stride = args_wire.up_stride;
            const a_stride = args_wire.a_stride;
            const b_stride = args_wire.b_stride;
            const out_stride = args_wire.out_stride;
            const experts = args_wire.experts;
            const n = args_wire.n;
            const k = args_wire.k;
            const limit = args_wire.limit;

            const cols = (n + block_columns - 1) / block_columns;
            const t = @workGroupId(0) / cols;
            if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);
            if (t >= segments.firstTileOrdinal(offsets, experts)) return;
            const e = segments.ownerForRaggedTile(offsets, experts, t);
            const start = offsets[e];
            const seg_end = offsets[e + 1];
            const m_offset = start + (t - segments.firstTileOrdinal(offsets, e)) * 128;
            if (m_offset >= seg_end) return;
            tileLoop(.{ .a = a, .b_gate = gate + e * gate_stride, .b_up = up + e * up_stride, .a_stride = a_stride, .b_stride = b_stride }, .{ .m = seg_end, .columns = n, .k = k, .panel = 1, .by_columns = 0, .splits = 1, .dp_tiles = 0, .partials = 0, .counters = 0 }, .{ .out = @intFromPtr(out), .out_stride = out_stride, .bias_up = 0, .bias_gate = 0, .limit = limit }, m_offset);
        }
        pub inline fn run(operands: Operands, problem: Problem, output: Output) void {
            tileLoop(operands, problem, output, 0);
        }
        inline fn tileLoop(operands: Operands, problem: Problem, output: Output, first_row: u32) void {
            @setEvalBranchQuota(100_000);
            var cursor: u32 = if (comptime grouped) 0 else blk: {
                const wg0 = @workGroupId(0);
                const tm = (problem.m + tiling.tile_m - 1) / tiling.tile_m;
                const tn = (problem.columns + block_columns - 1) / block_columns;
                const total_tiles = tm * tn;
                const nctaid = nvptx.nctaid(0);
                const is_persistent = (problem.splits == 1) and
                    (problem.dp_tiles < total_tiles or nctaid < total_tiles);
                if (!is_persistent) break :blk wg0 / problem.splits;
                if (wg0 < problem.dp_tiles) break :blk wg0;
                const ak = (problem.k + tiling.tile_k - 1) / tiling.tile_k;
                const tu = (total_tiles - problem.dp_tiles) * ak;
                const u_start: u32 = @intCast((@as(u64, wg0) * tu) / nctaid);
                break :blk 0x8000_0000 | u_start;
            };
            if (comptime !grouped and hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);

            while (true) {
                var accumulators: Accumulators = @splat(@splat(@splat(0)));
                var totals: if (kind == .store_f32) Accumulators else void =
                    if (kind == .store_f32) @splat(@splat(@splat(0))) else {};
                {
                    const tid = @workItemId(0);
                    const lane = tid % 32;
                    const warp = tid / 32;
                    const warp_row = warp / warps_n;
                    const warp_n = (warp % warps_n) * tiling.warp_n;
                    const warp_tile: WarpTile = .{
                        .a_slot = swizzle(warp_row * 16 + lane % 16, lane / 16, lane % 8),
                        .b_slot = swizzle(warp_n + lane % 8 + (lane / 16) * 8, (lane / 8) % 2, lane % 8),
                    };
                    const m = problem.m;
                    const columns = problem.columns;
                    const tiles_m = (m + tiling.tile_m - 1) / tiling.tile_m;
                    const tiles_n = (columns + block_columns - 1) / block_columns;
                    const total_tiles = tiles_m * tiles_n;
                    const all_k_tiles = (problem.k + tiling.tile_k - 1) / tiling.tile_k;
                    const wg = @workGroupId(0);
                    const nctaid = nvptx.nctaid(0);
                    const in_sk = (cursor & 0x8000_0000) != 0;
                    const u = cursor & 0x7FFF_FFFF;
                    const total_sk_units: u32 = if (in_sk) (total_tiles - problem.dp_tiles) * all_k_tiles else 1;
                    const u_end: u32 = if (in_sk)
                        @intCast((@as(u64, wg + 1) * total_sk_units) / nctaid)
                    else
                        1;
                    if (in_sk and u >= u_end) break;
                    const local_tile = if (in_sk) u / all_k_tiles else 0;
                    const tile_idx = if (in_sk) problem.dp_tiles + local_tile else cursor;
                    const split = if (in_sk or problem.splits == 1) 0 else wg % problem.splits;
                    const position: Position = if (comptime grouped) .{ .row_tile = 0, .column_tile = wg % tiles_n } else rasterPosition(
                        problem.panel,
                        problem.by_columns != 0,
                        tile_idx,
                        tiles_m,
                        tiles_n,
                    );
                    const column_tile = position.column_tile;
                    const m_offset = if (comptime grouped) first_row else position.row_tile * tiling.tile_m;
                    const k_begin = if (in_sk) u % all_k_tiles else split;
                    const next_u = if (in_sk) @min(u_end, (local_tile + 1) * all_k_tiles) else u_end;
                    const k_tiles = if (in_sk)
                        next_u - u
                    else
                        (all_k_tiles -| split + problem.splits - 1) / problem.splits;
                    const k_stride = if (in_sk or problem.splits == 1) tiling.tile_k else problem.splits * tiling.tile_k;

                    const chunk = tid % row_chunks;
                    const copy_slot = swizzle(tid / row_chunks, chunk, (tid / row_chunks) % 8);
                    const initial_col = k_begin * tiling.tile_k + chunk * 8;

                    var copy: Copy = undefined;
                    copy.column = initial_col;
                    copy.stride = k_stride;
                    copy.slot = copy_slot;
                    copy.k = problem.k;
                    var a_valid_mask: u32 = 0;
                    inline for (0..a_passes) |pass| {
                        const row = m_offset + tid / row_chunks + @as(u32, pass) * copy_rows;
                        if (row < m) a_valid_mask |= @as(u32, 1) << pass;
                        copy.a_rows[pass] = operands.a + @as(u64, @min(row, m - 1)) * operands.a_stride;
                    }
                    var b_valid_mask: u32 = 0;
                    inline for (0..b_passes) |pass| {
                        const tile_row = tid / row_chunks + @as(u32, pass) * copy_rows;
                        const row = bRow(column_tile, tile_row);
                        const b = if ((pass + 1) * copy_rows <= half)
                            operands.b_up
                        else if (pass * copy_rows >= half)
                            operands.b_gate
                        else if (tile_row < half) operands.b_up else operands.b_gate;
                        if (row < columns) b_valid_mask |= @as(u32, 1) << pass;
                        copy.b_rows[pass] = b + @as(u64, @min(row, columns - 1)) * operands.b_stride;
                    }
                    copy.a_valid_mask = a_valid_mask;
                    copy.b_valid_mask = b_valid_mask;

                    const full_tile = (m_offset + tiling.tile_m <= m) and
                        ((column_tile + 1) * block_columns <= columns) and
                        (problem.k % tiling.tile_k == 0) and
                        (k_tiles > 0);

                    if (full_tile and (in_sk or problem.splits == 1)) {
                        var fast_copy = UnitFastCopy.init(
                            copy_slot,
                            copy.a_rows,
                            copy.b_rows,
                            initial_col,
                        );
                        inline for (0..tiling.stages - 1) |stage| {
                            if (stage < k_tiles) fast_copy.tile(stage);
                            cp_async.commitGroup();
                        }
                        cp_async.waitGroup(tiling.stages - 2);
                        nvptx.barrierSyncAligned(.work_group, null);
                        multiplyTiles(UnitFastCopy, &fast_copy, warp_tile, k_tiles, &accumulators, &totals);
                    } else if (k_tiles > 0) {
                        inline for (0..tiling.stages - 1) |stage| {
                            if (stage < k_tiles) copy.tile(stage);
                            cp_async.commitGroup();
                        }
                        cp_async.waitGroup(tiling.stages - 2);
                        nvptx.barrierSyncAligned(.work_group, null);
                        multiplyTiles(Copy, &copy, warp_tile, k_tiles, &accumulators, &totals);
                    }
                    cp_async.waitAll();
                    if (kind == .store_f32 and k_tiles % run_tiles != 0) addRun(&totals, &accumulators);
                }

                // Recompute epilogue/Stream-K metadata from `problem`, `wg`, and `cursor` so only
                // `accumulators` and `cursor` stay live across `multiplyTiles` (zero register spills).
                const tid = @workItemId(0);
                const lane = tid % 32;
                const warp = tid / 32;
                const warp_row = warp / warps_n;
                const warp_n = (warp % warps_n) * tiling.warp_n;
                const m = problem.m;
                const columns = problem.columns;
                const tiles_m = (m + tiling.tile_m - 1) / tiling.tile_m;
                const tiles_n = (columns + block_columns - 1) / block_columns;
                const total_tiles = tiles_m * tiles_n;
                const all_k_tiles = (problem.k + tiling.tile_k - 1) / tiling.tile_k;
                const wg = @workGroupId(0);
                const nctaid = nvptx.nctaid(0);
                const is_persistent = (problem.splits == 1) and
                    (problem.dp_tiles < total_tiles or nctaid < total_tiles);
                const in_sk = (cursor & 0x8000_0000) != 0;
                const u = cursor & 0x7FFF_FFFF;
                const total_sk_units: u32 = if (in_sk) (total_tiles - problem.dp_tiles) * all_k_tiles else 1;
                const u_end: u32 = if (in_sk) @intCast((@as(u64, wg + 1) * total_sk_units) / nctaid) else 1;
                const local_tile = if (in_sk) u / all_k_tiles else 0;
                const next_u = if (in_sk) @min(u_end, (local_tile + 1) * all_k_tiles) else u_end;
                const tile_idx = if (in_sk) problem.dp_tiles + local_tile else cursor;
                const split = if (in_sk or problem.splits == 1) 0 else wg % problem.splits;
                const position: Position = if (comptime grouped) .{ .row_tile = 0, .column_tile = wg % tiles_n } else rasterPosition(
                    problem.panel,
                    problem.by_columns != 0,
                    tile_idx,
                    tiles_m,
                    tiles_n,
                );
                const m_offset = if (comptime grouped) first_row else position.row_tile * tiling.tile_m;
                const live = liveFragments(m - m_offset, warp_row);
                const sums = if (kind == .store_f32) &totals else &accumulators;

                const do_finish = if (in_sk) blk: {
                    const tile_first_u = local_tile * all_k_tiles;
                    const first_sk: u32 = @intCast(((@as(u64, tile_first_u) + 1) * nctaid - 1) / total_sk_units);
                    const last_sk: u32 = @intCast(((@as(u64, tile_first_u + all_k_tiles)) * nctaid - 1) / total_sk_units);
                    break :blk (first_sk == last_sk) or addStreamKPart(
                        problem,
                        local_tile,
                        tile_first_u,
                        total_sk_units,
                        nctaid,
                        wg,
                        first_sk,
                        last_sk,
                        tid,
                        live,
                        sums,
                    );
                } else (problem.splits == 1 or addSplits(problem, split, tid, live, sums));

                var has_next = false;
                var next_cursor: u32 = 0;
                if (comptime !grouped) {
                    if (is_persistent) {
                        if (!in_sk) {
                            const next_dp = cursor + nctaid;
                            if (next_dp < problem.dp_tiles) {
                                has_next = true;
                                next_cursor = next_dp;
                            } else if (problem.dp_tiles < total_tiles) {
                                const sk_units = (total_tiles - problem.dp_tiles) * all_k_tiles;
                                const u_start: u32 = @intCast((@as(u64, wg) * sk_units) / nctaid);
                                const ue: u32 = @intCast((@as(u64, wg + 1) * sk_units) / nctaid);
                                if (u_start < ue) {
                                    has_next = true;
                                    next_cursor = 0x8000_0000 | u_start;
                                }
                            }
                        } else if (next_u < u_end) {
                            has_next = true;
                            next_cursor = 0x8000_0000 | next_u;
                        }
                    }
                }
                if (!has_next) {
                    if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                }
                if (do_finish) {
                    finish(output, m, columns, m_offset, position.column_tile, warp_row, warp_n, lane, live, sums);
                }
                if (!has_next) break;
                cursor = next_cursor;
                nvptx.barrierSyncAligned(.work_group, null);
            }
        }

        const WarpTile = struct {
            a_slot: u32,
            b_slot: u32,
        };

        const BFragments = [tiling.warp_n / 8]@Vector(2, u32);
        const max_live = tiling.warp_m / 16;

        /// Pipelined inner loop with single-buffered in-place B-fragment reload on the last row of
        /// each `k_step` (saving 12 regs on 192x192x32 so 64-bit global pointers stay in aligned
        /// register pairs with zero register-shuffle MOVs, while keeping `BAR.SYNC` before the last
        /// `k_step` to hide all next-stage `LDSM`s behind 36 HMMAs).
        inline fn multiplyTiles(
            comptime Copier: type,
            copy: *Copier,
            warp_tile: WarpTile,
            k_tiles: u32,
            accumulators: *Accumulators,
            totals: *(if (kind == .store_f32) Accumulators else void),
        ) void {
            var b_frags: BFragments = loadB(0, 0, warp_tile);
            var a_frags: [max_live]@Vector(4, u32) = undefined;
            inline for (0..max_live) |i| a_frags[i] = loadA(0, 0, i, warp_tile);
            var k_tile: u32 = 0;
            tiles: while (true) {
                inline for (0..tiling.stages) |stage| {
                    if (k_tile == k_tiles) break :tiles;
                    inline for (0..k_steps) |k_step| {
                        const next_step = (k_step + 1) % k_steps;
                        const next_stage = if (next_step == 0) (stage + 1) % tiling.stages else stage;
                        if (k_step == k_steps - 1) {
                            cp_async.waitGroup(tiling.stages - 2);
                            nvptx.barrierSyncAligned(.work_group, null);
                        }
                        inline for (0..max_live) |i| {
                            if (i < max_live - 1) {
                                multiplyRow(0, i % 2 == 1, &accumulators[i], a_frags[i], b_frags);
                            } else {
                                // Last row of this k_step: reload each B pair in-place right after
                                // its 2 HMMAs finish, giving (cols-2) HMMAs (~64 cycles on 192x192)
                                // to hide LDSM latency before row 0 of the next k_step consumes it.
                                inline for (0..tiling.warp_n / 16) |pair_idx| {
                                    const j0 = pair_idx * 2;
                                    const j1 = j0 + 1;
                                    accumulators[i][j0] = nvptx.mmaSync(mma_options, a_frags[i], b_frags[j0], accumulators[i][j0]);
                                    accumulators[i][j1] = nvptx.mmaSync(mma_options, a_frags[i], b_frags[j1], accumulators[i][j1]);
                                    const loaded = loadBPair(next_stage, next_step, pair_idx, warp_tile);
                                    b_frags[j0] = .{ loaded[0], loaded[1] };
                                    b_frags[j1] = .{ loaded[2], loaded[3] };
                                }
                            }
                            a_frags[i] = loadA(next_stage, next_step, i, warp_tile);
                            if (k_step == 0 and i == max_live / 2 - 1) {
                                const refill_stage = (stage + tiling.stages - 1) % tiling.stages;
                                if (k_tile + tiling.stages - 1 < k_tiles) copy.tile(refill_stage);
                                cp_async.commitGroup();
                                copy.afterStage(stage);
                            }
                        }
                    }
                    if (kind == .store_f32 and (k_tile + 1) % run_tiles == 0) {
                        addRun(totals, accumulators);
                    }
                    k_tile += 1;
                }
            }
        }

        /// The fragments of the warps interleave, so that the rows of a tile that lie below `m`
        /// spread evenly over the warps.
        inline fn fragmentRow(warp_row: u32, comptime i: u32) u32 {
            return (i * warps_m + warp_row) * 16;
        }

        /// Returns the number of fragments of the warps in row `warp_row` that hold rows of C below
        /// `rows`. The row of a fragment grows with its index, so the warps skip every later one.
        inline fn liveFragments(rows: u32, warp_row: u32) u32 {
            const row_fragments = (rows + 15) / 16;
            return @min(tiling.warp_m / 16, (row_fragments -| warp_row + warps_m - 1) / warps_m);
        }

        /// Long sequences of `mma` instructions into one FP32 accumulator lose precision, so
        /// `store_f32` sums each run of `configurations.run_k` values of k in fresh accumulators.
        const run_tiles = configurations.run_k / tiling.tile_k;

        inline fn addRun(totals: *Accumulators, accumulators: *Accumulators) void {
            inline for (totals, accumulators) |*total_row, *row| {
                inline for (total_row, row) |*total, *fragment| {
                    total.* += fragment.*;
                    fragment.* = @splat(0);
                }
            }
        }

        const fragment_count = tiling.warp_m / 16 * (tiling.warp_n / 8);

        /// Returns whether this work group is the last of its tile to finish. The last work group
        /// zeroes the counter of the tile and sets `sums` to the partial sums added in part order.
        inline fn addSplits(
            problem: Problem,
            split: u32,
            tid: u32,
            live: u32,
            sums: *Accumulators,
        ) bool {
            const tile_index = @workGroupId(0) / problem.splits;
            const partials: [*]addrspace(.global) Sums = @ptrFromInt(problem.partials);
            const counters: [*]addrspace(.global) u32 = @ptrFromInt(problem.counters);
            const tile_base = @as(u64, tile_index) * problem.splits * fragment_count * threads;
            const own = tile_base + @as(u64, split) * fragment_count * threads + tid;
            inline for (0..fragment_count) |f| {
                if (isLive(f, live)) partials[own + f * threads] = fragmentAt(sums, f).*;
            }
            // The barriers around the release and acquire `atom` of work item 0 order every store
            // of a part before the loads of the last work group (PTX ISA 8.9.4, 8.9.5, 9.7.15.1).
            nvptx.barrierSyncAligned(.work_group, null);
            const last: *addrspace(.shared) u32 = @ptrCast(@alignCast(&shared_storage));
            if (tid == 0) {
                const arrived = nvptx.atom(.gpu, .acq_rel, .add, &counters[tile_index], 1);
                last.* = @intFromBool(arrived == problem.splits - 1);
                if (arrived == problem.splits - 1) counters[tile_index] = 0;
            }
            nvptx.barrierSyncAligned(.work_group, null);
            if (last.* == 0) return false;
            addParts(problem, tile_base + tid, live, sums);
            return true;
        }

        /// Lock-free last-arrival persistent Stream-K reduction (2 partial slots per CTA:
        /// `2 * w` for CTA `w`'s first split tile and `2 * w + 1` for its last split tile).
        /// Each participating CTA writes its partial to its unique slot via `.cg`, increments
        /// `counters[local_tile]` with `.gpu, .acq_rel, .add`, and moves on immediately if it is
        /// not the last arriver. Only the last arriver resets the counter and reduces
        /// `partials[first_sk ..= last_sk]` in exact k order, avoiding forward-progress spin-wait
        /// deadlocks while remaining safe across CUDA graph replays (PTX ISA 8.9.4, 8.9.5, 9.7.15.1).
        inline fn addStreamKPart(
            problem: Problem,
            local_tile: u32,
            tile_first_u: u32,
            total_sk_units: u32,
            nctaid: u32,
            sk_id: u32,
            first_sk: u32,
            last_sk: u32,
            tid: u32,
            live: u32,
            sums: *Accumulators,
        ) bool {
            const partials: [*]addrspace(.global) Sums = @ptrFromInt(problem.partials);
            const counters: [*]addrspace(.global) u32 = @ptrFromInt(problem.counters);
            const slot_stride: u64 = @as(u64, fragment_count) * threads;
            const own_start: u32 = @intCast((@as(u64, sk_id) * total_sk_units) / nctaid);
            const own_slot: u32 = 2 * sk_id + @intFromBool(own_start < tile_first_u);
            const own_base = @as(u64, own_slot) * slot_stride + tid;
            inline for (0..fragment_count) |f| {
                if (isLive(f, live)) {
                    nvptx.cache.store(
                        .{ .operator = .cache_global_level },
                        &partials[own_base + f * threads],
                        fragmentAt(sums, f).*,
                    );
                }
            }
            nvptx.barrierSyncAligned(.work_group, null);
            const last: *addrspace(.shared) u32 = @ptrCast(@alignCast(&shared_storage));
            if (tid == 0) {
                const arrived = nvptx.atom(.gpu, .acq_rel, .add, &counters[local_tile], 1);
                const is_last = arrived == last_sk - first_sk;
                last.* = @intFromBool(is_last);
                if (is_last) counters[local_tile] = 0;
            }
            nvptx.barrierSyncAligned(.work_group, null);
            if (last.* == 0) return false;
            var w = first_sk;
            while (w <= last_sk) : (w += 1) {
                const w_start: u32 = @intCast((@as(u64, w) * total_sk_units) / nctaid);
                const w_slot: u32 = 2 * w + @intFromBool(w_start < tile_first_u);
                const w_base = @as(u64, w_slot) * slot_stride + tid;
                inline for (0..fragment_count) |f| {
                    if (isLive(f, live)) {
                        const value = nvptx.cache.load(
                            .{ .operator = .cache_global_level },
                            &partials[w_base + f * threads],
                        );
                        const dst = fragmentAt(sums, f);
                        dst.* = if (w == first_sk) value else dst.* + value;
                    }
                }
            }
            return true;
        }

        /// Replaces `sums` with the `problem.splits` partial sums of the tile, added in their order.
        inline fn addParts(
            problem: Problem,
            base: u64,
            live: u32,
            sums: *Accumulators,
        ) void {
            const partials: [*]addrspace(.global) Sums = @ptrFromInt(problem.partials);
            var part: u32 = 0;
            while (part < problem.splits) : (part += 1) {
                const part_base = base + @as(u64, part) * fragment_count * threads;
                inline for (0..fragment_count) |f| {
                    if (isLive(f, live)) {
                        const value = nvptx.cache.load(
                            .{ .operator = .cache_global_level },
                            &partials[part_base + f * threads],
                        );
                        const dst = fragmentAt(sums, f);
                        dst.* = if (part == 0) value else dst.* + value;
                    }
                }
            }
        }

        inline fn isLive(comptime f: u32, live: u32) bool {
            return f / (tiling.warp_n / 8) < live;
        }

        inline fn fragmentAt(sums: *Accumulators, comptime f: u32) *Sums {
            return &sums[f / (tiling.warp_n / 8)][f % (tiling.warp_n / 8)];
        }

        inline fn bRow(column_tile: u32, row: u32) u32 {
            if (kind != .gated) return column_tile * tiling.tile_n + row;
            return column_tile * half + row % half;
        }

        /// Emits `cp.async.cg.shared.global.L2::128B` (PTX ISA 9.7.10.28.3.1) with compile-time
        /// immediate offsets on both the shared destination and global source addresses.
        inline fn cpAsyncCg128BOff(
            dst_base: [*]addrspace(.shared) u8,
            comptime dst_byte_offset: u32,
            src: *addrspace(.global) const Chunk,
            comptime src_byte_offset: u32,
        ) void {
            const text = std.fmt.comptimePrint(
                "cp.async.cg.shared.global.L2::128B [%[dst]+{d}], [%[src]+{d}], 16;",
                .{ dst_byte_offset, src_byte_offset },
            );
            asm volatile (text
                :
                : [dst] "r" (dst_base),
                  [src] "l" (src),
                : .{ .memory = true });
        }

        const UnitFastCopy = struct {
            a_smem: [*]addrspace(.shared) u8,
            b_smem: [*]addrspace(.shared) u8,
            a_rows: [a_passes]Global,
            b_rows: [b_passes]Global,

            const a_stage_bytes = tiling.tile_m * row_chunks * @sizeOf(Chunk);
            const b_stage_bytes = tiling.tile_n * row_chunks * @sizeOf(Chunk);
            const pass_bytes = copy_rows * row_chunks * @sizeOf(Chunk);

            inline fn init(
                slot: u32,
                a_rows_in: [a_passes]Global,
                b_rows_in: [b_passes]Global,
                initial_col: u32,
            ) @This() {
                const slot_bytes = slot * @sizeOf(Chunk);
                const a_base: [*]addrspace(.shared) u8 = @ptrCast(&tiles.a[0][0]);
                const b_base: [*]addrspace(.shared) u8 = @ptrCast(&tiles.b[0][0]);
                var res: @This() = .{
                    .a_smem = a_base + slot_bytes,
                    .b_smem = b_base + slot_bytes,
                    .a_rows = undefined,
                    .b_rows = undefined,
                };
                inline for (0..a_passes) |pass| res.a_rows[pass] = a_rows_in[pass] + initial_col;
                inline for (0..b_passes) |pass| res.b_rows[pass] = b_rows_in[pass] + initial_col;
                return res;
            }

            inline fn tile(copy: *@This(), comptime refill_stage: u32) void {
                const src_off = refill_stage * tiling.tile_k * 2;
                inline for (0..a_passes) |pass| {
                    const source: *addrspace(.global) const Chunk = @ptrCast(@alignCast(copy.a_rows[pass]));
                    cpAsyncCg128BOff(copy.a_smem, refill_stage * a_stage_bytes + pass * pass_bytes, source, src_off);
                }
                inline for (0..b_passes) |pass| {
                    const source: *addrspace(.global) const Chunk = @ptrCast(@alignCast(copy.b_rows[pass]));
                    cpAsyncCg128BOff(copy.b_smem, refill_stage * b_stage_bytes + pass * pass_bytes, source, src_off);
                }
            }

            inline fn afterStage(copy: *@This(), comptime stage: u32) void {
                if (stage == 0) {
                    inline for (0..a_passes) |pass| copy.a_rows[pass] += tiling.stages * tiling.tile_k;
                    inline for (0..b_passes) |pass| copy.b_rows[pass] += tiling.stages * tiling.tile_k;
                }
            }
        };

        const Copy = struct {
            column: u32,
            stride: u32,
            slot: u32,
            k: u32,
            a_valid_mask: u32,
            b_valid_mask: u32,
            a_rows: [a_passes]Global,
            b_rows: [b_passes]Global,

            /// Copies the next k tile into `stage`. A copy of source size 0 writes 16 zero bytes
            /// (PTX ISA 9.7.10.28.3.1), and the zero bytes add nothing to the sums.
            inline fn tile(copy: *Copy, comptime stage: u32) void {
                const column = copy.column;
                copy.column += copy.stride;
                const in_k = column < copy.k;
                inline for (0..a_passes) |pass| {
                    const slot = copy.slot + pass * copy_rows * row_chunks;
                    const valid = ((copy.a_valid_mask >> pass) & 1 != 0) and in_k;
                    issue(&tiles.a[stage][slot], copy.a_rows[pass], column, valid);
                }
                inline for (0..b_passes) |pass| {
                    const slot = copy.slot + pass * copy_rows * row_chunks;
                    const valid = ((copy.b_valid_mask >> pass) & 1 != 0) and in_k;
                    issue(&tiles.b[stage][slot], copy.b_rows[pass], column, valid);
                }
            }

            inline fn afterStage(_: *Copy, comptime _: u32) void {}

            inline fn issue(
                slot: *addrspace(.shared) Chunk,
                row: Global,
                column: u32,
                valid: bool,
            ) void {
                const source: *addrspace(.global) const Chunk =
                    @ptrCast(@alignCast(row + if (valid) column else 0));
                cp_async.copyZeroFill(.cache_global_level, slot, source, if (valid) 16 else 0);
            }
        };

        /// The swizzle makes an `ldmatrix` matrix use all 32 banks. The callers pass `row % 8`
        /// as `phase` so that the fragment addresses of a work item differ by constants.
        inline fn swizzle(row: u32, column: u32, phase: u32) u32 {
            return row * row_chunks + (column ^ ((phase * row_chunks) / 8));
        }

        // PTX ISA 9.7.16.5.8 and 9.7.16.5.15 give the `mma` and `ldmatrix` layouts.
        inline fn loadA(
            comptime stage: u32,
            comptime k_step: u32,
            comptime i: u32,
            warp_tile: WarpTile,
        ) @Vector(4, u32) {
            const slot = (warp_tile.a_slot ^ (k_step * 2)) + i * warps_m * 16 * row_chunks;
            return nvptx.ldmatrix(.x4, false, &tiles.a[stage][slot]);
        }

        inline fn loadBPair(
            comptime stage: u32,
            comptime k_step: u32,
            comptime pair_idx: u32,
            warp_tile: WarpTile,
        ) @Vector(4, u32) {
            const slot = (warp_tile.b_slot ^ (k_step * 2)) + pair_idx * 16 * row_chunks;
            return nvptx.ldmatrix(.x4, false, &tiles.b[stage][slot]);
        }

        inline fn loadB(
            comptime stage: u32,
            comptime k_step: u32,
            warp_tile: WarpTile,
        ) BFragments {
            var fragments: BFragments = undefined;
            // One `ldmatrix.x4` loads the two k halves of n rows 0-7, then of n rows 8-15.
            inline for (0..tiling.warp_n / 16) |j| {
                const pair = loadBPair(stage, k_step, j, warp_tile);
                fragments[j * 2] = .{ pair[0], pair[1] };
                fragments[j * 2 + 1] = .{ pair[2], pair[3] };
            }
            return fragments;
        }

        inline fn multiplyRow(
            comptime j_start: u32,
            comptime reverse: bool,
            row: *[tiling.warp_n / 8]Sums,
            a_fragment: @Vector(4, u32),
            b_fragments: BFragments,
        ) void {
            const cols = tiling.warp_n / 8;
            inline for (j_start..cols) |idx| {
                const j = if (reverse) cols - 1 - idx else idx;
                row[j] = nvptx.mmaSync(mma_options, a_fragment, b_fragments[j], row[j]);
            }
        }

        inline fn biasPair(bias: u64, row: u32, rows: u32) @Vector(2, f32) {
            if (bias == 0 or row >= rows) return @splat(0);
            const words: [*]addrspace(.global) const u32 = @ptrFromInt(bias);
            return bf16.unpack(words[row / 2]);
        }

        inline fn finish(
            output: Output,
            m: u32,
            columns: u32,
            m_offset: u32,
            column_tile: u32,
            warp_row: u32,
            warp_n: u32,
            lane: u32,
            live: u32,
            accumulators: *const Accumulators,
        ) void {
            const staged: *addrspace(.shared) Staged = @ptrCast(&shared_storage);
            const bias = if (warp_n < half) output.bias_up else output.bias_gate;
            if (kind != .store_f32) nvptx.barrierSyncAligned(.work_group, null);
            inline for (accumulators, 0..) |row_fragments, i| {
                if (i < live) {
                    inline for (row_fragments, 0..) |fragment, j| {
                        const column = warp_n + @as(u32, j) * 8 + (lane % 4) * 2;
                        const sums = biasPair(bias, bRow(column_tile, column), columns);
                        inline for (0..2) |row_half| {
                            const row = fragmentRow(warp_row, i) + lane / 4 + row_half * 8;
                            const v0 = fragment[row_half * 2] + sums[0];
                            const v1 = fragment[row_half * 2 + 1] + sums[1];
                            if (kind == .store_f32) {
                                const out_row = m_offset + row;
                                const out_column = column_tile * tiling.tile_n + column;
                                if (out_row < m and out_column < columns) {
                                    const out: [*]addrspace(.global) @Vector(2, f32) = @ptrFromInt(output.out);
                                    nvptx.cache.store(
                                        .{ .operator = .cache_streaming },
                                        &out[(@as(u64, out_row) * output.out_stride + out_column) / 2],
                                        .{ v0, v1 },
                                    );
                                }
                            } else {
                                const pair: *addrspace(.shared) u32 =
                                    @ptrCast(@alignCast(&staged[row][column]));
                                pair.* = bf16.pack(v0, v1);
                            }
                        }
                    }
                }
            }
            if (kind == .store_f32) return;
            nvptx.barrierSyncAligned(.work_group, null);
            store(
                staged,
                output,
                m,
                columns,
                m_offset,
                column_tile * block_columns,
            );
        }

        inline fn chunkAt(tile: *addrspace(.shared) const Staged, row: u32, column: u32) Chunk {
            const chunk: *addrspace(.shared) const Chunk = @ptrCast(@alignCast(&tile[row][column]));
            return chunk.*;
        }

        inline fn storePass(
            staged: *addrspace(.shared) const Staged,
            output: Output,
            m: u32,
            columns: u32,
            tile_row: u32,
            tile_column: u32,
            index: u32,
        ) void {
            const chunk_columns = block_columns / 8;
            const local_row = index / chunk_columns;
            const local_column = (index % chunk_columns) * 8;
            const row = tile_row + local_row;
            const column = tile_column + local_column;
            if (row < m and column < columns) {
                const values = chunkAt(staged, local_row, local_column);
                const gates = if (kind == .gated) chunkAt(staged, local_row, half + local_column) else undefined;
                storeChunk(grouped, kind, activation, output, values, gates, row, column);
            }
        }

        inline fn store(
            staged: *addrspace(.shared) const Staged,
            output: Output,
            m: u32,
            columns: u32,
            tile_row: u32,
            tile_column: u32,
        ) void {
            const chunk_columns = block_columns / 8;
            const passes = tiling.tile_m * chunk_columns / threads;
            comptime std.debug.assert(passes * threads == tiling.tile_m * chunk_columns);
            const tid = @workItemId(0);
            // A GELU expands to many instructions. Keep the cheap store fully
            // unrolled, and overlap two independent chunks for activations.
            // On Hopper (`sm_90`), omitting the single-trip loop header on
            // `.none` preserves `LDSM`/`HMMA` overlap in `ptxas`.
            if (comptime activation == .none and hw_base.arch.sm == 90) {
                inline for (0..passes) |pass| {
                    storePass(staged, output, m, columns, tile_row, tile_column, tid + @as(u32, pass) * threads);
                }
            } else {
                const batch = if (activation == .none) passes else if (passes % 2 == 0) 2 else 1;
                comptime std.debug.assert(passes % batch == 0);
                var first: u32 = 0;
                while (first < passes) : (first += batch) {
                    inline for (0..batch) |offset| {
                        storePass(staged, output, m, columns, tile_row, tile_column, tid + (first + @as(u32, offset)) * threads);
                    }
                }
            }
        }
    };
}

/// A work group multiplies 16 rows of B by up to `shape.max_m` rows of A. For `gated`, the rows of
/// B are the up rows and the gate rows of 8 columns of C. The rows of B form the A operand of
/// `mma`, and the rows of A form the B operand of `mma`, 8 rows at a time. A sum over k may add its
/// terms in any order, so the two operands only need to agree on the value of k at each position.
pub fn FewRowsGemm(comptime kind: Kind, comptime activation: Activation, comptime shape: FewRows) type {
    const a_tiles = shape.max_m / 8;
    const warp_k = shape.warp_k;
    const row_chunks = warp_k / 32;
    const b_rows = configurations.few_rows_b_rows;
    if (b_rows != 16) @compileError("the rows of B fill the 16 rows of one mma operand");
    if (warp_k % 32 != 0) @compileError("warp_k / 4 must be a whole number of chunks");
    return struct {
        pub const threads = shape.threads();
        const Partials = [shape.warps][shape.max_m][configurations.partial_stride]f32;

        comptime {
            std.debug.assert(@sizeOf(Partials) <= shape.sharedBytes());
            std.debug.assert(shape.max_m * 4 <= threads);
        }

        /// A work item reads rows `group_id + 8 j` of A, row `group_id` of the B tile as `low` and
        /// row `group_id + 8` as `high`. For `gated`, `low` and `high` are the up and gate rows.
        const Sources = struct {
            low: Global,
            high: Global,
            a: [a_tiles]Global,
            low_valid: bool,
            high_valid: bool,
            a_valid: [a_tiles]bool,
            k: u32,
            thread_in_group: u32,

            inline fn load(sources: Sources, k_turn: u32) Loaded {
                var loaded: Loaded = undefined;
                inline for (0..row_chunks) |h| {
                    const column = k_turn * warp_k + sources.thread_in_group * (warp_k / 4) +
                        @as(u32, h) * 8;
                    const in_k = column < sources.k;
                    loaded.low[h] = loadChunk(true, sources.low, column, in_k, sources.low_valid);
                    loaded.high[h] = loadChunk(true, sources.high, column, in_k, sources.high_valid);
                    inline for (&loaded.a, sources.a, sources.a_valid) |*chunks, row, valid| {
                        chunks[h] = loadChunk(false, row, column, in_k, valid);
                    }
                }
                return loaded;
            }
        };

        const Loaded = struct {
            low: [row_chunks]Chunk,
            high: [row_chunks]Chunk,
            a: [a_tiles][row_chunks]Chunk,

            /// Fresh accumulators for each `k_turn` keep the MMA promotion intervals short.
            inline fn multiply(loaded: Loaded, totals: *[a_tiles]Sums) void {
                var sums: [a_tiles]Sums = @splat(@splat(0));
                inline for (0..row_chunks) |h| {
                    inline for (0..2) |s| {
                        const b_fragment: @Vector(4, u32) = .{
                            loaded.low[h][2 * s],
                            loaded.high[h][2 * s],
                            loaded.low[h][2 * s + 1],
                            loaded.high[h][2 * s + 1],
                        };
                        inline for (&sums, loaded.a) |*sum, chunks| {
                            const a_fragment: @Vector(2, u32) = .{
                                chunks[h][2 * s],
                                chunks[h][2 * s + 1],
                            };
                            sum.* = nvptx.mmaSync(mma_options, b_fragment, a_fragment, sum.*);
                        }
                    }
                }
                inline for (totals, sums) |*total, sum| total.* += sum;
            }
        };

        inline fn loadChunk(comptime streaming: bool, row: Global, column: u32, in_k: bool, valid: bool) Chunk {
            const chunk: *addrspace(.global) const Chunk =
                @ptrCast(@alignCast(row + if (in_k) column else 0));
            const loaded = if (streaming) nvptx.cache.load(.{ .operator = .cache_streaming }, chunk) else chunk.*;
            return if (in_k and valid) loaded else @splat(0);
        }

        pub inline fn run(operands: Operands, problem: Problem, output: Output) void {
            @setEvalBranchQuota(20_000);
            const tid = @workItemId(0);
            const lane = tid % 32;
            const warp = tid / 32;
            // PTX ISA 9.7.16.5.8 calls the next two values `groupID` and `threadID_in_group`.
            const group_id = lane / 4;
            const thread_in_group = lane % 4;
            const m = problem.m;
            const columns = problem.columns;
            const first_column = @workGroupId(0) * if (kind == .gated) b_rows / 2 else b_rows;
            const low_row = first_column + group_id;
            const high_row = if (kind == .gated) low_row else low_row + 8;
            var sources: Sources = .{
                .low = operands.b_up + @as(u64, @min(low_row, columns - 1)) * operands.b_stride,
                .high = operands.b_gate + @as(u64, @min(high_row, columns - 1)) * operands.b_stride,
                .a = undefined,
                .low_valid = low_row < columns,
                .high_valid = high_row < columns,
                .a_valid = undefined,
                .k = problem.k,
                .thread_in_group = thread_in_group,
            };
            inline for (&sources.a, &sources.a_valid, 0..) |*row, *valid, j| {
                const a_row = @as(u32, j) * 8 + group_id;
                valid.* = a_row < m;
                row.* = operands.a + @as(u64, @min(a_row, m - 1)) * operands.a_stride;
            }

            if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);
            var totals: [a_tiles]Sums = @splat(@splat(0));
            const groups = (problem.k + warp_k - 1) / warp_k;
            // Each warp loads its next `k_turn` before it multiplies the current one.
            var k_turn = warp;
            var current = if (k_turn < groups) sources.load(k_turn) else undefined;
            while (k_turn < groups) : (k_turn += shape.warps) {
                const next = if (k_turn + shape.warps < groups)
                    sources.load(k_turn + shape.warps)
                else
                    undefined;
                current.multiply(&totals);
                current = next;
            }

            const partials: *addrspace(.shared) Partials = @ptrCast(&shared_storage);
            inline for (totals, 0..) |total, j| {
                const a_row = @as(u32, j) * 8 + thread_in_group * 2;
                partials[warp][a_row][group_id] = total[0];
                partials[warp][a_row + 1][group_id] = total[1];
                partials[warp][a_row][group_id + 8] = total[2];
                partials[warp][a_row + 1][group_id + 8] = total[3];
            }
            nvptx.barrierSyncAligned(.work_group, null);
            if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            switch (kind) {
                .store_f32 => storeF32(partials, output, m, columns, first_column, tid),
                else => storeBf16(
                    partials,
                    output,
                    m,
                    columns,
                    first_column,
                    tid,
                ),
            }
        }

        /// Adds the sums of the warps in the order of the warps.
        inline fn warpSum(
            comptime count: u32,
            partials: *addrspace(.shared) const Partials,
            row: u32,
            column: u32,
        ) [count]f32 {
            var sums: [count]f32 = undefined;
            inline for (0..shape.warps) |w| {
                inline for (0..count / 4) |q| {
                    const vector: *addrspace(.shared) const Sums =
                        @ptrCast(@alignCast(&partials[w][row][column + q * 4]));
                    const values: [4]f32 = vector.*;
                    inline for (0..4) |e| {
                        sums[q * 4 + e] = if (w == 0) values[e] else sums[q * 4 + e] + values[e];
                    }
                }
            }
            return sums;
        }

        inline fn storeBf16(
            partials: *addrspace(.shared) const Partials,
            output: Output,
            m: u32,
            columns: u32,
            first_column: u32,
            tid: u32,
        ) void {
            const chunks_per_row = if (kind == .gated) 1 else 2;
            const row = tid / chunks_per_row;
            const chunk = tid % chunks_per_row;
            const column = first_column + chunk * 8;
            if (row >= @min(m, shape.max_m) or column >= columns) return;
            const sums = warpSum(8, partials, row, chunk * 8);
            const values = biasedChunk(sums, output.bias_up, column);
            const gates = if (kind == .gated)
                biasedChunk(warpSum(8, partials, row, 8), output.bias_gate, column)
            else
                undefined;
            storeChunk(false, kind, activation, output, values, gates, row, column);
        }

        inline fn storeF32(
            partials: *addrspace(.shared) const Partials,
            output: Output,
            m: u32,
            columns: u32,
            first_column: u32,
            tid: u32,
        ) void {
            const row = tid / 4;
            const column = first_column + (tid % 4) * 4;
            if (row >= @min(m, shape.max_m) or column >= columns) return;
            var values = warpSum(4, partials, row, (tid % 4) * 4);
            if (output.bias_up != 0) {
                const biases: [*]addrspace(.global) const @Vector(2, u32) = @ptrFromInt(output.bias_up);
                const words = nvptx.cache.loadNonCoherent(.cache_all_levels, &biases[column / 4]);
                inline for (0..2) |w| {
                    const pair = bf16.unpack(words[w]);
                    values[2 * w] += pair[0];
                    values[2 * w + 1] += pair[1];
                }
            }
            const out: [*]addrspace(.global) @Vector(4, f32) = @ptrFromInt(output.out);
            nvptx.cache.store(
                .{ .operator = .cache_streaming },
                &out[(@as(u64, row) * output.out_stride + column) / 4],
                values,
            );
        }
    };
}
