//! The product `A Bᵀ` of two FP8 packs on compute capability 12.x for at most 128 rows of `A`.
//! The kernel computes `Yᵀ = B Aᵀ`: 128 rows of the weight `B` form the A operand of
//! `mma.sync.m16n8k32` and a tile of token rows of `A` forms its B operand. A unit is one 128-deep
//! K block of one tile of 128 weight rows. CTA `c` of `C` takes the units
//! `[c U / C, (c + 1) U / C)` with K fastest. A CTA that holds every unit of a tile stores the
//! BF16 result of the tile, and a CTA that holds part of a tile stores FP32 sums in its slot of the
//! partial workspace.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const hw_async = @import("hw_async");
const mma = @import("hw_mma_sm120");
const gemm_common = @import("gemm_common");
const configurations = configs.gemm_decode_sm120;
const tma = hw_async.tma_nd;
const pipeline = hw_async.pipeline;
const mbarrier = hw_async.mbarrier;
const bf16 = hw_base.bf16;
const fp8_swizzled = @import("hw_fp8").swizzled;
const decode_schedule = gemm_common.decode_schedule;

const Recipe = configurations.Recipe;
const Chunk = bf16.Chunk;
const UnitRange = decode_schedule.UnitRange;
const weight_rows = configurations.weight_rows;
const block_k = configurations.block_k;
const row_chunks = block_k / 16;
const k_steps = block_k / 32;
const weight_bytes = weight_rows * block_k;
const zero: mma.Accumulator = @splat(0);

comptime {
    std.debug.assert(row_chunks == 8);
}

extern var storage: [0]u8 align(16) addrspace(.shared);

const Problem = struct {
    out: u64,
    bias: u64,
    residual: u64,
    scale_x: u64,
    scale_w: u64,
    partials: u64,
    m: u32,
    n: u32,
    padded_n: u32,
    k_blocks: u32,
    ctas: u32,
};

pub fn Decode(comptime tokens: u32) type {
    return struct {
        const stages = configurations.stages(tokens);
        const stage_bytes = configurations.stageBytes(tokens);
        const n_tiles = tokens / 8;
        const scale_groups = (n_tiles + 7) / 8;
        const scale_words = (n_tiles + 3) / 4;
        const Ring = pipeline.Pipeline(stages, .cta);
        const Sums = [n_tiles]mma.Accumulator;

        var ring: Ring addrspace(.shared) = undefined;

        fn produce(
            map_w: *const tma.TensorMap,
            map_x: *const tma.TensorMap,
            base: u32,
            p: Problem,
            r: UnitRange,
        ) void {
            const weights = nvptx.cache.createpolicy(.evict_first, null, 1.0);
            const activations = nvptx.cache.createpolicy(.evict_last, null, 1.0);
            var slot: Ring.Slot = .{};
            var unit = r.begin;
            while (unit < r.end) : (unit += 1) {
                mbarrier.waitPhaseBounded(
                    ring.emptyBarrier(slot),
                    ~slot.phase,
                    null,
                    configurations.wait_limit_ns,
                );
                ring.producerExpect(slot, stage_bytes);
                const stage = base + slot.index * stage_bytes;
                const k: i32 = @intCast((unit % p.k_blocks) * block_k);
                const row: i32 = @intCast(unit / p.k_blocks * weight_rows);
                const full = ring.fullBarrier(slot);
                tma.load(2, stage, map_w, .{ k, row }, full, weights);
                tma.load(2, stage + weight_bytes, map_x, .{ k, 0 }, full, activations);
                slot = slot.next();
            }
        }

        fn Consumer(comptime recipe: Recipe) type {
            return struct {
                const BlockScales = switch (recipe) {
                    .mxfp8, .fp8_block128_e8m0 => struct { w: u32, x: [scale_words]u32 },
                    .fp8_block128_f32 => struct { w: f32, x: [scale_groups][2]f32 },
                    .fp8_rowwise => void,
                };

                /// With the thread selector 0 for the weight fragment and `j % 4` for token
                /// fragment `j`, the block-scaled MMA takes the byte of weight row `r` from work
                /// item `4 (r % 8) + r / 8` and the byte of token `t` of fragment `j` from work
                /// item `4 t + j % 4` (PTX ISA 9.7.16.3).
                inline fn blockScales(p: Problem, unit: u32, warp: u32, lane: u32) BlockScales {
                    const tile = unit / p.k_blocks;
                    const block = unit % p.k_blocks;
                    const span = (p.k_blocks + 3) / 4;
                    const weight_index = tile * (4 * span) + block;
                    switch (recipe) {
                        .mxfp8 => {
                            const words_w: [*]addrspace(.global) const u32 = @ptrFromInt(p.scale_w);
                            const words_x: [*]addrspace(.global) const u32 = @ptrFromInt(p.scale_x);
                            const row = tile * weight_rows + warp * 16 + lane / 4 + (lane % 2) * 8;
                            var scales: BlockScales = undefined;
                            scales.w = words_w[fp8_swizzled.atomIndex(row, block * 4, p.k_blocks) / 4];
                            inline for (&scales.x, 0..) |*word, quad| {
                                const token = @as(u32, quad) * 32 + (lane % 4) * 8 + lane / 4;
                                word.* = words_x[fp8_swizzled.atomIndex(token, block * 4, p.k_blocks) / 4];
                            }
                            return scales;
                        },
                        .fp8_block128_e8m0 => {
                            const bytes_w: [*]addrspace(.global) const u8 = @ptrFromInt(p.scale_w);
                            const bytes_x: [*]addrspace(.global) const u8 = @ptrFromInt(p.scale_x);
                            var scales: BlockScales = undefined;
                            scales.w = bytes_w[weight_index];
                            inline for (&scales.x, 0..) |*word, quad| {
                                const token = @as(u32, quad) * 32 + (lane % 4) * 8 + lane / 4;
                                word.* = bytes_x[fp8_swizzled.atomIndex(token, block, span)];
                            }
                            return scales;
                        },
                        .fp8_block128_f32 => {
                            const Factors = [*]addrspace(.global) const f32;
                            const factors_w: Factors = @ptrFromInt(p.scale_w);
                            const factors_x: Factors = @ptrFromInt(p.scale_x);
                            var scales: BlockScales = undefined;
                            scales.w = factors_w[weight_index];
                            // Each group of four lanes owns the eight token scales of one
                            // fragment. Eight groups cooperate through warp shuffles.
                            inline for (&scales.x, 0..) |*pair, g| {
                                const j = @as(u32, g * 8) + lane / 4;
                                inline for (pair, 0..) |*factor, e| {
                                    const token = j * 8 + (lane % 4) * 2 + @as(u32, e);
                                    factor.* = if (j < n_tiles) factors_x[fp8_swizzled.atomIndex(token, block, span)] else 0;
                                }
                            }
                            return scales;
                        },
                        .fp8_rowwise => return {},
                    }
                }

                inline fn multiply(
                    stage: [*]addrspace(.shared) Chunk,
                    a_lane: u32,
                    b_lane: u32,
                    lane: u32,
                    scales: BlockScales,
                    sums: *Sums,
                ) void {
                    @setEvalBranchQuota(100_000);
                    const x_stage = stage + weight_bytes / 16;
                    // FP32 block scales need a second accumulator. Pre-multiply scales
                    // before the K-loop, stream B pairs, and finish four N fragments at a time
                    // on the widest tile so peak registers stay low with zero spill.
                    const scaled = recipe == .fp8_block128_f32;
                    if (scaled) {
                        const quad = lane % 4;
                        const width = if (n_tiles > 8) 4 else n_tiles;
                        const ASource = if (width < n_tiles) [k_steps]mma.A else [*]addrspace(.shared) Chunk;
                        const a_source: ASource = if (width < n_tiles) blk: {
                            var cached: [k_steps]mma.A = undefined;
                            inline for (&cached, 0..) |*a, s| a.* = mma.loadA(stage, a_lane, s, 0);
                            break :blk cached;
                        } else stage;
                        var fx: [scale_groups][2]f32 = undefined;
                        inline for (0..scale_groups) |g| {
                            if (n_tiles % 8 == 0 or @as(u32, g * 8) + lane / 4 < n_tiles) {
                                fx[g] = .{ scales.x[g][0] * scales.w, scales.x[g][1] * scales.w };
                            } else {
                                fx[g] = .{ 0, 0 };
                            }
                        }
                        inline for (0..n_tiles / width) |group| {
                            const first = group * width;
                            var partial: [width]mma.Accumulator = @splat(zero);
                            inline for (0..k_steps) |s| {
                                const a: mma.A = if (width < n_tiles) a_source[s] else mma.loadA(a_source, a_lane, s, 0);
                                inline for (0..width / 2) |j2| {
                                    const b_pair = mma.loadB(x_stage + (first + j2 * 2) * 8 * row_chunks, b_lane, s, 2);
                                    inline for (b_pair, 0..) |b_frag, sub| {
                                        partial[j2 * 2 + sub] = mma.mmaUnitScaled(a, b_frag, partial[j2 * 2 + sub]);
                                    }
                                }
                            }
                            inline for (partial, first..) |sum, j| {
                                const owner = @as(u32, (j % 8) * 4) + quad;
                                const f0 = hw_base.warp.shuffleIdx(fx[j / 8][0], owner);
                                const f1 = hw_base.warp.shuffleIdx(fx[j / 8][1], owner);
                                inline for (0..4) |e| {
                                    const factor = if (e % 2 == 0) f0 else f1;
                                    sums[j][e] = @mulAdd(f32, sum[e], factor, sums[j][e]);
                                }
                            }
                        }
                        return;
                    }
                    inline for (0..k_steps) |s| {
                        const a: mma.A = mma.loadA(stage, a_lane, s, 0);
                        const fragments = mma.loadB(x_stage, b_lane, s, n_tiles);
                        inline for (fragments, 0..) |b, j| {
                            sums[j] = switch (recipe) {
                                .mxfp8, .fp8_block128_e8m0 => mma.mmaBlockScaled(
                                    .{
                                        .a_byte = if (recipe == .mxfp8) s else 0,
                                        .a_thread = 0,
                                        .b_byte = if (recipe == .mxfp8) s else 0,
                                        .b_thread = j % 4,
                                    },
                                    a,
                                    b,
                                    sums[j],
                                    scales.w,
                                    scales.x[j / 4],
                                ),
                                .fp8_rowwise => mma.mmaUnitScaled(a, b, sums[j]),
                                .fp8_block128_f32 => comptime unreachable,
                            };
                        }
                    }
                }

                /// Accumulator element `2 h + e` of fragment `j` holds weight row
                /// `lane / 4 + 8 h` and token `8 j + 2 (lane % 4) + e` (PTX ISA 9.7.16.5.14).
                inline fn store(
                    p: Problem,
                    tile: u32,
                    warp: u32,
                    lane: u32,
                    sums: *const Sums,
                ) void {
                    const out: [*]addrspace(.global) u16 = @ptrFromInt(p.out);
                    const token_scales: [*]addrspace(.global) const f32 = @ptrFromInt(p.scale_x);
                    const weight_scales: [*]addrspace(.global) const f32 = @ptrFromInt(p.scale_w);
                    inline for (0..2) |h| {
                        const column = tile * weight_rows + warp * 16 + lane / 4 + h * 8;
                        const inside = column < p.n;
                        const weight_factor = if (recipe == .fp8_rowwise and inside)
                            nvptx.cache.loadNonCoherent(.cache_all_levels, &weight_scales[column])
                        else
                            1;
                        const bias_term = if (p.bias != 0 and inside) blk: {
                            const bias: [*]addrspace(.global) const u16 = @ptrFromInt(p.bias);
                            break :blk bf16.toF32(nvptx.cache.loadNonCoherent(.cache_all_levels, &bias[column]));
                        } else 0;
                        inline for (0..n_tiles) |j| {
                            inline for (0..2) |e| {
                                const token = @as(u32, j) * 8 + (lane % 4) * 2 + @as(u32, e);
                                if (token < p.m and inside) {
                                    var x = sums[j][h * 2 + e];
                                    if (recipe == .fp8_rowwise) {
                                        x = x * nvptx.cache.loadNonCoherent(.cache_all_levels, &token_scales[token]) * weight_factor;
                                    }
                                    const token64: u64 = token;
                                    if (p.residual != 0) {
                                        const residual: [*]addrspace(.global) const u16 =
                                            @ptrFromInt(p.residual);
                                        x += bf16.toF32(nvptx.cache.load(.{ .l1_eviction_priority = .no_allocate }, &residual[token64 * p.n + column]));
                                    }
                                    if (p.bias != 0) x += bias_term;
                                    nvptx.cache.store(.{ .operator = .cache_streaming }, &out[token64 * p.n + column], nvptx.bf16FromF32(x));
                                }
                            }
                        }
                    }
                }

                inline fn storePartial(
                    p: Problem,
                    slot: u32,
                    warp: u32,
                    lane: u32,
                    sums: *const Sums,
                ) void {
                    const partials: [*]addrspace(.global) f32 = @ptrFromInt(p.partials);
                    const partial_slot: u64 = @as(u64, @workGroupId(0)) * 2 + slot;
                    inline for (0..2) |h| {
                        const row = warp * 16 + lane / 4 + h * 8;
                        inline for (0..n_tiles) |j| {
                            inline for (0..2) |e| {
                                const token = @as(u32, j) * 8 + (lane % 4) * 2 + @as(u32, e);
                                if (token < p.m) {
                                    const index = decode_schedule.partialRowOffset(
                                        partial_slot,
                                        tokens,
                                        token,
                                        weight_rows,
                                    ) + row;
                                    nvptx.cache.store(.{ .operator = .cache_streaming }, &partials[index], sums[j][h * 2 + e]);
                                }
                            }
                        }
                    }
                }

                fn run(p: Problem, r: UnitRange, base: u32, warp: u32, lane: u32) void {
                    const a_lane = tma.swizzle128(warp * 16 + lane % 16, lane / 16);
                    const b_lane = tma.swizzle128(lane % 8 + lane / 16 * 8, (lane / 8) % 2);
                    const first_tile = r.firstTile();
                    var sums: Sums = @splat(zero);
                    var slot: Ring.Slot = .{};
                    var scales = if (!r.isEmpty())
                        blockScales(p, r.begin, warp, lane)
                    else
                        undefined;
                    var unit = r.begin;
                    while (unit < r.end) : (unit += 1) {
                        const next_scales = blockScales(p, @min(unit + 1, r.end - 1), warp, lane);
                        mbarrier.waitPhaseBounded(
                            ring.fullBarrier(slot),
                            slot.phase,
                            null,
                            configurations.wait_limit_ns,
                        );
                        const stage: [*]addrspace(.shared) Chunk =
                            @ptrFromInt(base + slot.index * stage_bytes);
                        multiply(stage, a_lane, b_lane, lane, scales, &sums);
                        nvptx.barWarpSync(.all);
                        if (lane == 0) ring.consumerRelease(slot);
                        slot = slot.next();
                        scales = next_scales;
                        const tile = unit / p.k_blocks;
                        const tile_end = (tile + 1) * p.k_blocks;
                        if (unit + 1 == tile_end or unit + 1 == r.end) {
                            const whole = tile * p.k_blocks >= r.begin and tile_end <= r.end;
                            if (whole) {
                                store(p, tile, warp, lane, &sums);
                            } else {
                                const partial_slot: u32 = @intFromBool(tile != first_tile);
                                storePartial(p, partial_slot, warp, lane, &sums);
                            }
                            sums = @splat(zero);
                        }
                    }
                }
            };
        }

        pub fn Kernel(comptime recipe: Recipe) type {
            return struct {
                pub fn kernel(args_wire: anytype) void {
                    const map_w = args_wire.w_map;
                    const map_x = args_wire.x_map;
                    const out = args_wire.out;
                    const bias = args_wire.bias;
                    const residual = args_wire.residual;
                    const scale_x = args_wire.scale_x;
                    const scale_w = args_wire.scale_w;
                    const partials = args_wire.partials;
                    const m = args_wire.m;
                    const n = args_wire.n;
                    const padded_n = args_wire.padded_n;
                    const k = args_wire.k;
                    const ctas = args_wire.ctas;

                    const p: Problem = .{
                        .out = @intFromPtr(out),
                        .bias = @intFromPtr(bias),
                        .residual = @intFromPtr(residual),
                        .scale_x = @intFromPtr(scale_x),
                        .scale_w = @intFromPtr(scale_w),
                        .partials = @intFromPtr(partials),
                        .m = m,
                        .n = n,
                        .padded_n = padded_n,
                        .k_blocks = k / block_k,
                        .ctas = ctas,
                    };
                    const thread = @workItemId(0);
                    const warp = thread / 32;
                    const lane = thread % 32;
                    const base = std.mem.alignForward(
                        u32,
                        tma.sharedAddress(&storage),
                        configurations.swizzle_alignment,
                    );
                    if (thread == 0) {
                        nvptx.cache.prefetchTensormap(map_w);
                        nvptx.cache.prefetchTensormap(map_x);
                        ring.init(1, configurations.consumer_warps);
                    }
                    nvptx.barrierSyncAligned(.work_group, null);
                    nvptx.griddepcontrol(.wait);
                    nvptx.griddepcontrol(.launch_dependents);
                    const r = UnitRange.of(
                        p.k_blocks,
                        p.padded_n / weight_rows,
                        @workGroupId(0),
                        p.ctas,
                    );
                    if (warp == configurations.consumer_warps) {
                        if (lane == 0) produce(map_w, map_x, base, p, r);
                        return;
                    }
                    Consumer(recipe).run(p, r, base, warp, lane);
                }
            };
        }
    };
}
