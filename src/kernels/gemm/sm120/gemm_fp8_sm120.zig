//! The product `A Bᵀ` of two FP8 packs on compute capability 12.x. One producer warp copies
//! 128-deep K stages of `A` and `B` by TMA into a ring of shared buffers. Eight consumer warps read
//! fragments with `ldmatrix`, multiply with `mma.sync.m16n8k32` and store BF16 results.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const hw_async = @import("hw_async");
const mma = @import("hw_mma_sm120");
const configurations = configs.gemm_fp8_sm120;
const raster = configs.tile_order;
const cluster = hw_async.cluster;
const tma = hw_async.tma_nd;
const pipeline = hw_async.pipeline;
const mbarrier = hw_async.mbarrier;
const bf16 = hw_base.bf16;
const fp8 = @import("hw_fp8");
const fp8_swizzled = fp8.swizzled;
const warp_ops = hw_base.warp;
const glu_math = @import("glu");
const quad_transpose = @import("quad_transpose");

const Recipe = configurations.Recipe;
const Tile = configurations.Tile;
const Epilogue = configurations.Epilogue;
const Chunk = bf16.Chunk;
const zero: mma.Accumulator = @splat(0);

extern var storage: [0]u8 align(16) addrspace(.shared);

const Problem = struct {
    out: u64,
    bias: u64,
    residual: u64,
    scale_a: u64,
    scale_b: u64,
    scale_b_hi: u64 = 0,
    m: u32,
    n: u32,
    padded_n: u32,
    k_blocks: u32,
    low: u64 = 0,
    up: u64 = 0,
    rank: u32 = 0,
    h_scales: u64 = 0,
    z: u64 = 0,
    half: u32 = 0,
    hidden: u32 = 0,
    gate_first: bool = false,
    limit: f32 = 0,
    q: u64 = 0,
    kv: u64 = 0,
    qk_scales: u64 = 0,
    scales_bf16: bool = false,
    rope: u64 = 0,
    attn_dim: u32 = 0,
    rope_width: u32 = 0,
    eps: f32 = 0,
    partials: u64 = 0,
    splits: u32 = 0,
    split: u32 = 0,
    split_band: u32 = 0,
    k_first: u32 = 0,
    k_total: u32 = 0,
    /// Runtime zero (`n & 1`, `half & 1`, or `attn_dim & 1`, always 0 on valid SM120 launches)
    /// used to form a 1-instruction RAW dependency from `mmaStep(0)` to scalar scale `LDG`s
    /// so `ptxas` cannot hoist `next_scales` above the current stage's `W`-barrier wait.
    zero_mask: u32 = 0,
};

pub const Position = struct {
    row_tile: u32,
    column_tile: u32,
};

const GridRaster = struct {
    tiles_m: u32,
    tiles_n: u32,
    panel: u32,
    by_columns: bool,
    skip_acqbulk: bool = false,
};

/// Returns the tile of C of work group `tile`. Work groups visit tiles in serpentine panels of
/// `panel` tile rows (or `panel` tile columns when `by_columns` holds), reversing sweep direction
/// on odd panels so adjacent panels reuse tiles of A and B in L2.
pub inline fn rasterPosition(
    panel: u32,
    by_columns: bool,
    tile: u32,
    tiles_m: u32,
    tiles_n: u32,
) Position {
    const pos = raster.serpentineTile(tile, tiles_m, tiles_n, panel, by_columns);
    return .{ .row_tile = pos.m, .column_tile = pos.n };
}

const head_dim = configurations.qkv_head_dim;

const bf16_mma: nvptx.matrix.MmaOptions = .{
    .shape = .m16n8k16,
    .accumulator = .f32,
    .element = .bf16,
};

pub fn Gemm(comptime tile: Tile, comptime epilogue: Epilogue) type {
    return struct {
        const glu = epilogue == .swiglu or epilogue == .geglu_tanh;
        const split_k = epilogue == .split;
        /// A GLU tile computes `glu_columns` columns of `h`. Each warp multiplies its 32 columns
        /// of `lo` and of `hi`, which the B stage holds as two contiguous 128-row halves:
        /// `lo[0..128]` followed by `hi[0..128]`.
        const glu_columns = tile_n / 2;
        const Ring = pipeline.Pipeline(tile.stages, .cta);
        const tile_m = tile.m;
        const tile_n = tile.n;
        const tile_k = tile.k;
        const stage_bytes = tile.stageBytes();
        const row_chunks = tile_k / 16;
        const warp_m = tile_m / tile.warps_m;
        const warp_n = tile_n / tile.warps_n;
        const m_tiles = warp_m / 16;
        const n_tiles = warp_n / 8;
        const k_steps = tile_k / 32;
        const a_bytes = tile_m * tile_k;
        const use_clc = tile.stages == 2 and tile.producer_warp and epilogue != .split;
        const no_tile = std.math.maxInt(u32);
        const Accumulators = [m_tiles][n_tiles]mma.Accumulator;

        const WorkItem = extern struct {
            tile_row: u32,
            tile_column: u32,
            valid: u32,
            _pad: u32 = 0,
        };

        var ring: Ring addrspace(.shared) = undefined;
        var work_full: if (use_clc) nvptx.Mbarrier else [0]u8 addrspace(.shared) = undefined;
        var work_empty: if (use_clc) nvptx.Mbarrier else [0]u8 addrspace(.shared) = undefined;
        var work_item: if (use_clc) WorkItem else [0]u32 align(16) addrspace(.shared) = undefined;
        var cancel_response: if (use_clc) cluster.CancelResponse else [0]u32 align(16) addrspace(.shared) = undefined;
        var cancel_full: if (use_clc) nvptx.Mbarrier else [0]u8 addrspace(.shared) = undefined;
        var qkv_partials: if (epilogue == .qk_rms_norm_rope) [4][32]f32 else [0]f32 align(16) addrspace(.shared) = undefined;

        comptime {
            std.debug.assert(row_chunks == 8);
            std.debug.assert(n_tiles % 4 == 0);
            if (glu or epilogue == .qk_rms_norm_rope) {
                std.debug.assert(n_tiles == 8);
            }
            if (glu) {
                std.debug.assert(glu_columns == 64 or glu_columns == configurations.dense_glu_box_rows);
            }
            if (tile.producer_registers != 0 or tile.consumer_registers != 0) {
                std.debug.assert(tile.producer_warp and tile.producerWarpCount() == 4);
                const total = (configurations.consumer_warps * tile.consumer_registers +
                    tile.producerWarpCount() * tile.producer_registers) * 32;
                std.debug.assert(total <= 65_536);
            }
        }

        const Loader = struct {
            map_a: *const tma.TensorMap,
            map_b: *const tma.TensorMap,
            map_b_hi: *const tma.TensorMap,
            base: u32,
            tile_row: u32,
            tile_column: u32,
            k_first: u32 = 0,

            fn load(loader: Loader, slot: Ring.Slot, block: u32) void {
                mbarrier.waitPhaseBounded(
                    ring.emptyBarrier(slot),
                    ~slot.phase,
                    null,
                    configurations.wait_limit_ns,
                );
                ring.producerExpect(slot, stage_bytes);
                const stage = loader.base + slot.index * stage_bytes;
                const first = if (split_k) loader.k_first else 0;
                const k: i32 = @intCast((first + block) * tile_k);
                const full = ring.fullBarrier(slot);
                tma.load(2, stage, loader.map_a, .{ k, @intCast(loader.tile_row) }, full, null);
                const column: i32 = @intCast(loader.tile_column);
                if (glu) {
                    tma.load(2, stage + a_bytes, loader.map_b, .{ k, column }, full, null);
                    tma.load(
                        2,
                        stage + a_bytes + glu_columns * tile_k,
                        loader.map_b_hi,
                        .{ k, column },
                        full,
                        null,
                    );
                } else {
                    tma.load(2, stage + a_bytes, loader.map_b, .{ k, column }, full, null);
                }
            }
            fn loadStage(
                loader: Loader,
                comptime stage_idx: u32,
                block: u32,
                comptime wait_empty: bool,
                empty_phase: u32,
            ) void {
                if (comptime wait_empty) {
                    mbarrier.waitPhaseBounded(
                        &ring.empty[stage_idx],
                        empty_phase,
                        null,
                        configurations.wait_limit_ns,
                    );
                }
                const full = &ring.full[stage_idx];
                _ = full.arriveExpectTx(stage_bytes);
                const stage = loader.base + stage_idx * stage_bytes;
                const first = if (split_k) loader.k_first else 0;
                const k: i32 = @intCast((first + block) * tile_k);
                tma.load(2, stage, loader.map_a, .{ k, @intCast(loader.tile_row) }, full, null);
                const column: i32 = @intCast(loader.tile_column);
                if (glu) {
                    tma.load(2, stage + a_bytes, loader.map_b, .{ k, column }, full, null);
                    tma.load(
                        2,
                        stage + a_bytes + glu_columns * tile_k,
                        loader.map_b_hi,
                        .{ k, column },
                        full,
                        null,
                    );
                } else {
                    tma.load(2, stage + a_bytes, loader.map_b, .{ k, column }, full, null);
                }
            }
        };

        fn requestCancel(requests: *u32) void {
            if (requests.* > 0) nvptx.fenceProxyAsync(.shared);
            _ = cancel_full.arriveExpectTx(@sizeOf(cluster.CancelResponse));
            cluster.tryCancel(&cancel_response, &cancel_full, false);
            requests.* += 1;
        }

        fn publishWork(work_phase: *u32, item: WorkItem) void {
            mbarrier.waitPhaseBounded(&work_empty, work_phase.* ^ 1, null, configurations.wait_limit_ns);
            work_item = item;
            _ = work_full.arrive();
            work_phase.* ^= 1;
        }

        fn produceClc(
            map_a: *const tma.TensorMap,
            map_b: *const tma.TensorMap,
            map_b_hi: *const tma.TensorMap,
            base: u32,
            grid: GridRaster,
            k_blocks: u32,
        ) void {
            var work_phase: u32 = 0;
            var requests: u32 = 0;
            var ring_phase: u32 = 0;
            const col_step: u32 = if (glu) glu_columns else tile_n;
            while (true) {
                const cta_id: u32 = if (requests == 0)
                    @workGroupId(0)
                else blk: {
                    mbarrier.waitPhaseBounded(
                        &cancel_full,
                        requests - 1,
                        null,
                        configurations.wait_limit_ns,
                    );
                    break :blk cluster.firstCtaid(&cancel_response, 0);
                };
                if (cta_id == no_tile) {
                    publishWork(&work_phase, .{
                        .tile_row = 0,
                        .tile_column = 0,
                        .valid = 0,
                    });
                    return;
                }
                const pos = rasterPosition(
                    grid.panel,
                    grid.by_columns,
                    cta_id,
                    grid.tiles_m,
                    grid.tiles_n,
                );
                const tile_row = pos.row_tile * tile_m;
                const tile_column = pos.column_tile * col_step;
                publishWork(&work_phase, .{
                    .tile_row = tile_row,
                    .tile_column = tile_column,
                    .valid = 1,
                });
                const loader: Loader = .{
                    .map_a = map_a,
                    .map_b = map_b,
                    .map_b_hi = map_b_hi,
                    .base = base,
                    .tile_row = tile_row,
                    .tile_column = tile_column,
                };
                var block: u32 = 0;
                while (block + 2 <= k_blocks) : (block += 2) {
                    loader.loadStage(0, block, true, ring_phase ^ 1);
                    loader.loadStage(1, block + 1, true, ring_phase ^ 1);
                    ring_phase ^= 1;
                }
                if (block < k_blocks) {
                    loader.loadStage(0, block, true, ring_phase ^ 1);
                    mbarrier.waitPhaseBounded(
                        &ring.empty[1],
                        ring_phase ^ 1,
                        null,
                        configurations.wait_limit_ns,
                    );
                    _ = ring.full[1].arrive();
                    ring_phase ^= 1;
                }
                requestCancel(&requests);
            }
        }

        fn produce(loader: Loader, first: u32, k_blocks: u32) void {
            if (comptime tile.stages == 2 and tile.producer_warp) {
                std.debug.assert(first == 0);
                if (k_blocks == 0) return;
                loader.loadStage(0, 0, false, 0);
                if (k_blocks == 1) return;
                loader.loadStage(1, 1, false, 0);
                var block: u32 = 2;
                var empty_phase: u32 = 0;
                while (block + 2 <= k_blocks) : (block += 2) {
                    loader.loadStage(0, block, true, empty_phase);
                    loader.loadStage(1, block + 1, true, empty_phase);
                    empty_phase ^= 1;
                }
                if (block < k_blocks) {
                    loader.loadStage(0, block, true, empty_phase);
                }
                return;
            }
            if (comptime tile.stages == 3 and tile.producer_warp) {
                std.debug.assert(first == 0);
                if (k_blocks == 0) return;
                loader.loadStage(0, 0, false, 0);
                if (k_blocks == 1) return;
                loader.loadStage(1, 1, false, 0);
                if (k_blocks == 2) return;
                loader.loadStage(2, 2, false, 0);
                var block: u32 = 3;
                var empty_phase: u32 = 0;
                while (block + 3 <= k_blocks) : (block += 3) {
                    loader.loadStage(0, block, true, empty_phase);
                    loader.loadStage(1, block + 1, true, empty_phase);
                    loader.loadStage(2, block + 2, true, empty_phase);
                    empty_phase ^= 1;
                }
                if (block < k_blocks) {
                    loader.loadStage(0, block, true, empty_phase);
                    if (block + 1 < k_blocks) {
                        loader.loadStage(1, block + 1, true, empty_phase);
                    }
                }
                return;
            }
            var slot: Ring.Slot = .{};
            slot = slot.advance(first);
            var block = first;
            while (block < k_blocks) : (block += 1) {
                loader.load(slot, block);
                slot = slot.next();
            }
        }

        fn Consumer(comptime recipe: Recipe) type {
            return struct {
                const scaled_rows = recipe == .fp8_block128_f32 or recipe == .fp8_rowwise;
                const WeightFactor = if (glu) [2]f32 else f32;

                var glu_partials: if (use_clc and glu and recipe == .fp8_block128_e8m0)
                    [configurations.consumer_warps][16]f32
                else
                    [0]f32 align(16) addrspace(.shared) = undefined;

                /// Work item `lane` holds rows `lane / 4` and `lane / 4 + 8` of each accumulator
                /// fragment (PTX ISA 9.7.16.5.10).
                inline fn fragmentRow(
                    warp_row: u32,
                    comptime i: u32,
                    comptime h: u32,
                    lane: u32,
                ) u32 {
                    return warp_row + i * 16 + lane / 4 + h * 8;
                }

                inline fn scaleRow(row0: u32, comptime pair: u32, lane: u32) u32 {
                    return row0 + (pair * 2 + (lane / 2) % 2) * 16 + lane / 4 + (lane % 2) * 8;
                }

                /// The scales of one K block: E8M0 words for the block-scaled MMA or FP32
                /// factors. For `fp8_block128_f32`, the four lanes of a quad share the same
                /// fragment rows (`lane / 4`), so lane `q = lane % 4` loads only A fragment
                /// `4 * g + q` (4x fewer global `scale_a` loads) and `multiply` broadcasts
                /// each row's pair across the quad via `shfl.sync.idx`.
                const a_scale_groups = (m_tiles + 3) / 4;
                const BlockScales = switch (recipe) {
                    .mxfp8, .fp8_block128_e8m0 => struct { a: [m_tiles / 2]u32, b: [n_tiles / 4]u32 },
                    .fp8_block128_f32 => struct { a: [a_scale_groups][2]f32, b: WeightFactor },
                    .fp8_rowwise => void,
                };

                /// For `.mxfp8`, with thread selectors `i % 2` for `A` and `j % 4` for `B`
                /// (PTX ISA 9.7.16.3), rows `r0` and `r0 + 32` (for `row0 % 64 == 0`) are
                /// adjacent `u32` words at an 8-byte-aligned offset inside each 512-byte `128x4`
                /// scale atom, allowing one 64-bit load stepping 512 bytes per K-block. The same
                /// pairing holds for `B` on `wide` (`warp_n = 64`) when `!glu`.
                const ScaleLoader = if (recipe == .mxfp8) struct {
                    a: [*]addrspace(.global) const u8,
                    b: [*]addrspace(.global) const u8,
                    b_hi: if (glu) [*]addrspace(.global) const u8 else void,

                    comptime {
                        std.debug.assert(tile_m % 128 == 0 and (warp_m == 64 or warp_m == 32));
                        std.debug.assert(m_tiles == 4 or m_tiles == 2);
                        if (!glu and n_tiles / 4 == 2) {
                            std.debug.assert(tile_n % 128 == 0 and warp_n == 64);
                        }
                        if (glu) std.debug.assert(n_tiles == 8);
                    }

                    inline fn init(p: Problem, row0: u32, tile_column0: u32, lane: u32) @This() {
                        const k_blocks = if (split_k) p.k_total else p.k_blocks;
                        const first_step: u64 = if (split_k)
                            @as(u64, p.k_first) * fp8_swizzled.atom_bytes
                        else
                            0;
                        const r0 = scaleRow(row0, 0, lane);
                        const a_off = fp8_swizzled.atomIndex(r0, 0, k_blocks) + first_step;
                        const last_column0 = (p.n -| 1) / 128 * 128 + 128 - warp_n;
                        const column0 = if (comptime tile_n > 128 and !glu)
                            @min(tile_column0, last_column0)
                        else
                            tile_column0;
                        const c0 = column0 + (lane % 4) * 8 + lane / 4;
                        const b_off = fp8_swizzled.atomIndex(c0, 0, k_blocks) + first_step;
                        return .{
                            .a = @ptrFromInt(p.scale_a + a_off),
                            .b = @ptrFromInt(p.scale_b + b_off),
                            .b_hi = if (glu) @ptrFromInt(p.scale_b_hi + b_off) else {},
                        };
                    }

                    inline fn advance(self: *@This()) void {
                        self.a += fp8_swizzled.atom_bytes;
                        self.b += fp8_swizzled.atom_bytes;
                        if (glu) self.b_hi += fp8_swizzled.atom_bytes;
                    }

                    inline fn load(
                        self: @This(),
                        _: Problem,
                        _: u32,
                        _: u32,
                        _: u32,
                        _: u32,
                    ) BlockScales {
                        var scales: BlockScales = undefined;
                        if (comptime m_tiles / 2 == 2) {
                            const a_pair_ptr: *addrspace(.global) const @Vector(2, u32) =
                                @ptrCast(@alignCast(self.a));
                            const a_pair = a_pair_ptr.*;
                            scales.a = .{ a_pair[0], a_pair[1] };
                        } else {
                            const a_ptr: *addrspace(.global) const u32 =
                                @ptrCast(@alignCast(self.a));
                            scales.a = .{a_ptr.*};
                        }
                        if (glu) {
                            const b_ptr: *addrspace(.global) const u32 =
                                @ptrCast(@alignCast(self.b));
                            const b_hi_ptr: *addrspace(.global) const u32 =
                                @ptrCast(@alignCast(self.b_hi));
                            scales.b = .{ b_ptr.*, b_hi_ptr.* };
                        } else if (comptime n_tiles / 4 == 2) {
                            const b_pair_ptr: *addrspace(.global) const @Vector(2, u32) =
                                @ptrCast(@alignCast(self.b));
                            const b_pair = b_pair_ptr.*;
                            scales.b = .{ b_pair[0], b_pair[1] };
                        } else {
                            const b_ptr: *addrspace(.global) const u32 =
                                @ptrCast(@alignCast(self.b));
                            scales.b = .{b_ptr.*};
                        }
                        return scales;
                    }

                    /// Predicates scalar/narrow scale loads on `(bitCast(anchor) & zero_mask) == 0`
                    /// (always true since `zero_mask == 0`) so `ptxas` cannot hoist any `LDG` above
                    /// the `QMMA.SF` that produced `anchor` and retired the current stage's `W`-barrier.
                    inline fn loadAfter(
                        self: @This(),
                        _: Problem,
                        _: u32,
                        _: u32,
                        _: u32,
                        _: u32,
                        anchor: f32,
                        zero_mask: u32,
                    ) BlockScales {
                        const bits: u32 = @bitCast(anchor);
                        if (comptime glu) {
                            var b0: u32 = undefined;
                            var b1: u32 = undefined;
                            if (comptime m_tiles / 2 == 2) {
                                var a0: u32 = undefined;
                                var a1: u32 = undefined;
                                asm volatile (
                                    \\{
                                    \\  .reg .u32 %z;
                                    \\  .reg .pred %p;
                                    \\  and.b32 %z, %[bits], %[mask];
                                    \\  setp.eq.u32 %p, %z, 0;
                                    \\  @%p ld.global.v2.u32 {%[a0], %[a1]}, [%[pa]];
                                    \\  @%p ld.global.u32 %[b0], [%[pb]];
                                    \\  @%p ld.global.u32 %[b1], [%[pbh]];
                                    \\}
                                    : [a0] "=r" (a0),
                                      [a1] "=r" (a1),
                                      [b0] "=r" (b0),
                                      [b1] "=r" (b1),
                                    : [bits] "r" (bits),
                                      [mask] "r" (zero_mask),
                                      [pa] "l" (self.a),
                                      [pb] "l" (self.b),
                                      [pbh] "l" (self.b_hi),
                                );
                                return .{ .a = .{ a0, a1 }, .b = .{ b0, b1 } };
                            } else {
                                comptime std.debug.assert(m_tiles / 2 == 1);
                                var a0: u32 = undefined;
                                asm volatile (
                                    \\{
                                    \\  .reg .u32 %z;
                                    \\  .reg .pred %p;
                                    \\  and.b32 %z, %[bits], %[mask];
                                    \\  setp.eq.u32 %p, %z, 0;
                                    \\  @%p ld.global.u32 %[a0], [%[pa]];
                                    \\  @%p ld.global.u32 %[b0], [%[pb]];
                                    \\  @%p ld.global.u32 %[b1], [%[pbh]];
                                    \\}
                                    : [a0] "=r" (a0),
                                      [b0] "=r" (b0),
                                      [b1] "=r" (b1),
                                    : [bits] "r" (bits),
                                      [mask] "r" (zero_mask),
                                      [pa] "l" (self.a),
                                      [pb] "l" (self.b),
                                      [pbh] "l" (self.b_hi),
                                );
                                return .{ .a = .{a0}, .b = .{ b0, b1 } };
                            }
                        }
                        if (comptime m_tiles / 2 == 2 and n_tiles / 4 == 1) {
                            var a0: u32 = undefined;
                            var a1: u32 = undefined;
                            var b0: u32 = undefined;
                            asm volatile (
                                \\{
                                \\  .reg .u32 %z;
                                \\  .reg .pred %p;
                                \\  and.b32 %z, %[bits], %[mask];
                                \\  setp.eq.u32 %p, %z, 0;
                                \\  @%p ld.global.v2.u32 {%[a0], %[a1]}, [%[pa]];
                                \\  @%p ld.global.u32 %[b0], [%[pb]];
                                \\}
                                : [a0] "=r" (a0),
                                  [a1] "=r" (a1),
                                  [b0] "=r" (b0),
                                : [bits] "r" (bits),
                                  [mask] "r" (zero_mask),
                                  [pa] "l" (self.a),
                                  [pb] "l" (self.b),
                            );
                            return .{ .a = .{ a0, a1 }, .b = .{b0} };
                        }
                        if (comptime m_tiles / 2 == 1 and n_tiles / 4 == 2) {
                            var a0: u32 = undefined;
                            var b0: u32 = undefined;
                            var b1: u32 = undefined;
                            asm volatile (
                                \\{
                                \\  .reg .u32 %z;
                                \\  .reg .pred %p;
                                \\  and.b32 %z, %[bits], %[mask];
                                \\  setp.eq.u32 %p, %z, 0;
                                \\  @%p ld.global.u32 %[a0], [%[pa]];
                                \\  @%p ld.global.v2.u32 {%[b0], %[b1]}, [%[pb]];
                                \\}
                                : [a0] "=r" (a0),
                                  [b0] "=r" (b0),
                                  [b1] "=r" (b1),
                                : [bits] "r" (bits),
                                  [mask] "r" (zero_mask),
                                  [pa] "l" (self.a),
                                  [pb] "l" (self.b),
                            );
                            return .{ .a = .{a0}, .b = .{ b0, b1 } };
                        }
                        return self.load(undefined, 0, 0, 0, 0);
                    }
                } else struct {
                    inline fn init(_: Problem, _: u32, _: u32, _: u32) @This() {
                        return .{};
                    }

                    inline fn advance(_: *@This()) void {}

                    inline fn load(
                        _: @This(),
                        p: Problem,
                        rel_block: u32,
                        row0: u32,
                        tile_column0: u32,
                        lane: u32,
                    ) BlockScales {
                        const first = if (split_k) p.k_first else 0;
                        return blockScales(p, first + rel_block, row0, tile_column0, lane);
                    }

                    inline fn loadAfter(
                        _: @This(),
                        p: Problem,
                        rel_block: u32,
                        row0: u32,
                        tile_column0: u32,
                        lane: u32,
                        anchor: f32,
                        zero_mask: u32,
                    ) BlockScales {
                        const first = if (split_k) p.k_first else 0;
                        if (comptime recipe == .fp8_block128_e8m0 and m_tiles / 2 == 2) {
                            return blockScalesE8m0After(
                                p,
                                first + rel_block,
                                row0,
                                tile_column0,
                                lane,
                                anchor,
                                zero_mask,
                            );
                        }
                        return blockScales(p, first + rel_block, row0, tile_column0, lane);
                    }
                };

                inline fn blockScalesE8m0After(
                    p: Problem,
                    block: u32,
                    row0: u32,
                    tile_column0: u32,
                    lane: u32,
                    anchor: f32,
                    zero_mask: u32,
                ) BlockScales {
                    comptime std.debug.assert(recipe == .fp8_block128_e8m0 and m_tiles / 2 == 2);
                    const last_column0 = (p.n -| 1) / 128 * 128 + 128 - warp_n;
                    const column0 = if (tile_n > 128 and !glu)
                        @min(tile_column0, last_column0)
                    else
                        tile_column0;
                    const k_blocks = if (split_k) p.k_total else p.k_blocks;
                    const span = (k_blocks + 3) / 4;
                    const weight_index = column0 / 128 * (4 * span) + block +
                        if (comptime use_clc and recipe == .fp8_block128_e8m0) (lane & p.zero_mask) else 0;
                    const bytes_a: [*]addrspace(.global) const u8 = @ptrFromInt(p.scale_a);
                    const bytes_b: [*]addrspace(.global) const u8 = @ptrFromInt(p.scale_b);
                    const pa0 = &bytes_a[fp8_swizzled.atomIndex(scaleRow(row0, 0, lane), block, span)];
                    const pa1 = &bytes_a[fp8_swizzled.atomIndex(scaleRow(row0, 1, lane), block, span)];
                    const pb = &bytes_b[weight_index];
                    const bits: u32 = @bitCast(anchor);
                    var a0: u32 = undefined;
                    var a1: u32 = undefined;
                    var b0: u32 = undefined;
                    if (comptime glu) {
                        const bytes_b_hi: [*]addrspace(.global) const u8 = @ptrFromInt(p.scale_b_hi);
                        const pbh = &bytes_b_hi[weight_index];
                        var b1: u32 = undefined;
                        asm volatile (
                            \\{
                            \\  .reg .u32 %z;
                            \\  .reg .pred %p;
                            \\  and.b32 %z, %[bits], %[mask];
                            \\  setp.eq.u32 %p, %z, 0;
                            \\  @%p ld.global.u8 %[a0], [%[pa0]];
                            \\  @%p ld.global.u8 %[a1], [%[pa1]];
                            \\  @%p ld.global.u8 %[b0], [%[pb]];
                            \\  @%p ld.global.u8 %[b1], [%[pbh]];
                            \\}
                            : [a0] "=r" (a0),
                              [a1] "=r" (a1),
                              [b0] "=r" (b0),
                              [b1] "=r" (b1),
                            : [bits] "r" (bits),
                              [mask] "r" (zero_mask),
                              [pa0] "l" (pa0),
                              [pa1] "l" (pa1),
                              [pb] "l" (pb),
                              [pbh] "l" (pbh),
                        );
                        return .{ .a = .{ a0, a1 }, .b = .{ b0, b1 } };
                    }
                    asm volatile (
                        \\{
                        \\  .reg .u32 %z;
                        \\  .reg .pred %p;
                        \\  and.b32 %z, %[bits], %[mask];
                        \\  setp.eq.u32 %p, %z, 0;
                        \\  @%p ld.global.u8 %[a0], [%[pa0]];
                        \\  @%p ld.global.u8 %[a1], [%[pa1]];
                        \\  @%p ld.global.u8 %[b0], [%[pb]];
                        \\}
                        : [a0] "=r" (a0),
                          [a1] "=r" (a1),
                          [b0] "=r" (b0),
                        : [bits] "r" (bits),
                          [mask] "r" (zero_mask),
                          [pa0] "l" (pa0),
                          [pa1] "l" (pa1),
                          [pb] "l" (pb),
                    );
                    return .{ .a = .{ a0, a1 }, .b = @splat(b0) };
                }

                /// With the thread selectors `i % 2` for fragment `i` of `A` and `j % 4` for
                /// fragment `j` of `B`, the block-scaled MMA takes the byte of row `r` of
                /// fragment `i` from work item `4 (r % 8) + 2 (i % 2) + r / 8` and the byte of
                /// column `n` of fragment `j` from work item `4 n + j % 4` (PTX ISA 9.7.16.3).
                inline fn blockScales(
                    p: Problem,
                    block: u32,
                    row0: u32,
                    tile_column0: u32,
                    lane: u32,
                ) BlockScales {
                    const last_column0 = (p.n -| 1) / 128 * 128 + 128 - warp_n;
                    const column0 = if (tile_n > 128 and !glu)
                        @min(tile_column0, last_column0)
                    else
                        tile_column0;
                    const k_blocks = if (split_k) p.k_total else p.k_blocks;
                    const span = (k_blocks + 3) / 4;
                    const weight_index = column0 / 128 * (4 * span) + block +
                        if (comptime use_clc and recipe == .fp8_block128_e8m0) (lane & p.zero_mask) else 0;
                    switch (recipe) {
                        .mxfp8 => comptime unreachable,
                        .fp8_block128_e8m0 => {
                            const bytes_a: [*]addrspace(.global) const u8 = @ptrFromInt(p.scale_a);
                            const bytes_b: [*]addrspace(.global) const u8 = @ptrFromInt(p.scale_b);
                            const bytes_b_hi: [*]addrspace(.global) const u8 = @ptrFromInt(p.scale_b_hi);
                            var scales: BlockScales = undefined;
                            inline for (&scales.a, 0..) |*word, pair| {
                                const row = scaleRow(row0, pair, lane);
                                word.* = bytes_a[fp8_swizzled.atomIndex(row, block, span)];
                            }
                            scales.b = if (glu)
                                .{ bytes_b[weight_index], bytes_b_hi[weight_index] }
                            else
                                @splat(bytes_b[weight_index]);
                            return scales;
                        },
                        .fp8_block128_f32 => {
                            const Factors = [*]addrspace(.global) const f32;
                            const factors_a: Factors = @ptrFromInt(p.scale_a);
                            const factors_b: Factors = @ptrFromInt(p.scale_b);
                            const factors_b_hi: Factors = @ptrFromInt(p.scale_b_hi);
                            var scales: BlockScales = undefined;
                            const quad_lane = lane % 4;
                            inline for (&scales.a, 0..) |*pair, g| {
                                const i: u32 = @as(u32, g * 4) + quad_lane;
                                if (m_tiles % 4 == 0 or i < m_tiles) {
                                    inline for (pair, 0..) |*factor, h| {
                                        const row = row0 + i * 16 + lane / 4 + @as(u32, h) * 8;
                                        factor.* = factors_a[fp8_swizzled.atomIndex(row, block, span)];
                                    }
                                }
                            }
                            scales.b = if (glu)
                                .{ factors_b[weight_index], factors_b_hi[weight_index] }
                            else
                                factors_b[weight_index];
                            return scales;
                        },
                        .fp8_rowwise => return {},
                    }
                }

                inline fn swizzlePtr(base_addr: u32, comptime s: u32) [*]addrspace(.shared) Chunk {
                    return @ptrFromInt(base_addr ^ (s * 32));
                }

                inline fn loadBPair(
                    b_ptr: [*]addrspace(.shared) Chunk,
                    comptime stage_off: u32,
                    comptime pair: u32,
                ) [2]mma.B {
                    const off = if (glu and pair >= n_tiles / 4)
                        stage_off + glu_columns * row_chunks + (pair - n_tiles / 4) * 16 * row_chunks
                    else
                        stage_off + pair * 16 * row_chunks;
                    const w = nvptx.ldmatrix(.x4, false, &b_ptr[off]);
                    return .{ .{ w[0], w[1] }, .{ w[2], w[3] } };
                }

                const StageAddrs = struct {
                    a: [k_steps][*]addrspace(.shared) Chunk,
                    b: [k_steps][*]addrspace(.shared) Chunk,

                    inline fn init(base: u32, a_lane: u32, b_lane: u32) StageAddrs {
                        comptime std.debug.assert(configurations.swizzle_alignment >= 128);
                        comptime std.debug.assert(a_bytes % 128 == 0);
                        var addrs: StageAddrs = undefined;
                        inline for (0..k_steps) |s| {
                            addrs.a[s] = @ptrFromInt(base + (a_lane ^ (s * 2)) * 16);
                            addrs.b[s] = @ptrFromInt(base + a_bytes + (b_lane ^ (s * 2)) * 16);
                        }
                        return addrs;
                    }
                };

                const Fragments = struct {
                    a: [m_tiles]mma.A,
                    b: [n_tiles]mma.B,

                    inline fn load(addrs: StageAddrs, comptime stage_idx: u32, comptime s: u32) Fragments {
                        const stage_chunks = stage_idx * (stage_bytes / 16);
                        const a_ptr = addrs.a[s];
                        const b_ptr = addrs.b[s];
                        var a: [m_tiles]mma.A = undefined;
                        inline for (&a, 0..) |*fragment, i| {
                            fragment.* = nvptx.ldmatrix(.x4, false, &a_ptr[stage_chunks + i * 16 * row_chunks]);
                        }
                        var b: [n_tiles]mma.B = undefined;
                        inline for (0..n_tiles / 2) |pair| {
                            const bp = loadBPair(b_ptr, stage_chunks, pair);
                            b[pair * 2] = bp[0];
                            b[pair * 2 + 1] = bp[1];
                        }
                        return .{ .a = a, .b = b };
                    }

                    inline fn loadAt(a_base: u32, b_base: u32, comptime s: u32) Fragments {
                        const a_p = swizzlePtr(a_base, s);
                        const b_p = swizzlePtr(b_base, s);
                        var a: [m_tiles]mma.A = undefined;
                        inline for (&a, 0..) |*fragment, i| {
                            fragment.* = nvptx.ldmatrix(.x4, false, &a_p[i * 16 * row_chunks]);
                        }
                        var b: [n_tiles]mma.B = undefined;
                        inline for (0..n_tiles / 2) |pair| {
                            const bp = loadBPair(b_p, 0, pair);
                            b[pair * 2] = bp[0];
                            b[pair * 2 + 1] = bp[1];
                        }
                        return .{ .a = a, .b = b };
                    }
                };

                inline fn mmaOp(
                    comptime s: u32,
                    comptime i: u32,
                    comptime j: u32,
                    a_frag: mma.A,
                    b_frag: mma.B,
                    acc: mma.Accumulator,
                    scales: BlockScales,
                ) mma.Accumulator {
                    return switch (recipe) {
                        .mxfp8, .fp8_block128_e8m0 => mma.mmaBlockScaled(
                            .{
                                .a_byte = if (recipe == .mxfp8) s else 0,
                                .a_thread = i % 2,
                                .b_byte = if (recipe == .mxfp8) s else 0,
                                .b_thread = j % 4,
                            },
                            a_frag,
                            b_frag,
                            acc,
                            scales.a[i / 2],
                            scales.b[j / 4],
                        ),
                        .fp8_rowwise => mma.mmaUnitScaled(a_frag, b_frag, acc),
                        .fp8_block128_f32 => comptime unreachable,
                    };
                }

                inline fn mmaStep(
                    comptime s: u32,
                    frags: Fragments,
                    scales: BlockScales,
                    sums: *Accumulators,
                ) void {
                    inline for (0..m_tiles) |i| {
                        inline for (0..n_tiles) |j| {
                            sums[i][j] = mmaOp(s, i, j, frags.a[i], frags.b[j], sums[i][j], scales);
                        }
                    }
                }

                inline fn mmaStepWithPrefetch(
                    comptime s: u32,
                    frags: Fragments,
                    scales: BlockScales,
                    sums: *Accumulators,
                    addrs: StageAddrs,
                    comptime next_stage: u32,
                ) Fragments {
                    return mmaStepWithPrefetchStep(s, frags, scales, sums, addrs, next_stage, 0);
                }

                inline fn mmaStepWithPrefetchStep(
                    comptime s: u32,
                    frags: Fragments,
                    scales: BlockScales,
                    sums: *Accumulators,
                    addrs: StageAddrs,
                    comptime next_stage: u32,
                    comptime next_s: u32,
                ) Fragments {
                    const stride: u32 = if (m_tiles * n_tiles >= 32) 3 else 2;
                    comptime std.debug.assert((m_tiles + n_tiles / 2 - 1) * stride < m_tiles * n_tiles);
                    const stage_chunks = next_stage * (stage_bytes / 16);
                    const a_ptr = addrs.a[next_s];
                    const b_ptr = addrs.b[next_s];
                    var next_frags: Fragments = undefined;
                    inline for (0..m_tiles) |i| {
                        inline for (0..n_tiles) |j| {
                            const ord = i * n_tiles + j;
                            if (comptime ord % stride == 0) {
                                const slot = ord / stride;
                                if (comptime slot < m_tiles) {
                                    next_frags.a[slot] = nvptx.ldmatrix(.x4, false, &a_ptr[stage_chunks + slot * 16 * row_chunks]);
                                } else if (comptime slot < m_tiles + n_tiles / 2) {
                                    const bp = loadBPair(b_ptr, stage_chunks, slot - m_tiles);
                                    next_frags.b[(slot - m_tiles) * 2] = bp[0];
                                    next_frags.b[(slot - m_tiles) * 2 + 1] = bp[1];
                                }
                            }
                            sums[i][j] = mmaOp(s, i, j, frags.a[i], frags.b[j], sums[i][j], scales);
                        }
                    }
                    return next_frags;
                }

                const StageStepResult = struct {
                    frags: Fragments,
                    next_scales: BlockScales,
                };

                inline fn stepStage(
                    comptime stage_idx: u32,
                    p: Problem,
                    block: u32,
                    row0: u32,
                    column0: u32,
                    lane: u32,
                    addrs: StageAddrs,
                    frags0: Fragments,
                    scales: BlockScales,
                    scale_loader: *ScaleLoader,
                    sums: *Accumulators,
                    comptime has_next: bool,
                    next_phase: u32,
                ) StageStepResult {
                    @setEvalBranchQuota(100_000);
                    // On stage 1 (2-stage wide) or any unrolled stage (3-stage square), scalar
                    // scale loads have no basic-block boundary separating adjacent stages, so
                    // ptxas can hoist a freed-register scale `LDG` before the current stage's `W`
                    // drain. Predicating on `(@bitCast(sums[0][0][0]) & zero_mask) == 0` anchors
                    // them right after `mmaStep(0)` with >500c..1360c hiding.
                    const anchor_scale_load = comptime if (tile.stages == 3)
                        (recipe == .mxfp8 or recipe == .fp8_block128_e8m0)
                    else
                        (stage_idx == 1 and ((recipe == .mxfp8 and glu) or recipe == .fp8_block128_e8m0));
                    if (comptime tile.stages == 3) {
                        const frags1 = mmaStepWithPrefetchStep(0, frags0, scales, sums, addrs, stage_idx, 1);
                        var next_scales: BlockScales = undefined;
                        if (comptime has_next) {
                            scale_loader.advance();
                            next_scales = if (comptime anchor_scale_load)
                                scale_loader.loadAfter(p, block + 1, row0, column0, lane, sums[0][0][0], p.zero_mask)
                            else
                                scale_loader.load(p, block + 1, row0, column0, lane);
                        }
                        const frags2 = mmaStepWithPrefetchStep(1, frags1, scales, sums, addrs, stage_idx, 2);
                        const frags3 = mmaStepWithPrefetchStep(2, frags2, scales, sums, addrs, stage_idx, 3);
                        nvptx.barWarpSync(.all);
                        if (lane == 0) _ = ring.empty[stage_idx].arrive();
                        if (comptime has_next) {
                            const next_stage = (stage_idx + 1) % tile.stages;
                            mbarrier.waitPhaseBounded(
                                &ring.full[next_stage],
                                next_phase,
                                null,
                                configurations.wait_limit_ns,
                            );
                            return .{
                                .frags = mmaStepWithPrefetchStep(3, frags3, scales, sums, addrs, next_stage, 0),
                                .next_scales = next_scales,
                            };
                        }
                        mmaStep(3, frags3, scales, sums);
                        return .{ .frags = undefined, .next_scales = undefined };
                    }
                    mmaStep(0, frags0, scales, sums);
                    var next_scales: BlockScales = undefined;
                    if (comptime has_next) {
                        scale_loader.advance();
                        next_scales = if (comptime anchor_scale_load)
                            scale_loader.loadAfter(p, block + 1, row0, column0, lane, sums[0][0][0], p.zero_mask)
                        else
                            scale_loader.load(p, block + 1, row0, column0, lane);
                    }
                    const frags1 = Fragments.load(addrs, stage_idx, 1);
                    mmaStep(1, frags1, scales, sums);
                    const frags2 = Fragments.load(addrs, stage_idx, 2);
                    mmaStep(2, frags2, scales, sums);
                    const frags3 = Fragments.load(addrs, stage_idx, 3);
                    nvptx.barWarpSync(.all);
                    if (lane == 0) _ = ring.empty[stage_idx].arrive();
                    if (comptime has_next) {
                        const next_stage = (stage_idx + 1) % tile.stages;
                        mbarrier.waitPhaseBounded(
                            &ring.full[next_stage],
                            next_phase,
                            null,
                            configurations.wait_limit_ns,
                        );
                        return .{
                            .frags = mmaStepWithPrefetch(3, frags3, scales, sums, addrs, next_stage),
                            .next_scales = next_scales,
                        };
                    }
                    mmaStep(3, frags3, scales, sums);
                    return .{ .frags = undefined, .next_scales = undefined };
                }

                inline fn multiplyPipelined(
                    comptime stage_off: u32,
                    a_base: u32,
                    b_base: u32,
                    scales: BlockScales,
                    sums: *Accumulators,
                ) void {
                    @setEvalBranchQuota(100_000);
                    comptime std.debug.assert(recipe != .fp8_block128_f32);
                    comptime std.debug.assert(configurations.swizzle_alignment >= 128);
                    comptime std.debug.assert(a_bytes % 128 == 0);
                    comptime std.debug.assert(stage_off == 0);
                    inline for (0..k_steps) |s| {
                        const frags = Fragments.loadAt(a_base, b_base, s);
                        mmaStep(s, frags, scales, sums);
                    }
                }

                inline fn multiply(
                    stage: [*]addrspace(.shared) Chunk,
                    a_lane: u32,
                    b_lane: u32,
                    lane: u32,
                    scales: BlockScales,
                    sums: *Accumulators,
                ) void {
                    @setEvalBranchQuota(100_000);
                    const b_stage = stage + a_bytes / 16;
                    if (recipe == .fp8_block128_f32) {
                        const quad_base = lane & ~@as(u32, 3);
                        if (n_tiles == 4 and !glu) {
                            // On 128x128x128 (`m_tiles=4, n_tiles=4`), load B per K-step (4 regs
                            // instead of 32) and serialize M-row partials with `bar.warp.sync` so
                            // peak registers drop below 168 with 0 stack spill.
                            inline for (0..m_tiles) |i| {
                                var partial: [n_tiles]mma.Accumulator = @splat(zero);
                                inline for (0..k_steps) |s| {
                                    const a = mma.loadA(stage, a_lane, s, i);
                                    inline for (0..n_tiles / 2) |jp| {
                                        const pair = mma.loadB(b_stage + jp * 16 * row_chunks, b_lane, s, 2);
                                        partial[jp * 2] = mma.mmaUnitScaled(a, pair[0], partial[jp * 2]);
                                        partial[jp * 2 + 1] = mma.mmaUnitScaled(a, pair[1], partial[jp * 2 + 1]);
                                    }
                                }
                                const owner = quad_base | @as(u32, i % 4);
                                const sa0 = warp_ops.shuffleIdx(scales.a[i / 4][0], owner);
                                const sa1 = warp_ops.shuffleIdx(scales.a[i / 4][1], owner);
                                const f0 = sa0 * scales.b;
                                const f1 = sa1 * scales.b;
                                const factor: mma.Accumulator = .{ f0, f0, f1, f1 };
                                inline for (0..n_tiles) |j| {
                                    sums[i][j] = @mulAdd(mma.Accumulator, partial[j], factor, sums[i][j]);
                                }
                                if (i + 1 < m_tiles) nvptx.barWarpSync(.all);
                            }
                        } else {
                            // Single-row sweep across all N fragments: preload B once for all K-steps,
                            // accumulate each A row into a 1-row partial (halving partial regs 64 -> 32
                            // and eliminating duplicate A `ldmatrix` reads), then promote once per
                            // 128-K block into FP32 `sums`.
                            var b: [k_steps][n_tiles]mma.B = undefined;
                            inline for (&b, 0..) |*b_step, s| {
                                inline for (0..n_tiles / 2) |j| {
                                    const b_src = if (glu and j >= n_tiles / 4)
                                        b_stage + glu_columns * row_chunks
                                    else
                                        b_stage;
                                    const j_local = if (glu and j >= n_tiles / 4)
                                        j - n_tiles / 4
                                    else
                                        j;
                                    const pair = nvptx.ldmatrix(.x4, false, &b_src[
                                        (b_lane ^ (s * 2)) + j_local * 16 * row_chunks
                                    ]);
                                    b_step[j * 2] = .{ pair[0], pair[1] };
                                    b_step[j * 2 + 1] = .{ pair[2], pair[3] };
                                }
                            }
                            inline for (0..m_tiles) |i| {
                                var partial: [n_tiles]mma.Accumulator = @splat(zero);
                                inline for (b, 0..) |b_step, s| {
                                    const a = nvptx.ldmatrix(.x4, false, &stage[
                                        (a_lane ^ (s * 2)) + i * 16 * row_chunks
                                    ]);
                                    inline for (0..n_tiles) |j| {
                                        partial[j] = mma.mmaUnitScaled(a, b_step[j], partial[j]);
                                    }
                                }
                                const owner = quad_base | @as(u32, i % 4);
                                const sa0 = warp_ops.shuffleIdx(scales.a[i / 4][0], owner);
                                const sa1 = warp_ops.shuffleIdx(scales.a[i / 4][1], owner);
                                if (glu) {
                                    const f0_lo = sa0 * scales.b[0];
                                    const f1_lo = sa1 * scales.b[0];
                                    const f0_hi = sa0 * scales.b[1];
                                    const f1_hi = sa1 * scales.b[1];
                                    const factor_lo: mma.Accumulator = .{ f0_lo, f0_lo, f1_lo, f1_lo };
                                    const factor_hi: mma.Accumulator = .{ f0_hi, f0_hi, f1_hi, f1_hi };
                                    inline for (0..n_tiles) |j| {
                                        const factor = if (j < n_tiles / 2) factor_lo else factor_hi;
                                        sums[i][j] = @mulAdd(mma.Accumulator, partial[j], factor, sums[i][j]);
                                    }
                                } else {
                                    const f0 = sa0 * scales.b;
                                    const f1 = sa1 * scales.b;
                                    const factor: mma.Accumulator = .{ f0, f0, f1, f1 };
                                    inline for (0..n_tiles) |j| {
                                        sums[i][j] = @mulAdd(mma.Accumulator, partial[j], factor, sums[i][j]);
                                    }
                                }
                            }
                        }
                    } else {
                        const stage_addr = tma.sharedAddress(stage);
                        multiplyPipelined(0, stage_addr + a_lane * 16, stage_addr + a_bytes + b_lane * 16, scales, sums);
                    }
                }

                /// Adds `low[row] · up[column]` to the sums with BF16 MMAs. Each MMA takes the K
                /// values `2 (lane % 4)`, `+ 1`, `+ 8` and `+ 9` of its step from the rows
                /// `lane / 4` and `lane / 4 + 8` of `A` and from the column `lane / 4` of `B`
                /// (PTX ISA 9.7.16.5.8).
                inline fn addLowRank(
                    p: Problem,
                    row0: u32,
                    column0: u32,
                    lane: u32,
                    sums: *Accumulators,
                ) void {
                    const low: [*]addrspace(.global) const u32 = @ptrFromInt(p.low);
                    const up: [*]addrspace(.global) const u32 = @ptrFromInt(p.up);
                    const words: u64 = p.rank / 2;
                    var step: u32 = 0;
                    while (step < p.rank / 16) : (step += 1) {
                        const word = step * 8 + lane % 4;
                        var a: [m_tiles]mma.A = @splat(@splat(0));
                        inline for (&a, 0..) |*fragment, i| {
                            inline for (0..4) |r| {
                                const row = fragmentRow(row0, i, r % 2, lane);
                                if (row < p.m) fragment[r] = low[row * words + word + r / 2 * 4];
                            }
                        }
                        inline for (0..n_tiles) |j| {
                            const column = column0 + j * 8 + lane / 4;
                            var b: mma.B = @splat(0);
                            if (column < p.n) {
                                const first = column * words + word;
                                b = .{ up[first], up[first + 4] };
                            }
                            inline for (0..m_tiles) |i| {
                                sums[i][j] = nvptx.matrix.mmaSync(bf16_mma, a[i], b, sums[i][j]);
                            }
                        }
                    }
                }

                fn consumeClc(
                    p: Problem,
                    base: u32,
                    warp: u32,
                    lane: u32,
                ) void {
                    @setEvalBranchQuota(100_000);
                    const warp_row = warp / tile.warps_n * warp_m;
                    const warp_column = (warp % tile.warps_n) * warp_n;
                    const a_lane = tma.swizzle128(warp_row + lane % 16, lane / 16);
                    const warp_b_column = if (glu) warp_column / 2 else warp_column;
                    const b_lane = tma.swizzle128(
                        warp_b_column + lane % 8 + lane / 16 * 8,
                        (lane / 8) % 2,
                    );
                    const addrs: StageAddrs = .init(base, a_lane, b_lane);
                    var work_phase: u32 = 0;
                    var ring_phase: u32 = 0;

                    mbarrier.waitPhaseBounded(&work_full, work_phase, null, configurations.wait_limit_ns);
                    var tile_row = work_item.tile_row;
                    var tile_column = work_item.tile_column;
                    const init_valid = work_item.valid;
                    nvptx.barWarpSync(.all);
                    if (lane == 0) _ = work_empty.arrive();
                    work_phase ^= 1;
                    if (init_valid == 0) return;

                    var row0 = tile_row + warp_row;
                    var column0 = tile_column + warp_b_column;
                    var scale_loader: ScaleLoader = .init(p, row0, column0, lane);
                    var scales: BlockScales = if (p.k_blocks > 0)
                        scale_loader.load(p, 0, row0, column0, lane)
                    else
                        undefined;

                    while (true) {
                        var sums: Accumulators = @splat(@splat(zero));
                        if (p.k_blocks > 0) {
                            var phase = ring_phase;
                            mbarrier.waitPhaseBounded(
                                &ring.full[0],
                                phase,
                                null,
                                configurations.wait_limit_ns,
                            );
                            var frags0 = Fragments.load(addrs, 0, 0);

                            var block: u32 = 0;
                            while (block + 2 < p.k_blocks) : (block += 2) {
                                const r0 = stepStage(0, p, block, row0, column0, lane, addrs, frags0, scales, &scale_loader, &sums, true, phase);
                                const next_phase = phase ^ 1;
                                const r1 = stepStage(1, p, block + 1, row0, column0, lane, addrs, r0.frags, r0.next_scales, &scale_loader, &sums, true, next_phase);
                                frags0 = r1.frags;
                                scales = r1.next_scales;
                                phase = next_phase;
                            }
                            if (block + 2 == p.k_blocks) {
                                const r0 = stepStage(0, p, block, row0, column0, lane, addrs, frags0, scales, &scale_loader, &sums, true, phase);
                                _ = stepStage(1, p, block + 1, row0, column0, lane, addrs, r0.frags, r0.next_scales, &scale_loader, &sums, false, 0);
                                phase ^= 1;
                            } else {
                                _ = stepStage(0, p, block, row0, column0, lane, addrs, frags0, scales, &scale_loader, &sums, false, 0);
                                mbarrier.waitPhaseBounded(
                                    &ring.full[1],
                                    phase,
                                    null,
                                    configurations.wait_limit_ns,
                                );
                                nvptx.barWarpSync(.all);
                                if (lane == 0) _ = ring.empty[1].arrive();
                                phase ^= 1;
                            }
                            ring_phase = phase;
                        }

                        // Pop the next tile and issue its block-0 scale loads before the epilogue
                        // so both TMA loads (blocks 0..1) and cold scale LDGs overlap the epilogue.
                        mbarrier.waitPhaseBounded(
                            &work_full,
                            work_phase,
                            null,
                            configurations.wait_limit_ns,
                        );
                        const next_tile_row = work_item.tile_row;
                        const next_tile_column = work_item.tile_column;
                        const next_valid = work_item.valid;
                        nvptx.barWarpSync(.all);
                        if (lane == 0) _ = work_empty.arrive();
                        work_phase ^= 1;

                        const next_row0 = next_tile_row + warp_row;
                        const next_column0 = next_tile_column + warp_b_column;
                        var next_scales: BlockScales = undefined;
                        if (next_valid != 0 and p.k_blocks > 0) {
                            const init_loader: ScaleLoader = .init(p, next_row0, next_column0, lane);
                            next_scales = init_loader.load(p, 0, next_row0, next_column0, lane);
                        }

                        if (epilogue == .low_rank) addLowRank(p, row0, column0, lane, &sums);
                        if (glu) {
                            storeGlu(p, base, row0, column0, warp, lane, &sums);
                        } else if (epilogue == .qk_rms_norm_rope) {
                            storeQkv(p, tile_row, row0, column0, warp, lane, &sums);
                        } else {
                            store(p, row0, column0, lane, &sums);
                        }
                        // Reconverge lanes before the persistent loop back-edge so ptxas preserves
                        // uniform control flow across the K-loop (ptxas elides this to zero WARPSYNCs).
                        nvptx.barWarpSync(.all);

                        if (next_valid == 0) break;
                        tile_row = next_tile_row;
                        tile_column = next_tile_column;
                        row0 = next_row0;
                        column0 = next_column0;
                        scale_loader = .init(p, row0, column0, lane);
                        scales = next_scales;
                    }
                }

                fn run(
                    p: Problem,
                    loader: ?Loader,
                    base: u32,
                    tile_row: u32,
                    tile_column: u32,
                    warp: u32,
                    lane: u32,
                ) void {
                    @setEvalBranchQuota(100_000);
                    const warp_row = warp / tile.warps_n * warp_m;
                    const warp_column = (warp % tile.warps_n) * warp_n;
                    const a_lane = tma.swizzle128(warp_row + lane % 16, lane / 16);
                    const warp_b_column = if (glu) warp_column / 2 else warp_column;
                    const b_lane = tma.swizzle128(
                        warp_b_column + lane % 8 + lane / 16 * 8,
                        (lane / 8) % 2,
                    );
                    const row0 = tile_row + warp_row;
                    const column0 = tile_column + if (glu) warp_column / 2 else warp_column;
                    var sums: Accumulators = @splat(@splat(zero));
                    var scale_loader: ScaleLoader = .init(p, row0, column0, lane);
                    var scales = if (p.k_blocks > 0)
                        scale_loader.load(p, 0, row0, column0, lane)
                    else
                        undefined;
                    if (comptime tile.stages == 2 and tile.producer_warp) {
                        if (p.k_blocks > 0) {
                            const addrs: StageAddrs = .init(base, a_lane, b_lane);
                            mbarrier.waitPhaseBounded(&ring.full[0], 0, null, configurations.wait_limit_ns);
                            var frags0 = Fragments.load(addrs, 0, 0);

                            var block: u32 = 0;
                            var phase: u32 = 0;
                            while (block + 2 < p.k_blocks) : (block += 2) {
                                const r0 = stepStage(0, p, block, row0, column0, lane, addrs, frags0, scales, &scale_loader, &sums, true, phase);
                                const next_phase = phase ^ 1;
                                const r1 = stepStage(1, p, block + 1, row0, column0, lane, addrs, r0.frags, r0.next_scales, &scale_loader, &sums, true, next_phase);
                                frags0 = r1.frags;
                                scales = r1.next_scales;
                                phase = next_phase;
                            }
                            if (block + 2 == p.k_blocks) {
                                const r0 = stepStage(0, p, block, row0, column0, lane, addrs, frags0, scales, &scale_loader, &sums, true, phase);
                                _ = stepStage(1, p, block + 1, row0, column0, lane, addrs, r0.frags, r0.next_scales, &scale_loader, &sums, false, 0);
                            } else {
                                _ = stepStage(0, p, block, row0, column0, lane, addrs, frags0, scales, &scale_loader, &sums, false, 0);
                            }
                        }
                    } else if (comptime tile.stages == 3 and tile.producer_warp and recipe != .fp8_block128_f32) {
                        if (p.k_blocks > 0) {
                            const addrs: StageAddrs = .init(base, a_lane, b_lane);
                            mbarrier.waitPhaseBounded(&ring.full[0], 0, null, configurations.wait_limit_ns);
                            var frags0 = Fragments.load(addrs, 0, 0);

                            var block: u32 = 0;
                            var phase: u32 = 0;
                            while (block + 3 < p.k_blocks) : (block += 3) {
                                const r0 = stepStage(0, p, block, row0, column0, lane, addrs, frags0, scales, &scale_loader, &sums, true, phase);
                                const r1 = stepStage(1, p, block + 1, row0, column0, lane, addrs, r0.frags, r0.next_scales, &scale_loader, &sums, true, phase);
                                const next_phase = phase ^ 1;
                                const r2 = stepStage(2, p, block + 2, row0, column0, lane, addrs, r1.frags, r1.next_scales, &scale_loader, &sums, true, next_phase);
                                frags0 = r2.frags;
                                scales = r2.next_scales;
                                phase = next_phase;
                            }
                            if (block + 1 == p.k_blocks) {
                                _ = stepStage(0, p, block, row0, column0, lane, addrs, frags0, scales, &scale_loader, &sums, false, 0);
                            } else {
                                const r0 = stepStage(0, p, block, row0, column0, lane, addrs, frags0, scales, &scale_loader, &sums, true, phase);
                                if (block + 2 == p.k_blocks) {
                                    _ = stepStage(1, p, block + 1, row0, column0, lane, addrs, r0.frags, r0.next_scales, &scale_loader, &sums, false, 0);
                                } else {
                                    const r1 = stepStage(1, p, block + 1, row0, column0, lane, addrs, r0.frags, r0.next_scales, &scale_loader, &sums, true, phase);
                                    _ = stepStage(2, p, block + 2, row0, column0, lane, addrs, r1.frags, r1.next_scales, &scale_loader, &sums, false, 0);
                                }
                            }
                        }
                    } else {
                        var slot: Ring.Slot = .{};
                        var block: u32 = 0;
                        while (block < p.k_blocks) : (block += 1) {
                            var next_scales: BlockScales = undefined;
                            if (block + 1 < p.k_blocks) {
                                scale_loader.advance();
                                next_scales = scale_loader.load(p, block + 1, row0, column0, lane);
                            }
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
                            if (comptime !tile.producer_warp) {
                                if (loader) |l| {
                                    if (block + tile.stages < p.k_blocks) {
                                        l.load(slot.advance(tile.stages), block + tile.stages);
                                    }
                                }
                                nvptx.barWarpSync(.all);
                            }
                            slot = slot.next();
                            scales = next_scales;
                        }
                    }
                    if (epilogue == .low_rank) addLowRank(p, row0, column0, lane, &sums);
                    if (glu) {
                        storeGlu(p, base, row0, column0, warp, lane, &sums);
                    } else if (epilogue == .qk_rms_norm_rope) {
                        storeQkv(p, tile_row, row0, column0, warp, lane, &sums);
                    } else if (split_k and p.partials != 0) {
                        storePartial(p, row0, column0, lane, &sums);
                    } else {
                        store(p, row0, column0, lane, &sums);
                    }
                }

                inline fn packHeadRow(
                    fragments: [n_tiles]mma.Accumulator,
                    comptime h: u32,
                    quad: u32,
                ) [2]Chunk {
                    var chunks: [2]Chunk = undefined;
                    inline for (&chunks, 0..) |*chunk, group| {
                        var words: [4]u32 = undefined;
                        inline for (&words, group * 4..) |*word, j| {
                            word.* = bf16.pack(fragments[j][2 * h], fragments[j][2 * h + 1]);
                        }
                        chunk.* = quad_transpose.transposeQuad(words, quad);
                    }
                    return chunks;
                }

                inline fn sumOfSquaresChunk4(chunk: Chunk) f32 {
                    const math = nvptx.math;
                    var sum: f32 = 0;
                    inline for (0..4) |k| {
                        const w: nvptx.Bf16x2 = @fromBackingInt(chunk[k]);
                        const rounded = nvptx.Bf16x2.toF32(w.mul(w));
                        sum = math.addF32(.nearest_even, .{}, sum, rounded[0]);
                        sum = math.addF32(.nearest_even, .{}, sum, rounded[1]);
                    }
                    sum = math.addF32(.nearest_even, .{}, sum, warp_ops.shuffleXor(sum, 1));
                    sum = math.addF32(.nearest_even, .{}, sum, warp_ops.shuffleXor(sum, 2));
                    return sum;
                }

                inline fn rotateBf16Pair(word: u32, cosine: f32, sine: f32) u32 {
                    const pair = hw_base.pair;
                    const x = bf16.unpack(word);
                    const a = pair.mul(@splat(x[0]), .{ cosine, sine });
                    const b = pair.mul(@splat(x[1]), .{ sine, cosine });
                    const r = pair.add(a, .{ -b[0], b[1] });
                    return bf16.pack(r[0], r[1]);
                }

                inline fn scaleBf16Chunk(chunk: Chunk, coeff: f32) Chunk {
                    const pair = hw_base.pair;
                    var out: Chunk = undefined;
                    inline for (0..4) |k| {
                        const scaled = pair.mul(bf16.unpack(chunk[k]), @splat(coeff));
                        out[k] = bf16.pack(scaled[0], scaled[1]);
                    }
                    return out;
                }

                inline fn applyRopeChunkFast(
                    chunk: Chunk,
                    coeff: f32,
                    rope_ptr: [*]addrspace(.global) const Chunk,
                ) Chunk {
                    const scaled = scaleBf16Chunk(chunk, coeff);
                    const raw = hw_base.vec256.loadNonCoherent(.cache_all_levels, rope_ptr, true);
                    const lo: @Vector(4, f32) = @bitCast(raw[0]);
                    const hi: @Vector(4, f32) = @bitCast(raw[1]);
                    return .{
                        rotateBf16Pair(scaled[0], lo[0], lo[1]),
                        rotateBf16Pair(scaled[1], lo[2], lo[3]),
                        rotateBf16Pair(scaled[2], hi[0], hi[1]),
                        rotateBf16Pair(scaled[3], hi[2], hi[3]),
                    };
                }

                inline fn applyRopeChunkSlow(
                    chunk: Chunk,
                    coeff: f32,
                    rope_addr: u64,
                    row: u64,
                    first: u32,
                    rope_width: u32,
                ) Chunk {
                    var out = scaleBf16Chunk(chunk, coeff);
                    if (first >= rope_width) return out;
                    const addr = rope_addr + (row * rope_width + first) * @sizeOf(f32);
                    if (first + 8 <= rope_width and addr % 16 == 0) {
                        const raw = hw_base.vec256.loadNonCoherent(
                            .cache_all_levels,
                            @ptrFromInt(addr),
                            addr % 32 == 0,
                        );
                        const lo: @Vector(4, f32) = @bitCast(raw[0]);
                        const hi: @Vector(4, f32) = @bitCast(raw[1]);
                        return .{
                            rotateBf16Pair(out[0], lo[0], lo[1]),
                            rotateBf16Pair(out[1], lo[2], lo[3]),
                            rotateBf16Pair(out[2], hi[0], hi[1]),
                            rotateBf16Pair(out[3], hi[2], hi[3]),
                        };
                    }
                    const rope: [*]addrspace(.global) const f32 = @ptrFromInt(addr);
                    inline for (0..4) |k| {
                        if (first + 2 * k + 1 < rope_width) {
                            out[k] = rotateBf16Pair(out[k], rope[2 * k], rope[2 * k + 1]);
                        }
                    }
                    return out;
                }

                inline fn exchangeQkvHalves(
                    warp: u32,
                    lane: u32,
                    quad: u32,
                    halves: [4]f32,
                ) [4]f32 {
                    const math = nvptx.math;
                    const consumer_barrier: nvptx.NamedBarrier = @fromBackingInt(1);
                    const consumer_threads = configurations.consumer_warps * 32;
                    const pair_idx = warp / 2;
                    const is_even = (warp & 1) == 0;
                    const quad_leader = lane & ~@as(u32, 3);
                    if (!is_even and quad == 0) {
                        inline for (0..4) |rl| {
                            qkv_partials[pair_idx][rl * 8 + lane / 4] = halves[rl];
                        }
                    }
                    nvptx.barrierSyncAligned(consumer_barrier, consumer_threads);
                    var totals: [4]f32 = halves;
                    if (is_even) {
                        if (quad == 0) {
                            inline for (0..4) |rl| {
                                const slot = rl * 8 + lane / 4;
                                const sum = math.addF32(.nearest_even, .{}, halves[rl], qkv_partials[pair_idx][slot]);
                                qkv_partials[pair_idx][slot] = sum;
                                totals[rl] = sum;
                            }
                        }
                        inline for (0..4) |rl| {
                            totals[rl] = warp_ops.shuffleIdx(totals[rl], quad_leader);
                        }
                    }
                    nvptx.barrierSyncAligned(consumer_barrier, consumer_threads);
                    if (!is_even) {
                        if (quad == 0) {
                            inline for (0..4) |rl| {
                                totals[rl] = qkv_partials[pair_idx][rl * 8 + lane / 4];
                            }
                        }
                        inline for (0..4) |rl| {
                            totals[rl] = warp_ops.shuffleIdx(totals[rl], quad_leader);
                        }
                    }
                    return totals;
                }

                /// Decoupled SM120 fused QKV RMSNorm + RoPE epilogue. Uses dedicated 512-byte
                /// `qkv_partials: [4][32]f32` and consumer-only `BAR.SYNC 1, 256` across two
                /// 32-row passes so the producer warpgroup exits after `produce()` with zero
                /// epilogue barriers.
                inline fn storeQkv(
                    p: Problem,
                    tile_row: u32,
                    row0: u32,
                    column0: u32,
                    warp: u32,
                    lane: u32,
                    sums: *const Accumulators,
                ) void {
                    comptime std.debug.assert(head_dim == 128 and tile_m == 128 and (warp_m == 64 or warp_m == 32));
                    comptime std.debug.assert((m_tiles == 4 or m_tiles == 2) and n_tiles == 8 and tile.warps_n % 2 == 0);
                    const qkv_passes = m_tiles / 2;
                    const math = nvptx.math;
                    const quad = lane % 4;
                    const plane = column0 / p.attn_dim;
                    const stride: u64 = p.attn_dim / 8;
                    const col_in_plane = column0 % p.attn_dim;
                    const column = col_in_plane + quad * 8;
                    const kv: [*]addrspace(.global) Chunk = @ptrFromInt(p.kv);
                    if (plane == 2) {
                        if (p.z == 0 and row0 + warp_m <= p.m) {
                            const v_row_step = 2 * stride * 8;
                            var v_ptr = kv + @as(u64, row0 + lane / 4) * (2 * stride) + stride + column / 8;
                            inline for (0..m_tiles) |i| {
                                inline for (0..2) |h| {
                                    const pair_chunks = packHeadRow(sums[i], h, quad);
                                    nvptx.cache.store(.{ .operator = .cache_streaming }, &v_ptr[0], pair_chunks[0]);
                                    nvptx.cache.store(.{ .operator = .cache_streaming }, &v_ptr[4], pair_chunks[1]);
                                    if (i + 1 < m_tiles or h == 0) v_ptr += v_row_step;
                                }
                            }
                            return;
                        }
                        inline for (0..m_tiles * 2) |r| {
                            const pair_chunks = packHeadRow(sums[r / 2], r % 2, quad);
                            const row = row0 + @as(u32, r) * 8 + lane / 4;
                            if (row < p.m) {
                                if (p.z != 0) {
                                    const z: [*]addrspace(.global) Chunk = @ptrFromInt(p.z);
                                    const z_base = @as(u64, row) * (3 * stride) + column0 / 8 + quad;
                                    inline for (0..2) |g| {
                                        nvptx.cache.store(.{ .operator = .cache_streaming }, &z[z_base + g * 4], pair_chunks[g]);
                                    }
                                }
                                const v_base = @as(u64, row) * (2 * stride) + stride + column / 8;
                                inline for (0..2) |g| {
                                    nvptx.cache.store(.{ .operator = .cache_streaming }, &kv[v_base + g * 4], pair_chunks[g]);
                                }
                            }
                        }
                        return;
                    }

                    const head = column / 128;
                    const scale = if (p.scales_bf16)
                        bf16.toF32(nvptx.cache.loadNonCoherent(
                            .cache_all_levels,
                            &@as([*]addrspace(.global) const u16, @ptrFromInt(p.qk_scales))[head],
                        ))
                    else
                        nvptx.cache.loadNonCoherent(
                            .cache_all_levels,
                            &@as([*]addrspace(.global) const f32, @ptrFromInt(p.qk_scales))[head],
                        );
                    const out = if (plane == 0) @as([*]addrspace(.global) Chunk, @ptrFromInt(p.q)) else kv;
                    const row_stride = if (plane == 0) stride else 2 * stride;

                    // CTA-uniform fast path so all 8 consumer warps hit `BAR.SYNC 1, 256` together.
                    if (p.z == 0 and tile_row + tile_m <= p.m and p.rope_width == 128 and p.rope % 32 == 0) {
                        const out_row_step = row_stride * 8;
                        var out_ptr = out + @as(u64, row0 + lane / 4) * row_stride + col_in_plane / 8 + quad;
                        const rope_row_step: u64 = 8 * 128 * @sizeOf(f32);
                        var rope_addr = p.rope +
                            (@as(u64, row0 + lane / 4) * 128 + (col_in_plane % 128) + quad * 8) * @sizeOf(f32);
                        inline for (0..qkv_passes) |pass| {
                            var chunks: [4][2]Chunk = undefined;
                            var halves: [4]f32 = undefined;
                            inline for (0..4) |rl| {
                                const r = pass * 4 + rl;
                                chunks[rl] = packHeadRow(sums[r / 2], r % 2, quad);
                                const lo = sumOfSquaresChunk4(chunks[rl][0]);
                                const hi = sumOfSquaresChunk4(chunks[rl][1]);
                                halves[rl] = math.addF32(.nearest_even, .{}, lo, hi);
                            }
                            const totals = exchangeQkvHalves(warp, lane, quad, halves);
                            inline for (0..4) |rl| {
                                const mean = math.mulF32(.nearest_even, .{}, totals[rl], 1.0 / 128.0);
                                const root = math.rsqrtApproxF32(true, math.addF32(.nearest_even, .{}, mean, p.eps));
                                const coeff = bf16.round(math.mulF32(.nearest_even, .{}, scale, root));
                                const rope_ptr: [*]addrspace(.global) const Chunk = @ptrFromInt(rope_addr);
                                const r0 = applyRopeChunkFast(chunks[rl][0], coeff, rope_ptr);
                                const r1 = applyRopeChunkFast(chunks[rl][1], coeff, rope_ptr + 8);
                                nvptx.cache.store(.{ .operator = .cache_streaming }, &out_ptr[0], r0);
                                nvptx.cache.store(.{ .operator = .cache_streaming }, &out_ptr[4], r1);
                                if (pass + 1 < qkv_passes or rl + 1 < 4) {
                                    out_ptr += out_row_step;
                                    rope_addr += rope_row_step;
                                }
                            }
                        }
                        return;
                    }

                    inline for (0..qkv_passes) |pass| {
                        var chunks: [4][2]Chunk = undefined;
                        var halves: [4]f32 = undefined;
                        inline for (0..4) |rl| {
                            const r = pass * 4 + rl;
                            chunks[rl] = packHeadRow(sums[r / 2], r % 2, quad);
                            const row = row0 + @as(u32, r) * 8 + lane / 4;
                            if (row < p.m and p.z != 0) {
                                const z: [*]addrspace(.global) Chunk = @ptrFromInt(p.z);
                                const z_base = @as(u64, row) * (3 * stride) + column0 / 8 + quad;
                                inline for (0..2) |g| {
                                    nvptx.cache.store(.{ .operator = .cache_streaming }, &z[z_base + g * 4], chunks[rl][g]);
                                }
                            }
                            const lo = sumOfSquaresChunk4(chunks[rl][0]);
                            const hi = sumOfSquaresChunk4(chunks[rl][1]);
                            halves[rl] = math.addF32(.nearest_even, .{}, lo, hi);
                        }
                        const totals = exchangeQkvHalves(warp, lane, quad, halves);
                        inline for (0..4) |rl| {
                            const r = pass * 4 + rl;
                            const row = row0 + @as(u32, r) * 8 + lane / 4;
                            if (row < p.m) {
                                const mean = math.mulF32(.nearest_even, .{}, totals[rl], 1.0 / 128.0);
                                const root = math.rsqrtApproxF32(true, math.addF32(.nearest_even, .{}, mean, p.eps));
                                const coeff = bf16.round(math.mulF32(.nearest_even, .{}, scale, root));
                                inline for (0..2) |g| {
                                    const col = column + @as(u32, g) * 32;
                                    const result = applyRopeChunkSlow(
                                        chunks[rl][g],
                                        coeff,
                                        p.rope,
                                        row,
                                        col % 128,
                                        p.rope_width,
                                    );
                                    nvptx.cache.store(
                                        .{ .operator = .cache_streaming },
                                        &out[@as(u64, row) * row_stride + col / 8],
                                        result,
                                    );
                                }
                            }
                        }
                    }
                }

                const GluFactors = if (recipe == .fp8_rowwise) struct {
                    rows: [m_tiles * 2]@Vector(2, f32),
                    columns: [n_tiles]@Vector(2, f32),
                } else void;

                /// Loads the row scales of the fragment rows and the column scales of the `lo`
                /// and `hi` columns that work item `lane` holds.
                inline fn gluFactors(p: Problem, row0: u32, column0: u32, lane: u32) GluFactors {
                    if (recipe != .fp8_rowwise) return {};
                    const row_scales: [*]addrspace(.global) const f32 = @ptrFromInt(p.scale_a);
                    const column_scales: [*]addrspace(.global) const f32 = @ptrFromInt(p.scale_b);
                    const column_scales_hi: [*]addrspace(.global) const f32 = @ptrFromInt(p.scale_b_hi);
                    var factors: GluFactors = undefined;
                    inline for (&factors.rows, 0..) |*factor, r| {
                        const row = fragmentRow(row0, r / 2, r % 2, lane);
                        factor.* = @splat(if (row < p.m) row_scales[row] else 1);
                    }
                    inline for (&factors.columns, 0..) |*factor, j| {
                        const src = if (j < n_tiles / 2) column_scales else column_scales_hi;
                        const column = column0 + (j % (n_tiles / 2)) * 8 + (lane % 4) * 2;
                        factor.* = .{ src[column], src[column + 1] };
                    }
                    return factors;
                }

                /// Returns the packed BF16 `h` chunk (8 contiguous columns
                /// `column0 + (lane % 4) * 8 .. +7`) of fragment row `r`: the GLU products of the
                /// BF16 `lo` and `hi` columns, which the epilogue also writes to `Z` when `p.z` is
                /// set. The rowwise values of `Z` are `(acc · row scale) · column scale`, as in
                /// `store`.
                inline fn gluRow(
                    p: Problem,
                    comptime r: u32,
                    row0: u32,
                    column0: u32,
                    lane: u32,
                    sums: *const Accumulators,
                    factors: GluFactors,
                ) Chunk {
                    const quad = lane % 4;
                    const i = r / 2;
                    const h = r % 2;
                    const row = fragmentRow(row0, i, h, lane);
                    const block_values = n_tiles / 2;
                    var lo_pairs: [block_values]u32 = undefined;
                    var hi_pairs: [block_values]u32 = undefined;
                    inline for (0..block_values) |j| {
                        if (recipe == .fp8_rowwise) {
                            const lo_sum = sums[i][j];
                            const hi_sum = sums[i][j + block_values];
                            var x: @Vector(2, f32) = .{ lo_sum[h * 2], lo_sum[h * 2 + 1] };
                            var y: @Vector(2, f32) = .{ hi_sum[h * 2], hi_sum[h * 2 + 1] };
                            x = x * factors.rows[r] * factors.columns[j];
                            y = y * factors.rows[r] * factors.columns[j + block_values];
                            lo_pairs[j] = bf16.pack(x[0], x[1]);
                            hi_pairs[j] = bf16.pack(y[0], y[1]);
                        } else {
                            lo_pairs[j] = bf16.pack(sums[i][j][h * 2], sums[i][j][h * 2 + 1]);
                            hi_pairs[j] = bf16.pack(
                                sums[i][j + block_values][h * 2],
                                sums[i][j + block_values][h * 2 + 1],
                            );
                        }
                    }
                    const lo_chunk = quad_transpose.transposeQuad(lo_pairs, quad);
                    const hi_chunk = quad_transpose.transposeQuad(hi_pairs, quad);
                    const column = column0 + quad * 8;
                    if (p.z != 0 and row < p.m) {
                        if (p.z % 16 == 0 and p.hidden % 8 == 0) {
                            if (column < p.hidden) {
                                const z_chunks: [*]addrspace(.global) Chunk = @ptrFromInt(p.z);
                                const hidden_chunks: u64 = p.hidden / 8;
                                const base_idx = @as(u64, row) * 2 * hidden_chunks + column / 8;
                                nvptx.cache.store(.{ .operator = .cache_streaming }, &z_chunks[base_idx], lo_chunk);
                                nvptx.cache.store(.{ .operator = .cache_streaming }, &z_chunks[base_idx + hidden_chunks], hi_chunk);
                            }
                        } else {
                            const z: [*]addrspace(.global) u32 = @ptrFromInt(p.z);
                            inline for (0..4) |w| {
                                const col = column + @as(u32, w) * 2;
                                if (col < p.hidden) {
                                    const index = (@as(u64, row) * 2 * p.hidden + col) / 2;
                                    nvptx.cache.store(.{ .operator = .cache_streaming }, &z[index], lo_chunk[w]);
                                    nvptx.cache.store(.{ .operator = .cache_streaming }, &z[index + p.hidden / 2], hi_chunk[w]);
                                }
                            }
                        }
                    }
                    var result: Chunk = undefined;
                    inline for (0..4) |w| {
                        const lo_pair = bf16.unpack(lo_chunk[w]);
                        const hi_pair = bf16.unpack(hi_chunk[w]);
                        const up = if (p.gate_first) hi_pair else lo_pair;
                        const gate = if (p.gate_first) lo_pair else hi_pair;
                        var word = switch (epilogue) {
                            .swiglu => glu_math.swiglu2(up, gate, p.limit),
                            .geglu_tanh => glu_math.gegluTanh2(up, gate),
                            else => comptime unreachable,
                        };
                        const col = column + @as(u32, w) * 2;
                        if (row >= p.m or col >= p.hidden) {
                            word = 0;
                        } else if (col + 1 >= p.hidden) {
                            word &= 0x0000_ffff;
                        }
                        result[w] = word;
                    }
                    return result;
                }

                inline fn storeCodes(
                    comptime format: fp8.ScaleFormat,
                    p: Problem,
                    row: u32,
                    column0: u32,
                    quad: u32,
                    chunk: Chunk,
                    scaling: fp8_swizzled.Scaling(format),
                ) void {
                    if (row < p.m) {
                        const column = column0 + quad * 8;
                        const codes = fp8_swizzled.quantizeBf16Chunk(format, chunk, scaling);
                        const codes_ptr: *addrspace(.global) fp8.Codes =
                            @ptrFromInt(p.out + @as(u64, row) * p.half + column);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, codes_ptr, codes);
                    }
                }

                /// Fast branchless GLU row for full in-bounds tiles with `p.z == 0` (`.mxfp8`).
                inline fn gluRowFast(
                    p: Problem,
                    comptime r: u32,
                    quad: u32,
                    sums: *const Accumulators,
                ) Chunk {
                    const i = r / 2;
                    const h = r % 2;
                    const block_values = n_tiles / 2;
                    var lo_pairs: [block_values]u32 = undefined;
                    var hi_pairs: [block_values]u32 = undefined;
                    inline for (0..block_values) |j| {
                        lo_pairs[j] = bf16.pack(sums[i][j][h * 2], sums[i][j][h * 2 + 1]);
                        hi_pairs[j] = bf16.pack(
                            sums[i][j + block_values][h * 2],
                            sums[i][j + block_values][h * 2 + 1],
                        );
                    }
                    const lo_chunk = quad_transpose.transposeQuad(lo_pairs, quad);
                    const hi_chunk = quad_transpose.transposeQuad(hi_pairs, quad);
                    const up_chunk = if (p.gate_first) hi_chunk else lo_chunk;
                    const gate_chunk = if (p.gate_first) lo_chunk else hi_chunk;
                    var result: Chunk = undefined;
                    inline for (0..4) |w| {
                        const up = bf16.unpack(up_chunk[w]);
                        const gate = bf16.unpack(gate_chunk[w]);
                        result[w] = switch (epilogue) {
                            .swiglu => glu_math.swiglu2(up, gate, p.limit),
                            .geglu_tanh => glu_math.gegluTanh2(up, gate),
                            else => comptime unreachable,
                        };
                    }
                    return result;
                }

                /// Writes the pack of the 32 columns of `h` that start at `column0`, or the BF16
                /// `h` for the rowwise recipe, whose row scales need whole rows of `h`. After
                /// `quad_transpose.transposeQuad`, the four work items of a row hold the 32 values of
                /// an MXFP8 scale block (8 contiguous columns each). A block128 block spans the
                /// four warps of a warp row, which exchange their BF16 `u16` amaxes through the
                /// first 1 KB of the ring buffer while keeping packed BF16 chunks in registers. A
                /// block128 scale of a row from `m` to the end of the tile, or of a block after
                /// the last one up to the end of its scale atom, is 0, as in the padding of
                /// `glu_quantize.zig`.
                inline fn storeGlu(
                    p: Problem,
                    base: u32,
                    row0: u32,
                    column0: u32,
                    warp: u32,
                    lane: u32,
                    sums: *const Accumulators,
                ) void {
                    const quad = lane % 4;
                    const factors = gluFactors(p, row0, column0, lane);
                    switch (recipe) {
                        .mxfp8 => {
                            comptime std.debug.assert(tile_m % 128 == 0 and (warp_m == 64 or warp_m == 32));
                            const scales: [*]addrspace(.global) u8 = @ptrFromInt(p.h_scales);
                            const scale_base = scales +
                                fp8_swizzled.atomIndex(row0 + lane / 4, column0 / 32, p.half / 128);
                            if (p.z == 0 and row0 + warp_m <= p.m and column0 + warp_n / 2 <= p.hidden) {
                                const row_step = @as(u64, p.half) * 8;
                                var codes_addr = p.out + @as(u64, row0 + lane / 4) * p.half + column0 + quad * 8;
                                inline for (0..m_tiles * 2) |r| {
                                    const chunk = gluRowFast(p, r, quad, sums);
                                    const amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(chunk), 4);
                                    const scaling: fp8_swizzled.Scaling(.e8m0) = .init(amax);
                                    const codes = fp8_swizzled.quantizeBf16Chunk(.e8m0, chunk, scaling);
                                    const codes_ptr: *addrspace(.global) fp8.Codes = @ptrFromInt(codes_addr);
                                    nvptx.cache.store(.{ .operator = .cache_streaming }, codes_ptr, codes);
                                    if (quad == 0) {
                                        nvptx.cache.store(
                                            .{ .operator = .cache_streaming },
                                            &scale_base[(r % 4) * 128 + (r / 4) * 4],
                                            scaling.scale,
                                        );
                                    }
                                    if (r + 1 < m_tiles * 2) codes_addr += row_step;
                                }
                                return;
                            }
                            inline for (0..m_tiles * 2) |r| {
                                const row = fragmentRow(row0, r / 2, r % 2, lane);
                                const chunk = gluRow(p, r, row0, column0, lane, sums, factors);
                                const amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(chunk), 4);
                                const scaling: fp8_swizzled.Scaling(.e8m0) = .init(amax);
                                storeCodes(.e8m0, p, row, column0, quad, chunk, scaling);
                                if (quad == 0) {
                                    nvptx.cache.store(
                                        .{ .operator = .cache_streaming },
                                        &scale_base[(r % 4) * 128 + (r / 4) * 4],
                                        scaling.scale,
                                    );
                                }
                            }
                        },
                        .fp8_rowwise => {
                            const h_aligned = p.out % 16 == 0 and p.hidden % 8 == 0;
                            inline for (0..m_tiles * 2) |r| {
                                const row = fragmentRow(row0, r / 2, r % 2, lane);
                                const chunk = gluRow(p, r, row0, column0, lane, sums, factors);
                                if (row < p.m) {
                                    const column = column0 + quad * 8;
                                    if (h_aligned) {
                                        if (column < p.hidden) {
                                            const h_chunks: [*]addrspace(.global) Chunk =
                                                @ptrFromInt(p.out);
                                            nvptx.cache.store(
                                                .{ .operator = .cache_streaming },
                                                &h_chunks[(@as(u64, row) * p.hidden + column) / 8],
                                                chunk,
                                            );
                                        }
                                    } else {
                                        const h: [*]addrspace(.global) u32 = @ptrFromInt(p.out);
                                        inline for (0..4) |w| {
                                            const col = column + @as(u32, w) * 2;
                                            if (col < p.hidden) {
                                                nvptx.cache.store(
                                                    .{ .operator = .cache_streaming },
                                                    &h[(@as(u64, row) * p.hidden + col) / 2],
                                                    chunk[w],
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        },
                        .fp8_block128_e8m0, .fp8_block128_f32 => {
                            comptime std.debug.assert(glu_columns == configurations.dense_glu_box_rows);
                            const format: fp8.ScaleFormat =
                                if (recipe == .fp8_block128_e8m0) .e8m0 else .f32;
                            const Scale = fp8.Scale(format);
                            const scales: [*]addrspace(.global) Scale = @ptrFromInt(p.h_scales);
                            const consumer_barrier: nvptx.NamedBarrier = @fromBackingInt(1);
                            const consumer_threads = configurations.consumer_warps * 32;
                            const first_warp = warp / tile.warps_n * tile.warps_n;
                            const block = column0 / 128;
                            const atoms_per_row = (p.half + 511) / 512;
                            if (comptime use_clc and recipe == .fp8_block128_e8m0) {
                                // Use dedicated 512-byte `glu_partials` across four 2-row passes
                                // so `storeGlu` never collides with the next CLC tile's TMA stage 0.
                                inline for (0..m_tiles) |pass| {
                                    var rows: [2]Chunk = undefined;
                                    var amaxes: [2]f32 = undefined;
                                    inline for (0..2) |rl| {
                                        const r = pass * 2 + rl;
                                        rows[rl] = gluRow(p, r, row0, column0, lane, sums, factors);
                                        amaxes[rl] = fp8.maxNanOverLanes(fp8.amaxOfBf16(rows[rl]), 4);
                                    }
                                    nvptx.barrierSyncAligned(consumer_barrier, consumer_threads);
                                    if (quad == 0) {
                                        inline for (0..2) |rl| {
                                            glu_partials[warp][rl * 8 + lane / 4] = amaxes[rl];
                                        }
                                    }
                                    nvptx.barrierSyncAligned(consumer_barrier, consumer_threads);
                                    inline for (0..2) |rl| {
                                        const r = pass * 2 + rl;
                                        const row = fragmentRow(row0, r / 2, r % 2, lane);
                                        const slot = rl * 8 + lane / 4;
                                        var amax = glu_partials[first_warp][slot];
                                        inline for (1..tile.warps_n) |w| {
                                            amax = fp8.maxNan(amax, glu_partials[first_warp + w][slot]);
                                        }
                                        const scaling: fp8_swizzled.Scaling(.e8m0) = .init(amax);
                                        storeCodes(.e8m0, p, row, column0, quad, rows[rl], scaling);
                                        if (quad == 0) fp8_swizzled.writeBlock128ScaleAndPad(
                                            .e8m0,
                                            scales,
                                            row,
                                            p.m,
                                            block,
                                            p.half / 128,
                                            atoms_per_row,
                                            warp % tile.warps_n,
                                            scaling.scale,
                                        );
                                    }
                                }
                                return;
                            }
                            const partials: [*]addrspace(.shared) f32 = @ptrFromInt(base);
                            var rows: [m_tiles * 2]Chunk = undefined;
                            var amaxes: [m_tiles * 2]f32 = undefined;
                            inline for (&rows, &amaxes, 0..) |*chunk, *amax_val, r| {
                                chunk.* = gluRow(p, r, row0, column0, lane, sums, factors);
                                amax_val.* = fp8.maxNanOverLanes(fp8.amaxOfBf16(chunk.*), 4);
                            }
                            if (comptime tile.producer_warp) {
                                nvptx.barrierSyncAligned(consumer_barrier, consumer_threads);
                            } else {
                                nvptx.barrierSyncAligned(.work_group, null);
                            }
                            if (quad == 0) {
                                inline for (amaxes, 0..) |amax_val, r| {
                                    partials[warp * warp_m + r * 8 + lane / 4] = amax_val;
                                }
                            }
                            if (comptime tile.producer_warp) {
                                nvptx.barrierSyncAligned(consumer_barrier, consumer_threads);
                            } else {
                                nvptx.barrierSyncAligned(.work_group, null);
                            }
                            inline for (rows, 0..) |chunk, r| {
                                const row = fragmentRow(row0, r / 2, r % 2, lane);
                                const slot = r * 8 + lane / 4;
                                var amax = partials[first_warp * warp_m + slot];
                                inline for (1..tile.warps_n) |w| {
                                    amax = fp8.maxNan(amax, partials[(first_warp + w) * warp_m + slot]);
                                }
                                const scaling: fp8_swizzled.Scaling(format) = .init(amax);
                                storeCodes(format, p, row, column0, quad, chunk, scaling);
                                if (quad == 0) fp8_swizzled.writeBlock128ScaleAndPad(
                                    format,
                                    scales,
                                    row,
                                    p.m,
                                    block,
                                    p.half / 128,
                                    atoms_per_row,
                                    warp % tile.warps_n,
                                    scaling.scale,
                                );
                            }
                        },
                    }
                }

                /// Writes the FP32 sums of split `p.split` to slot `2 c` of the partials
                /// `[c][2][128][128]` of `gemm_decode_reduce.zig`, with `c = column / 128 * splits +
                /// split`, so that the reduce kernel adds the splits of a tile in order.
                inline fn storePartial(
                    p: Problem,
                    row0: u32,
                    column0: u32,
                    lane: u32,
                    sums: *const Accumulators,
                ) void {
                    const partials: [*]addrspace(.global) @Vector(2, f32) = @ptrFromInt(p.partials);
                    const band_row0 = p.split_band * tile_m;
                    inline for (0..m_tiles) |i| {
                        inline for (0..2) |h| {
                            const row = fragmentRow(row0, i, h, lane);
                            if (row < p.m) {
                                inline for (0..n_tiles) |j| {
                                    const column = column0 + j * 8 + (lane % 4) * 2;
                                    if (column < p.n) {
                                        const sum = sums[i][j];
                                        const c: u64 = column / 128 * p.splits + p.split;
                                        const offset = (2 * c * 128 + row - band_row0) * 128;
                                        nvptx.cache.store(
                                            .{ .operator = .cache_streaming },
                                            &partials[(offset + column % 128) / 2],
                                            .{ sum[h * 2], sum[h * 2 + 1] },
                                        );
                                    }
                                }
                            }
                        }
                    }
                }

                /// The epilogue adds the FP32 terms in the order `acc + residual + bias`, rounds
                /// each pair to BF16, transposes across the 4-lane quad so each lane holds 8
                /// contiguous columns, and emits coalesced 16-byte `.cs` stores when `n` and `out`
                /// are 16-byte aligned (falling back to 4-byte stores for unaligned tails).
                inline fn store(
                    p: Problem,
                    row0: u32,
                    column0: u32,
                    lane: u32,
                    sums: *const Accumulators,
                ) void {
                    const quad = lane % 4;
                    if (p.out % 16 == 0 and p.n % 8 == 0 and p.bias == 0 and p.residual == 0 and
                        row0 + warp_m <= p.m and column0 + warp_n <= p.n)
                    {
                        var column_factors: if (recipe == .fp8_rowwise) [n_tiles]@Vector(2, f32) else void = undefined;
                        if (recipe == .fp8_rowwise) {
                            const column_scales: [*]addrspace(.global) const f32 =
                                @ptrFromInt(p.scale_b);
                            inline for (0..n_tiles) |j| {
                                const column = column0 + j * 8 + quad * 2;
                                column_factors[j] = .{
                                    column_scales[column],
                                    column_scales[column + 1],
                                };
                            }
                        }
                        const out_chunks: [*]addrspace(.global) Chunk = @ptrFromInt(p.out);
                        const stride_chunks: u64 = p.n / 8;
                        const row_step = stride_chunks * 8;
                        var row_ptr = out_chunks +
                            @as(u64, row0 + lane / 4) * stride_chunks +
                            (column0 / 8 + quad);
                        const row_scales: if (recipe == .fp8_rowwise) [*]addrspace(.global) const f32 else void =
                            if (recipe == .fp8_rowwise) @ptrFromInt(p.scale_a) else {};
                        inline for (0..m_tiles) |i| {
                            inline for (0..2) |h| {
                                const row_factor: if (recipe == .fp8_rowwise) @Vector(2, f32) else void =
                                    if (recipe == .fp8_rowwise) @splat(row_scales[fragmentRow(row0, i, h, lane)]) else {};
                                inline for (0..n_tiles / 4) |g| {
                                    var words: [4]u32 = undefined;
                                    inline for (0..4) |k| {
                                        const j = g * 4 + k;
                                        const sum = sums[i][j];
                                        var x: @Vector(2, f32) = .{ sum[h * 2], sum[h * 2 + 1] };
                                        if (recipe == .fp8_rowwise) {
                                            x = x * row_factor * column_factors[j];
                                        }
                                        words[k] = bf16.pack(x[0], x[1]);
                                    }
                                    const chunk = quad_transpose.transposeQuad(words, quad);
                                    nvptx.cache.store(
                                        .{ .operator = .cache_streaming },
                                        &row_ptr[g * 4],
                                        chunk,
                                    );
                                }
                                if (i + 1 < m_tiles or h == 0) row_ptr += row_step;
                            }
                        }
                        return;
                    }
                    var column_factors: if (recipe == .fp8_rowwise) [n_tiles]@Vector(2, f32) else void = undefined;
                    if (recipe == .fp8_rowwise) {
                        const column_scales: [*]addrspace(.global) const f32 =
                            @ptrFromInt(p.scale_b);
                        inline for (0..n_tiles) |j| {
                            const column = column0 + j * 8 + quad * 2;
                            column_factors[j] = if (column < p.n)
                                .{ column_scales[column], column_scales[column + 1] }
                            else
                                .{ 1, 1 };
                        }
                    }
                    const row_scales: if (recipe == .fp8_rowwise) [*]addrspace(.global) const f32 else void =
                        if (recipe == .fp8_rowwise) @ptrFromInt(p.scale_a) else {};
                    const bias: [*]addrspace(.global) const u32 = @ptrFromInt(p.bias);
                    const residual: [*]addrspace(.global) const u32 = @ptrFromInt(p.residual);
                    inline for (0..n_tiles / 4) |g| {
                        inline for (0..m_tiles) |i| {
                            inline for (0..2) |h| {
                                const row = fragmentRow(row0, i, h, lane);
                                const row64: u64 = row;
                                const row_valid = row < p.m;
                                const row_factor: if (recipe == .fp8_rowwise) @Vector(2, f32) else void =
                                    if (recipe == .fp8_rowwise)
                                        @splat(if (row_valid) row_scales[row] else 1)
                                    else {};
                                var words: [4]u32 = @splat(0);
                                inline for (0..4) |k| {
                                    const j = g * 4 + k;
                                    const column = column0 + j * 8 + quad * 2;
                                    if (row_valid and column < p.n) {
                                        const sum = sums[i][j];
                                        var x: @Vector(2, f32) = .{ sum[h * 2], sum[h * 2 + 1] };
                                        if (recipe == .fp8_rowwise) {
                                            x = x * row_factor * column_factors[j];
                                        }
                                        if (p.residual != 0) {
                                            const index = (row64 * p.n + column) / 2;
                                            x += bf16.unpack(residual[index]);
                                        }
                                        if (p.bias != 0) {
                                            x += bf16.unpack(nvptx.cache.loadNonCoherent(
                                                .cache_all_levels,
                                                &bias[column / 2],
                                            ));
                                        }
                                        words[k] = bf16.pack(x[0], x[1]);
                                    }
                                }
                                const chunk = quad_transpose.transposeQuad(words, quad);
                                if (row_valid) {
                                    const out_column = column0 + (@as(u32, g * 4) + quad) * 8;
                                    const elem_base = row64 * p.n + out_column;
                                    const byte_addr = p.out + elem_base * 2;
                                    if (out_column + 8 <= p.n and byte_addr % 16 == 0) {
                                        const out_ptr: *addrspace(.global) Chunk = @ptrFromInt(byte_addr);
                                        nvptx.cache.store(
                                            .{ .operator = .cache_streaming },
                                            out_ptr,
                                            chunk,
                                        );
                                    } else {
                                        const out: [*]addrspace(.global) u32 = @ptrFromInt(p.out);
                                        var bits: u128 = @bitCast(chunk);
                                        var w: u32 = 0;
                                        while (w < 4) : (w += 1) {
                                            const col = out_column + w * 2;
                                            if (col < p.n) {
                                                nvptx.cache.store(
                                                    .{ .operator = .cache_streaming },
                                                    &out[(row64 * p.n + col) / 2],
                                                    @as(u32, @truncate(bits)),
                                                );
                                            }
                                            bits >>= 32;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            };
        }

        pub fn Kernel(comptime recipe: Recipe) type {
            return struct {
                inline fn gridRaster(
                    m: u32,
                    col_extent: u32,
                    panel: u32,
                    by_columns: u32,
                ) GridRaster {
                    const col_step: u32 = if (glu) glu_columns else tile_n;
                    return .{
                        .tiles_m = (m + tile_m - 1) / tile_m,
                        .tiles_n = (col_extent + col_step - 1) / col_step,
                        .panel = panel,
                        .by_columns = (by_columns & 1) != 0,
                        .skip_acqbulk = if (comptime tile.n == 128) (by_columns & 2) != 0 else false,
                    };
                }

                pub fn kernel(args_wire: anytype) void {
                    const map_a = args_wire.a_map;
                    const map_b = args_wire.b_map;
                    const out = args_wire.out;
                    const bias = args_wire.bias;
                    const residual = args_wire.residual;
                    const scale_a = args_wire.scale_a;
                    const scale_b = args_wire.scale_b;
                    const m = args_wire.m;
                    const n = args_wire.n;
                    const padded_n = args_wire.padded_n;
                    const k = args_wire.k;
                    const panel = args_wire.panel;
                    const by_columns = args_wire.by_columns;

                    runGrid(map_a, map_b, map_b, .{
                        .out = @intFromPtr(out),
                        .bias = @intFromPtr(bias),
                        .residual = @intFromPtr(residual),
                        .scale_a = @intFromPtr(scale_a),
                        .scale_b = @intFromPtr(scale_b),
                        .m = m,
                        .n = n,
                        .padded_n = padded_n,
                        .k_blocks = (k + tile_k - 1) / tile_k,
                        .zero_mask = n & 1,
                    }, gridRaster(m, n, panel, by_columns));
                }

                /// Work groups `[0, split_band * tiles_n)` compute whole row bands with serpentine
                /// panel rasterization; work groups `[split_band * tiles_n, ...)` compute the last
                /// row band over the K blocks of split `s` and write FP32 partials.
                pub fn kernelSplit(args_wire: anytype) void {
                    const map_a = args_wire.a_map;
                    const map_b = args_wire.b_map;
                    const out = args_wire.out;
                    const bias = args_wire.bias;
                    const residual = args_wire.residual;
                    const scale_a = args_wire.scale_a;
                    const scale_b = args_wire.scale_b;
                    const m = args_wire.m;
                    const n = args_wire.n;
                    const padded_n = args_wire.padded_n;
                    const k = args_wire.k;
                    const partials = args_wire.partials;
                    const splits = args_wire.splits;
                    const panel = args_wire.panel;
                    const by_columns = args_wire.by_columns;

                    const k_total = (k + tile_k - 1) / tile_k;
                    const split_band = (m + tile_m - 1) / tile_m - 1;
                    const tiles_n = (n + tile_n - 1) / tile_n;
                    const dp_ctas = split_band * tiles_n;
                    const cta_id = @workGroupId(0);
                    const partial = cta_id >= dp_ctas;
                    const tail_idx = cta_id -| dp_ctas;
                    const split = if (partial) tail_idx / tiles_n else 0;
                    const pos: Position = if (partial)
                        .{ .row_tile = split_band, .column_tile = tail_idx % tiles_n }
                    else
                        rasterPosition(panel, (by_columns & 1) != 0, cta_id, split_band, tiles_n);
                    const k_first = if (partial) split * k_total / splits else 0;
                    const k_end = if (partial) (split + 1) * k_total / splits else k_total;
                    run(map_a, map_b, map_b, .{
                        .out = @intFromPtr(out),
                        .bias = @intFromPtr(bias),
                        .residual = @intFromPtr(residual),
                        .scale_a = @intFromPtr(scale_a),
                        .scale_b = @intFromPtr(scale_b),
                        .m = m,
                        .n = n,
                        .padded_n = padded_n,
                        .k_blocks = k_end - k_first,
                        .partials = if (partial) @intFromPtr(partials) else 0,
                        .splits = splits,
                        .split = split,
                        .split_band = split_band,
                        .k_first = k_first,
                        .k_total = k_total,
                        .zero_mask = n & 1,
                    }, pos, false);
                }

                pub fn kernelLowRank(args_wire: anytype) void {
                    const map_a = args_wire.a_map;
                    const map_b = args_wire.b_map;
                    const out = args_wire.out;
                    const bias = args_wire.bias;
                    const residual = args_wire.residual;
                    const scale_a = args_wire.scale_a;
                    const scale_b = args_wire.scale_b;
                    const m = args_wire.m;
                    const n = args_wire.n;
                    const padded_n = args_wire.padded_n;
                    const k = args_wire.k;
                    const low = args_wire.low;
                    const up = args_wire.up;
                    const rank = args_wire.rank;
                    const panel = args_wire.panel;
                    const by_columns = args_wire.by_columns;

                    runGrid(map_a, map_b, map_b, .{
                        .out = @intFromPtr(out),
                        .bias = @intFromPtr(bias),
                        .residual = @intFromPtr(residual),
                        .scale_a = @intFromPtr(scale_a),
                        .scale_b = @intFromPtr(scale_b),
                        .m = m,
                        .n = n,
                        .padded_n = padded_n,
                        .k_blocks = (k + tile_k - 1) / tile_k,
                        .low = @intFromPtr(low),
                        .up = @intFromPtr(up),
                        .rank = rank,
                        .zero_mask = n & 1,
                    }, gridRaster(m, n, panel, by_columns));
                }

                pub fn kernelGlu(args_wire: anytype) void {
                    const map_a = args_wire.a_map;
                    const map_b = args_wire.b_map;
                    const map_b_hi = args_wire.b_hi_map;
                    const codes = args_wire.codes;
                    const h_scales = args_wire.h_scales;
                    const z = args_wire.z;
                    const scale_a = args_wire.scale_a;
                    const scale_b = args_wire.scale_b;
                    const scale_b_hi = args_wire.scale_b_hi;
                    const m = args_wire.m;
                    const half = args_wire.half;
                    const hidden = args_wire.hidden;
                    const k = args_wire.k;
                    const gate_first = args_wire.gate_first;
                    const limit = args_wire.limit;
                    const panel = args_wire.panel;
                    const by_columns = args_wire.by_columns;

                    runGrid(map_a, map_b, map_b_hi, .{
                        .out = @intFromPtr(codes),
                        .bias = 0,
                        .residual = 0,
                        .scale_a = @intFromPtr(scale_a),
                        .scale_b = @intFromPtr(scale_b),
                        .scale_b_hi = @intFromPtr(scale_b_hi),
                        .m = m,
                        .n = 2 * half,
                        .padded_n = 2 * half,
                        .k_blocks = (k + tile_k - 1) / tile_k,
                        .h_scales = @intFromPtr(h_scales),
                        .z = @intFromPtr(z),
                        .half = half,
                        .hidden = hidden,
                        .gate_first = gate_first != 0,
                        .limit = limit,
                        .zero_mask = half & 1,
                    }, gridRaster(m, half, panel, by_columns));
                }

                pub fn kernelQkv(args_wire: anytype) void {
                    const map_a = args_wire.a_map;
                    const map_b = args_wire.b_map;
                    const q = args_wire.q;
                    const kv = args_wire.kv;
                    const z = args_wire.z;
                    const scale_a = args_wire.scale_a;
                    const scale_b = args_wire.scale_b;
                    const qk_scales = args_wire.qk_scales;
                    const rope = args_wire.rope;
                    const scales_bf16 = args_wire.scales_bf16;
                    const m = args_wire.m;
                    const attn_dim = args_wire.attn_dim;
                    const k = args_wire.k;
                    const rope_width = args_wire.rope_width;
                    const eps = args_wire.eps;
                    const panel = args_wire.panel;
                    const by_columns = args_wire.by_columns;

                    runGrid(map_a, map_b, map_b, .{
                        .out = 0,
                        .bias = 0,
                        .residual = 0,
                        .scale_a = @intFromPtr(scale_a),
                        .scale_b = @intFromPtr(scale_b),
                        .m = m,
                        .n = 3 * attn_dim,
                        .padded_n = 3 * attn_dim,
                        .k_blocks = (k + tile_k - 1) / tile_k,
                        .z = @intFromPtr(z),
                        .q = @intFromPtr(q),
                        .kv = @intFromPtr(kv),
                        .qk_scales = @intFromPtr(qk_scales),
                        .scales_bf16 = scales_bf16 != 0,
                        .rope = @intFromPtr(rope),
                        .attn_dim = attn_dim,
                        .rope_width = rope_width,
                        .eps = eps,
                        .zero_mask = attn_dim & 1,
                    }, gridRaster(m, 3 * attn_dim, panel, by_columns));
                }

                inline fn runGrid(
                    map_a: *const tma.TensorMap,
                    map_b: *const tma.TensorMap,
                    map_b_hi: *const tma.TensorMap,
                    p: Problem,
                    grid: GridRaster,
                ) void {
                    if (comptime use_clc) {
                        const thread = @workItemId(0);
                        const warp = thread / 32;
                        const lane = thread % 32;
                        const base = std.mem.alignForward(
                            u32,
                            tma.sharedAddress(&storage),
                            configurations.swizzle_alignment,
                        );
                        if (thread == 0) {
                            nvptx.cache.prefetchTensormap(map_a);
                            nvptx.cache.prefetchTensormap(map_b);
                            if (glu) nvptx.cache.prefetchTensormap(map_b_hi);
                            work_full.init(1);
                            work_empty.init(configurations.consumer_warps);
                            cancel_full.init(1);
                            ring.init(1, configurations.consumer_warps);
                        }
                        nvptx.barrierSyncAligned(.work_group, null);
                        nvptx.griddepcontrol(.wait);
                        nvptx.griddepcontrol(.launch_dependents);
                        if (warp >= configurations.consumer_warps) {
                            if (comptime tile.producer_registers != 0) {
                                cluster.setMaxRegisters(.dec, tile.producer_registers);
                            }
                            if (warp == configurations.consumer_warps) {
                                if (nvptx.electSync(.all)) {
                                    produceClc(map_a, map_b, map_b_hi, base, grid, p.k_blocks);
                                }
                            }
                            return;
                        }
                        if (comptime tile.consumer_registers != 0) {
                            cluster.setMaxRegisters(.inc, tile.consumer_registers);
                        }
                        const consumer = Consumer(recipe);
                        consumer.consumeClc(p, base, warp, lane);
                        return;
                    }
                    const pos = rasterPosition(
                        grid.panel,
                        grid.by_columns,
                        @workGroupId(0),
                        grid.tiles_m,
                        grid.tiles_n,
                    );
                    run(map_a, map_b, map_b_hi, p, pos, grid.skip_acqbulk);
                }

                inline fn run(
                    map_a: *const tma.TensorMap,
                    map_b: *const tma.TensorMap,
                    map_b_hi: *const tma.TensorMap,
                    p: Problem,
                    pos: Position,
                    skip_acqbulk: bool,
                ) void {
                    const thread = @workItemId(0);
                    const warp = thread / 32;
                    const lane = thread % 32;
                    const base = std.mem.alignForward(
                        u32,
                        tma.sharedAddress(&storage),
                        configurations.swizzle_alignment,
                    );
                    if (thread == 0) {
                        nvptx.cache.prefetchTensormap(map_a);
                        nvptx.cache.prefetchTensormap(map_b);
                        if (glu) nvptx.cache.prefetchTensormap(map_b_hi);
                        ring.init(1, configurations.consumer_warps);
                    }
                    nvptx.barrierSyncAligned(.work_group, null);
                    if (comptime tile.n == 128) {
                        if (!skip_acqbulk) {
                            nvptx.griddepcontrol(.wait);
                            nvptx.griddepcontrol(.launch_dependents);
                        } else {
                            nvptx.fence(.acq_rel, .gpu);
                        }
                    } else {
                        nvptx.griddepcontrol(.wait);
                        nvptx.griddepcontrol(.launch_dependents);
                    }
                    const tile_row = pos.row_tile * tile_m;
                    const tile_column = pos.column_tile * if (glu) glu_columns else tile_n;
                    const loader: Loader = .{
                        .map_a = map_a,
                        .map_b = map_b,
                        .map_b_hi = map_b_hi,
                        .base = base,
                        .tile_row = tile_row,
                        .tile_column = tile_column,
                        .k_first = p.k_first,
                    };
                    if (comptime tile.producer_warp) {
                        if (warp >= configurations.consumer_warps) {
                            if (comptime tile.producer_registers != 0) {
                                hw_async.cluster.setMaxRegisters(.dec, tile.producer_registers);
                            }
                            if (warp == configurations.consumer_warps) {
                                if (nvptx.electSync(.all)) {
                                    produce(loader, 0, p.k_blocks);
                                }
                            }
                            return;
                        }
                        if (comptime tile.consumer_registers != 0) {
                            hw_async.cluster.setMaxRegisters(.inc, tile.consumer_registers);
                        }
                    } else if (thread == 0) {
                        produce(loader, 0, @min(p.k_blocks, tile.stages));
                    }
                    const refill_loader: ?Loader = if ((comptime !tile.producer_warp) and thread == 0)
                        loader
                    else
                        null;
                    const consumer = Consumer(recipe);
                    consumer.run(p, refill_loader, base, tile_row, tile_column, warp, lane);
                }
            };
        }
    };
}
