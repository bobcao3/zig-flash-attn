const std = @import("std");
const policy = @import("../policy.zig");
const smem_layout = @import("../smem_layout.zig");
const attn_tiling = @import("tiling.zig");

const Mask = policy.Mask;
const SequenceLimits = policy.SequenceLimits;
const L2SwizzlePolicy = policy.L2SwizzlePolicy;
const SchedulingMode = policy.SchedulingMode;
const Variants = policy.Variants;
const VariantList = policy.VariantList;

pub const Sm80BwdSchedule = struct {
    /// Gives the query tile a second buffer, so that its next copy overlaps the current GEMMs.
    double_buffered_query: bool = false,
    /// Makes the upper half of the warps add dQ in parts between their dK and dV GEMM steps, and
    /// starts the copy of the next query block between the S and dP GEMMs.
    interleaved_dq_reduction: bool = false,
    /// Splits the dQ GEMM into column parts; a warp adds each part before it computes the next.
    dq_column_splits: u32 = 1,
    /// Omits the `bar.warp.sync` before the CTA barriers of the main loop.
    plain_loop_barriers: bool = false,
    /// Starts the CTAs of the first key blocks of a bounded mask first, across several heads.
    key_block_major: bool = false,
    /// Decodes the work tile again after the main loop, which then holds fewer registers.
    decode_work_twice: bool = false,

    pub fn init(head_dim: u32) Sm80BwdSchedule {
        return switch (head_dim) {
            64 => .{ .decode_work_twice = true },
            96 => .{
                .double_buffered_query = true,
                .plain_loop_barriers = true,
                .decode_work_twice = true,
            },
            128 => .{
                .interleaved_dq_reduction = true,
                .dq_column_splits = 4,
                .plain_loop_barriers = true,
                .decode_work_twice = true,
            },
            256 => .{ .dq_column_splits = 2 },
            else => .{},
        };
    }

    pub fn queryStages(schedule: Sm80BwdSchedule, tiling: Sm80BwdTiling) u32 {
        return if (schedule.double_buffered_query) 2 else tiling.stages;
    }

    pub fn sharedBytes(schedule: Sm80BwdSchedule, tiling: Sm80BwdTiling) u32 {
        const query_buffers = schedule.queryStages(tiling) - tiling.stages;
        return tiling.sharedBytes() + query_buffers * tiling.tileBytes(tiling.block_m);
    }
};

pub const Sm80FwdTiling = struct {
    head_dim: u32,
    block_m: u32,
    block_n: u32,
    stages: u32,
    prefetch_stages: u32,
    q_in_regs: bool,
    /// Holds only this many 16-column steps of the query in registers. The kernel loads them
    /// from global memory, and the query tile in shared memory keeps the remaining columns.
    q_register_steps: ?u32 = null,
    tma: bool = false,
    max_registers: ?u32 = null,
    mma_m_per_warp: u32 = 1,
    separate_v_empty: bool = false,
    use_wait_group: bool = false,
    batch_major: bool = false,
    l2_swizzle: L2SwizzlePolicy = &.{},
    scheduling_mode: SchedulingMode = .single_tile,

    pub const chunk_bytes = smem_layout.chunk_bytes;
    pub const chunk_elements = smem_layout.chunk_elements;
    pub const element_bytes = smem_layout.element_bytes;

    pub fn rowChunks(tiling: Sm80FwdTiling) u32 {
        return tiling.head_dim / chunk_elements;
    }

    pub fn rowPitchChunks(tiling: Sm80FwdTiling) u32 {
        return if (tiling.tma) tiling.rowChunks() else smem_layout.pitchChunks(tiling.rowChunks());
    }

    pub fn warps(tiling: Sm80FwdTiling) u32 {
        return tiling.block_m / (16 * tiling.mma_m_per_warp);
    }

    pub fn threads(tiling: Sm80FwdTiling) u32 {
        return tiling.warps() * 32;
    }

    pub fn shareQvSmem(tiling: Sm80FwdTiling) bool {
        return tiling.q_in_regs and tiling.stages > 1 and tiling.block_m <= 2 * tiling.block_n;
    }

    pub fn tileBytes(tiling: Sm80FwdTiling, rows: u32) u32 {
        return rows * tiling.rowPitchChunks() * chunk_bytes;
    }

    /// Returns the number of chunks per row of the query tile in shared memory.
    pub fn queryChunks(tiling: Sm80FwdTiling) u32 {
        const steps = tiling.q_register_steps orelse return tiling.rowChunks();
        return tiling.rowChunks() - 2 * steps;
    }

    pub fn queryBytes(tiling: Sm80FwdTiling) u32 {
        if (tiling.q_register_steps == null) return tiling.tileBytes(tiling.block_m);
        return tiling.block_m * smem_layout.pitchChunks(tiling.queryChunks()) * chunk_bytes;
    }

    pub fn sharedBytes(tiling: Sm80FwdTiling) u32 {
        const stages = tiling.stages * 2 * tiling.tileBytes(tiling.block_n);
        return if (tiling.shareQvSmem()) @max(stages, tiling.queryBytes()) else stages +
            tiling.queryBytes();
    }
};

pub fn forwardSm80(head_dim: u32) Sm80FwdTiling {
    return switch (head_dim) {
        64 => .{
            .head_dim = 64,
            .block_m = 128,
            .block_n = 64,
            .stages = 3,
            .prefetch_stages = 1,
            .q_in_regs = true,
            .max_registers = 128,
        },
        72 => .{
            .head_dim = 72,
            .block_m = 128,
            .block_n = 64,
            .stages = 2,
            .prefetch_stages = 1,
            .q_in_regs = true,
            .max_registers = 128,
        },
        96 => .{
            .head_dim = 96,
            .block_m = 128,
            .block_n = 64,
            .stages = 3,
            .prefetch_stages = 1,
            .q_in_regs = true,
        },
        128 => .{
            .head_dim = 128,
            .block_m = 128,
            .block_n = 64,
            .stages = 3,
            .prefetch_stages = 1,
            .q_in_regs = true,
        },
        256 => .{
            .head_dim = 256,
            .block_m = 128,
            .block_n = 16,
            .stages = 2,
            .prefetch_stages = 1,
            .q_in_regs = true,
        },
        else => @panic("unsupported head dimension"),
    };
}

pub fn forwardSm80SmallTiles(head_dim: u32) ?Sm80FwdTiling {
    return switch (head_dim) {
        64, 96, 128 => .{
            .head_dim = head_dim,
            .block_m = 64,
            .block_n = 32,
            .stages = 2,
            .prefetch_stages = 1,
            .q_in_regs = true,
        },
        else => null,
    };
}

fn forwardSm80Regular(head_dim: u32) Sm80FwdTiling {
    var tiling = forwardSm80(head_dim);
    if (head_dim == 96) {
        tiling.block_n = 64;
        tiling.stages = 1;
        tiling.q_in_regs = false;
        tiling.mma_m_per_warp = 2;
        tiling.separate_v_empty = true;
    }
    if (head_dim == 256) {
        tiling.block_m = 64;
        tiling.block_n = 64;
        tiling.stages = 1;
        tiling.q_in_regs = false;
        tiling.separate_v_empty = true;
    }
    return tiling;
}

/// Returns the tiling for dense and causal attention over short sequences. Rows of 64 queries waste
/// less of the causal triangle, and `use_wait_group` avoids mbarrier spin-wait overhead.
fn forwardSm80Short(head_dim: u32) Sm80FwdTiling {
    var tiling = forwardSm80(head_dim);
    tiling.block_m = 64;
    tiling.block_n = 64;
    tiling.stages = 3;
    tiling.prefetch_stages = 2;
    tiling.q_in_regs = true;
    tiling.separate_v_empty = false;
    tiling.use_wait_group = true;
    return tiling;
}

pub fn forwardSm80Variants(comptime head_dim: u32) Variants(Sm80FwdTiling) {
    comptime {
        const regular = forwardSm80Regular(head_dim);
        var swizzled = regular;
        swizzled.l2_swizzle = policy.default_l2_swizzle;
        const small_tiles = forwardSm80SmallTiles(head_dim);
        const small_tiles_swizzled: ?Sm80FwdTiling = if (small_tiles) |t| blk: {
            var s = t;
            s.l2_swizzle = policy.default_l2_swizzle;
            break :blk s;
        } else null;
        const sorted_head_dim = head_dim == 64 or head_dim == 128;
        const maxq256: SequenceLimits = .{ .max_seqlen_q = 256 };
        const dense_or_causal: std.EnumSet(Mask) = .initMany(&.{ .dense, .causal });
        var list: VariantList(Sm80FwdTiling) = .{};
        if (sorted_head_dim) list.add(regular, policy.grouped_split_kv);
        list.add(small_tiles orelse regular, policy.split_kv);
        if (sorted_head_dim) if (small_tiles_swizzled) |tiling| list.add(tiling, policy.varlenSorted(maxq256));
        switch (head_dim) {
            72 => {
                var tiling = forwardSm80(head_dim);
                tiling.batch_major = true;
                list.add(tiling, .{ .inputs = .varlen, .limits = .{ .max_seqlen_q = 1024 } });
            },
            96 => list.add(swizzled, .{
                .inputs = .varlen,
                .limits = .{ .min_seqlen_q = 257, .max_seqlen_q = 1024 },
            }),
            128 => {
                var short_varlen = forwardSm80Short(head_dim);
                short_varlen.l2_swizzle = policy.default_l2_swizzle;
                list.add(short_varlen, .{
                    .inputs = .varlen,
                    .limits = .{
                        .min_seqlen_q = 257,
                        .max_seqlen_q = 2048,
                        .max_seqlen_k = 2048,
                        .masks = dense_or_causal,
                    },
                });
            },
            else => {},
        }
        if (sorted_head_dim) {
            list.add(swizzled, policy.varlen_sorted);
            list.add(swizzled, policy.grouped_pack);
        }
        if (small_tiles_swizzled) |tiling| list.add(tiling, .{ .limits = maxq256 });
        if (head_dim == 128) {
            var short = forwardSm80Short(head_dim);
            short.l2_swizzle = policy.default_l2_swizzle;
            list.add(short, .{ .limits = .{
                .max_seqlen_q = 1024,
                .max_seqlen_k = 2048,
                .masks = dense_or_causal,
            } });
        }
        list.add(swizzled, .{});
        if (head_dim == policy.single_tile_inter_sequence_head_dim) {
            list.add(regular, policy.inter_sequence_block_table);
            list.add(regular, policy.inter_sequence_packed);
        }
        return list.slice();
    }
}

pub const Sm80BwdTiling = struct {
    head_dim: u32,
    block_m: u32,
    block_n: u32,
    warps: u32,
    stages: u32,
    /// Holds the value operand of the dP GEMM in registers for the whole CTA.
    v_in_regs: bool = false,
    /// Sets the number of 16-row tiles of the S and dP GEMMs that one warp computes.
    score_row_tiles: u32 = 1,
    /// Sets the number of 16-row tiles of the dK, dV and dQ GEMMs that one warp computes.
    gradient_row_tiles: u32 = 1,
    tma: bool = false,
    bulk_reduce: bool = false,
    p_first: bool = false,
    alternate_gradient_order: bool = false,
    skips_padding_rows: bool = false,
    pdl: bool = false,
    batch_major: bool = false,
    l2_swizzle: L2SwizzlePolicy = &.{},
    scheduling_mode: SchedulingMode = .single_tile,
    schedule: Sm80BwdSchedule = .{},

    pub const dq_accum_box_rows = 16;

    pub fn headDimPadded(tiling: Sm80BwdTiling) u32 {
        return std.mem.alignForward(u32, tiling.head_dim, 16);
    }

    pub const rowChunks = attn_tiling.paddedRowChunks;

    pub fn rowPitchChunks(tiling: Sm80BwdTiling) u32 {
        const chunks = tiling.rowChunks();
        return if (tiling.tma and smem_layout.swizzleBytes(chunks) != 0) chunks else smem_layout.pitchChunks(chunks);
    }

    pub fn threads(tiling: Sm80BwdTiling) u32 {
        return tiling.warps * 32;
    }

    pub fn tileBytes(tiling: Sm80BwdTiling, rows: u32) u32 {
        return rows * tiling.rowPitchChunks() * Sm80FwdTiling.chunk_bytes;
    }

    /// Names the shared memory that the value tile occupies. When the warps hold the values in
    /// registers, they copy the values before anything else writes that memory.
    pub const ValueTile = enum { own, last_query_stage, shared_with_pds };

    pub fn valueTile(tiling: Sm80BwdTiling) ValueTile {
        if (!tiling.v_in_regs) return .own;
        if (tiling.stages > 1 and tiling.block_n <= tiling.block_m) return .last_query_stage;
        return .shared_with_pds;
    }

    pub fn pdsBytes(tiling: Sm80BwdTiling) u32 {
        return 2 * tiling.block_m *
            smem_layout.pitchChunks(tiling.block_n / Sm80FwdTiling.chunk_elements) *
            Sm80FwdTiling.chunk_bytes;
    }

    pub fn dqAccumBoxColumns(tiling: Sm80BwdTiling) u32 {
        const warp_columns = tiling.headDimPadded() * (tiling.block_m / 16) / tiling.warps;
        return if (warp_columns % 32 == 0) 32 else 16;
    }

    pub fn sharedBytes(tiling: Sm80BwdTiling) u32 {
        const pds_bytes = tiling.pdsBytes();
        const dq_accum_staging = if (tiling.bulk_reduce)
            tiling.warps * dq_accum_box_rows * tiling.dqAccumBoxColumns() * @sizeOf(f32)
        else
            0;
        const value_bytes = tiling.tileBytes(tiling.block_n);
        const values_and_pds = switch (tiling.valueTile()) {
            .own => value_bytes + pds_bytes,
            .last_query_stage => pds_bytes,
            .shared_with_pds => @max(value_bytes, pds_bytes),
        };
        return tiling.tileBytes(tiling.block_n) +
            tiling.stages * 2 * tiling.tileBytes(tiling.block_m) +
            values_and_pds + dq_accum_staging;
    }
};

/// Returns the tile shape that the SM80 and SM120 backward tilings start from.
pub fn backwardTiling(head_dim: u32) Sm80BwdTiling {
    return switch (head_dim) {
        64 => .{ .head_dim = 64, .block_m = 64, .block_n = 128, .warps = 8, .stages = 2 },
        72 => .{ .head_dim = 72, .block_m = 64, .block_n = 64, .warps = 8, .stages = 2 },
        96 => .{ .head_dim = 96, .block_m = 64, .block_n = 64, .warps = 8, .stages = 1 },
        128 => .{ .head_dim = 128, .block_m = 64, .block_n = 64, .warps = 8, .stages = 1 },
        256 => .{ .head_dim = 256, .block_m = 32, .block_n = 32, .warps = 4, .stages = 1 },
        else => @panic("unsupported head dimension"),
    };
}

pub fn backwardSm80(head_dim: u32) Sm80BwdTiling {
    var tiling = backwardTiling(head_dim);
    tiling.schedule = .init(head_dim);
    switch (head_dim) {
        64 => {
            tiling.p_first = true;
            tiling.alternate_gradient_order = true;
            tiling.gradient_row_tiles = 2;
        },
        72 => {
            tiling.block_n = 128;
            tiling.v_in_regs = true;
            tiling.score_row_tiles = 2;
            tiling.alternate_gradient_order = true;
        },
        96 => {
            tiling.block_n = 128;
            tiling.v_in_regs = true;
            tiling.score_row_tiles = 2;
            tiling.p_first = true;
            tiling.gradient_row_tiles = 2;
        },
        128 => {
            tiling.stages = 2;
            tiling.v_in_regs = true;
            tiling.alternate_gradient_order = true;
            tiling.p_first = true;
        },
        256 => {
            tiling.block_m = 64;
            tiling.warps = 8;
            tiling.v_in_regs = true;
            tiling.gradient_row_tiles = 2;
            tiling.skips_padding_rows = true;
        },
        else => {},
    }
    return tiling;
}

pub fn backwardSm80SmallTiles(head_dim: u32) ?Sm80BwdTiling {
    return switch (head_dim) {
        64 => .{ .head_dim = 64, .block_m = 64, .block_n = 64, .warps = 8, .stages = 2 },
        72, 96, 128 => .{
            .head_dim = head_dim,
            .block_m = 32,
            .block_n = 64,
            .warps = 4,
            .stages = 2,
        },
        else => null,
    };
}

pub fn backwardSm80Variants(comptime head_dim: u32) Variants(Sm80BwdTiling) {
    comptime {
        var regular = backwardSm80(head_dim);
        regular.l2_swizzle = policy.default_l2_swizzle;
        var interleaved = regular;
        if (head_dim == 64) interleaved.schedule.interleaved_dq_reduction = true;
        if (head_dim == 128) interleaved.skips_padding_rows = true;
        const small_tiles: ?Sm80BwdTiling = if (backwardSm80SmallTiles(head_dim)) |t| blk: {
            var s = t;
            s.l2_swizzle = policy.default_l2_swizzle;
            break :blk s;
        } else null;
        const maxk128: SequenceLimits = .{ .max_seqlen_k = 128 };
        var list: VariantList(Sm80BwdTiling) = .{};
        if (head_dim == 64 or head_dim == 128) {
            if (small_tiles) |tiling| list.add(tiling, policy.varlenSorted(maxk128));
            list.add(interleaved, policy.varlen_sorted);
        }
        list.add(interleaved, policy.grouped_head_split);
        if (small_tiles) |tiling| list.add(tiling, .{ .limits = maxk128 });
        list.add(regular, .{});
        if (policy.hasInterSequence(head_dim)) list.add(interleaved, policy.inter_sequence_sorted);
        return list.slice();
    }
}
