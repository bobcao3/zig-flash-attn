//! Shared work partitioning and partial-workspace indexing for split-K GEMM decode kernels
//! (`gemm_decode_sm90`, `gemm_decode_sm100`, `gemm_decode_sm120`) and `gemm_decode_reduce`.

/// K-block range `[first, last)` of weight tile `tile` owned by one CTA, with partial workspace
/// slot `slot` (0 for the CTA's first tile, 1 for its last tile if split across two tiles).
pub const Segment = struct {
    tile: u32,
    first: u32,
    last: u32,
    slot: u32,
};

/// Contiguous unit range `[begin, end)` assigned to CTA `cta` of `ctas`, where a unit is one
/// weight tile x one 128-deep K block with K fastest.
pub const UnitRange = struct {
    begin: u32,
    end: u32,
    k_blocks: u32,

    pub inline fn of(k_blocks: u32, tiles: u32, cta: u32, ctas: u32) UnitRange {
        const units: u64 = @as(u64, tiles) * k_blocks;
        return .{
            .begin = @intCast(@as(u64, cta) * units / ctas),
            .end = @intCast(@as(u64, cta + 1) * units / ctas),
            .k_blocks = k_blocks,
        };
    }

    pub inline fn isEmpty(range: UnitRange) bool {
        return range.begin >= range.end;
    }

    pub inline fn firstTile(range: UnitRange) u32 {
        return range.begin / range.k_blocks;
    }

    pub inline fn endTile(range: UnitRange) u32 {
        if (range.end <= range.begin) return range.firstTile();
        return (range.end - 1) / range.k_blocks + 1;
    }

    pub inline fn lastTile(range: UnitRange) u32 {
        return (range.end - 1) / range.k_blocks;
    }

    pub inline fn segment(range: UnitRange, tile: u32) Segment {
        const start = tile * range.k_blocks;
        return .{
            .tile = tile,
            .first = @max(range.begin, start) - start,
            .last = @min(range.end, start + range.k_blocks) - start,
            .slot = if (tile == range.firstTile()) 0 else 1,
        };
    }
};

/// Inverse lookup used by `gemm_decode_reduce`: maps unit indices back to owning CTAs.
pub const Schedule = struct {
    units: u32,
    ctas: u32,

    pub inline fn start(s: Schedule, cta: u32) u32 {
        return @intCast(@as(u64, cta) * s.units / s.ctas);
    }

    pub inline fn owner(s: Schedule, unit: u32) u32 {
        return @intCast((@as(u64, unit + 1) * s.ctas - 1) / s.units);
    }
};

/// Element index in the partial workspace laid out as `[ctas, 2, token_tile, tile_cols]`.
pub inline fn partialQuadIndex(
    slot: u64,
    token_tile: u64,
    row: u64,
    quad: u64,
    quads_per_tile: u64,
) u64 {
    return (slot * token_tile + row) * quads_per_tile + quad;
}

pub inline fn partialRowOffset(slot: u64, token_tile: u64, row: u64, tile_cols: u64) u64 {
    return (slot * token_tile + row) * tile_cols;
}
