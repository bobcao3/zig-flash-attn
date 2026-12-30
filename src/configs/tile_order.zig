//! Shared serpentine panel rasterization for GEMM and convolution tile grids across all architectures.

pub const Tile = struct {
    m: u32,
    n: u32,
};

/// Returns the `(m, n)` tile coordinate for work-group / cluster `index` over a
/// `tiles_m x tiles_n` grid. Panels of `panel` tile rows (when `!by_columns`) or
/// `panel` tile columns (when `by_columns`) reverse sweep direction on odd panels
/// to preserve L2 locality across panel turns. Clamps `panel` to `[1, major_dim]`.
pub inline fn serpentineTile(
    index: u32,
    tiles_m: u32,
    tiles_n: u32,
    panel: u32,
    by_columns: bool,
) Tile {
    if (!by_columns) {
        const p = @min(@max(panel, 1), tiles_m);
        const panel_tiles = p * tiles_n;
        const panel_idx = index / panel_tiles;
        const first = panel_idx * p;
        const height = @min(p, tiles_m - first);
        const within = index - first * tiles_n;
        const col = within / height;
        const n = if (panel_idx & 1 == 1) tiles_n - 1 - col else col;
        return .{ .m = first + within % height, .n = n };
    }
    const p = @min(@max(panel, 1), tiles_n);
    const panel_tiles = p * tiles_m;
    const panel_idx = index / panel_tiles;
    const first = panel_idx * p;
    const width = @min(p, tiles_n - first);
    const within = index - first * tiles_m;
    const row = within / width;
    const m = if (panel_idx & 1 == 1) tiles_m - 1 - row else row;
    return .{ .m = m, .n = first + within % width };
}
