const ops = @import("root.zig");

pub const Recipe = enum { mxfp8, fp8_block128, fp8_rowwise };
pub const Operation = enum { gemm, gemm_tn, gemm_low_rank, gemm_glu_quantize_swiglu, gemm_glu_quantize_geglu_tanh };
pub const glu_operations = [_]Operation{ .gemm_glu_quantize_swiglu, .gemm_glu_quantize_geglu_tanh };

pub const epilogue_warps = 4;
pub const threads = (epilogue_warps + 2) * 32;
pub const stages = 6;
pub const tile = 256;
pub const half = tile / 2;
pub const k_block = 128;
pub const rank_block = 64;
pub const chunk_columns = 64;
pub const tile_alignment = 1024;
pub const value_stage_bytes = 2 * half * k_block;
pub const scale_atom_bytes = 512;
pub const scale_stage_bytes = 3 * scale_atom_bytes;
pub const shared_bytes = tile_alignment + stages * (value_stage_bytes + scale_stage_bytes);
pub const output_bytes = half * chunk_columns * 2;
pub const weight_span_bytes = 2 * 32 * 4;
pub const weight_spans = 88;
pub const weight_table_bytes = weight_spans * weight_span_bytes;
pub const band_rows = 8;

pub const Tile = struct { m: u32, n: u32 };

/// Serpentine cluster-tile rasterization for 2-CTA clusters on SM100. Both CTAs of a cluster
/// compute the exact same `(m, n)` 256x256 output tile coordinate so producer, MMA, and epilogue
/// cluster synchronization stay in lockstep. Panels of `panel` tile rows (when `!by_columns`) or
/// `panel` tile columns (when `by_columns`) reverse sweep direction on odd panels to preserve L2
/// locality across panel boundaries. Safely guards `panel >= 1` and clamps `panel` to the major
/// dimension.
pub inline fn rasterTile(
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

pub fn name(comptime recipe: Recipe, comptime operation: Operation) []const u8 {
    const op_suffix = switch (operation) {
        .gemm => "",
        .gemm_tn => "_tn",
        .gemm_low_rank => "_low_rank",
        .gemm_glu_quantize_swiglu => "_glu_quantize_swiglu",
        .gemm_glu_quantize_geglu_tanh => "_glu_quantize_geglu_tanh",
    };
    return "gemm_" ++ @tagName(recipe) ++ op_suffix ++ "_sm100";
}

fn kernel(comptime recipe: Recipe, comptime operation: Operation) ops.Kernel {
    const extra_bytes = if (recipe == .fp8_block128) weight_table_bytes else output_bytes;
    return .{ .name = name(recipe, operation), .launch = .{
        .threads = threads,
        .shared_bytes = shared_bytes + extra_bytes,
        .tile_m = tile,
        .tile_n = tile,
        .tile_k = k_block,
        .stages = stages,
    } };
}

pub const modules: []const ops.Module = &.{.{
    .name = "gemm_fp8_sm100",
    .source = "gemm_fp8_sm100",
    .export_path = "zig/kernels/exports/sm100/gemm_fp8.zig",
    .family = .gemm_tcgen05,
    .arch = 100,
    .targets = &.{"sm_100f"},
    .kernels = &.{
        kernel(.mxfp8, .gemm),
        kernel(.fp8_block128, .gemm),
        kernel(.fp8_rowwise, .gemm),
        kernel(.mxfp8, .gemm_tn),
        kernel(.mxfp8, .gemm_low_rank),
        kernel(.mxfp8, .gemm_glu_quantize_swiglu),
        kernel(.mxfp8, .gemm_glu_quantize_geglu_tanh),
    },
}};
