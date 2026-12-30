const gemm = @import("../gemm.zig");
const ops = @import("../device_spec.zig");
const std = @import("std");

const tile_order = @import("../tile_order.zig");

pub const Recipe = enum { mxfp8, fp8_block128, fp8_rowwise };
pub const Operation = enum {
    gemm,
    gemm_tn,
    gemm_low_rank,
    gemm_glu_quantize_swiglu,
    gemm_glu_quantize_geglu_tanh,
    gemm_qk_rms_norm_rope,
};
pub const glu_operations = [_]Operation{ .gemm_glu_quantize_swiglu, .gemm_glu_quantize_geglu_tanh };
pub const qkv_head_dim = 128;

pub const epilogue_warps = 4;
pub const threads = (epilogue_warps + 2) * 32;
pub const stages = 6;
pub const tile = 256;
pub const half = tile / 2;
pub const k_block = 128;
pub const rank_block = 64;
pub const rank_step = 16;

pub inline fn rankBlockSteps(rank_steps: u32, first: u32) u32 {
    return @min(rank_steps - first, rank_block / rank_step);
}

pub const chunk_columns = 64;
pub const tile_alignment = 1024;
pub const value_stage_bytes = 2 * half * k_block;
pub const scale_atom_bytes = 512;
pub const scale_stage_bytes = 3 * scale_atom_bytes;
pub const shared_bytes = tile_alignment + stages * (value_stage_bytes + scale_stage_bytes);
pub const output_bytes = half * chunk_columns * 2;
pub const band_rows = 8;

pub const Tile = tile_order.Tile;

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
    return tile_order.serpentineTile(index, tiles_m, tiles_n, panel, by_columns);
}

pub fn Key(comptime recipe: Recipe, comptime operation: Operation) type {
    return struct {
        pub const symbol = name(recipe, operation);

        pub fn Body(comptime pkg: type) type {
            const impl = pkg.gemm_fp8_sm100;
            return struct {
                pub const run = switch (operation) {
                    .gemm, .gemm_tn => impl.Entry(recipe, operation).run,
                    .gemm_low_rank => impl.LowRankEntry.run,
                    .gemm_qk_rms_norm_rope => impl.QkRmsNormRopeEntry.run,
                    else => impl.GluEntry(operation).run,
                };
            };
        }
    };
}
pub fn name(comptime recipe: Recipe, comptime operation: Operation) []const u8 {
    const op_suffix = switch (operation) {
        .gemm => "",
        .gemm_tn => "_tn",
        .gemm_low_rank => "_low_rank",
        .gemm_glu_quantize_swiglu => "_glu_" ++ ops.GluActivation.swiglu.gateActivationName() ++ "_quantize",
        .gemm_glu_quantize_geglu_tanh => "_glu_" ++ ops.GluActivation.geglu_tanh.gateActivationName() ++ "_quantize",
        .gemm_qk_rms_norm_rope => std.fmt.comptimePrint("_qk_rms_norm_rope_d{d}", .{qkv_head_dim}),
    };
    return "gemm_" ++ @tagName(recipe) ++ op_suffix ++ "_sm100";
}

fn kernel(comptime recipe: Recipe, comptime operation: Operation) ops.KernelSpec {
    const extra_bytes: u32 = if (operation == .gemm_qk_rms_norm_rope) 0 else output_bytes;
    return .{
        .Key = Key(recipe, operation),
        .block = .maximum,
        .KernelAbi = switch (operation) {
            .gemm, .gemm_tn => gemm.Sm100Store,
            .gemm_low_rank => gemm.Sm100LowRank,
            .gemm_glu_quantize_swiglu, .gemm_glu_quantize_geglu_tanh => gemm.Sm100Glu,
            .gemm_qk_rms_norm_rope => gemm.Sm100Qkv,
        },
        .launch = .{
            .threads = threads,
            .shared_bytes = shared_bytes + extra_bytes,
            .tile_m = tile,
            .tile_n = tile,
            .tile_k = k_block,
            .stages = stages,
        },
    };
}

pub const modules: []const ops.DeviceModule = &.{.{
    .name = "gemm_fp8_sm100",

    .package = gemm.tcgen05,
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
        kernel(.mxfp8, .gemm_qk_rms_norm_rope),
    },
}};
