const std = @import("std");
const ops = @import("root.zig");

pub const Recipe = enum { mxfp8, fp8_block128, fp8_rowwise };

pub const recipes = [_]Recipe{ .mxfp8, .fp8_block128, .fp8_rowwise };
pub const token_tiles = [_]u32{ 16, 32, 64, 128 };
pub const epilogue_warps = 4;
pub const threads = (epilogue_warps + 2) * 32;
pub const tile_rows = 128;
pub const k_block = 128;
pub const tile_alignment = 1024;
pub const scale_atom_bytes = 512;
pub const max_stages = 12;
pub const max_shared_bytes = 232448;

pub fn scaleSlotBytes(comptime recipe: Recipe) u32 {
    return switch (recipe) {
        .mxfp8, .fp8_block128 => 2 * scale_atom_bytes,
        .fp8_rowwise => 0,
    };
}

pub fn valueStageBytes(comptime tokens: u32) u32 {
    return tile_rows * k_block + tokens * k_block;
}

pub fn stages(comptime recipe: Recipe, comptime tokens: u32) u32 {
    const per_stage = valueStageBytes(tokens) + scaleSlotBytes(recipe);
    return @min(max_stages, (max_shared_bytes - tile_alignment) / per_stage);
}

pub fn sharedBytes(comptime recipe: Recipe, comptime tokens: u32) u32 {
    return tile_alignment + stages(recipe, tokens) * (valueStageBytes(tokens) + scaleSlotBytes(recipe));
}

pub fn name(comptime recipe: Recipe, comptime tokens: u32) []const u8 {
    return "gemm_decode_" ++ @tagName(recipe) ++ "_sm100_t" ++ std.fmt.comptimePrint("{d}", .{tokens});
}

fn kernels() [recipes.len * token_tiles.len]ops.Kernel {
    var list: [recipes.len * token_tiles.len]ops.Kernel = undefined;
    inline for (recipes, 0..) |recipe, r| {
        inline for (token_tiles, 0..) |tokens, t| {
            list[r * token_tiles.len + t] = .{ .name = name(recipe, tokens), .abi = .sm100_decode, .launch = .{
                .threads = threads,
                .shared_bytes = sharedBytes(recipe, tokens),
                .tile_m = tile_rows,
                .tile_n = tokens,
                .tile_k = k_block,
                .stages = stages(recipe, tokens),
            } };
        }
    }
    return list;
}

const kernel_list = kernels();

pub const modules: []const ops.Module = &.{.{
    .name = "gemm_decode_sm100",
    .source = "gemm_decode_sm100",
    .export_path = "zig/kernels/exports/sm100/gemm_decode.zig",
    .family = .gemm_tcgen05,
    .arch = 100,
    .targets = &.{"sm_100f"},
    .kernels = &kernel_list,
}};
