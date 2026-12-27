const std = @import("std");
const ops = @import("root.zig");

pub const ScaleFormat = ops.ScaleFormat;

pub const Element = enum { bf16, f32 };

pub const Quantizer = enum {
    mxfp8,
    block128,
    tile128,
    rowwise,
    rowwise_held,
    rowwise_held_narrow,
    rowwise_held_mid,
    mxfp8_col,
    mxfp8_dual,
};

pub const threads = 256;
pub const narrow_row_threads = 128;
pub const column_threads = 256;
pub const chunk_values = 16;
pub const tile = 128;
pub const row_chunks = 4;

pub fn threadsOf(comptime quantizer: Quantizer) u32 {
    return switch (quantizer) {
        .rowwise_held_narrow => narrow_row_threads,
        .mxfp8_col, .mxfp8_dual => column_threads,
        else => threads,
    };
}

pub fn kernelName(
    comptime quantizer: Quantizer,
    comptime element: Element,
    comptime format: ScaleFormat,
) []const u8 {
    const prefix = switch (quantizer) {
        .mxfp8 => "quantize_mxfp8_",
        .block128 => "quantize_fp8_block128_swizzled_",
        .tile128 => "quantize_fp8_tile128_swizzled_",
        .rowwise => "quantize_fp8_rowwise_",
        .rowwise_held => "quantize_fp8_rowwise_held_",
        .rowwise_held_narrow => "quantize_fp8_rowwise_held_narrow_",
        .rowwise_held_mid => "quantize_fp8_rowwise_held_mid_",
        .mxfp8_col => "quantize_mxfp8_col_",
        .mxfp8_dual => "quantize_mxfp8_dual_",
    };
    const suffix = switch (quantizer) {
        .mxfp8, .rowwise, .rowwise_held, .rowwise_held_narrow, .rowwise_held_mid, .mxfp8_col, .mxfp8_dual => "",
        .block128, .tile128 => "_" ++ @tagName(format),
    };
    return prefix ++ @tagName(element) ++ suffix;
}

pub fn formatsOf(comptime quantizer: Quantizer) []const ScaleFormat {
    return switch (quantizer) {
        .mxfp8, .mxfp8_col, .mxfp8_dual => &.{.e8m0},
        .rowwise, .rowwise_held, .rowwise_held_narrow, .rowwise_held_mid => &.{.f32},
        .block128, .tile128 => &.{ .e8m0, .f32 },
    };
}

pub const modules: []const ops.Module = &.{.{
    .name = "quantize_fp8_swizzled_sm89",
    .source = "quantize_fp8_swizzled",
    .export_path = "zig/kernels/exports/sm89/quantize_fp8_swizzled.zig",
    .family = .quantize,
    .arch = 89,
    .kernels = kernels(),
}};

fn kernels() []const ops.Kernel {
    var list: []const ops.Kernel = &.{};
    for (std.enums.values(Quantizer)) |quantizer| {
        for (std.enums.values(Element)) |element| {
            for (formatsOf(quantizer)) |format| {
                list = list ++ .{ops.Kernel{
                    .name = kernelName(quantizer, element, format),
                    .launch = .{
                        .threads = threadsOf(quantizer),
                        .tile_m = if (quantizer == .tile128) tile else 0,
                    },
                }};
            }
        }
    }
    return list;
}
