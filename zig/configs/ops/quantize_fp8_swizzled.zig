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

pub const ModuleKind = enum { mxfp8, fp8_swizzled };

pub const module_kinds = [_]ModuleKind{ .mxfp8, .fp8_swizzled };

pub fn quantizersOf(comptime kind: ModuleKind) []const Quantizer {
    return switch (kind) {
        .mxfp8 => &.{ .mxfp8, .mxfp8_col, .mxfp8_dual },
        .fp8_swizzled => &.{ .block128, .tile128, .rowwise, .rowwise_held, .rowwise_held_narrow, .rowwise_held_mid },
    };
}

pub fn moduleName(comptime kind: ModuleKind) []const u8 {
    return switch (kind) {
        .mxfp8 => "quantize_mxfp8_sm89",
        .fp8_swizzled => "quantize_fp8_swizzled_sm89",
    };
}

fn kindKernels(comptime kind: ModuleKind) []const ops.Kernel {
    var list: []const ops.Kernel = &.{};
    for (quantizersOf(kind)) |quantizer| {
        for (std.enums.values(Element)) |element| {
            for (formatsOf(quantizer)) |format| {
                list = list ++ .{ops.Kernel{
                    .name = kernelName(quantizer, element, format),
                    .abi = switch (quantizer) {
                        .mxfp8, .block128 => .quantize_block,
                        .mxfp8_col, .mxfp8_dual => .quantize_column,
                        .tile128 => .quantize_tile,
                        .rowwise => .quantize_row,
                        .rowwise_held, .rowwise_held_narrow, .rowwise_held_mid => .quantize_held,
                    },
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

pub const modules: []const ops.Module = modules: {
    var list: [module_kinds.len]ops.Module = undefined;
    for (module_kinds, 0..) |kind, index| {
        list[index] = .{
            .name = moduleName(kind),
            .source = "quantize_fp8_swizzled",
            .export_path = "zig/kernels/exports/sm89/quantize_fp8_swizzled.zig",
            .family = .quantize,
            .variant = index,
            .arch = 89,
            .kernels = kindKernels(kind),
        };
    }
    const final = list;
    break :modules &final;
};
