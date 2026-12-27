const std = @import("std");
const ops = @import("root.zig");

pub const ScaleFormat = ops.ScaleFormat;

pub const Activation = enum { swiglu, geglu_tanh };

/// `rowwise` writes BF16 `h` for `quantize_fp8_rowwise_bf16`, while `rowwise_one_pass_*`
/// write FP8 codes and row scales in one pass (narrow: 128T x 1 chunk <= 2048,
/// mid: 256T x 1 chunk <= 4096, wide: 256T x 6 chunks <= 24576).
pub const Format = enum {
    mxfp8,
    block128_e8m0,
    block128_f32,
    rowwise,
    rowwise_one_pass_narrow,
    rowwise_one_pass_mid,
    rowwise_one_pass,
};

pub const threads = 256;
pub const narrow_row_threads = 128;
pub const chunk_values = 16;
pub const row_chunks = 6;

pub fn threadsOf(format: Format) u32 {
    return if (format == .rowwise_one_pass_narrow) narrow_row_threads else threads;
}

pub fn kernelName(comptime format: Format, comptime activation: Activation) []const u8 {
    const prefix = switch (format) {
        .mxfp8 => "glu_quantize_mxfp8_",
        .block128_e8m0 => "glu_quantize_fp8_block128_e8m0_",
        .block128_f32 => "glu_quantize_fp8_block128_f32_",
        .rowwise => "glu_bf16_",
        .rowwise_one_pass_narrow => "glu_quantize_fp8_rowwise_narrow_",
        .rowwise_one_pass_mid => "glu_quantize_fp8_rowwise_mid_",
        .rowwise_one_pass => "glu_quantize_fp8_rowwise_",
    };
    return prefix ++ @tagName(activation);
}

/// Wide (`row_chunks = 6`) GEGLU spills registers, so wide GEGLU takes the two-kernel path;
/// narrow and mid (`row_chunks = 1`) fit cleanly in registers for both activations.
pub fn hasKernel(comptime format: Format, comptime activation: Activation) bool {
    return format != .rowwise_one_pass or activation == .swiglu;
}

pub const modules: []const ops.Module = &.{.{
    .name = "glu_quantize_sm89",
    .source = "glu_quantize",
    .export_path = "zig/kernels/exports/sm89/glu_quantize.zig",
    .family = .activations,
    .arch = 89,
    .kernels = kernels(),
}};

fn kernels() []const ops.Kernel {
    var list: []const ops.Kernel = &.{};
    for (std.enums.values(Format)) |format| {
        for (std.enums.values(Activation)) |activation| {
            if (!hasKernel(format, activation)) continue;
            list = list ++ .{ops.Kernel{
                .name = kernelName(format, activation),
                .launch = .{ .threads = threadsOf(format) },
            }};
        }
    }
    return list;
}
