const std = @import("std");
const ops = @import("root.zig");

pub const ScaleFormat = ops.ScaleFormat;
pub const Element = enum { bf16, f32 };
pub const Quantizer = enum { block128, tile128, tensorwise, amax };

pub const scale_group = 128;
pub const threads = 256;

pub fn kernelName(
    comptime quantizer: Quantizer,
    comptime element: Element,
    comptime format: ScaleFormat,
) []const u8 {
    if (quantizer == .amax) {
        return "quantize_fp8_amax_" ++ @tagName(element);
    }
    const suffix = if (format == .e8m0) "_e8m0" else "";
    return "quantize_fp8_linear_" ++ @tagName(quantizer) ++ "_" ++ @tagName(element) ++ suffix;
}

pub const modules: []const ops.Module = &.{.{
    .name = "quantize_fp8_linear_sm89",
    .source = "quantize_fp8_linear",
    .export_path = "zig/kernels/exports/sm89/quantize_fp8_linear.zig",
    .family = .quantize,
    .arch = 89,
    .kernels = quantizerKernels(),
}};

fn quantizerKernels() []const ops.Kernel {
    var kernels: []const ops.Kernel = &.{};
    for ([_]Quantizer{ .block128, .tile128, .tensorwise, .amax }) |quantizer| {
        const formats: []const ScaleFormat = switch (quantizer) {
            .block128, .tile128 => &.{ .f32, .e8m0 },
            .tensorwise, .amax => &.{.f32},
        };
        for ([_]Element{ .bf16, .f32 }) |element| {
            for (formats) |format| {
                kernels = kernels ++ .{ops.Kernel{
                    .name = kernelName(quantizer, element, format),
                    .abi = switch (quantizer) {
                        .block128, .tile128 => .quantize_linear,
                        .tensorwise => .quantize_tensor,
                        .amax => .amax,
                    },
                    .launch = .{
                        .threads = threads,
                        .tile_m = if (quantizer == .tile128) scale_group else 0,
                    },
                }};
            }
        }
    }
    return kernels;
}
