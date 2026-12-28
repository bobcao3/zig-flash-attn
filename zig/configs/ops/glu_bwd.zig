const std = @import("std");
const ops = @import("root.zig");

pub const Activation = @import("glu_quantize.zig").Activation;

pub const threads = 128;
pub const operands_threads = 256;

/// `operands` writes the three MXFP8 backward GEMM operands, and `bf16` writes the BF16
/// gradient with an optional BF16 `h` and rowwise FP8 quantization of the gradient.
pub const Outputs = enum { operands, bf16 };

pub fn kernelName(comptime outputs: Outputs, comptime activation: Activation) []const u8 {
    const gate_act = activation.gateActivationName();
    return switch (outputs) {
        .operands => "glu_" ++ gate_act ++ "_quantize_mxfp8_bwd",
        .bf16 => "glu_" ++ gate_act ++ "_bwd",
    };
}

pub const modules: []const ops.Module = &.{.{
    .name = "glu_bwd_sm89",
    .source = "glu_bwd",
    .export_path = "zig/kernels/exports/sm89/glu_bwd.zig",
    .family = .activations,
    .arch = 89,
    .kernels = kernels(),
}};

fn kernels() []const ops.Kernel {
    var list: []const ops.Kernel = &.{};
    for (std.enums.values(Outputs)) |outputs| {
        for (std.enums.values(Activation)) |activation| {
            list = list ++ .{ops.Kernel{
                .name = kernelName(outputs, activation),
                .abi = if (outputs == .operands) .glu_operands else .glu_backward,
                .launch = .{ .threads = if (outputs == .operands) operands_threads else threads },
            }};
        }
    }
    return list;
}
