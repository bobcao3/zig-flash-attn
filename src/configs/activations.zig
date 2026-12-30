const std = @import("std");
pub const device_spec = @import("device_spec.zig");
pub const kernel_abi = @import("kernel_abi.zig");
pub const smem_layout = @import("smem_layout.zig");
pub const tile_order = @import("tile_order.zig");

const ops = device_spec;
pub fn GluBlock(comptime Scale: type) type {
    return struct {
        z: [*]const @Vector(4, u32),
        codes: [*]@Vector(4, u32),
        scales: [*]align(if (Scale == f32) 16 else 4) Scale,
        rows: u32,
        padded: u32,
        hidden: u32,
        zero_pad: u32,
        scale_width: u32,
        z_row_stride: u32,
        z_hi_offset: u64,
        gate_first: u32,
        limit: f32,
    };
}
pub const GluBlockHost = kernel_abi.HostArgs(GluBlock(u8));
pub const GluRow = struct {
    z: [*]const @Vector(4, u32),
    out: [*]@Vector(4, u32),
    rows: u32,
    padded: u32,
    hidden: u32,
    z_row_stride: u32,
    z_hi_offset: u64,
    gate_first: u32,
    limit: f32,
};
pub const GluRowQuant = struct {
    z: [*]const @Vector(4, u32),
    codes: [*]@Vector(4, u32),
    scales: [*]f32,
    padded: u32,
    hidden: u32,
    z_row_stride: u32,
    z_hi_offset: u64,
    gate_first: u32,
    limit: f32,
};
pub const GluBackward = struct {
    dh: [*]const @Vector(4, u32),
    z: [*]const @Vector(4, u32),
    dz: [*]@Vector(4, u32),
    dz_q: [*]allowzero @Vector(2, u32),
    s_dz: [*]allowzero align(4) u8,
    h: [*]allowzero @Vector(4, u32),
    rows: u32,
    hidden: u32,
    gate_first: u32,
    limit: f32,
};
pub const GluOperands = struct {
    dh: [*]const @Vector(4, u32),
    z: [*]const @Vector(4, u32),
    dz_rw: [*]@Vector(4, u32),
    s_dz_rw: [*]align(4) u8,
    dz_cw: [*]@Vector(4, u32),
    s_dz_cw: [*]u8,
    h_cw: [*]@Vector(4, u32),
    s_h_cw: [*]u8,
    rows: u32,
    hidden: u32,
    padded: u32,
    gate_first: u32,
    limit: f32,
};
pub const glu_quantize = struct {
    pub const ScaleFormat = ops.ScaleFormat;

    pub const Activation = ops.GluActivation;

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

    pub fn Key(comptime format: Format, comptime activation: Activation) type {
        return struct {
            pub const symbol = kernelName(format, activation);
            pub fn Body(comptime pkg: type) type {
                const impl = pkg.glu_quantize;
                return struct {
                    pub const run = switch (format) {
                        .mxfp8 => impl.BlockGlu(activation, 32, .e8m0).kernel,
                        .block128_e8m0 => impl.BlockGlu(activation, 128, .e8m0).kernel,
                        .block128_f32 => impl.BlockGlu(activation, 128, .f32).kernel,
                        .rowwise => impl.RowGlu(activation).kernel,
                        else => impl.RowGluQuant(activation, threadsOf(format), if (format == .rowwise_one_pass) row_chunks else 1).kernel,
                    };
                };
            }
        };
    }
    pub fn kernelName(comptime format: Format, comptime activation: Activation) []const u8 {
        const gate_act = activation.gateActivationName();
        return switch (format) {
            .mxfp8 => "glu_" ++ gate_act ++ "_quantize_mxfp8",
            .block128_e8m0 => "glu_" ++ gate_act ++ "_quantize_fp8_block128_e8m0",
            .block128_f32 => "glu_" ++ gate_act ++ "_quantize_fp8_block128_f32",
            .rowwise => "glu_" ++ gate_act ++ "_bf16",
            .rowwise_one_pass_narrow => "glu_" ++ gate_act ++ "_quantize_fp8_rowwise_narrow",
            .rowwise_one_pass_mid => "glu_" ++ gate_act ++ "_quantize_fp8_rowwise_mid",
            .rowwise_one_pass => "glu_" ++ gate_act ++ "_quantize_fp8_rowwise",
        };
    }

    /// Wide (`row_chunks = 6`) GEGLU spills registers, so wide GEGLU takes the two-kernel path;
    /// narrow and mid (`row_chunks = 1`) fit cleanly in registers for both activations.
    pub fn hasKernel(comptime format: Format, comptime activation: Activation) bool {
        return format != .rowwise_one_pass or activation == .swiglu;
    }

    pub const modules: []const ops.DeviceModule = &.{.{
        .name = "glu_quantize_sm89",

        .package = .{ .name = "activations", .path = "src/kernels/activations/root.zig", .imports = &.{ ops.hw, ops.hw_fp8 } },
        .arch = 89,
        .kernels = kernels(),
    }};

    fn kernels() []const ops.KernelSpec {
        var list: []const ops.KernelSpec = &.{};
        for (std.enums.values(Format)) |format| {
            for (std.enums.values(Activation)) |activation| {
                if (!hasKernel(format, activation)) continue;
                list = list ++ .{ops.KernelSpec{
                    .Key = Key(format, activation),
                    .block = .required,
                    .KernelAbi = switch (format) {
                        .mxfp8, .block128_e8m0 => GluBlock(u8),
                        .block128_f32 => GluBlock(f32),
                        .rowwise => GluRow,
                        .rowwise_one_pass_narrow, .rowwise_one_pass_mid, .rowwise_one_pass => GluRowQuant,
                    },
                    .launch = .{ .threads = threadsOf(format) },
                }};
            }
        }
        return list;
    }
};
pub const glu_bwd = struct {
    pub const Activation = glu_quantize.Activation;

    pub const threads = 128;
    pub const operands_threads = 256;

    /// `operands` writes the three MXFP8 backward GEMM operands, and `bf16` writes the BF16
    /// gradient with an optional BF16 `h` and rowwise FP8 quantization of the gradient.
    pub const Outputs = enum { operands, bf16 };

    pub fn Key(comptime outputs: Outputs, comptime activation: Activation) type {
        return struct {
            pub const symbol = kernelName(outputs, activation);

            pub fn Body(comptime pkg: type) type {
                return struct {
                    pub const run = if (outputs == .operands) pkg.glu_bwd.GluBackward(activation).operands else pkg.glu_bwd.GluBackward(activation).bf16Outputs;
                };
            }
        };
    }
    pub fn kernelName(comptime outputs: Outputs, comptime activation: Activation) []const u8 {
        const gate_act = activation.gateActivationName();
        return switch (outputs) {
            .operands => "glu_" ++ gate_act ++ "_quantize_mxfp8_bwd",
            .bf16 => "glu_" ++ gate_act ++ "_bwd",
        };
    }

    pub const modules: []const ops.DeviceModule = &.{.{
        .name = "glu_bwd_sm89",

        .package = .{ .name = "activations", .path = "src/kernels/activations/root.zig", .imports = &.{ ops.hw, ops.hw_fp8 } },
        .arch = 89,
        .kernels = kernels(),
    }};

    fn kernels() []const ops.KernelSpec {
        var list: []const ops.KernelSpec = &.{};
        for (std.enums.values(Outputs)) |outputs| {
            for (std.enums.values(Activation)) |activation| {
                list = list ++ .{ops.KernelSpec{
                    .Key = Key(outputs, activation),
                    .block = .required,
                    .min_blocks = if (outputs == .operands) 4 else null,
                    .KernelAbi = if (outputs == .operands) GluOperands else GluBackward,
                    .launch = .{ .threads = if (outputs == .operands) operands_threads else threads },
                }};
            }
        }
        return list;
    }
};
pub const modules: []const ops.DeviceModule = glu_quantize.modules ++ glu_bwd.modules;
