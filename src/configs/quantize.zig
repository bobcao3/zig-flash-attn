const std = @import("std");
pub const device_spec = @import("device_spec.zig");
pub const kernel_abi = @import("kernel_abi.zig");
pub const smem_layout = @import("smem_layout.zig");
pub const tile_order = @import("tile_order.zig");

const ops = device_spec;
pub fn QuantizeLinear(comptime Scale: type) type {
    return struct {
        input: [*]const @Vector(4, u32),
        input_stride: u32,
        codes: [*]@Vector(2, u32),
        scales: [*]Scale,
        scale_stride: u32,
        rows: u32,
        width: u32,
    };
}
pub const QuantizeLinearHost = kernel_abi.HostArgs(QuantizeLinear(u8));
pub const QuantizeTensor = struct {
    input: [*]const @Vector(4, u32),
    input_stride: u32,
    codes: [*]@Vector(2, u32),
    rows: u32,
    width: u32,
    scale: [*]f32,
    amax: [*]allowzero const u32,
};
pub const Amax = struct {
    input: [*]const @Vector(4, u32),
    input_stride: u32,
    rows: u32,
    width: u32,
    amax: [*]u32,
};
pub fn QuantizeBlock(comptime Scale: type) type {
    const scale_align: usize = if (Scale == f32) 16 else 4;
    return struct {
        input: [*]const @Vector(4, u32),
        codes: [*]@Vector(4, u32),
        scales: [*]align(scale_align) Scale,
        rows: u32,
        width: u32,
        code_rows: u32,
        code_width: u32,
        scale_width: u32,
    };
}
pub const QuantizeBlockHost = kernel_abi.HostArgs(QuantizeBlock(u8));
pub fn QuantizeTile(comptime Scale: type) type {
    return struct {
        input: [*]const @Vector(4, u32),
        codes: [*]@Vector(4, u32),
        scales: [*]Scale,
        width: u32,
        scale_width: u32,
    };
}
pub const QuantizeTileHost = kernel_abi.HostArgs(QuantizeTile(u8));
pub const QuantizeRow = struct {
    input: [*]const @Vector(4, u32),
    codes: [*]@Vector(4, u32),
    scales: [*]f32,
    rows: u32,
    width: u32,
};
pub const QuantizeHeld = struct {
    input: [*]const @Vector(4, u32),
    codes: [*]@Vector(4, u32),
    scales: [*]f32,
    width: u32,
};
pub fn QuantizeColumn(comptime Elem: type, comptime dual: bool) type {
    return struct {
        input: [*]const Elem,
        row_codes: if (dual) [*]align(4) u16 else [*]allowzero align(4) u16,
        row_scales: if (dual) [*]align(4) u8 else [*]allowzero align(4) u8,
        col_codes: [*]align(4) u16,
        col_scales: [*]u8,
        rows: u32,
        width: u32,
        code_width: u32,
    };
}
pub const QuantizeColumnHost = kernel_abi.HostArgs(QuantizeColumn(u32, false));
pub const quantize_fp8_linear = struct {
    pub const ScaleFormat = ops.ScaleFormat;
    pub const Element = ops.SwizzledFp8Element;
    pub const Quantizer = enum { block128, tile128, tensorwise, amax };

    pub const scale_group = 128;
    pub const threads = 256;

    pub fn Key(
        comptime quantizer: Quantizer,
        comptime element: Element,
        comptime format: ScaleFormat,
    ) type {
        return struct {
            pub const symbol = kernelName(quantizer, element, format);
            pub fn Body(comptime pkg: type) type {
                const impl = pkg.quantize_fp8_linear;
                return struct {
                    pub const run = switch (quantizer) {
                        .block128 => impl.QuantizeRows(element, format).kernel,
                        .tile128 => impl.QuantizeTiles(element, format).kernel,
                        .tensorwise => impl.QuantizeTensorwise(element).kernel,
                        .amax => impl.Amax(element).kernel,
                    };
                };
            }
        };
    }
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

    pub const modules: []const ops.DeviceModule = &.{.{
        .name = "quantize_fp8_linear_sm89",

        .package = .{ .name = "quantize", .path = "src/kernels/quantize/root.zig", .imports = &.{ ops.hw, ops.hw_fp8 } },
        .arch = 89,
        .kernels = quantizerKernels(),
    }};

    fn quantizerKernels() []const ops.KernelSpec {
        var kernels: []const ops.KernelSpec = &.{};
        for ([_]Quantizer{ .block128, .tile128, .tensorwise, .amax }) |quantizer| {
            const formats: []const ScaleFormat = switch (quantizer) {
                .block128, .tile128 => &.{ .f32, .e8m0 },
                .tensorwise, .amax => &.{.f32},
            };
            for ([_]Element{ .bf16, .f32 }) |element| {
                for (formats) |format| {
                    kernels = kernels ++ .{ops.KernelSpec{
                        .Key = Key(quantizer, element, format),
                        .block = .required,
                        .KernelAbi = switch (quantizer) {
                            .block128, .tile128 => QuantizeLinear(if (format == .f32) f32 else u8),
                            .tensorwise => QuantizeTensor,
                            .amax => Amax,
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
};
pub const quantize_fp8_swizzled = struct {
    pub const ScaleFormat = ops.ScaleFormat;

    pub const Element = ops.SwizzledFp8Element;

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
    pub const chunk_values = ops.swizzled_chunk_values;
    pub const tile = 128;
    pub const row_chunks = 4;

    pub fn threadsOf(comptime quantizer: Quantizer) u32 {
        return switch (quantizer) {
            .rowwise_held_narrow => narrow_row_threads,
            .mxfp8_col, .mxfp8_dual => column_threads,
            else => threads,
        };
    }

    pub fn Key(
        comptime quantizer: Quantizer,
        comptime element: Element,
        comptime format: ScaleFormat,
    ) type {
        return struct {
            pub const symbol = kernelName(quantizer, element, format);
            pub fn Body(comptime pkg: type) type {
                const impl = pkg.quantize_fp8_swizzled;
                return struct {
                    pub const run = switch (quantizer) {
                        .mxfp8, .block128 => impl.BlockQuantizer(element, if (quantizer == .mxfp8) 32 else tile, format).kernel,
                        .tile128 => impl.TileQuantizer(element, format).kernel,
                        .rowwise => impl.RowQuantizer(element).kernel,
                        .mxfp8_col, .mxfp8_dual => impl.ColumnQuantizer(element, quantizer == .mxfp8_dual).kernel,
                        else => impl.HeldRowQuantizer(element, threadsOf(quantizer), if (quantizer == .rowwise_held) row_chunks else 1).kernel,
                    };
                };
            }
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

    fn kindKernels(comptime kind: ModuleKind) []const ops.KernelSpec {
        var list: []const ops.KernelSpec = &.{};
        for (quantizersOf(kind)) |quantizer| {
            for (std.enums.values(Element)) |element| {
                for (formatsOf(quantizer)) |format| {
                    list = list ++ .{ops.KernelSpec{
                        .Key = Key(quantizer, element, format),
                        .block = .required,
                        .min_blocks = if (quantizer == .mxfp8_col or quantizer == .mxfp8_dual) 4 else null,
                        .max_registers = if (element != .bf16) null else switch (quantizer) {
                            .mxfp8, .block128 => if (ops.packed_float) 32 else null,
                            .mxfp8_col, .mxfp8_dual => if (ops.packed_float) 32 else if (ops.sm < 90) 40 else null,
                            else => null,
                        },
                        .KernelAbi = switch (quantizer) {
                            .mxfp8, .block128 => QuantizeBlock(if (format == .f32) f32 else u8),
                            .mxfp8_col => QuantizeColumn(if (element == .bf16) u32 else @Vector(2, u32), false),
                            .mxfp8_dual => QuantizeColumn(if (element == .bf16) u32 else @Vector(2, u32), true),
                            .tile128 => QuantizeTile(if (format == .f32) f32 else u8),
                            .rowwise => QuantizeRow,
                            .rowwise_held, .rowwise_held_narrow, .rowwise_held_mid => QuantizeHeld,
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

    pub const modules: []const ops.DeviceModule = modules: {
        var list: [module_kinds.len]ops.DeviceModule = undefined;
        for (module_kinds, 0..) |kind, index| {
            list[index] = .{
                .name = moduleName(kind),

                .package = .{ .name = "quantize", .path = "src/kernels/quantize/root.zig", .imports = &.{ ops.hw, ops.hw_fp8 } },

                .arch = 89,
                .kernels = kindKernels(kind),
            };
        }
        const final = list;
        break :modules &final;
    };
};
pub const modules: []const ops.DeviceModule = quantize_fp8_linear.modules ++ quantize_fp8_swizzled.modules;

comptime {
    const col_only = @typeInfo(@FieldType(kernel_abi.DeviceParams(QuantizeColumn(u32, false)), "row_codes")).pointer;
    const dual = @typeInfo(@FieldType(kernel_abi.DeviceParams(QuantizeColumn(u32, true)), "row_codes")).pointer;
    std.debug.assert(col_only.attrs.@"allowzero");
    std.debug.assert(!dual.attrs.@"allowzero");
    std.debug.assert(kernel_abi.HostArgs(QuantizeColumn(u32, false)) == kernel_abi.HostArgs(QuantizeColumn(u32, true)));
    std.debug.assert(kernel_abi.pointerAlign(QuantizeBlock(u8), "scales") == 4);
    std.debug.assert(kernel_abi.pointerAlign(QuantizeBlock(f32), "scales") == 16);
}
