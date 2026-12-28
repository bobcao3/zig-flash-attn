const std = @import("std");
const build_options = @import("build_options");
const configs = @import("configs");
const quantize = @import("quantize");

const abi = configs.ops.abi;
const configurations = configs.ops.quantize_fp8_swizzled;
const quantize_fp8_swizzled = quantize.quantize_fp8_swizzled;

comptime {
    var exporter = abi.Exporter(configurations.modules[build_options.variant]).init();
    const kind = configurations.module_kinds[build_options.variant];
    switch (kind) {
        .mxfp8 => {
            for (std.enums.values(configurations.Element)) |element| {
                exporter.exportKernel(abi.QuantizeBlock, &quantize_fp8_swizzled.BlockQuantizer(element, 32, .e8m0).kernel, configurations.kernelName(.mxfp8, element, .e8m0));
                exporter.exportKernel(abi.QuantizeColumn, &quantize_fp8_swizzled.ColumnQuantizer(element, false).kernel, configurations.kernelName(.mxfp8_col, element, .e8m0));
                exporter.exportKernel(abi.QuantizeColumn, &quantize_fp8_swizzled.ColumnQuantizer(element, true).kernel, configurations.kernelName(.mxfp8_dual, element, .e8m0));
            }
        },
        .fp8_swizzled => {
            for (std.enums.values(configurations.Element)) |element| {
                for (std.enums.values(configurations.ScaleFormat)) |format| {
                    exporter.exportKernel(abi.QuantizeBlock, &quantize_fp8_swizzled.BlockQuantizer(element, configurations.tile, format).kernel, configurations.kernelName(.block128, element, format));
                    exporter.exportKernel(abi.QuantizeTile, &quantize_fp8_swizzled.TileQuantizer(element, format).kernel, configurations.kernelName(.tile128, element, format));
                }
                exporter.exportKernel(abi.QuantizeRow, &quantize_fp8_swizzled.RowQuantizer(element).kernel, configurations.kernelName(.rowwise, element, .f32));
                exporter.exportKernel(abi.QuantizeHeld, &quantize_fp8_swizzled.HeldRowQuantizer(element, configurations.threads, configurations.row_chunks).kernel, configurations.kernelName(.rowwise_held, element, .f32));
                exporter.exportKernel(abi.QuantizeHeld, &quantize_fp8_swizzled.HeldRowQuantizer(element, configurations.narrow_row_threads, 1).kernel, configurations.kernelName(.rowwise_held_narrow, element, .f32));
                exporter.exportKernel(abi.QuantizeHeld, &quantize_fp8_swizzled.HeldRowQuantizer(element, configurations.threads, 1).kernel, configurations.kernelName(.rowwise_held_mid, element, .f32));
            }
        },
    }
    exporter.finish();
}
