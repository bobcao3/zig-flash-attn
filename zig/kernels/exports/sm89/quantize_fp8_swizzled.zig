const std = @import("std");
const configs = @import("configs");
const quantize = @import("quantize");

const abi = configs.ops.abi;
const configurations = configs.ops.quantize_fp8_swizzled;
const quantize_fp8_swizzled = quantize.quantize_fp8_swizzled;

comptime {
    for (std.enums.values(configurations.Element)) |element| {
        abi.exportKernel(abi.QuantizeBlock, &quantize_fp8_swizzled.BlockQuantizer(element, 32, .e8m0).kernel, configurations.kernelName(.mxfp8, element, .e8m0));
        for (std.enums.values(configurations.ScaleFormat)) |format| {
            abi.exportKernel(abi.QuantizeBlock, &quantize_fp8_swizzled.BlockQuantizer(element, configurations.tile, format).kernel, configurations.kernelName(.block128, element, format));
            abi.exportKernel(abi.QuantizeTile, &quantize_fp8_swizzled.TileQuantizer(element, format).kernel, configurations.kernelName(.tile128, element, format));
        }
        abi.exportKernel(abi.QuantizeRow, &quantize_fp8_swizzled.RowQuantizer(element).kernel, configurations.kernelName(.rowwise, element, .f32));
        abi.exportKernel(abi.QuantizeHeld, &quantize_fp8_swizzled.HeldRowQuantizer(element, configurations.threads, configurations.row_chunks).kernel, configurations.kernelName(.rowwise_held, element, .f32));
        abi.exportKernel(abi.QuantizeHeld, &quantize_fp8_swizzled.HeldRowQuantizer(element, configurations.narrow_row_threads, 1).kernel, configurations.kernelName(.rowwise_held_narrow, element, .f32));
        abi.exportKernel(abi.QuantizeHeld, &quantize_fp8_swizzled.HeldRowQuantizer(element, configurations.threads, 1).kernel, configurations.kernelName(.rowwise_held_mid, element, .f32));
        abi.exportKernel(abi.QuantizeColumn, &quantize_fp8_swizzled.ColumnQuantizer(element, false).kernel, configurations.kernelName(.mxfp8_col, element, .e8m0));
        abi.exportKernel(abi.QuantizeColumn, &quantize_fp8_swizzled.ColumnQuantizer(element, true).kernel, configurations.kernelName(.mxfp8_dual, element, .e8m0));
    }
}
