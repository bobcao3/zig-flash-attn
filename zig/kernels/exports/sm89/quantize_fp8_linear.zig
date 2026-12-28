const std = @import("std");
const configs = @import("configs");
const quantize = @import("quantize");

const abi = configs.ops.abi;
const configurations = configs.ops.quantize_fp8_linear;
const quantize_fp8_linear = quantize.quantize_fp8_linear;

comptime {
    var exporter = abi.Exporter(configurations.modules[0]).init();
    for (std.enums.values(configurations.Element)) |element| {
        for (std.enums.values(configurations.ScaleFormat)) |format| {
            exporter.exportKernel(abi.QuantizeLinear, &quantize_fp8_linear.QuantizeRows(element, format).kernel, configurations.kernelName(.block128, element, format));
            exporter.exportKernel(abi.QuantizeLinear, &quantize_fp8_linear.QuantizeTiles(element, format).kernel, configurations.kernelName(.tile128, element, format));
        }
        exporter.exportKernel(abi.QuantizeTensor, &quantize_fp8_linear.QuantizeTensorwise(element).kernel, configurations.kernelName(.tensorwise, element, .f32));
        exporter.exportKernel(abi.Amax, &quantize_fp8_linear.Amax(element).kernel, configurations.kernelName(.amax, element, .f32));
    }
    exporter.finish();
}
