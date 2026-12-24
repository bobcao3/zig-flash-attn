const std = @import("std");
const configs = @import("configs");
const quant = @import("quant");

const configurations = configs.ops.fp8_gemm;
const fp8_quantize = quant.fp8_quantize;

comptime {
    for (std.enums.values(configurations.Element)) |element| {
        for (std.enums.values(configurations.ScaleFormat)) |format| {
            @export(&fp8_quantize.QuantizeRows(element, format).kernel, .{
                .name = configurations.quantizerName(.rows, element, format),
            });
            @export(&fp8_quantize.QuantizeTiles(element, format).kernel, .{
                .name = configurations.quantizerName(.tiles, element, format),
            });
        }
        @export(&fp8_quantize.QuantizeTensorwise(element).kernel, .{
            .name = configurations.quantizerName(.tensorwise, element, .f32),
        });
        @export(&fp8_quantize.Amax(element).kernel, .{
            .name = configurations.quantizerName(.amax, element, .f32),
        });
    }
}
