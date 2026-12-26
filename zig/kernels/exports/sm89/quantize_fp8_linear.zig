const std = @import("std");
const configs = @import("configs");
const quantize = @import("quantize");

const configurations = configs.ops.quantize_fp8_linear;
const quantize_fp8_linear = quantize.quantize_fp8_linear;

comptime {
    for (std.enums.values(configurations.Element)) |element| {
        for (std.enums.values(configurations.ScaleFormat)) |format| {
            @export(&quantize_fp8_linear.QuantizeRows(element, format).kernel, .{
                .name = configurations.kernelName(.block128, element, format),
            });
            @export(&quantize_fp8_linear.QuantizeTiles(element, format).kernel, .{
                .name = configurations.kernelName(.tile128, element, format),
            });
        }
        @export(&quantize_fp8_linear.QuantizeTensorwise(element).kernel, .{
            .name = configurations.kernelName(.tensorwise, element, .f32),
        });
        @export(&quantize_fp8_linear.Amax(element).kernel, .{
            .name = configurations.kernelName(.amax, element, .f32),
        });
    }
}
