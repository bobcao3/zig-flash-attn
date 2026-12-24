const std = @import("std");
const configs = @import("configs");
const quant = @import("quant");

const configurations = configs.ops.glu_quant;
const glu_quant = quant.glu_quant;

comptime {
    for (std.enums.values(configurations.Activation)) |activation| {
        @export(&glu_quant.BlockGlu(activation, 32, .e8m0, false).kernel, .{
            .name = configurations.kernelName(.mxfp8, activation),
        });
        @export(&glu_quant.BlockGlu(activation, 128, .e8m0, true).kernel, .{
            .name = configurations.kernelName(.b128_e8m0, activation),
        });
        @export(&glu_quant.BlockGlu(activation, 128, .f32, true).kernel, .{
            .name = configurations.kernelName(.b128_f32, activation),
        });
        @export(&glu_quant.RowGlu(activation).kernel, .{
            .name = configurations.kernelName(.rowwise, activation),
        });
        if (configurations.hasKernel(.rowwise_one_pass, activation)) {
            @export(&glu_quant.RowGluQuant(activation).kernel, .{
                .name = configurations.kernelName(.rowwise_one_pass, activation),
            });
        }
    }
}
