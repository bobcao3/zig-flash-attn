const std = @import("std");
const configs = @import("configs");
const activations = @import("activations");

const configurations = configs.ops.glu_quantize;
const glu_quantize = activations.glu_quantize;

comptime {
    for (std.enums.values(configurations.Activation)) |activation| {
        @export(&glu_quantize.BlockGlu(activation, 32, .e8m0, false).kernel, .{
            .name = configurations.kernelName(.mxfp8, activation),
        });
        @export(&glu_quantize.BlockGlu(activation, 128, .e8m0, true).kernel, .{
            .name = configurations.kernelName(.block128_e8m0, activation),
        });
        @export(&glu_quantize.BlockGlu(activation, 128, .f32, true).kernel, .{
            .name = configurations.kernelName(.block128_f32, activation),
        });
        @export(&glu_quantize.RowGlu(activation).kernel, .{
            .name = configurations.kernelName(.rowwise, activation),
        });
        if (configurations.hasKernel(.rowwise_one_pass, activation)) {
            @export(&glu_quantize.RowGluQuant(activation).kernel, .{
                .name = configurations.kernelName(.rowwise_one_pass, activation),
            });
        }
    }
}
