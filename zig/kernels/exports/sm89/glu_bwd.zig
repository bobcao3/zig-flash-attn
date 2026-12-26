const std = @import("std");
const configs = @import("configs");
const activations = @import("activations");

const configurations = configs.ops.glu_bwd;
const glu_bwd = activations.glu_bwd;

comptime {
    for (std.enums.values(configurations.Activation)) |activation| {
        @export(&glu_bwd.GluBackward(activation).operands, .{
            .name = configurations.kernelName(.operands, activation),
        });
        @export(&glu_bwd.GluBackward(activation).bf16Outputs, .{
            .name = configurations.kernelName(.bf16, activation),
        });
    }
}
