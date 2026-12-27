const std = @import("std");
const configs = @import("configs");
const activations = @import("activations");

const abi = configs.ops.abi;
const configurations = configs.ops.glu_bwd;
const glu_bwd = activations.glu_bwd;

comptime {
    for (std.enums.values(configurations.Activation)) |activation| {
        abi.exportKernel(abi.GluOperands, &glu_bwd.GluBackward(activation).operands, configurations.kernelName(.operands, activation));
        abi.exportKernel(abi.GluBackward, &glu_bwd.GluBackward(activation).bf16Outputs, configurations.kernelName(.bf16, activation));
    }
}
