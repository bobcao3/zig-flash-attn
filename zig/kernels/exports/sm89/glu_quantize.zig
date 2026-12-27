const std = @import("std");
const configs = @import("configs");
const activations = @import("activations");

const abi = configs.ops.abi;
const configurations = configs.ops.glu_quantize;
const glu_quantize = activations.glu_quantize;

comptime {
    for (std.enums.values(configurations.Activation)) |activation| {
        abi.exportKernel(abi.GluBlock, &glu_quantize.BlockGlu(activation, 32, .e8m0).kernel, configurations.kernelName(.mxfp8, activation));
        abi.exportKernel(abi.GluBlock, &glu_quantize.BlockGlu(activation, 128, .e8m0).kernel, configurations.kernelName(.block128_e8m0, activation));
        abi.exportKernel(abi.GluBlock, &glu_quantize.BlockGlu(activation, 128, .f32).kernel, configurations.kernelName(.block128_f32, activation));
        abi.exportKernel(abi.GluRow, &glu_quantize.RowGlu(activation).kernel, configurations.kernelName(.rowwise, activation));
        abi.exportKernel(
            abi.GluRowQuant,
            &glu_quantize.RowGluQuant(activation, configurations.narrow_row_threads, 1).kernel,
            configurations.kernelName(.rowwise_one_pass_narrow, activation),
        );
        abi.exportKernel(
            abi.GluRowQuant,
            &glu_quantize.RowGluQuant(activation, configurations.threads, 1).kernel,
            configurations.kernelName(.rowwise_one_pass_mid, activation),
        );
        if (configurations.hasKernel(.rowwise_one_pass, activation)) {
            abi.exportKernel(
                abi.GluRowQuant,
                &glu_quantize.RowGluQuant(activation, configurations.threads, configurations.row_chunks).kernel,
                configurations.kernelName(.rowwise_one_pass, activation),
            );
        }
    }
}
