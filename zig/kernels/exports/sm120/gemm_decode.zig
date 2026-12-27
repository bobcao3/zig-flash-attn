const std = @import("std");
const configs = @import("configs");
const gemm_sm120 = @import("gemm_sm120");

const abi = configs.ops.abi;
const configurations = configs.ops.gemm_decode_sm120;
const decode = gemm_sm120.gemm_decode_sm120;

comptime {
    for (std.enums.values(configurations.Recipe)) |recipe| {
        for (configurations.token_tiles) |tokens| {
            abi.exportKernel(abi.Sm120Decode, &decode.Decode(tokens).Kernel(recipe).kernel, configurations.kernelName(recipe, tokens));
        }
    }
}
