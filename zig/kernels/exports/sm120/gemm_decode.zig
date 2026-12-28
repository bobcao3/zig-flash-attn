const std = @import("std");
const configs = @import("configs");
const gemm_sm120 = @import("gemm_sm120");

const abi = configs.ops.abi;
const configurations = configs.ops.gemm_decode_sm120;
const decode = gemm_sm120.gemm_decode_sm120;

comptime {
    var exporter = abi.Exporter(configurations.modules[0]).init();
    for (std.enums.values(configurations.Recipe)) |recipe| {
        for (configurations.token_tiles) |tokens| {
            exporter.exportKernel(abi.Sm120Decode, &decode.Decode(tokens).Kernel(recipe).kernel, configurations.kernelName(recipe, tokens));
        }
    }
    exporter.finish();
}
