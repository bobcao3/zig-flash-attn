const configs = @import("configs");
const gemm_tcgen05 = @import("gemm_tcgen05");

const abi = configs.ops.abi;
const configurations = configs.ops.gemm_decode_sm100;
const decode = gemm_tcgen05.gemm_decode_sm100;

comptime {
    for (configurations.recipes) |recipe| {
        for (configurations.token_tiles) |tokens| {
            abi.exportKernel(abi.Sm100Decode, &decode.Entry(recipe, tokens).run, configurations.name(recipe, tokens));
        }
    }
}
