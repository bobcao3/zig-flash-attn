const configs = @import("configs");
const gemm_wgmma = @import("gemm_wgmma");

const abi = configs.ops.abi;
const configurations = configs.ops.gemm_decode_sm90;
const decode = gemm_wgmma.gemm_decode_sm90;

comptime {
    for (configurations.variants) |variant| {
        abi.exportKernel(abi.Sm90Decode, &decode.Kernel(variant).kernel, configurations.kernelName(variant));
    }
}
