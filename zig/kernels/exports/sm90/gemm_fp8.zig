const configs = @import("configs");
const gemm_wgmma = @import("gemm_wgmma");

const abi = configs.ops.abi;
const configurations = configs.ops.gemm_fp8_sm90;
const gemm_fp8 = gemm_wgmma.gemm_fp8_sm90;

comptime {
    var exporter = abi.Exporter(configurations.modules[0]).init();
    for (configurations.variants) |variant| {
        const entry = if (variant.glu())
            &gemm_fp8.Kernel(variant).kernelGlu
        else if (variant.split_tail)
            &gemm_fp8.Kernel(variant).kernelSplit
        else
            &gemm_fp8.Kernel(variant).kernel;
        const Args = if (variant.glu()) abi.Sm90Glu else if (variant.split_tail) abi.Sm90Split else abi.Sm90Store;
        exporter.exportKernel(Args, entry, configurations.kernelName(variant));
    }
    exporter.finish();
}
