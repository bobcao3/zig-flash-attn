const configs = @import("configs");
const gemm_wgmma = @import("gemm_wgmma");

const configurations = configs.ops.gemm_fp8_sm90;
const gemm_fp8 = gemm_wgmma.gemm_fp8_sm90;

comptime {
    for (configurations.variants) |variant| {
        const entry = if (variant.glu())
            &gemm_fp8.Kernel(variant).kernelGlu
        else if (variant.split_tail)
            &gemm_fp8.Kernel(variant).kernelSplit
        else
            &gemm_fp8.Kernel(variant).kernel;
        @export(entry, .{ .name = configurations.kernelName(variant) });
    }
}
