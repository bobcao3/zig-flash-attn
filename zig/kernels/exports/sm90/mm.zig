const configs = @import("configs");
const gemm_wgmma = @import("gemm_wgmma");

const configurations = configs.ops.mm_sm90;
const mm = gemm_wgmma.mm_sm90;

comptime {
    for (configurations.variants) |variant| {
        const entry = if (variant.glu())
            &mm.Kernel(variant).kernelGlu
        else if (variant.split_tail)
            &mm.Kernel(variant).kernelSplit
        else
            &mm.Kernel(variant).kernel;
        @export(entry, .{ .name = configurations.kernelName(variant) });
    }
}
