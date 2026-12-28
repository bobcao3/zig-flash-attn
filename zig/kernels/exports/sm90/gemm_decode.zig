const build_options = @import("build_options");
const configs = @import("configs");
const gemm_wgmma = @import("gemm_wgmma");

const abi = configs.ops.abi;
const configurations = configs.ops.gemm_decode_sm90;
const decode = gemm_wgmma.gemm_decode_sm90;

comptime {
    var exporter = abi.Exporter(configurations.modules[build_options.variant]).init();
    const spec = configurations.module_specs[build_options.variant];
    for (configurations.token_tiles) |tokens| {
        const variant: configurations.Variant = .{
            .recipe = spec.recipe,
            .epilogue = spec.epilogue,
            .tokens = tokens,
        };
        exporter.exportKernel(abi.Sm90Decode, &decode.Kernel(variant).kernel, configurations.kernelName(variant));
    }
    exporter.finish();
}
