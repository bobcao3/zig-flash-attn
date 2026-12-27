const build_options = @import("build_options");
const configs = @import("configs");
const norm = @import("norm");

const abi = configs.ops.abi;
const configurations = configs.ops.rms_norm;

comptime {
    const options = configurations.instances[build_options.variant];
    for (configurations.sizesOf(options)) |size| {
        const name = configurations.kernelName(options, size);
        abi.exportKernel(abi.RmsNorm, &norm.rms_norm.RmsNorm(options, size).kernel, name);
    }
}
