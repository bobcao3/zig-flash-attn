const build_options = @import("build_options");
const configs = @import("configs");
const norm = @import("norm");

const abi = configs.ops.abi;
const configurations = configs.ops.rms_norm;

comptime {
    var exporter = abi.Exporter(configurations.modules[build_options.variant]).init();
    const options = configurations.instances[build_options.variant];
    for (configurations.sizesOf(options)) |size| {
        const name = configurations.kernelName(options, size);
        exporter.exportKernel(abi.RmsNorm, &norm.rms_norm.RmsNorm(options, size).kernel, name);
    }
    exporter.finish();
}
