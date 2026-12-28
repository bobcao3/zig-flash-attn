const build_options = @import("build_options");
const configs = @import("configs");
const norm = @import("norm");

const abi = configs.ops.abi;
const configurations = configs.ops.rms_norm_varlen;

comptime {
    var exporter = abi.Exporter(configurations.modules[build_options.variant]).init();
    const options = configurations.instances[build_options.variant];
    for (configs.ops.rms_norm.sizesOf(options)) |size| {
        const name = configurations.kernelName(options, size);
        exporter.exportKernel(abi.RmsNormVarlen, &norm.rms_norm.Mapped(options, size, .varlen).varlenKernel, name);
    }
    exporter.finish();
}
