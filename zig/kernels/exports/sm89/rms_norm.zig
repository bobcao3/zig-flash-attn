const build_options = @import("build_options");
const configs = @import("configs");
const norm_registers = @import("norm_registers");

const configurations = configs.ops.rms_norm;

comptime {
    const options = configurations.instances[build_options.variant];
    for (configurations.sizesOf(options)) |size| {
        const name = configurations.kernelName(options, size, .registers);
        @export(&norm_registers.Kernel(options, size).kernel, .{ .name = name });
    }
}
