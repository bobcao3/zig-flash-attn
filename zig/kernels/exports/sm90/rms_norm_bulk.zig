const build_options = @import("build_options");
const configs = @import("configs");
const norm_bulk = @import("norm_bulk");

const configurations = configs.ops.rms_norm;

comptime {
    const options = configurations.instances[build_options.variant];
    for (configurations.sizesOf(options)) |size| {
        const name = configurations.kernelName(options, size, .bulk);
        @export(&norm_bulk.Kernel(options, size).bulkKernel, .{ .name = name });
    }
}
