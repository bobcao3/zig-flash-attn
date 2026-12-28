const std = @import("std");
const configs = @import("configs");
const elementwise = @import("elementwise");

const abi = configs.ops.abi;
const configurations = configs.ops.randn;

comptime {
    var exporter = abi.Exporter(configurations.modules[0]).init();
    for (std.enums.values(configurations.Dtype)) |dtype| {
        exporter.exportKernel(abi.Randn, &elementwise.randn.Randn(dtype).kernel, configurations.kernelName(dtype));
    }
    exporter.finish();
}
