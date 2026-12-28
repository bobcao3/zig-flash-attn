const std = @import("std");
const configs = @import("configs");
const elementwise = @import("elementwise");

const abi = configs.ops.abi;
const configurations = configs.ops.axpby;

comptime {
    var exporter = abi.Exporter(configurations.modules[0]).init();
    for (std.enums.values(configurations.Element)) |element| {
        exporter.exportKernel(abi.Axpby, &elementwise.axpby.Axpby(element).kernel, configurations.kernelName(element));
    }
    exporter.finish();
}
