const std = @import("std");
const configs = @import("configs");
const elementwise = @import("elementwise");

const configurations = configs.ops.axpby;

comptime {
    for (std.enums.values(configurations.Element)) |element| {
        @export(&elementwise.axpby.Axpby(element).kernel, .{ .name = configurations.kernelName(element) });
    }
}
