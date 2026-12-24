const std = @import("std");
const configs = @import("configs");
const elementwise = @import("elementwise");

const configurations = configs.ops.randn;

comptime {
    for (std.enums.values(configurations.Dtype)) |dtype| {
        @export(&elementwise.randn.Randn(dtype).kernel, .{ .name = configurations.kernelName(dtype) });
    }
}
