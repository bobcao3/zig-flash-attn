const std = @import("std");
const configs = @import("configs");
const decode_reduce = @import("decode_reduce");

const configurations = configs.ops.decode_reduce;

comptime {
    for (std.enums.values(configurations.Recipe)) |recipe| {
        for (std.enums.values(configurations.Epilogue)) |epilogue| {
            @export(&decode_reduce.Reduce(recipe, epilogue).kernel, .{
                .name = configurations.kernelName(recipe, epilogue),
            });
        }
    }
}
