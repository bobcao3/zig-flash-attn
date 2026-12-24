const std = @import("std");
const configs = @import("configs");
const gemm_sm120 = @import("gemm_sm120");

const configurations = configs.ops.decode_sm120;
const decode = gemm_sm120.decode_sm120;

comptime {
    for (std.enums.values(configurations.Recipe)) |recipe| {
        for (configurations.token_tiles) |tokens| {
            @export(&decode.Decode(tokens).Kernel(recipe).kernel, .{
                .name = configurations.kernelName(recipe, tokens),
            });
        }
    }
}
