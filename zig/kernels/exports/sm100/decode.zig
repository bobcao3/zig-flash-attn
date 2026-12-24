const configs = @import("configs");
const gemm_tcgen05 = @import("gemm_tcgen05");

const configurations = configs.ops.decode_sm100;
const decode = gemm_tcgen05.decode_sm100;

comptime {
    for (configurations.recipes) |recipe| {
        for (configurations.token_tiles) |tokens| {
            @export(&decode.Entry(recipe, tokens).run, .{
                .name = configurations.name(recipe, tokens),
            });
        }
    }
}
