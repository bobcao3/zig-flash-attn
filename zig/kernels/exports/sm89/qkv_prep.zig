const configs = @import("configs");
const quant = @import("quant");

const configurations = configs.ops.qkv_prep;
const qkv_prep = quant.qkv_prep;

comptime {
    for (configurations.head_dims) |head_dim| {
        @export(&qkv_prep.QkvPrep(head_dim).kernel, .{
            .name = configurations.kernelName(head_dim),
        });
    }
}
