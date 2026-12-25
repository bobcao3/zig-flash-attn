const configs = @import("configs");
const quant = @import("quant");

const configurations = configs.ops.qk_rms_norm_rope;
const qk_rms_norm_rope = quant.qk_rms_norm_rope;

comptime {
    for (configurations.head_dims) |head_dim| {
        @export(&qk_rms_norm_rope.QkRmsNormRope(head_dim).kernel, .{
            .name = configurations.kernelName(head_dim),
        });
    }
}
