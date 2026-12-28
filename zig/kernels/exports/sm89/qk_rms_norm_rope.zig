const configs = @import("configs");
const norm = @import("norm");

const abi = configs.ops.abi;
const configurations = configs.ops.qk_rms_norm_rope;
const qk_rms_norm_rope = norm.qk_rms_norm_rope;

comptime {
    var exporter = abi.Exporter(configurations.modules[0]).init();
    for (configurations.head_dims) |head_dim| {
        exporter.exportKernel(abi.QkRope, &qk_rms_norm_rope.QkRmsNormRope(head_dim).kernel, configurations.kernelName(head_dim));
    }
    exporter.finish();
}
