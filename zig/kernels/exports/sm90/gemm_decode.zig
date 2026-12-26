const configs = @import("configs");
const gemm_wgmma = @import("gemm_wgmma");

const configurations = configs.ops.gemm_decode_sm90;
const decode = gemm_wgmma.gemm_decode_sm90;

comptime {
    for (configurations.variants) |variant| {
        @export(&decode.Kernel(variant).kernel, .{ .name = configurations.kernelName(variant) });
    }
}
