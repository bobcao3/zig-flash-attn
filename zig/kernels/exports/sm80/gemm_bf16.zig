const std = @import("std");
const configs = @import("configs");
const gemm_mma_sync = @import("gemm_mma_sync");

const abi = configs.ops.abi;
const configurations = configs.ops.gemm_bf16_sm80;
const gemm = gemm_mma_sync.gemm_bf16_sm80;

comptime {
    for (std.enums.values(configurations.Kind)) |kind| {
        const Args = switch (kind) {
            .store_bf16 => abi.Sm80Bf16,
            .store_f32 => abi.Sm80F32,
            .gated => abi.Sm80Gated,
        };
        for (configurations.tilingsOf(kind)) |tiling| {
            const name = configurations.kernelName(kind, tiling);
            abi.exportKernel(Args, &gemm.Entry(kind, gemm.Tiled(kind, tiling)).kernel, name);
        }
        for (configurations.few_rows) |shape| {
            const name = configurations.fewRowsName(kind, shape);
            abi.exportKernel(Args, &gemm.Entry(kind, gemm.FewRowsGemm(kind, shape)).kernel, name);
        }
    }
}
