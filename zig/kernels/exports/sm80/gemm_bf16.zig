const std = @import("std");
const configs = @import("configs");
const gemm_mma_sync = @import("gemm_mma_sync");

const configurations = configs.ops.gemm_bf16_sm80;
const gemm = gemm_mma_sync.gemm_bf16_sm80;

comptime {
    for (std.enums.values(configurations.Kind)) |kind| {
        for (configurations.tilingsOf(kind)) |tiling| {
            const name = configurations.kernelName(kind, tiling);
            @export(&gemm.Entry(kind, gemm.Tiled(kind, tiling)).kernel, .{ .name = name });
        }
        for (configurations.few_rows) |shape| {
            const name = configurations.fewRowsName(kind, shape);
            @export(&gemm.Entry(kind, gemm.FewRowsGemm(kind, shape)).kernel, .{ .name = name });
        }
    }
}
