const configs = @import("configs");
const gemm_mma_sync = @import("gemm_mma_sync");

const configurations = configs.ops.fp8_gemm;
const fp8_gemm = gemm_mma_sync.fp8_gemm_sm89;

comptime {
    for (configurations.variants) |variant| {
        for (configurations.tilingsOf(variant)) |tiling| {
            const Store = fp8_gemm.Gemm(variant, .store, tiling);
            @export(&Store.storeKernel, .{
                .name = configurations.gemmName(variant, .store, tiling),
            });
            if (variant.scaling == .mxfp8) {
                @export(&Store.lowRankKernel, .{
                    .name = configurations.lowRankName(tiling),
                });
            }
            if (variant.scaling != .mxfp8) {
                const Gated = fp8_gemm.Gemm(variant, .gated, tiling);
                @export(&Gated.gatedKernel, .{
                    .name = configurations.gemmName(variant, .gated, tiling),
                });
            }
            if (configurations.hasGlu(variant, tiling)) {
                @export(&fp8_gemm.Gemm(variant, .glu, tiling).gluKernel, .{
                    .name = configurations.gemmName(variant, .glu, tiling),
                });
            }
            if (configurations.hasQkvPrep(variant, tiling)) {
                @export(&fp8_gemm.Gemm(variant, .qkv_prep, tiling).qkvPrepKernel, .{
                    .name = configurations.gemmName(variant, .qkv_prep, tiling),
                });
            }
        }
    }
}
