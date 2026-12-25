const configs = @import("configs");
const gemm_mma_sync = @import("gemm_mma_sync");

const configurations = configs.ops.fp8_gemm;
const fp8_gemm = gemm_mma_sync.fp8_gemm_sm89;

comptime {
    @setEvalBranchQuota(100_000);
    for (configurations.variants) |variant| {
        for (configurations.tilingsOf(variant)) |tiling| {
            const Store = fp8_gemm.Gemm(variant, .store, tiling);
            @export(&Store.storeKernel, .{
                .name = configurations.gemmName(variant, .store, tiling),
            });
            if (variant.scaling == .mxfp8) {
                @export(&Store.lowRankKernel, .{
                    .name = configurations.lowRankName(variant, tiling),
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
            if (configurations.hasQkRmsNormRope(variant, tiling)) {
                @export(&fp8_gemm.Gemm(variant, .qk_rms_norm_rope, tiling).qkRmsNormRopeKernel, .{
                    .name = configurations.gemmName(variant, .qk_rms_norm_rope, tiling),
                });
            }
        }
    }
    for ([_]configurations.Scaling{ .block128, .rowwise }) |scaling| {
        @export(&fp8_gemm.decode.DecodeContiguous(scaling).storeKernel, .{
            .name = configurations.decodeContigName(scaling),
        });
        for (configurations.decode_max_ms) |max_m| {
            @export(&fp8_gemm.decode.Decode(scaling, max_m, configurations.decode_k_warps).storeKernel, .{
                .name = configurations.decodeName(scaling, max_m),
            });
        }
    }
    @export(&fp8_gemm.FewRowsMxfp8.storeKernel, .{
        .name = configurations.mxfp8_few_rows_name,
    });
}
