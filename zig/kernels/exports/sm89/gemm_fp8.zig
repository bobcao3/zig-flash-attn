const configs = @import("configs");
const gemm_mma_sync = @import("gemm_mma_sync");

const abi = configs.ops.abi;
const configurations = configs.ops.gemm_fp8_sm89;
const gemm_fp8 = gemm_mma_sync.gemm_fp8_sm89;

comptime {
    @setEvalBranchQuota(100_000);
    for (configurations.variants) |variant| {
        for (configurations.tilingsOf(variant)) |tiling| {
            const Store = gemm_fp8.Gemm(variant, .store, tiling);
            abi.exportKernel(abi.Sm89Store, &Store.storeKernel, configurations.gemmName(variant, .store, tiling));
            if (variant.scaling == .mxfp8) {
                abi.exportKernel(abi.Sm89LowRank, &Store.lowRankKernel, configurations.lowRankName(variant, tiling));
            }
            if (variant.scaling != .mxfp8) {
                const Gated = gemm_fp8.Gemm(variant, .gated, tiling);
                abi.exportKernel(abi.Sm89Gated, &Gated.gatedKernel, configurations.gemmName(variant, .gated, tiling));
            }
            if (configurations.hasGlu(variant, tiling)) {
                abi.exportKernel(abi.Sm89Glu, &gemm_fp8.Gemm(variant, .glu, tiling).gluKernel, configurations.gemmName(variant, .glu, tiling));
            }
            if (configurations.hasQkRmsNormRope(variant, tiling)) {
                abi.exportKernel(abi.Sm89Qkv, &gemm_fp8.Gemm(variant, .qk_rms_norm_rope, tiling).qkRmsNormRopeKernel, configurations.gemmName(variant, .qk_rms_norm_rope, tiling));
            }
        }
    }
    for ([_]configurations.Scaling{ .block128, .rowwise }) |scaling| {
        abi.exportKernel(abi.Sm89Store, &gemm_fp8.decode.DecodeContiguous(scaling).storeKernel, configurations.decodeContigName(scaling));
        for (configurations.decode_max_ms) |max_m| {
            abi.exportKernel(abi.Sm89Store, &gemm_fp8.decode.Decode(scaling, max_m, configurations.decode_k_warps).storeKernel, configurations.decodeName(scaling, max_m));
        }
    }
    abi.exportKernel(abi.Sm89Store, &gemm_fp8.FewRowsMxfp8.storeKernel, configurations.mxfp8_few_rows_name);
}
