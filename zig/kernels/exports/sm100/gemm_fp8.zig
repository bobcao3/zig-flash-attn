const configs = @import("configs");
const gemm_tcgen05 = @import("gemm_tcgen05");

const configurations = configs.ops.gemm_fp8_sm100;
const gemm_fp8 = gemm_tcgen05.gemm_fp8_sm100;
const Recipe = configurations.Recipe;

comptime {
    for (configurations.glu_operations) |operation| {
        const name = configurations.name(.mxfp8, operation);
        @export(&gemm_fp8.GluEntry(operation).run, .{ .name = name });
    }
    for ([_]Recipe{ .mxfp8, .fp8_block128, .fp8_rowwise }) |recipe| {
        const name = configurations.name(recipe, .gemm);
        @export(&gemm_fp8.Entry(recipe, .gemm).run, .{ .name = name });
    }
    const tn_name = configurations.name(.mxfp8, .gemm_tn);
    @export(&gemm_fp8.Entry(.mxfp8, .gemm_tn).run, .{ .name = tn_name });
    const low_rank_name = configurations.name(.mxfp8, .gemm_low_rank);
    @export(&gemm_fp8.LowRankEntry.run, .{ .name = low_rank_name });
    const qk_name = configurations.name(.mxfp8, .gemm_qk_rms_norm_rope);
    @export(&gemm_fp8.QkRmsNormRopeEntry.run, .{ .name = qk_name });
}
