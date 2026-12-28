const configs = @import("configs");
const gemm_tcgen05 = @import("gemm_tcgen05");

const abi = configs.ops.abi;
const configurations = configs.ops.gemm_fp8_sm100;
const gemm_fp8 = gemm_tcgen05.gemm_fp8_sm100;
const Recipe = configurations.Recipe;

comptime {
    var exporter = abi.Exporter(configurations.modules[0]).init();
    for (configurations.glu_operations) |operation| {
        const name = configurations.name(.mxfp8, operation);
        exporter.exportKernel(abi.Sm100Glu, &gemm_fp8.GluEntry(operation).run, name);
    }
    for ([_]Recipe{ .mxfp8, .fp8_block128, .fp8_rowwise }) |recipe| {
        const name = configurations.name(recipe, .gemm);
        exporter.exportKernel(abi.Sm100Store, &gemm_fp8.Entry(recipe, .gemm).run, name);
    }
    const tn_name = configurations.name(.mxfp8, .gemm_tn);
    exporter.exportKernel(abi.Sm100Store, &gemm_fp8.Entry(.mxfp8, .gemm_tn).run, tn_name);
    const low_rank_name = configurations.name(.mxfp8, .gemm_low_rank);
    exporter.exportKernel(abi.Sm100LowRank, &gemm_fp8.LowRankEntry.run, low_rank_name);
    const qk_name = configurations.name(.mxfp8, .gemm_qk_rms_norm_rope);
    exporter.exportKernel(abi.Sm100Qkv, &gemm_fp8.QkRmsNormRopeEntry.run, qk_name);
    exporter.finish();
}
