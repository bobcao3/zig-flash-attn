const configs = @import("configs");
const gemm_tcgen05 = @import("gemm_tcgen05");

const configurations = configs.ops.mm_sm100;
const mm = gemm_tcgen05.mm_sm100;
const Recipe = configurations.Recipe;

comptime {
    for (configurations.glu_operations) |operation| {
        const name = configurations.name(.mxfp8, operation);
        @export(&mm.GluEntry(operation).run, .{ .name = name });
    }
    for ([_]Recipe{ .mxfp8, .fp8_b128, .fp8_rowwise }) |recipe| {
        const name = configurations.name(recipe, .mm_abt);
        @export(&mm.Entry(recipe, .mm_abt).run, .{ .name = name });
    }
    const atb_name = configurations.name(.mxfp8, .mm_atb);
    @export(&mm.Entry(.mxfp8, .mm_atb).run, .{ .name = atb_name });
    const low_rank_name = configurations.name(.mxfp8, .mm_abt_low_rank);
    @export(&mm.LowRankEntry.run, .{ .name = low_rank_name });
}
