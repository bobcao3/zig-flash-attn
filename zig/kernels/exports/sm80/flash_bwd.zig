const build_options = @import("build_options");
const configs = @import("configs");
const attn = @import("attn");
const mma_sync = @import("mma_sync");

const abi = attn.abi;
const BackwardParams = attn.BackwardParams;
const preprocess = attn.bwd_aux.preprocess;
const postprocess = attn.bwd_aux.postprocess;
const bwd = mma_sync.bwd;

const variant = configs.variants(.flash_bwd_sm80, build_options.head_dim)[build_options.variant];
const backward_tiling = variant.tiling;
const Backward = bwd.FlashAttnBwdSm80(
    backward_tiling,
    variant.specialization,
    bwd.SharedStorage(backward_tiling, backward_tiling.schedule),
);
const auxiliary: preprocess.Options = .{
    .head_dim = build_options.head_dim,
    .varlen_as_one_sequence = variant.specialization.scheduler_metadata,
    .fragment_ordered_dq_accum = bwd.fragment_ordered_dq_accum,
};

const Entry = abi.Entry(BackwardParams, Backward.Args, .{
    "q",         "k",         "v",        "do", "lse_log2", "dpsum",
    "pivot_sum", "pivot_key", "dq_accum", "dk", "dv",
} ++ abi.backward_sequence ++ abi.strides("q") ++ abi.strides("k") ++ abi.strides("v") ++
    abi.strides("do") ++ abi.strides("dk") ++ abi.strides("dv") ++
    abi.strides("dq_accum") ++ .{ "lse_batch_stride", "lse_head_stride", "num_batch" } ++
    (if (variant.specialization.scheduler_metadata) .{"scheduler_metadata"} else .{}) ++
    if (variant.specialization.inter_sequence) .{ "visibility_bits", "window_sizes" } else .{}, .{
    .required_work_group_size = .{ .x = Backward.thread_count },
}, Backward.Kernel.run);

comptime {
    @export(&Entry.entry, .{ .name = "flash_attn_bwd" });
    @export(
        &preprocess.FlashAttnBwdPreprocess(auxiliary).flashAttnBwdPreprocess,
        .{ .name = "flash_attn_bwd_preprocess" },
    );
    @export(
        &postprocess.FlashAttnBwdPostprocessConvertDq(auxiliary).flashAttnBwdPostprocess,
        .{ .name = "flash_attn_bwd_postprocess" },
    );
    if (variant.specialization.scheduler_metadata) {
        @export(&Backward.PrepareScheduler.prepareVarlenNumBlocks, .{
            .name = "flash_attn_bwd_prepare_varlen_num_blocks",
        });
    }
    @export(
        &postprocess.FlashAttnBwdFixDk(auxiliary).flashAttnBwdFixDk,
        .{ .name = "flash_attn_bwd_fix_dk" },
    );
    @export(&preprocess.flashAttnBwdClear, .{ .name = "flash_attn_bwd_clear" });
}
