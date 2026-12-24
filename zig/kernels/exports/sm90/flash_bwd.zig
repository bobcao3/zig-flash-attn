const std = @import("std");
const nvptx = std.nvptx;
const build_options = @import("build_options");
const configs = @import("configs");
const attn = @import("attn");
const wgmma = @import("wgmma");

const abi = attn.abi;
const BackwardParams = attn.BackwardParams;
const prepare_scheduler = attn.prepare_scheduler;
const preprocess = attn.bwd_aux.preprocess;
const postprocess = attn.bwd_aux.postprocess;
const bwd = wgmma.bwd;

const variant = configs.variants(.flash_bwd_sm90, build_options.head_dim)[build_options.variant];
const backward_tiling = variant.tiling;

comptime {
    std.debug.assert(configs.launch(
        .flash_bwd_sm90,
        build_options.head_dim,
        build_options.variant,
    ).max_qhead_splits <= bwd.split_units);
}

const auxiliary: preprocess.Options = .{
    .head_dim = build_options.head_dim,
    .pdl = true,
    .varlen_as_one_sequence = variant.specialization.scheduler_metadata,
};
const Backward = if (backward_tiling.pds_stage == 1)
    bwd.FlashAttnBwdSm90SinglePdsStage(backward_tiling, variant.specialization)
else
    bwd.FlashAttnBwdSm90(backward_tiling, variant.specialization);

fn launch(params: BackwardParams, args: Backward.Args) void {
    nvptx.griddepcontrol(.launch_dependents);
    if (variant.specialization.scheduler_metadata) nvptx.griddepcontrol(.wait);
    Backward.Kernel.run(params, args);
}

const Entry = abi.Entry(BackwardParams, Backward.Args, .{
    "q_map",     "k_map",     "v_map", "do_map", "dq_accum_map", "lse_log2", "dpsum",
    "pivot_sum", "pivot_key", "dk",    "dv",
} ++ abi.backward_sequence ++ abi.strides("dk") ++ abi.strides("dv") ++
    .{ "lse_batch_stride", "lse_head_stride", "num_batch" } ++
    (if (variant.specialization.scheduler_metadata) .{"scheduler_metadata"} else .{}) ++
    if (variant.specialization.inter_sequence) .{ "visibility_bits", "window_sizes" } else .{}, .{
    .required_work_group_size = .{ .x = Backward.thread_count },
    .max_registers_per_work_item = Backward.max_registers,
}, launch);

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
    @export(
        &postprocess.FlashAttnBwdFixDk(auxiliary).flashAttnBwdFixDk,
        .{ .name = "flash_attn_bwd_fix_dk" },
    );
    @export(&preprocess.flashAttnBwdClear, .{ .name = "flash_attn_bwd_clear" });
    if (variant.specialization.scheduler_metadata) {
        const options = bwd.schedulerOptions(backward_tiling, variant.specialization);
        const PrepareScheduler = prepare_scheduler.PrepareScheduler(
            options.block_m,
            options.block_order,
            variant.specialization.sort_batches,
        );
        @export(&PrepareScheduler.prepareVarlenNumBlocks, .{
            .name = "flash_attn_bwd_prepare_varlen_num_blocks",
        });
    }
}
