const std = @import("std");
const nvptx = std.nvptx;
const build_options = @import("build_options");
const configs = @import("configs");
const attn = @import("attn");
const tcgen05 = @import("tcgen05");

const abi = attn.abi;
const ForwardParams = attn.ForwardParams;

const variant = configs.variants(.flash_fwd_sm100, build_options.head_dim)[build_options.variant];
const forward_tiling = variant.tiling;
const Forward = tcgen05.fwd.FlashAttnFwdSm100(forward_tiling, variant.specialization);

fn launch(params: ForwardParams, args: Forward.Args) void {
    if (variant.specialization.scheduler_metadata) nvptx.griddepcontrol(.wait);
    Forward.Kernel.run(params, args);
    Forward.finish();
}

const Entry = abi.Entry(ForwardParams, Forward.Args, .{
    "q_map",            "k_map",             "v_map",            "o_map",
    "o",                "lse",               "cu_seqlens_q",     "cu_seqlens_k",
    "seqlen_q",         "seqlen_k",          "qhead_per_kvhead", "softmax_scale_log2",
    "window_size_left", "window_size_right", "num_m_blocks",     "num_head",
    "num_batch",
} ++ abi.strides("o") ++ .{ "lse_batch_stride", "lse_head_stride" } ++
    if (variant.specialization.scheduler_metadata) .{"scheduler_metadata"} else .{}, .{
    .required_work_group_size = .{ .x = Forward.thread_count },
    .max_registers_per_work_item = Forward.max_registers,
    .cluster_size = if (forward_tiling.use_2cta_instrs) .{
        .x = forward_tiling.clusterCtas(),
    } else null,
}, launch);

comptime {
    @export(&Entry.entry, .{ .name = "flash_attn_fwd" });
    if (variant.specialization.scheduler_metadata) {
        @export(&Forward.PrepareScheduler.prepareVarlenNumBlocks, .{
            .name = "flash_attn_fwd_prepare_varlen_num_blocks",
        });
    }
}
