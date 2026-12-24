const std = @import("std");
const nvptx = std.nvptx;
const build_options = @import("build_options");
const configs = @import("configs");
const attn = @import("attn");
const mma_sync = @import("mma_sync");

const abi = attn.abi;
const ForwardParams = attn.ForwardParams;
const profile = attn.profile;

const variant = configs.variants(.flash_fwd_sm120, build_options.head_dim)[build_options.variant];
const forward_tiling = variant.tiling;
const Forward = mma_sync.fwd.FlashAttnFwdSm80(
    forward_tiling,
    variant.specialization,
    mma_sync.tma_storage.SharedStorage(forward_tiling, variant.specialization),
);

fn launch(params: ForwardParams, args: Forward.Args) void {
    var grid_params = params;
    grid_params.num_m_blocks = nvptx.nctaid(0);
    grid_params.num_head = nvptx.nctaid(1);
    Forward.run(grid_params, args);
}

const Entry = abi.Entry(ForwardParams, Forward.Args, .{
    "q_map",             "k_map",            "v_map",              "o",
    "lse",               "cu_seqlens_q",     "cu_seqlens_k",       "seqlen_q",
    "seqlen_k",          "qhead_per_kvhead", "softmax_scale_log2", "window_size_left",
    "window_size_right",
} ++ abi.strides("o") ++ .{ "lse_batch_stride", "lse_head_stride", "num_batch" } ++
    if (variant.specialization.scheduler_metadata) .{"scheduler_metadata"} else .{}, .{
    .required_work_group_size = .{ .x = Forward.thread_count },
    .max_registers_per_work_item = Forward.max_registers,
}, launch);

comptime {
    @export(&Entry.entry, .{ .name = "flash_attn_fwd" });
    profile.exportZones(profile.Zone);
    if (variant.specialization.scheduler_metadata) {
        @export(&Forward.PrepareScheduler.prepareVarlenNumBlocks, .{
            .name = "flash_attn_fwd_prepare_varlen_num_blocks",
        });
    }
}
