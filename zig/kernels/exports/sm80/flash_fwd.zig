const std = @import("std");
const nvptx = std.nvptx;
const build_options = @import("build_options");
const configs = @import("configs");
const attn = @import("attn");
const mma_sync = @import("mma_sync");

const abi = attn.abi;
const ForwardParams = attn.ForwardParams;
const inter_sequence = attn.inter_seq.table;
const profile = attn.profile;
const fwd = mma_sync.fwd;

const variant = configs.variants(.flash_fwd_sm80, build_options.head_dim)[build_options.variant];
const forward_tiling = variant.tiling;
const Forward = fwd.FlashAttnFwdSm80(
    forward_tiling,
    variant.specialization,
    fwd.SharedStorage(forward_tiling, variant.specialization),
);

fn launch(params: ForwardParams, args: Forward.Args) void {
    var grid_params = params;
    const splits = if (variant.specialization.split_kv) params.num_splits else 1;
    grid_params.num_m_blocks = nvptx.nctaid(0) / splits;
    grid_params.num_head = nvptx.nctaid(1);
    Forward.run(grid_params, args);
}

const names = .{
    "q",                 "k",                "v",                  "o",
    "lse",               "cu_seqlens_q",     "cu_seqlens_k",       "seqlen_q",
    "seqlen_k",          "qhead_per_kvhead", "softmax_scale_log2", "window_size_left",
    "window_size_right",
} ++ abi.strides("q") ++ abi.strides("k") ++ abi.strides("v") ++ abi.strides("o") ++
    .{ "lse_batch_stride", "lse_head_stride", "num_batch" } ++
    (if (variant.specialization.scheduler_metadata) .{"scheduler_metadata"} else .{}) ++
    (if (variant.specialization.split_kv) .{
        "o_accum", "split_counters", "num_splits", "o_accum_warps",
    } else .{}) ++
    if (variant.specialization.inter_sequence) .{
        "visibility_bits",  "window_sizes", "block_table",
        "sequence_records", "num_head",
    } else .{};

const options: std.lang.CallingConvention.NvptxKernelOptions = .{
    .required_work_group_size = .{ .x = Forward.thread_count },
    .max_registers_per_work_item = Forward.max_registers,
};

const Entry = abi.Entry(
    ForwardParams,
    Forward.Args,
    names,
    options,
    if (variant.specialization.inter_sequence) Forward.run else launch,
);

comptime {
    @export(&Entry.entry, .{ .name = "flash_attn_fwd" });
    profile.exportZones(profile.Zone);
    if (variant.specialization.scheduler_metadata) {
        @export(&Forward.PrepareScheduler.prepareVarlenNumBlocks, .{
            .name = "flash_attn_fwd_prepare_varlen_num_blocks",
        });
    }
    if (variant.specialization.inter_sequence) {
        @export(&inter_sequence.transposeVisibility, .{ .name = "inter_sequence_transpose" });
        const BlockTable = inter_sequence.TableKernel(&.{forward_tiling.block_m}, false);
        @export(&BlockTable.build, .{ .name = "inter_sequence_block_table" });
        @export(&inter_sequence.countVisibleTokens, .{
            .name = "inter_sequence_count_visible_tokens",
        });
    }
}
