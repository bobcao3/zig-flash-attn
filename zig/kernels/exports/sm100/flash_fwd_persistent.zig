const std = @import("std");
const nvptx = std.nvptx;
const build_options = @import("build_options");
const configs = @import("configs");
const attn = @import("attn");
const tcgen05 = @import("tcgen05");

const abi = attn.abi;
const inter_sequence = attn.inter_seq.table;
const common = attn.inter_seq.common;
const tma_args = attn.inter_seq.tma_args;
const profile = attn.profile;

const variants = configs.variants(.flash_fwd_persistent_sm100, build_options.head_dim);
const variant = variants[build_options.variant];
const Forward = tcgen05.inter_seq_fwd.InterSequenceFwdSm100(
    variant.tiling.forward(),
    variant.specialization.pack_gqa,
);

fn launch(params: common.Params, args: tma_args.Args) void {
    nvptx.griddepcontrol(.wait);
    Forward.Kernel.run(params, args);
}

const Entry = abi.Entry(common.Params, tma_args.Args, tma_args.names, .{
    .required_work_group_size = .{ .x = Forward.thread_count },
    .max_registers_per_work_item = Forward.max_registers,
}, launch);
const BlockTable = inter_sequence.TableKernel(&inter_sequence.BlockTable.block_rows, true);

comptime {
    std.debug.assert(Forward.thread_count == variant.tiling.threads());
    std.debug.assert(Forward.shared_bytes == variant.tiling.sharedBytes());
    @export(&Entry.entry, .{ .name = "flash_attn_fwd" });
    @export(&BlockTable.build, .{ .name = "inter_sequence_block_table" });
    @export(&inter_sequence.transposeVisibility, .{ .name = "inter_sequence_transpose" });
    @export(&inter_sequence.countVisibleTokens, .{
        .name = "inter_sequence_count_visible_tokens",
    });
    profile.exportZones(profile.Zone);
}
