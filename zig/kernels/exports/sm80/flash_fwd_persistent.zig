const std = @import("std");
const build_options = @import("build_options");
const configs = @import("configs");
const attn = @import("attn");
const mma_sync = @import("mma_sync");

const abi = attn.abi;
const inter_sequence = attn.inter_seq.table;
const common = attn.inter_seq.common;
const profile = attn.profile;

const persistent = configs.inter_sequence_persistent;
const variants = configs.variants(.flash_fwd_persistent_sm80, build_options.head_dim);
const variant = variants[build_options.variant];
const Kernel = if (persistent.largeHeadDim(build_options.head_dim))
    mma_sync.inter_seq_cp_async_large_head_dim.Kernel(
        build_options.head_dim,
        variant.specialization.pack_gqa,
    )
else
    mma_sync.inter_seq_cp_async.Kernel(
        build_options.head_dim,
        variant.specialization.pack_gqa,
    );

const Entry = abi.Entry(
    common.Params,
    common.Args,
    common.names,
    .{
        .required_work_group_size = .{ .x = Kernel.threads },
        .max_registers_per_work_item = if (persistent.largeHeadDim(build_options.head_dim))
            null
        else
            configs.forwardSm80(build_options.head_dim).max_registers,
    },
    Kernel.run,
);
const BlockTable = inter_sequence.TableKernel(&inter_sequence.BlockTable.block_rows, true);

comptime {
    std.debug.assert(Kernel.threads == variant.tiling.threads());
    std.debug.assert(Kernel.shared_bytes == variant.tiling.sharedBytes());
    @export(&Entry.entry, .{ .name = "flash_attn_fwd" });
    @export(&BlockTable.build, .{ .name = "inter_sequence_block_table" });
    @export(&inter_sequence.transposeVisibility, .{ .name = "inter_sequence_transpose" });
    @export(&inter_sequence.countVisibleTokens, .{
        .name = "inter_sequence_count_visible_tokens",
    });
    profile.exportZones(profile.Zone);
}
