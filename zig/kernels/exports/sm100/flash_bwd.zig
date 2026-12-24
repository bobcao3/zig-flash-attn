const std = @import("std");
const nvptx = std.nvptx;
const build_options = @import("build_options");
const configs = @import("configs");
const attn = @import("attn");
const tcgen05 = @import("tcgen05");

const abi = attn.abi;
const BackwardParams = attn.BackwardParams;
const preprocess = attn.bwd_aux.preprocess;
const postprocess = attn.bwd_aux.postprocess;

const variant = configs.variants(.flash_bwd_sm100, build_options.head_dim)[build_options.variant];
const backward_tiling = variant.tiling;
const Backward = if (backward_tiling.use_2cta_instrs)
    tcgen05.bwd_2cta.FlashAttnBwdSm100TwoCta(
        backward_tiling,
        variant.specialization.head_split,
        variant.specialization.inter_sequence,
    )
else
    tcgen05.bwd.FlashAttnBwdSm100(backward_tiling, variant.specialization);

fn launch(params: BackwardParams, args: Backward.Args) void {
    if (backward_tiling.pdl) nvptx.griddepcontrol(.launch_dependents);
    if (variant.specialization.scheduler_metadata) nvptx.griddepcontrol(.wait);
    Backward.Kernel.run(params, args);
    if (backward_tiling.use_2cta_instrs) Backward.finish();
}

const Entry = abi.Entry(BackwardParams, Backward.Args, .{
    "q_map",     "k_map",     "v_map", "do_map", "dq_accum_map", "lse_log2", "dpsum",
    "pivot_sum", "pivot_key", "dk",    "dv",
} ++ abi.backward_sequence ++ abi.strides("dk") ++ abi.strides("dv") ++
    .{ "lse_batch_stride", "lse_head_stride", "num_batch" } ++
    (if (variant.specialization.scheduler_metadata) .{"scheduler_metadata"} else .{}) ++
    (if (backward_tiling.use_tma_store) .{ "dk_map", "dv_map" } else .{}) ++
    if (variant.specialization.inter_sequence) .{ "visibility_bits", "window_sizes" } else .{}, .{
    .required_work_group_size = .{ .x = Backward.thread_count },
    .max_registers_per_work_item = Backward.max_registers,
    .cluster_size = if (backward_tiling.use_2cta_instrs) .{ .x = 2 } else null,
}, launch);

fn SplitEntry(comptime Split: type, comptime tensors: anytype, comptime strides: anytype) type {
    const Launch = struct {
        fn launch(params: BackwardParams, args: Split.Args) void {
            if (backward_tiling.pdl) nvptx.griddepcontrol(.launch_dependents);
            Split.Kernel.run(params, args);
            Split.finish();
        }
    };
    return abi.Entry(BackwardParams, Split.Args, .{
        "q_map", "k_map", "v_map", "do_map", "lse_log2", "dpsum", "pivot_sum", "pivot_key",
    } ++ tensors ++ abi.backward_sequence ++ strides ++
        .{ "lse_batch_stride", "lse_head_stride", "num_batch" }, .{
        .required_work_group_size = .{ .x = Split.thread_count },
        .max_registers_per_work_item = Split.max_registers,
        .cluster_size = .{ .x = 2 },
    }, Launch.launch);
}

const EntryDkdv = SplitEntry(
    tcgen05.bwd_dkdv.FlashAttnBwdSm100Dkdv(backward_tiling),
    .{ "dq_accum", "dk", "dv" },
    abi.strides("dk") ++ abi.strides("dv") ++ abi.strides("dq_accum"),
);
const EntryDq = SplitEntry(
    tcgen05.bwd_dq.FlashAttnBwdSm100Dq(backward_tiling),
    .{ "dq", "k" },
    abi.strides("dq") ++ abi.strides("k"),
);

comptime {
    const auxiliary: preprocess.Options = .{
        .head_dim = build_options.head_dim,
        .clear_dq_accum = backward_tiling.dq_block_m == 0,
        .pdl = backward_tiling.pdl,
        .varlen_as_one_sequence = variant.specialization.scheduler_metadata,
    };
    @export(
        &preprocess.FlashAttnBwdPreprocess(auxiliary).flashAttnBwdPreprocess,
        .{ .name = "flash_attn_bwd_preprocess" },
    );
    if (backward_tiling.dq_block_m != 0) {
        @export(&EntryDkdv.entry, .{ .name = "flash_attn_bwd" });
        @export(&EntryDq.entry, .{ .name = "flash_attn_bwd_dq" });
    } else {
        @export(
            &postprocess.FlashAttnBwdPostprocessConvertDq(auxiliary).flashAttnBwdPostprocess,
            .{ .name = "flash_attn_bwd_postprocess" },
        );
        @export(
            &postprocess.FlashAttnBwdFixDk(auxiliary).flashAttnBwdFixDk,
            .{ .name = "flash_attn_bwd_fix_dk" },
        );
        @export(&preprocess.flashAttnBwdClear, .{ .name = "flash_attn_bwd_clear" });
        @export(&Entry.entry, .{ .name = "flash_attn_bwd" });
    }
    if (variant.specialization.scheduler_metadata) {
        if (backward_tiling.dq_block_m != 0) @compileError(
            "the backward with a separate query gradient kernel has no block table",
        );
        @export(&Backward.PrepareScheduler.prepareVarlenNumBlocks, .{
            .name = "flash_attn_bwd_prepare_varlen_num_blocks",
        });
    }
}
