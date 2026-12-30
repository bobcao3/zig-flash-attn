const std = @import("std");
const nvptx = std.nvptx;
const cfg = @import("configs");
const attn = @import("attn");
const bwd_aux = @import("attn_bwd_aux");
const kernel = @import("kernel");
const abi_args = @import("abi_args.zig");
const pre = bwd_aux.preprocess;
const post = bwd_aux.postprocess;

fn Main(comptime inst: cfg.Instance, comptime role: cfg.AttnKernelKind) type {
    const hd = inst.head_dim;
    const variant = cfg.variants(inst.source, hd)[inst.variant_index];
    const t = variant.tiling;
    const s = variant.specialization;
    return switch (inst.source) {
        .flash_bwd_sm80 => kernel.FlashAttnBwdSm80(t, s, kernel.SharedStorage(t, t.schedule)),
        .flash_bwd_sm120 => kernel.bwd.FlashAttnBwdSm80(t, s, kernel.tma_storage.BackwardStorage(t)),
        .flash_bwd_sm90 => if (t.pds_stage == 1) kernel.FlashAttnBwdSm90SinglePdsStage(t, s) else kernel.FlashAttnBwdSm90(t, s),
        .flash_bwd_sm100 => if (role == .bwd_dq)
            kernel.bwd_dq.FlashAttnBwdSm100Dq(t)
        else if (t.dq_block_m != 0)
            kernel.bwd_dkdv.FlashAttnBwdSm100Dkdv(t)
        else if (t.use_2cta_instrs)
            kernel.FlashAttnBwdSm100TwoCta(t, s.head_split, s.inter_sequence)
        else
            kernel.FlashAttnBwdSm100(t, s),
        else => unreachable,
    };
}

pub fn Body(comptime inst: cfg.Instance, comptime role: cfg.AttnKernelKind) type {
    const source = inst.source;
    const variant = cfg.variants(source, inst.head_dim)[inst.variant_index];
    const t = variant.tiling;
    const s = variant.specialization;
    const auxiliary: pre.Options = .{
        .head_dim = inst.head_dim,
        .pdl = inst.launch.pdl != 0,
        .varlen_as_one_sequence = s.scheduler_metadata,
        .clear_dq_accum = inst.launch.dq_block_m == 0,
        .fragment_ordered_dq_accum = switch (source) {
            .flash_bwd_sm80 => kernel.fragment_ordered_dq_accum,
            .flash_bwd_sm120 => kernel.bwd.fragment_ordered_dq_accum,
            else => false,
        },
    };
    if (!role.usesDynamicSmem()) return struct {
        pub const run = switch (role) {
            .bwd_preprocess => pre.FlashAttnBwdPreprocess(auxiliary).flashAttnBwdPreprocess,
            .bwd_postprocess => post.FlashAttnBwdPostprocessConvertDq(auxiliary).flashAttnBwdPostprocess,
            .bwd_fix_dk => post.FlashAttnBwdFixDk(auxiliary).flashAttnBwdFixDk,
            .bwd_clear => pre.flashAttnBwdClear,
            .bwd_prepare => if (source == .flash_bwd_sm90) blk: {
                const opts = kernel.schedulerOptions(t, s);
                break :blk attn.prepare_scheduler.PrepareScheduler(opts.block_m, opts.block_order, s.sort_batches).prepareVarlenNumBlocks;
            } else Main(inst, role).PrepareScheduler.prepareVarlenNumBlocks,
            else => unreachable,
        };
    };
    const Kernel = Main(inst, role);
    return struct {
        pub inline fn run(values: anytype) void {
            const unpacked = abi_args.unpack(attn.BackwardParams, Kernel.Args, values);
            switch (comptime source) {
                .flash_bwd_sm90, .flash_bwd_sm100 => {
                    if (comptime inst.launch.pdl != 0) nvptx.griddepcontrol(.launch_dependents);
                    if (comptime s.scheduler_metadata) nvptx.griddepcontrol(.wait);
                    Kernel.Kernel.run(unpacked.params, unpacked.args);
                    if (comptime source == .flash_bwd_sm100 and inst.launch.cluster_ctas != 0) Kernel.finish();
                },
                .flash_bwd_sm80, .flash_bwd_sm120 => Kernel.Kernel.run(unpacked.params, unpacked.args),
                else => unreachable,
            }
        }
    };
}
