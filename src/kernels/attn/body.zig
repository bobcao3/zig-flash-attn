const std = @import("std");
const nvptx = std.nvptx;
const cfg = @import("configs");
const attn = @import("attn");
const kernels = @import("kernels");
const table = attn.inter_seq.table;
const pre = attn.bwd_aux.preprocess;
const post = attn.bwd_aux.postprocess;
const common = attn.inter_seq.common;

fn Main(comptime inst: cfg.attn.Instance, comptime role: cfg.attn.AttnKernelKind) type {
    const hd = inst.head_dim;
    const variant = cfg.variants(inst.source, hd)[inst.variant_index];
    const t = variant.tiling;
    const s = variant.specialization;
    return switch (inst.source) {
        .flash_fwd_sm80 => kernels.fwd.FlashAttnFwdSm80(t, s, kernels.fwd.SharedStorage(t, s)),
        .flash_fwd_sm120 => kernels.fwd.FlashAttnFwdSm80(t, s, kernels.tma_storage.SharedStorage(t, s)),
        .flash_fwd_sm90 => kernels.fwd.FlashAttnFwdSm90(t, s),
        .flash_fwd_sm100 => kernels.fwd.FlashAttnFwdSm100(t, s),
        .flash_bwd_sm80 => kernels.bwd.FlashAttnBwdSm80(t, s, kernels.bwd.SharedStorage(t, t.schedule)),
        .flash_bwd_sm120 => kernels.bwd.FlashAttnBwdSm80(t, s, kernels.tma_storage.BackwardStorage(t)),
        .flash_bwd_sm90 => if (t.pds_stage == 1) kernels.bwd.FlashAttnBwdSm90SinglePdsStage(t, s) else kernels.bwd.FlashAttnBwdSm90(t, s),
        .flash_bwd_sm100 => if (role == .bwd_dq) kernels.bwd_dq.FlashAttnBwdSm100Dq(t) else if (t.dq_block_m != 0) kernels.bwd_dkdv.FlashAttnBwdSm100Dkdv(t) else if (t.use_2cta_instrs) kernels.bwd_2cta.FlashAttnBwdSm100TwoCta(t, s.head_split, s.inter_sequence) else kernels.bwd.FlashAttnBwdSm100(t, s),
        .flash_fwd_persistent_sm80 => if (cfg.inter_sequence_persistent.largeHeadDim(hd)) kernels.inter_seq_cp_async_large_head_dim.Kernel(hd, s.pack_gqa) else kernels.inter_seq_cp_async.Kernel(hd, s.pack_gqa),
        .flash_fwd_persistent_sm90 => kernels.inter_seq_fwd.Kernel(hd, s.pack_gqa),
        .flash_fwd_persistent_sm100 => kernels.inter_seq_fwd.InterSequenceFwdSm100(t.forward(), s.pack_gqa),
        .flash_fwd_persistent_sm120 => kernels.inter_seq_tma.Kernel(hd, s.pack_gqa, t.scheduling_mode),
    };
}
pub fn Body(comptime inst: cfg.attn.Instance, comptime role: cfg.attn.AttnKernelKind) type {
    const source = inst.source;
    const variant = cfg.variants(source, inst.head_dim)[inst.variant_index];
    const t = variant.tiling;
    const s = variant.specialization;
    const persistent = std.mem.startsWith(u8, @tagName(source), "flash_fwd_persistent");
    const auxiliary: pre.Options = .{
        .head_dim = inst.head_dim,
        .pdl = inst.launch.pdl != 0,
        .varlen_as_one_sequence = s.scheduler_metadata,
        .clear_dq_accum = inst.launch.dq_block_m == 0,
        .fragment_ordered_dq_accum = if (source.family() == .mma_sync) kernels.bwd.fragment_ordered_dq_accum else false,
    };
    if (!role.usesDynamicSmem()) return struct {
        pub const run = switch (role) {
            .inter_seq_transpose => table.transposeVisibility,
            .inter_seq_count => table.countVisibleTokens,
            .inter_seq_block_table => if (persistent) table.TableKernel(&table.BlockTable.block_rows, true).build else table.TableKernel(&.{t.block_m}, false).build,
            .bwd_preprocess => pre.FlashAttnBwdPreprocess(auxiliary).flashAttnBwdPreprocess,
            .bwd_postprocess => post.FlashAttnBwdPostprocessConvertDq(auxiliary).flashAttnBwdPostprocess,
            .bwd_fix_dk => post.FlashAttnBwdFixDk(auxiliary).flashAttnBwdFixDk,
            .bwd_clear => pre.flashAttnBwdClear,
            .fwd_prepare, .bwd_prepare => if (source == .flash_bwd_sm90) blk: {
                const opts = kernels.bwd.schedulerOptions(t, s);
                break :blk attn.prepare_scheduler.PrepareScheduler(opts.block_m, opts.block_order, s.sort_batches).prepareVarlenNumBlocks;
            } else Main(inst, role).PrepareScheduler.prepareVarlenNumBlocks,
            else => unreachable,
        };
    };
    if (comptime role == .fwd and cfg.profiling) {
        attn.profile.exportZones(attn.profile.Zone);
    }
    const Kernel = Main(inst, role);
    const Params = if (persistent) common.Params else if (role == .fwd) attn.ForwardParams else attn.BackwardParams;
    const Args = if (!persistent) Kernel.Args else if (source.arch() == 80) common.Args else attn.inter_seq.tma_args.Args;
    const map_bindings = .{
        .{ "q_map", "q" },
        .{ "k_map", "k" },
        .{ "v_map", "v" },
        .{ "o_map", "o" },
        .{ "do_map", "do" },
        .{ "dq_accum_map", "dq_accum" },
        .{ "dk_map", "dk" },
        .{ "dv_map", "dv" },
    };
    return struct {
        fn mapArgName(comptime field_name: []const u8) []const u8 {
            inline for (map_bindings) |pair| {
                if (std.mem.eql(u8, pair[0], field_name)) return pair[1];
            }
            @compileError("unmapped TensorMap field in attention kernel ABI: " ++ field_name);
        }

        pub inline fn run(values: anytype) void {
            var params: Params = .{};
            var args: Args = undefined;
            inline for (@typeInfo(@TypeOf(values)).@"struct".field_names) |name| {
                const value = @field(values, name);
                const ValueType = @TypeOf(value);
                if (comptime ValueType == *const cfg.kernel_abi.TensorMap) {
                    @field(args, mapArgName(name)) = value;
                } else if (@hasField(Params, name)) {
                    if (comptime @typeInfo(ValueType) == .pointer and @FieldType(Params, name) == u64) {
                        @field(params, name) = @intFromPtr(value);
                    } else {
                        @field(params, name) = value;
                    }
                } else {
                    if (comptime @typeInfo(ValueType) == .pointer and @FieldType(Args, name) == u64) {
                        @field(args, name) = @intFromPtr(value);
                    } else {
                        @field(args, name) = value;
                    }
                }
            }
            switch (comptime source) {
                .flash_fwd_sm80, .flash_fwd_sm120 => {
                    if (comptime !s.inter_sequence) {
                        params.num_m_blocks = nvptx.nctaid(0) / (if (comptime s.split_kv) params.num_splits else 1);
                        params.num_head = nvptx.nctaid(1);
                    }
                    Kernel.run(params, args);
                },
                .flash_fwd_sm90, .flash_fwd_sm100, .flash_fwd_persistent_sm100 => {
                    nvptx.griddepcontrol(.wait);
                    if (comptime source == .flash_fwd_sm90 and s.pack_gqa) params.qhead_per_kvhead_divmod = .init(params.qhead_per_kvhead);
                    Kernel.Kernel.run(params, args);
                    if (comptime source == .flash_fwd_sm100) Kernel.finish();
                },
                .flash_bwd_sm90, .flash_bwd_sm100 => {
                    if (comptime inst.launch.pdl != 0) nvptx.griddepcontrol(.launch_dependents);
                    if (comptime s.scheduler_metadata) nvptx.griddepcontrol(.wait);
                    Kernel.Kernel.run(params, args);
                    if (comptime source == .flash_bwd_sm100 and inst.launch.cluster_ctas != 0) Kernel.finish();
                },
                .flash_bwd_sm80, .flash_bwd_sm120 => Kernel.Kernel.run(params, args),
                else => Kernel.run(params, args),
            }
        }
    };
}
