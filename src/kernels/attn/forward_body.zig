const std = @import("std");
const nvptx = std.nvptx;
const cfg = @import("configs");
const attn = @import("attn");
const kernel = @import("kernel");
const abi_args = @import("abi_args.zig");
const table = attn.inter_seq_table;

fn Main(comptime inst: cfg.Instance) type {
    const hd = inst.head_dim;
    const variant = cfg.variants(inst.source, hd)[inst.variant_index];
    const t = variant.tiling;
    const s = variant.specialization;
    return switch (inst.source) {
        .flash_fwd_sm80 => kernel.FlashAttnFwdSm80(t, s, kernel.SharedStorage(t, s)),
        .flash_fwd_sm120 => kernel.fwd.FlashAttnFwdSm80(t, s, kernel.tma_storage.SharedStorage(t, s)),
        .flash_fwd_sm90 => kernel.FlashAttnFwdSm90(t, s),
        .flash_fwd_sm100 => kernel.FlashAttnFwdSm100(t, s),
        else => unreachable,
    };
}

pub fn Body(comptime inst: cfg.Instance, comptime role: cfg.AttnKernelKind) type {
    const source = inst.source;
    const variant = cfg.variants(source, inst.head_dim)[inst.variant_index];
    const t = variant.tiling;
    const s = variant.specialization;
    if (!role.usesDynamicSmem()) return struct {
        pub const run = switch (role) {
            .inter_seq_transpose => table.transposeVisibility,
            .inter_seq_count => table.countVisibleTokens,
            .inter_seq_block_table => table.TableKernel(&.{t.block_m}, false).build,
            .fwd_prepare => Main(inst).PrepareScheduler.prepareVarlenNumBlocks,
            else => unreachable,
        };
    };
    if (comptime role == .fwd and cfg.profiling) {
        attn.profile.exportZones(attn.profile.Zone);
    }
    const Kernel = Main(inst);
    return struct {
        pub inline fn run(values: anytype) void {
            var unpacked = abi_args.unpack(attn.ForwardParams, Kernel.Args, values);
            switch (comptime source) {
                .flash_fwd_sm80, .flash_fwd_sm120 => {
                    if (comptime !s.inter_sequence) {
                        unpacked.params.num_m_blocks = nvptx.nctaid(0) / (if (comptime s.split_kv) unpacked.params.num_splits else 1);
                        unpacked.params.num_head = nvptx.nctaid(1);
                    }
                    Kernel.run(unpacked.params, unpacked.args);
                },
                .flash_fwd_sm90, .flash_fwd_sm100 => {
                    nvptx.griddepcontrol(.wait);
                    if (comptime source == .flash_fwd_sm90 and s.pack_gqa) {
                        unpacked.params.qhead_per_kvhead_divmod = .init(unpacked.params.qhead_per_kvhead);
                    }
                    Kernel.Kernel.run(unpacked.params, unpacked.args);
                    if (comptime source == .flash_fwd_sm100) Kernel.finish();
                },
                else => unreachable,
            }
        }
    };
}
