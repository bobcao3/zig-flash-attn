const std = @import("std");
const nvptx = std.nvptx;
const cfg = @import("configs");
const attn = @import("attn");
const inter_seq = @import("attn_inter_seq");
const kernel = @import("kernel");
const abi_args = @import("abi_args.zig");
const table = attn.inter_seq_table;
const common = inter_seq.common;

fn Main(comptime inst: cfg.Instance) type {
    const hd = inst.head_dim;
    const variant = cfg.variants(inst.source, hd)[inst.variant_index];
    const t = variant.tiling;
    const s = variant.specialization;
    return switch (inst.source) {
        .flash_fwd_persistent_sm80 => kernel.Kernel(hd, s.pack_gqa),
        .flash_fwd_persistent_sm90 => kernel.Kernel(hd, s.pack_gqa),
        .flash_fwd_persistent_sm100 => kernel.InterSequenceFwdSm100(t.forward(), s.pack_gqa),
        .flash_fwd_persistent_sm120 => kernel.Kernel(hd, s.pack_gqa, t.scheduling_mode),
        else => unreachable,
    };
}

pub fn Body(comptime inst: cfg.Instance, comptime role: cfg.AttnKernelKind) type {
    const source = inst.source;
    if (!role.usesDynamicSmem()) return struct {
        pub const run = switch (role) {
            .inter_seq_transpose => table.transposeVisibility,
            .inter_seq_count => table.countVisibleTokens,
            .inter_seq_block_table => table.TableKernel(&table.BlockTable.block_rows, true).build,
            else => unreachable,
        };
    };
    if (comptime role == .fwd and cfg.profiling) {
        attn.profile.exportZones(attn.profile.Zone);
    }
    const Kernel = Main(inst);
    const Args = if (source.arch() == 80) common.Args else inter_seq.tma_args.Args;
    return struct {
        pub inline fn run(values: anytype) void {
            const unpacked = abi_args.unpack(common.Params, Args, values);
            switch (comptime source) {
                .flash_fwd_persistent_sm100 => {
                    nvptx.griddepcontrol(.wait);
                    Kernel.Kernel.run(unpacked.params, unpacked.args);
                },
                .flash_fwd_persistent_sm80, .flash_fwd_persistent_sm90, .flash_fwd_persistent_sm120 => {
                    Kernel.run(unpacked.params, unpacked.args);
                },
                else => unreachable,
            }
        }
    };
}
