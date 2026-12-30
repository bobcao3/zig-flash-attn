//! Comptime kernel and module tables derived directly from `configs`, plus shared host planning types.

const std = @import("std");
const configs = @import("configs");
const device_info = @import("device_info");

pub const Source = configs.Source;
pub const AttnLaunch = configs.Launch;
pub const DeviceModule = configs.device_module.DeviceModule;
pub const LaunchMeta = configs.device_module.LaunchMeta;

pub const MemClass = device_info.MemClass;
pub const SmGen = device_info.SmGen;
pub const ArchResources = device_info.ArchResources;
pub const DeviceInfo = device_info.DeviceInfo;
pub const LaunchConfig = device_info.LaunchConfig;
pub const ceilDiv = device_info.ceilDiv;
pub const alignUp = device_info.alignUp;
pub const toU32 = device_info.toU32;
pub const toGridDim = device_info.toGridDim;
pub const chunkGrid = device_info.chunkGrid;
pub const isAligned = device_info.isAligned;

pub const AttnKernelKind = configs.attn.AttnKernelKind;
pub const AttnModuleEntry = struct {
    source: Source,
    head_dim: u32,
    variant_index: u16,
    name: [:0]const u8,
    variant_name: []const u8,
    launch: AttnLaunch,
    slots: [AttnKernelKind.count]?u16 = @splat(null),
};
pub const attn_module_count = configs.attn.modules.len;
pub const attn_modules = blk: {
    @setEvalBranchQuota(30_000_000);
    var entries: [attn_module_count]AttnModuleEntry = undefined;
    var i: usize = 0;
    for (configs.catalog.catalog_modules, 0..) |cm, idx| {
        if (cm.attention) |a| {
            entries[i] = .{ .source = a.source, .head_dim = a.head_dim, .variant_index = a.variant_index, .name = cm.device.name ++ "", .variant_name = a.variant_name, .launch = a.launch };
            for (cm.device.kernels, 0..) |k, j| entries[i].slots[@backingInt(k.Key.kind)] = device_modules[idx].kernel_start + @as(u16, @intCast(j));
            i += 1;
        }
    }
    break :blk entries;
};
pub fn findAttnModule(source: Source, head_dim: u32, variant_name: []const u8) ?u16 {
    for (attn_modules, 0..) |m, i| {
        if (m.source == source and m.head_dim == head_dim and std.mem.eql(u8, m.variant_name, variant_name)) {
            return @intCast(i);
        }
    }
    return null;
}

pub const DeviceModuleEntry = struct {
    name: [:0]const u8,
    arch: u32,
    kernel_start: u16,
    kernel_len: u16,
    is_attn: bool,
    has_profiling_zones: bool,
};

pub const DeviceKernelEntry = struct {
    module_idx: u16,
    name: [:0]const u8,
    arch: u32,
    launch: LaunchMeta,
};

pub const device_module_count: usize = configs.device_module.modules.len;

pub const device_kernel_count: usize = blk: {
    @setEvalBranchQuota(4_000_000);
    var total: usize = 0;
    for (configs.device_module.modules) |m| total += m.kernels.len;
    break :blk total;
};

pub const device_modules: [device_module_count]DeviceModuleEntry = blk: {
    @setEvalBranchQuota(4_000_000);
    var mods: [device_module_count]DeviceModuleEntry = undefined;
    var k_cursor: usize = 0;
    for (configs.catalog.catalog_modules, 0..) |cm, mi| {
        const m = cm.device;
        const has_zones = if (cm.attention != null) blk_z: {
            for (m.kernels) |k| if (k.Key.kind == .fwd) break :blk_z true;
            break :blk_z false;
        } else false;
        mods[mi] = .{
            .name = std.fmt.comptimePrint("{s}", .{m.name}),
            .arch = m.arch,
            .kernel_start = @intCast(k_cursor),
            .kernel_len = @intCast(m.kernels.len),
            .is_attn = cm.attention != null,
            .has_profiling_zones = has_zones,
        };
        k_cursor += m.kernels.len;
    }
    break :blk mods;
};

pub const device_kernels: [device_kernel_count]DeviceKernelEntry = blk: {
    @setEvalBranchQuota(4_000_000);
    var ks: [device_kernel_count]DeviceKernelEntry = undefined;
    var k_cursor: usize = 0;
    for (configs.device_module.modules, 0..) |m, mi| {
        for (m.kernels) |k| {
            ks[k_cursor] = .{
                .module_idx = @intCast(mi),
                .name = std.fmt.comptimePrint("{s}", .{k.Key.symbol}),
                .arch = m.arch,
                .launch = k.launch,
            };
            k_cursor += 1;
        }
    }
    break :blk ks;
};

pub const Slots = configs.device_module.Slots;
pub const slot = configs.device_module.slot;
pub fn metadata(k: anytype) DeviceKernelEntry {
    return device_kernels[@backingInt(k)];
}
pub const AttnFwdSlot = blk: {
    @setEvalBranchQuota(4000000);
    var names: [attn_modules.len][]const u8 = undefined;
    var ids: [attn_modules.len]u16 = undefined;
    var n: usize = 0;
    for (attn_modules) |m| {
        const id = m.slots[@backingInt(AttnKernelKind.fwd)] orelse continue;
        names[n] = m.name;
        ids[n] = id;
        n += 1;
    }
    break :blk @Enum(u16, .exhaustive, names[0..n], ids[0..n]);
};

comptime {
    @setEvalBranchQuota(40_000_000);
    // Every compiled device kernel has one typed slot, matching host ABI, and matching metadata.
    var id: u16 = 0;
    for (configs.device_module.modules) |m| {
        for (m.kernels) |k| {
            const s = slot(k.Key);
            std.debug.assert(@backingInt(s) == id);
            std.debug.assert(configs.device_module.HostArgsOf(@TypeOf(s)) == configs.kernel_abi.HostArgs(k.KernelAbi));
            const entry = metadata(s);
            std.debug.assert(std.mem.eql(u8, entry.name, k.Key.symbol));
            std.debug.assert(entry.arch == m.arch);
            std.debug.assert(std.meta.eql(entry.launch, k.launch));
            id += 1;
        }
    }
    std.debug.assert(device_kernels.len == id);

    // FlashAttention manifest PDL parity: SM90/SM100 dense/varlen enabled; SM80 and SM120 fwd disabled.
    for (attn_modules) |m| {
        switch (m.source) {
            .flash_fwd_sm90, .flash_fwd_sm100, .flash_bwd_sm90 => std.debug.assert(m.launch.pdl == 1),
            .flash_fwd_sm80, .flash_bwd_sm80, .flash_fwd_sm120 => std.debug.assert(m.launch.pdl == 0),
            else => {},
        }
    }

    // FlashAttention L2 swizzle policies: varlen rules leave block_order null and eligible variants cover all masks.
    const attn_sources = [_]configs.Source{
        .flash_fwd_sm80,  .flash_bwd_sm80,
        .flash_fwd_sm90,  .flash_bwd_sm90,
        .flash_fwd_sm100, .flash_bwd_sm100,
        .flash_fwd_sm120, .flash_bwd_sm120,
    };
    for (attn_sources) |src| {
        for (src.headDims()) |hd| {
            for (configs.variants(src, hd)) |v| {
                for (v.tiling.l2_swizzle) |rule| {
                    if (rule.varlen) std.debug.assert(rule.block_order == null);
                }
                const skip = v.specialization.split_kv or
                    (v.specialization.inter_sequence and (src == .flash_fwd_sm80)) or
                    (v.tiling.batch_major and v.specialization.inputs == .varlen);
                if (!skip) {
                    std.debug.assert(v.tiling.l2_swizzle.len > 0);
                    for (std.enums.values(configs.Mask)) |mask| {
                        var covered = false;
                        for (v.tiling.l2_swizzle) |rule| {
                            if (rule.masks.contains(mask)) {
                                if (v.specialization.inputs != .varlen or rule.varlen) {
                                    covered = true;
                                }
                            }
                        }
                        std.debug.assert(covered);
                    }
                }
            }
        }
    }
}
