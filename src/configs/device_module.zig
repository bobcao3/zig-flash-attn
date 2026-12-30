//! Host-only global kernel inventory with dense `u16` IDs, `O(K)` comptime validation,
//! and `O(1)` open-addressed comptime lookup tables for specialization keys and host ABI slot enums.
//! Never imported by device kernels.

const std = @import("std");
const kernel_abi = @import("kernel_abi.zig");
const spec = @import("device_spec.zig");
const catalog = @import("catalog.zig");

pub const sm = spec.sm;
pub const packed_float = spec.packed_float;
pub const TensorMap = spec.TensorMap;
pub const ScaleFormat = spec.ScaleFormat;
pub const Activation = spec.Activation;
pub const Fp8Format = spec.Fp8Format;
pub const GluActivation = spec.GluActivation;
pub const LaunchMeta = spec.LaunchMeta;
pub const max_kernels_per_module = spec.max_kernels_per_module;
pub const BlockPolicy = spec.BlockPolicy;
pub const KernelSpec = spec.KernelSpec;
pub const DeviceImport = spec.DeviceImport;
pub const DeviceModule = spec.DeviceModule;
pub const hw = spec.hw;
pub const async_hw = spec.async_hw;
pub const wgmma = spec.wgmma;
pub const tcgen05 = spec.tcgen05;
pub const mma120 = spec.mma120;
pub const ptxTarget = spec.ptxTarget;
pub const isPtxTarget = spec.isPtxTarget;
pub const targetSmSuffix = spec.targetSmSuffix;
pub const ptxCpu = spec.ptxCpu;
pub const ownCpu = spec.ownCpu;
pub const cubinTargets = spec.cubinTargets;
pub const defaultTargets = spec.defaultTargets;

fn hashBytes(bytes: []const u8) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

fn mixHash(h: u64, x: u64) u64 {
    return (h ^ x) *% 0x100000001b3;
}

fn hashHostType(comptime H: type) u64 {
    const info = @typeInfo(H).@"struct";
    var h: u64 = 0xcbf29ce484222325 ^ @as(u64, info.field_names.len);
    for (info.field_names, info.field_types) |name, F| {
        h = mixHash(h, hashBytes(name));
        h = mixHash(h, hashBytes(@typeName(F)));
    }
    return h;
}

fn tableCap(comptime count: usize) usize {
    var cap: usize = 16;
    while (cap < count * 2 + 1) cap *= 2;
    return cap;
}

fn extractDevice(comptime entry: anytype) DeviceModule {
    return if (@TypeOf(entry) == catalog.CatalogModule) entry.device else entry;
}

fn isAttnEntry(comptime entry: anytype) bool {
    return if (@TypeOf(entry) == catalog.CatalogModule) entry.attention != null else false;
}

/// Validates a slice of `DeviceModule` or `catalog.CatalogModule` in `O(K)` comptime work
/// using open-addressed hash tables with exact Zig type and string equality on probe.
/// Preserves global symbol uniqueness for non-attention modules and per-module symbol uniqueness
/// for attention modules.
pub fn validate(comptime ms: anytype) void {
    comptime {
        @setEvalBranchQuota(40_000_000);
        var total_k: usize = 0;
        var non_attn_k: usize = 0;
        for (ms) |entry| {
            const dev = extractDevice(entry);
            if (dev.kernels.len == 0) @compileError("empty device module " ++ dev.name);
            if (dev.kernels.len > max_kernels_per_module) @compileError("more than 16 kernels in module " ++ dev.name);
            total_k += dev.kernels.len;
            if (!isAttnEntry(entry)) non_attn_k += dev.kernels.len;
        }

        const mod_cap = tableCap(ms.len);
        const mod_mask = mod_cap - 1;
        var mod_names: [mod_cap]?[]const u8 = @splat(null);

        const key_cap = tableCap(total_k);
        const key_mask = key_cap - 1;
        var seen_keys: [key_cap]?type = @splat(null);

        const sym_cap = tableCap(non_attn_k);
        const sym_mask = sym_cap - 1;
        var non_attn_syms: [sym_cap]?[]const u8 = @splat(null);

        for (ms) |entry| {
            const dev = extractDevice(entry);
            const is_attn = isAttnEntry(entry);

            var mi: usize = @truncate(hashBytes(dev.name) & mod_mask);
            while (mod_names[mi]) |existing| {
                if (std.mem.eql(u8, existing, dev.name)) @compileError("duplicate device module");
                mi = (mi + 1) & mod_mask;
            }
            mod_names[mi] = dev.name;

            for (dev.kernels, 0..) |k, j| {
                if (k.block != .unspecified and k.launch.threads == 0) {
                    @compileError("zero threads for explicit block policy in " ++ dev.name);
                }
                kernel_abi.validate(k.KernelAbi);

                var ki: usize = @truncate(hashBytes(@typeName(k.Key)) & key_mask);
                while (seen_keys[ki]) |existing| {
                    if (existing == k.Key) @compileError("duplicate specialization key");
                    ki = (ki + 1) & key_mask;
                }
                seen_keys[ki] = k.Key;

                if (is_attn) {
                    for (dev.kernels[0..j]) |other| {
                        if (std.mem.eql(u8, k.Key.symbol, other.Key.symbol)) {
                            @compileError("duplicate kernel symbol");
                        }
                    }
                } else {
                    var si: usize = @truncate(hashBytes(k.Key.symbol) & sym_mask);
                    while (non_attn_syms[si]) |existing| {
                        if (std.mem.eql(u8, existing, k.Key.symbol)) {
                            @compileError("duplicate kernel symbol");
                        }
                        si = (si + 1) & sym_mask;
                    }
                    non_attn_syms[si] = k.Key.symbol;
                }
            }
        }
    }
}

pub const modules = catalog.modules;
pub const catalog_modules = catalog.catalog_modules;

const total_kernels: usize = blk: {
    var n: usize = 0;
    for (modules) |m| n += m.kernels.len;
    break :blk n;
};

const FlatKernel = struct {
    spec: KernelSpec,
    module_name: []const u8,
};

const flat_kernels: [total_kernels]FlatKernel = blk: {
    @setEvalBranchQuota(10_000_000);
    var out: [total_kernels]FlatKernel = undefined;
    var i: usize = 0;
    for (modules) |m| {
        for (m.kernels) |k| {
            out[i] = .{ .spec = k, .module_name = m.name };
            i += 1;
        }
    }
    break :blk out;
};

const key_table_cap: usize = tableCap(total_kernels);

const key_index_table: [key_table_cap]?u16 = blk: {
    @setEvalBranchQuota(20_000_000);
    const mask = key_table_cap - 1;
    var table: [key_table_cap]?u16 = @splat(null);
    for (flat_kernels, 0..) |fk, id| {
        var pos: usize = @truncate(hashBytes(@typeName(fk.spec.Key)) & mask);
        while (table[pos] != null) : (pos = (pos + 1) & mask) {}
        table[pos] = @intCast(id);
    }
    break :blk table;
};

const HostGroup = struct {
    Host: type,
    start: u16,
    len: u16,
};

const HostAbiIndex = struct {
    group_count: usize,
    table_cap: usize,
    groups: []const HostGroup,
    table: []const ?u16,
    member_ids: [total_kernels]u16,
};

const host_abi_groups: HostAbiIndex = blk: {
    @setEvalBranchQuota(40_000_000);
    var kernel_abis: [total_kernels]type = undefined;
    for (flat_kernels, 0..) |fk, id| {
        kernel_abis[id] = kernel_abi.HostArgs(fk.spec.KernelAbi);
    }

    const cap = tableCap(total_kernels);
    const mask = cap - 1;
    var table: [cap]?u16 = @splat(null);
    var group_types: [total_kernels]type = undefined;
    var group_counts: [total_kernels]u16 = @splat(0);
    var kernel_group: [total_kernels]u16 = undefined;
    var num_groups: usize = 0;

    for (kernel_abis, 0..) |H, id| {
        var pos: usize = @truncate(hashHostType(H) & mask);
        const g: u16 = while (table[pos]) |existing_g| {
            if (group_types[existing_g] == H) break existing_g;
            pos = (pos + 1) & mask;
        } else new_g: {
            const ng: u16 = @intCast(num_groups);
            group_types[ng] = H;
            table[pos] = ng;
            num_groups += 1;
            break :new_g ng;
        };
        kernel_group[id] = g;
        group_counts[g] += 1;
    }

    var groups: [num_groups]HostGroup = undefined;
    var cursors: [num_groups]u16 = undefined;
    var offset: u16 = 0;
    for (0..num_groups) |g| {
        groups[g] = .{
            .Host = group_types[g],
            .start = offset,
            .len = group_counts[g],
        };
        cursors[g] = offset;
        offset += group_counts[g];
    }

    var members: [total_kernels]u16 = undefined;
    for (kernel_group, 0..) |g, id| {
        members[cursors[g]] = @intCast(id);
        cursors[g] += 1;
    }

    const final_groups = groups;
    const final_table = table;
    break :blk .{
        .group_count = num_groups,
        .table_cap = cap,
        .groups = &final_groups,
        .table = &final_table,
        .member_ids = members,
    };
};

fn findHostGroup(comptime TargetHost: type) ?HostGroup {
    comptime {
        const mask = host_abi_groups.table_cap - 1;
        var pos: usize = @truncate(hashHostType(TargetHost) & mask);
        while (host_abi_groups.table[pos]) |g| {
            const group = host_abi_groups.groups[g];
            if (group.Host == TargetHost) return group;
            pos = (pos + 1) & mask;
        }
        return null;
    }
}

fn SlotsForHost(comptime TargetHost: type) type {
    comptime {
        @setEvalBranchQuota(4_000_000);
        const group = findHostGroup(TargetHost) orelse return @Enum(u16, .exhaustive, &.{}, &.{});
        const ids = host_abi_groups.member_ids[group.start .. group.start + group.len];
        var names: [group.len][]const u8 = undefined;
        for (ids, 0..) |id, i| {
            const fk = flat_kernels[id];
            names[i] = fk.module_name ++ "." ++ fk.spec.Key.symbol;
        }
        return @Enum(u16, .exhaustive, &names, ids);
    }
}

/// The enum values are global kernel IDs. A slot can only name an entry
/// whose host parameter ABI matches P, even when symbols repeat across cubins
/// or specializations differ in device pointer element types.
pub fn Slots(comptime P: type) type {
    return SlotsForHost(kernel_abi.HostArgs(P));
}

pub fn byId(comptime id: u16) KernelSpec {
    return flat_kernels[id].spec;
}

pub fn HostArgsOf(comptime S: type) type {
    comptime {
        if (@typeInfo(S) != .@"enum") @compileError("invalid kernel slot");
        const vals = std.enums.values(S);
        if (vals.len == 0) @compileError("invalid kernel slot");
        const H = kernel_abi.HostArgs(byId(@backingInt(vals[0])).KernelAbi);
        if (S != SlotsForHost(H)) @compileError("invalid kernel slot");
        return H;
    }
}

fn index(comptime Key: type) u16 {
    comptime {
        const mask = key_table_cap - 1;
        var pos: usize = @truncate(hashBytes(@typeName(Key)) & mask);
        while (key_index_table[pos]) |id| {
            if (flat_kernels[id].spec.Key == Key) return id;
            pos = (pos + 1) & mask;
        }
        @compileError("absent specialization key");
    }
}

pub fn slot(comptime Key: type) Slots(byId(index(Key)).KernelAbi) {
    return @fromBackingInt(@intCast(comptime index(Key)));
}
