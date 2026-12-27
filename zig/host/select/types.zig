//! Comptime kernel and module tables derived directly from `configs`, plus shared host planning types.

const std = @import("std");
const configs = @import("configs");

pub const Source = configs.Source;
pub const AttnLaunch = configs.Launch;
pub const OpsModule = configs.ops.Module;
pub const OpsLaunch = configs.ops.Launch;
pub const OpsFamily = configs.ops.Family;

pub const DeviceInfo = struct {
    device_id: i32,
    cc_major: u32,
    cc_minor: u32,
    sm_arch: u32, // cc_major * 10 + cc_minor (e.g. 80, 86, 89, 90, 100, 120)
    sm_count: u32,
    max_shared_mem_optin: u32,
    max_shared_mem_per_sm: u32,
    l2_cache_bytes: u32,
    has_tma: bool,

    pub fn synthetic(sm_arch: u32, sm_count: u32) DeviceInfo {
        const major = sm_arch / 10;
        const minor = sm_arch % 10;
        const smem: u32 = switch (major) {
            8 => if (minor == 0) 166912 else 101376,
            9 => 232448,
            10 => 232448,
            12 => 101376,
            else => 101376,
        };
        const l2: u32 = switch (major) {
            8 => if (minor == 9) 96 * 1024 * 1024 else 40 * 1024 * 1024,
            9 => 50 * 1024 * 1024,
            10 => 96 * 1024 * 1024,
            12 => 96 * 1024 * 1024,
            else => 40 * 1024 * 1024,
        };
        return .{
            .device_id = 0,
            .cc_major = major,
            .cc_minor = minor,
            .sm_arch = sm_arch,
            .sm_count = sm_count,
            .max_shared_mem_optin = smem,
            .max_shared_mem_per_sm = smem,
            .l2_cache_bytes = l2,
            .has_tma = sm_arch >= 90,
        };
    }
};

pub const LaunchConfig = struct {
    grid: [3]u32,
    block: [3]u32,
    cluster: [3]u32 = .{ 1, 1, 1 },
    shared_bytes: u32 = 0,
    pdl: bool = false,
};

pub const AttnKernelKind = enum(u8) {
    fwd = 0,
    fwd_prepare = 1,
    bwd = 2,
    bwd_dq = 3,
    bwd_preprocess = 4,
    bwd_postprocess = 5,
    bwd_fix_dk = 6,
    bwd_clear = 7,
    bwd_prepare = 8,
    inter_seq_transpose = 9,
    inter_seq_count = 10,
    inter_seq_block_table = 11,

    pub const count = 12;

    pub fn symbolName(self: AttnKernelKind) [*:0]const u8 {
        return switch (self) {
            .fwd => "flash_attn_fwd",
            .fwd_prepare => "flash_attn_fwd_prepare_varlen_num_blocks",
            .bwd => "flash_attn_bwd",
            .bwd_dq => "flash_attn_bwd_dq",
            .bwd_preprocess => "flash_attn_bwd_preprocess",
            .bwd_postprocess => "flash_attn_bwd_postprocess",
            .bwd_fix_dk => "flash_attn_bwd_fix_dk",
            .bwd_clear => "flash_attn_bwd_clear",
            .bwd_prepare => "flash_attn_bwd_prepare_varlen_num_blocks",
            .inter_seq_transpose => "inter_sequence_transpose",
            .inter_seq_count => "inter_sequence_count_visible_tokens",
            .inter_seq_block_table => "inter_sequence_block_table",
        };
    }

    pub fn usesDynamicSmem(self: AttnKernelKind) bool {
        return switch (self) {
            .fwd, .bwd, .bwd_dq => true,
            else => false,
        };
    }
};

pub const AttnModuleEntry = struct {
    source: Source,
    head_dim: u32,
    variant_index: u16,
    name: [:0]const u8,
    variant_name: []const u8,
    launch: AttnLaunch,
};

fn attnInstanceName(comptime source: Source, comptime variant: []const u8, comptime head_dim: u32) [:0]const u8 {
    return std.fmt.comptimePrint("{s}{s}_hd{d}", .{ @tagName(source), variant, head_dim });
}

pub const attn_module_count: usize = blk: {
    @setEvalBranchQuota(400_000);
    var total: usize = 0;
    for (std.enums.values(Source)) |source| {
        for (source.headDims()) |hd| {
            total += configs.variants(source, hd).len;
        }
    }
    break :blk total;
};

pub const attn_modules: [attn_module_count]AttnModuleEntry = blk: {
    @setEvalBranchQuota(400_000);
    var entries: [attn_module_count]AttnModuleEntry = undefined;
    var idx: usize = 0;
    for (std.enums.values(Source)) |source| {
        for (source.headDims()) |hd| {
            const vs = configs.variants(source, hd);
            for (0..vs.len) |vi| {
                const vname = vs[vi].specialization.name();
                entries[idx] = .{
                    .source = source,
                    .head_dim = hd,
                    .variant_index = @intCast(vi),
                    .name = attnInstanceName(source, vname, hd),
                    .variant_name = vname,
                    .launch = configs.launch(source, hd, vi),
                };
                idx += 1;
            }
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

pub const OpsModuleEntry = struct {
    name: [:0]const u8,
    arch: u32,
    family: OpsFamily,
    kernel_start: u16,
    kernel_len: u16,
};

pub const OpsKernelEntry = struct {
    module_idx: u16,
    name: [:0]const u8,
    arch: u32,
    family: OpsFamily,
    launch: OpsLaunch,
};

pub const ops_module_count: usize = configs.ops.modules.len;

pub const ops_kernel_count: usize = blk: {
    @setEvalBranchQuota(400_000);
    var total: usize = 0;
    for (configs.ops.modules) |m| total += m.kernels.len;
    break :blk total;
};

pub const ops_modules: [ops_module_count]OpsModuleEntry = blk: {
    @setEvalBranchQuota(400_000);
    var mods: [ops_module_count]OpsModuleEntry = undefined;
    var k_cursor: usize = 0;
    for (configs.ops.modules, 0..) |m, mi| {
        mods[mi] = .{
            .name = std.fmt.comptimePrint("{s}", .{m.name}),
            .arch = m.arch,
            .family = m.family,
            .kernel_start = @intCast(k_cursor),
            .kernel_len = @intCast(m.kernels.len),
        };
        k_cursor += m.kernels.len;
    }
    break :blk mods;
};

pub const ops_kernels: [ops_kernel_count]OpsKernelEntry = blk: {
    @setEvalBranchQuota(400_000);
    var ks: [ops_kernel_count]OpsKernelEntry = undefined;
    var k_cursor: usize = 0;
    for (configs.ops.modules, 0..) |m, mi| {
        for (m.kernels) |k| {
            ks[k_cursor] = .{
                .module_idx = @intCast(mi),
                .name = std.fmt.comptimePrint("{s}", .{k.name}),
                .arch = m.arch,
                .family = m.family,
                .launch = k.launch,
            };
            k_cursor += 1;
        }
    }
    break :blk ks;
};

/// Comptime kernel lookup by exact symbol name; fails compilation if the symbol does not exist.
pub fn opsKernelId(comptime symbol_name: []const u8) u16 {
    return comptime blk: {
        @setEvalBranchQuota(400_000);
        for (ops_kernels, 0..) |k, i| {
            if (std.mem.eql(u8, k.name, symbol_name)) break :blk @intCast(i);
        }
        @compileError("Unknown ops kernel symbol: " ++ symbol_name);
    };
}

pub fn ceilDiv(a: anytype, b: anytype) @TypeOf(a) {
    if (a == 0) return 0;
    return (a - 1) / b + 1;
}

pub fn alignUp(a: anytype, alignment: anytype) @TypeOf(a) {
    return ceilDiv(a, alignment) * alignment;
}

pub fn findOpsKernelByName(symbol_name: []const u8) ?u16 {
    for (ops_kernels, 0..) |k, i| {
        if (std.mem.eql(u8, k.name, symbol_name)) return @intCast(i);
    }
    return null;
}

pub fn toU32(v: u64) !u32 {
    if (v > std.math.maxInt(u32)) return error.DimensionOverflow;
    return @intCast(v);
}

pub fn toGridDim(v: u64) !u32 {
    if (v > std.math.maxInt(i32)) return error.GridDimOverflow;
    return @intCast(v);
}

pub fn isAligned(addr: u64, alignment: u64) bool {
    return addr % alignment == 0;
}
