//! Comptime kernel and module tables derived directly from `configs`, plus shared host planning types.

const std = @import("std");
const configs = @import("configs");

pub const Source = configs.Source;
pub const AttnLaunch = configs.Launch;
pub const OpsModule = configs.ops.Module;
pub const OpsLaunch = configs.ops.Launch;
pub const OpsFamily = configs.ops.Family;

pub const MemClass = enum { hbm, gddr };

/// SM generation identity for explicit per-generation resource and dispatch tables.
/// Devices within a generation share SM-level resources (warps, threads, blocks,
/// register file, shared memory, and ISA capabilities).
pub const SmGen = enum(u8) {
    sm80, // 80 (A100, A30)
    sm86, // 86, 87 (RTX 3090, A10, A40, Orin)
    sm89, // 89 (L4, L40S, RTX 4090, RTX 6000 Ada)
    sm90, // 90 (H100, H200)
    sm100, // 100, 103 (B200, B300, GB200)
    sm120, // 120, 121 (RTX 5090, RTX PRO 6000 Blackwell, DGX Spark)

    pub fn fromSmArch(sm_arch: u32) ?SmGen {
        return switch (sm_arch) {
            80 => .sm80,
            86, 87 => .sm86,
            89 => .sm89,
            90 => .sm90,
            100, 103 => .sm100,
            120, 121 => .sm120,
            else => if (sm_arch >= 120)
                .sm120
            else if (sm_arch >= 100)
                .sm100
            else if (sm_arch >= 90)
                .sm90
            else if (sm_arch >= 89)
                .sm89
            else if (sm_arch >= 86)
                .sm86
            else if (sm_arch >= 80)
                .sm80
            else
                null,
        };
    }

    pub fn resources(self: SmGen) ArchResources {
        return arch_resources[@backingInt(self)];
    }
};

pub const ArchResources = struct {
    max_warps_per_sm: u32,
    max_threads_per_sm: u32,
    max_blocks_per_sm: u32,
    regs_per_sm: u32,
    smem_per_sm: u32,
    smem_optin: u32,
    default_l2_bytes: u32,
    has_fp8: bool,
    has_tma: bool,
    has_pdl: bool,
    /// True only where hardware executes packed `f32x2` (SM100/SM103; SM120 scalarizes `f32x2`).
    has_f32x2: bool,
    has_tcgen05: bool,
    mem_class: MemClass,
    attn_std_arch: u32,
    attn_inter_seq_arch: u32,
    fused_proj_cluster_ctas: u32,
    fused_proj_tile_m_factor: u32,
    glu_b_map_rows: u32,
    qkv_b_map_rows: u32,

    /// Maximum resident CTAs per SM limited by threads/block and block-slot count.
    pub fn maxCtasForThreads(self: ArchResources, threads: u32) u32 {
        return @min(self.max_blocks_per_sm, self.max_threads_per_sm / @max(1, threads));
    }

    /// Dynamic shared memory (1 KiB hardware granularity) that caps resident CTAs/SM
    /// to `max_ctas` for streaming kernels with negligible static SMEM.
    pub fn smemCapForCtas(self: ArchResources, max_ctas: u32) u32 {
        if (max_ctas == 0) return 0;
        const raw = self.smem_per_sm / (max_ctas + 1) + 1;
        return @min(alignUp(raw, @as(u32, 1024)), self.smem_optin);
    }
};

const arch_resources = [_]ArchResources{
    // sm80 (Ampere datacenter: A100)
    .{
        .max_warps_per_sm = 64,
        .max_threads_per_sm = 2048,
        .max_blocks_per_sm = 32,
        .regs_per_sm = 65536,
        .smem_per_sm = 167936,
        .smem_optin = 166912,
        .default_l2_bytes = 40 * 1024 * 1024,
        .has_fp8 = false,
        .has_tma = false,
        .has_pdl = false,
        .has_f32x2 = false,
        .has_tcgen05 = false,
        .mem_class = .hbm,
        .attn_std_arch = 80,
        .attn_inter_seq_arch = 80,
        .fused_proj_cluster_ctas = 1,
        .fused_proj_tile_m_factor = 1,
        .glu_b_map_rows = 128,
        .qkv_b_map_rows = 256,
    },
    // sm86 (Ampere consumer/workstation: RTX 3090, A10, A40, Orin)
    .{
        .max_warps_per_sm = 48,
        .max_threads_per_sm = 1536,
        .max_blocks_per_sm = 16,
        .regs_per_sm = 65536,
        .smem_per_sm = 102400,
        .smem_optin = 101376,
        .default_l2_bytes = 6 * 1024 * 1024,
        .has_fp8 = false,
        .has_tma = false,
        .has_pdl = false,
        .has_f32x2 = false,
        .has_tcgen05 = false,
        .mem_class = .gddr,
        .attn_std_arch = 80,
        .attn_inter_seq_arch = 80,
        .fused_proj_cluster_ctas = 1,
        .fused_proj_tile_m_factor = 1,
        .glu_b_map_rows = 128,
        .qkv_b_map_rows = 256,
    },
    // sm89 (Ada Lovelace: L4, L40S, RTX 4090, RTX 6000 Ada)
    .{
        .max_warps_per_sm = 48,
        .max_threads_per_sm = 1536,
        .max_blocks_per_sm = 24,
        .regs_per_sm = 65536,
        .smem_per_sm = 102400,
        .smem_optin = 101376,
        .default_l2_bytes = 96 * 1024 * 1024,
        .has_fp8 = true,
        .has_tma = false,
        .has_pdl = false,
        .has_f32x2 = false,
        .has_tcgen05 = false,
        .mem_class = .gddr,
        .attn_std_arch = 80,
        .attn_inter_seq_arch = 80,
        .fused_proj_cluster_ctas = 1,
        .fused_proj_tile_m_factor = 1,
        .glu_b_map_rows = 128,
        .qkv_b_map_rows = 256,
    },
    // sm90 (Hopper: H100, H200)
    .{
        .max_warps_per_sm = 64,
        .max_threads_per_sm = 2048,
        .max_blocks_per_sm = 32,
        .regs_per_sm = 65536,
        .smem_per_sm = 233472,
        .smem_optin = 232448,
        .default_l2_bytes = 50 * 1024 * 1024,
        .has_fp8 = true,
        .has_tma = true,
        .has_pdl = true,
        .has_f32x2 = false,
        .has_tcgen05 = false,
        .mem_class = .hbm,
        .attn_std_arch = 90,
        .attn_inter_seq_arch = 90,
        .fused_proj_cluster_ctas = 2,
        .fused_proj_tile_m_factor = 2,
        .glu_b_map_rows = 128,
        .qkv_b_map_rows = 256,
    },
    // sm100 (Blackwell datacenter: B200, B300, GB200)
    .{
        .max_warps_per_sm = 64,
        .max_threads_per_sm = 2048,
        .max_blocks_per_sm = 32,
        .regs_per_sm = 65536,
        .smem_per_sm = 233472,
        .smem_optin = 232448,
        .default_l2_bytes = 126 * 1024 * 1024,
        .has_fp8 = true,
        .has_tma = true,
        .has_pdl = true,
        .has_f32x2 = true,
        .has_tcgen05 = true,
        .mem_class = .hbm,
        .attn_std_arch = 100,
        .attn_inter_seq_arch = 100,
        .fused_proj_cluster_ctas = 2,
        .fused_proj_tile_m_factor = 1,
        .glu_b_map_rows = 128,
        .qkv_b_map_rows = 128,
    },
    // sm120 (Blackwell workstation/consumer: RTX 5090, RTX PRO 6000 Blackwell, DGX Spark)
    .{
        .max_warps_per_sm = 48,
        .max_threads_per_sm = 1536,
        .max_blocks_per_sm = 24,
        .regs_per_sm = 65536,
        .smem_per_sm = 102400,
        .smem_optin = 101376,
        .default_l2_bytes = 96 * 1024 * 1024,
        .has_fp8 = true,
        .has_tma = true,
        .has_pdl = true,
        .has_f32x2 = false,
        .has_tcgen05 = false,
        .mem_class = .gddr,
        .attn_std_arch = 120,
        .attn_inter_seq_arch = 80,
        .fused_proj_cluster_ctas = 1,
        .fused_proj_tile_m_factor = 1,
        .glu_b_map_rows = 32,
        .qkv_b_map_rows = 256,
    },
};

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
    /// True when FP8 `QMMA.16832.F32` executes at full Tensor Core rate (workstation/datacenter `sm_89` and `sm_90+`).
    /// False on consumer GeForce `sm_89` where `QMMA.F32` is half-rate relative to `QMMA.F16`.
    fp8_f32_full_rate: bool = true,

    pub fn smGen(self: DeviceInfo) ?SmGen {
        return SmGen.fromSmArch(self.sm_arch);
    }

    pub fn resources(self: DeviceInfo) ?ArchResources {
        const gen = self.smGen() orelse return null;
        return gen.resources();
    }

    /// True only for exact Hopper `sm_90a` devices (architecture-accelerated WGMMA/TMA).
    pub fn isSm90a(self: DeviceInfo) bool {
        return self.cc_major == 9 and self.cc_minor == 0;
    }

    pub fn synthetic(sm_arch: u32, sm_count: u32) DeviceInfo {
        return syntheticWithRate(sm_arch, sm_count, true);
    }

    pub fn syntheticWithRate(sm_arch: u32, sm_count: u32, fp8_f32_full_rate: bool) DeviceInfo {
        const major = sm_arch / 10;
        const minor = sm_arch % 10;
        const res_opt = SmGen.fromSmArch(sm_arch);
        const smem_optin: u32 = if (res_opt) |g| g.resources().smem_optin else 101376;
        const smem_per_sm: u32 = if (res_opt) |g| g.resources().smem_per_sm else 102400;
        const l2: u32 = if (res_opt) |g| g.resources().default_l2_bytes else 40 * 1024 * 1024;
        const has_tma: bool = if (res_opt) |g| g.resources().has_tma else false;
        return .{
            .device_id = 0,
            .cc_major = major,
            .cc_minor = minor,
            .sm_arch = sm_arch,
            .sm_count = sm_count,
            .max_shared_mem_optin = smem_optin,
            .max_shared_mem_per_sm = smem_per_sm,
            .l2_cache_bytes = l2,
            .has_tma = has_tma,
            .fp8_f32_full_rate = fp8_f32_full_rate,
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
    abi: configs.ops.abi.Kind,
    arch: u32,
    family: OpsFamily,
    launch: OpsLaunch,
};

pub const ops_module_count: usize = configs.ops.modules.len;

pub const ops_kernel_count: usize = blk: {
    @setEvalBranchQuota(4_000_000);
    var total: usize = 0;
    for (configs.ops.modules) |m| total += m.kernels.len;
    break :blk total;
};

pub const ops_modules: [ops_module_count]OpsModuleEntry = blk: {
    @setEvalBranchQuota(4_000_000);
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
    @setEvalBranchQuota(4_000_000);
    var ks: [ops_kernel_count]OpsKernelEntry = undefined;
    var k_cursor: usize = 0;
    for (configs.ops.modules, 0..) |m, mi| {
        for (m.kernels) |k| {
            ks[k_cursor] = .{
                .module_idx = @intCast(mi),
                .name = std.fmt.comptimePrint("{s}", .{k.name}),
                .abi = k.abi,
                .arch = m.arch,
                .family = m.family,
                .launch = k.launch,
            };
            k_cursor += 1;
        }
    }
    break :blk ks;
};

/// Branded handle to an operator kernel whose host-to-device argument contract is `Args`.
/// Can only be minted from `configs.ops` via `kernel(source, name)` so host launchers cannot
/// pass a mismatched ABI struct or an unrelated kernel.
pub fn Kernel(comptime Args: type) type {
    const expected = comptime configs.ops.abi.Kind.of(Args);
    return struct {
        id: u16,

        pub const Abi = Args;
        pub const abi_kind = expected;

        pub inline fn entry(self: @This()) OpsKernelEntry {
            return ops_kernels[self.id];
        }

        pub inline fn launch(self: @This()) OpsLaunch {
            return ops_kernels[self.id].launch;
        }

        pub inline fn name(self: @This()) [:0]const u8 {
            return ops_kernels[self.id].name;
        }
    };
}

/// Resolves a kernel within one `configs.ops.Source` and returns a handle branded with the
/// kernel's authoritative ABI struct from `configs.ops`.
pub fn kernel(
    comptime source: configs.ops.Source,
    comptime symbol_name: []const u8,
) Kernel(configs.ops.findInSource(source, symbol_name).abi.Struct()) {
    const found = comptime configs.ops.findInSource(source, symbol_name);
    return .{ .id = found.index };
}

pub fn ceilDiv(a: anytype, b: anytype) @TypeOf(a) {
    if (a == 0) return 0;
    return (a - 1) / b + 1;
}

pub fn alignUp(a: anytype, alignment: anytype) @TypeOf(a) {
    return ceilDiv(a, alignment) * alignment;
}

pub fn toU32(v: u64) !u32 {
    if (v > std.math.maxInt(u32)) return error.DimensionOverflow;
    return @intCast(v);
}

pub fn toGridDim(v: u64) !u32 {
    if (v > std.math.maxInt(i32)) return error.GridDimOverflow;
    return @intCast(v);
}

/// Linear kernels divide a u32 chunk index. Validate before rounding the grid up.
pub fn chunkGrid(chunks: u64, threads: u32) !u32 {
    if (chunks > std.math.maxInt(u32)) return error.GridDimOverflow;
    return toGridDim(ceilDiv(chunks, threads));
}

pub fn isAligned(addr: u64, alignment: u64) bool {
    return addr % alignment == 0;
}
