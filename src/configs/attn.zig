const std = @import("std");
pub const device_spec = @import("device_spec.zig");
pub const kernel_abi = @import("kernel_abi.zig");
pub const smem_layout = @import("smem_layout.zig");
pub const tile_order = @import("tile_order.zig");
pub const profiling = @import("profiling.zig").enabled;

pub const policy = @import("policy.zig");
pub const tiling = @import("attn/tiling.zig");
pub const types = @import("attn/types.zig");
pub const sm80 = @import("attn/sm80.zig");
pub const sm90 = @import("attn/sm90.zig");
pub const sm100 = @import("attn/sm100.zig");
pub const sm120 = @import("attn/sm120.zig");
pub const inter_sequence = @import("attn/inter_sequence.zig");

const spec = device_spec;
const Variants = policy.Variants;

pub const warps_per_warp_group = tiling.warps_per_warp_group;
pub const registers_per_cta = tiling.registers_per_cta;
pub const head_dims = tiling.head_dims;
pub const maxRegistersPerThread = tiling.maxRegistersPerThread;
pub const chunk_bytes = smem_layout.chunk_bytes;
pub const chunk_elements = smem_layout.chunk_elements;
pub const element_bytes = smem_layout.element_bytes;
pub const rowSwizzleBytes = smem_layout.rowSwizzleBytes;
pub const pitchChunks = smem_layout.pitchChunks;
pub const swizzleBytes = smem_layout.swizzleBytes;
pub const wgmmaSwizzleBytes = smem_layout.wgmmaSwizzleBytes;
pub const boxChunks = smem_layout.boxChunks;

pub const SchedulingMode = policy.SchedulingMode;
pub const Mask = policy.Mask;
pub const BlockOrder = policy.BlockOrder;
pub const Ex2EmulationPlacement = policy.Ex2EmulationPlacement;
pub const Inputs = policy.Inputs;
pub const SequenceLimits = policy.SequenceLimits;
pub const Specialization = policy.Specialization;
pub const Variant = policy.Variant;
pub const L2SwizzleRule = policy.L2SwizzleRule;
pub const L2SwizzlePolicy = policy.L2SwizzlePolicy;
pub const inter_sequence_head_dims = policy.inter_sequence_head_dims;
pub const inter_sequence_splits = policy.inter_sequence_splits;

pub const Sm80BwdSchedule = sm80.Sm80BwdSchedule;
pub const Sm80FwdTiling = sm80.Sm80FwdTiling;
pub const Sm80BwdTiling = sm80.Sm80BwdTiling;
pub const forwardSm80 = sm80.forwardSm80;
pub const forwardSm80SmallTiles = sm80.forwardSm80SmallTiles;
pub const forwardSm80Variants = sm80.forwardSm80Variants;
pub const backwardSm80 = sm80.backwardSm80;
pub const backwardSm80SmallTiles = sm80.backwardSm80SmallTiles;
pub const backwardSm80Variants = sm80.backwardSm80Variants;

pub const backwardSm120 = sm120.backwardSm120;
pub const backwardSm120Variants = sm120.backwardSm120Variants;
pub const forwardSm120Variants = sm120.forwardSm120Variants;

pub const registerRequirements = sm90.registerRequirements;
pub const Sm90FwdTiling = sm90.Sm90FwdTiling;
pub const Sm90BwdTiling = sm90.Sm90BwdTiling;
pub const forwardSm90 = sm90.forwardSm90;
pub const forwardSm90Bounded = sm90.forwardSm90Bounded;
pub const forwardSm90Variants = sm90.forwardSm90Variants;
pub const backwardSm90 = sm90.backwardSm90;
pub const backwardSm90Variants = sm90.backwardSm90Variants;

pub const Sm100FwdTiling = sm100.Sm100FwdTiling;
pub const Sm100BwdTiling = sm100.Sm100BwdTiling;
pub const forwardSm100 = sm100.forwardSm100;
pub const forwardSm100OneQueryStage = sm100.forwardSm100OneQueryStage;
pub const forwardSm100Bounded = sm100.forwardSm100Bounded;
pub const forwardSm100Variants = sm100.forwardSm100Variants;
pub const backwardSm100 = sm100.backwardSm100;
pub const backwardSm100Variants = sm100.backwardSm100Variants;

pub const inter_sequence_persistent = inter_sequence.inter_sequence_persistent;
pub const PersistentTiling = inter_sequence.PersistentTiling;
pub const inter_sequence_sm120 = inter_sequence.inter_sequence_sm120;
pub const PersistentSm120Tiling = inter_sequence.PersistentSm120Tiling;
pub const inter_sequence_sm90 = inter_sequence.inter_sequence_sm90;
pub const PersistentSm90Tiling = inter_sequence.PersistentSm90Tiling;
pub const inter_sequence_sm100 = inter_sequence.inter_sequence_sm100;
pub const PersistentSm100Tiling = inter_sequence.PersistentSm100Tiling;

pub const KernelFamily = types.KernelFamily;
pub const Source = types.Source;
pub const Launch = types.Launch;
pub const AttnKernelKind = types.AttnKernelKind;
pub const Instance = types.Instance;

pub fn Tiling(comptime source: Source) type {
    return switch (source) {
        .flash_fwd_sm80, .flash_fwd_sm120 => sm80.Sm80FwdTiling,
        .flash_fwd_persistent_sm80 => inter_sequence.PersistentTiling,
        .flash_bwd_sm80, .flash_bwd_sm120 => sm80.Sm80BwdTiling,
        .flash_fwd_sm90 => sm90.Sm90FwdTiling,
        .flash_bwd_sm90 => sm90.Sm90BwdTiling,
        .flash_fwd_sm100 => sm100.Sm100FwdTiling,
        .flash_bwd_sm100 => sm100.Sm100BwdTiling,
        .flash_fwd_persistent_sm120 => inter_sequence.PersistentSm120Tiling,
        .flash_fwd_persistent_sm90 => inter_sequence.PersistentSm90Tiling,
        .flash_fwd_persistent_sm100 => inter_sequence.PersistentSm100Tiling,
    };
}

pub fn variants(comptime source: Source, comptime head_dim: u32) Variants(Tiling(source)) {
    const list = comptime switch (source) {
        .flash_fwd_sm80 => sm80.forwardSm80Variants(head_dim),
        .flash_fwd_persistent_sm80 => inter_sequence.persistentVariants(head_dim),
        .flash_bwd_sm80 => sm80.backwardSm80Variants(head_dim),
        .flash_fwd_sm120 => sm120.forwardSm120Variants(head_dim),
        .flash_fwd_sm90 => sm90.forwardSm90Variants(head_dim),
        .flash_bwd_sm90 => sm90.backwardSm90Variants(head_dim),
        .flash_fwd_sm100 => sm100.forwardSm100Variants(head_dim),
        .flash_bwd_sm100 => sm100.backwardSm100Variants(head_dim),
        .flash_bwd_sm120 => sm120.backwardSm120Variants(head_dim),
        .flash_fwd_persistent_sm120 => inter_sequence.PersistentSm120Tiling.variants(head_dim),
        .flash_fwd_persistent_sm90 => inter_sequence.PersistentSm90Tiling.variants(head_dim),
        .flash_fwd_persistent_sm100 => inter_sequence.PersistentSm100Tiling.variants(head_dim),
    };
    comptime {
        @setEvalBranchQuota(2_000_000);
        var unrestricted = 0;
        for (list, 0..) |variant, index| {
            if (variant.specialization.name().len == 0) unrestricted += 1;
            for (list[0..index]) |earlier| if (std.mem.eql(
                u8,
                earlier.specialization.name(),
                variant.specialization.name(),
            )) @compileError("two variants share the name " ++ variant.specialization.name());
        }
        if (unrestricted != 1) @compileError("a source needs one variant without conditions");
    }
    return list;
}

pub fn launch(comptime source: Source, comptime head_dim: u32, comptime index: usize) Launch {
    const variant = comptime variants(source, head_dim)[index];
    const tile = variant.tiling;
    const specialization = variant.specialization;
    const limits = specialization.limits;
    const cta_tiler = source == .flash_fwd_sm100;
    var result: Launch = .{
        .threads = tile.threads(),
        .shared_bytes = tile.sharedBytes(),
        .block_m = if (cta_tiler) tile.ctaTilerM() else tile.block_m,
        .block_n = if (cta_tiler) tile.block_n / tile.clusterCtas() else tile.block_n,
        .scheduling_mode = tile.scheduling_mode,
        .scheduler_metadata = @intFromBool(specialization.scheduler_metadata),
        .pack_gqa = @intFromBool(specialization.pack_gqa),
        .head_split = @intFromBool(specialization.head_split),
        .min_seqlen_q = limits.min_seqlen_q,
        .max_seqlen_q = limits.max_seqlen_q,
        .max_seqlen_k = limits.max_seqlen_k,
        .max_window_size = limits.max_window_size,
        .two_sided_window = @intFromBool(limits.two_sided_window),
        .inputs = specialization.inputs,
        .grouped = @intFromBool(specialization.grouped),
        .inter_sequence = @intFromBool(specialization.inter_sequence),
        .split_kv = @intFromBool(specialization.split_kv),
        .arch = source.arch(),
    };
    var masks = limits.masks.iterator();
    while (masks.next()) |mask| result.masks |= @as(u32, 1) << @backingInt(mask);
    switch (source) {
        .flash_fwd_sm80, .flash_fwd_persistent_sm80 => {},
        .flash_bwd_sm80 => result.shared_bytes = tile.schedule.sharedBytes(tile),
        .flash_fwd_sm120, .flash_bwd_sm120 => {
            const pitch = tile.rowPitchChunks();
            const swizzle_bytes = smem_layout.swizzleBytes(pitch);
            result.box_columns = smem_layout.boxChunks(pitch, swizzle_bytes) * smem_layout.chunk_elements;
            result.swizzle_bytes = smem_layout.swizzleBytes(tile.rowChunks());
        },
        else => {
            result.box_columns = tile.boxColumns();
            result.swizzle_bytes = tile.swizzleBytes();
        },
    }
    switch (source) {
        .flash_bwd_sm120 => {
            result.dq_accum_box_rows =
                if (tile.bulk_reduce) sm80.Sm80BwdTiling.dq_accum_box_rows else 0;
            result.bulk_reduce = @intFromBool(tile.bulk_reduce);
            result.dq_accum_box_columns = if (tile.bulk_reduce) tile.dqAccumBoxColumns() else 0;
            result.pdl = @intFromBool(tile.pdl);
        },
        .flash_fwd_sm90 => result.pdl = 1,
        .flash_fwd_persistent_sm120, .flash_fwd_persistent_sm90 => {
            result.q_box_rows = inter_sequence.inter_sequence_sm120.slot_rows;
            result.pdl = 1;
        },
        .flash_fwd_persistent_sm100 => {
            result.q_box_rows = tile.forward().m_block_size;
            result.pdl = 1;
        },
        .flash_bwd_sm90 => {
            result.bulk_reduce = 1;
            result.dq_accum_box_columns = sm90.Sm90BwdTiling.dq_accum_box_columns;
            result.pdl = 1;
            result.min_qhead_per_split = 2;
            result.dq_accum_interleave = 1;
            result.max_qhead_splits = 8;
            result.qhead_split_bounded_only = 1;
            result.qhead_split_by_waves = 1;
        },
        .flash_fwd_sm100 => {
            result.grid_per_tile_when_windowed = 1;
            result.q_box_rows = tile.m_block_size;
            result.cluster_ctas = if (tile.use_2cta_instrs) tile.clusterCtas() else 0;
            result.pdl = 1;
        },
        .flash_bwd_sm100 => {
            const separate_dq = tile.dq_block_m != 0;
            result.dq_accum_box_rows = if (tile.use_2cta_instrs) tile.block_m / 2 else 0;
            result.bulk_reduce = @intFromBool(!separate_dq);
            result.cluster_ctas = if (!separate_dq and !tile.use_2cta_instrs) 0 else 2;
            result.dq_block_m = tile.dq_block_m;
            result.dq_accum_box_columns = if (separate_dq) 0 else sm100.Sm100BwdTiling.dq_reduce_ncol;
            result.pdl = @intFromBool(tile.pdl);
            result.min_qhead_per_split = if (separate_dq) 0 else tile.min_qhead_per_split;
            result.max_qhead_splits = if (!separate_dq and !tile.use_2cta_instrs) 2 else 0;
            result.dkv_box_rows = if (tile.use_tma_store) sm100.Sm100BwdTiling.dkv_box_rows else 0;
        },
        else => {},
    }
    return result;
}

const attn_pkg = spec.DeviceImport{
    .name = "attn",
    .path = "src/attn/root.zig",
    .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw },
};

const attn_bwd_aux_pkg = spec.DeviceImport{
    .name = "attn_bwd_aux",
    .path = "src/attn/bwd_aux/root.zig",
    .imports = &[_]spec.DeviceImport{ spec.hw, attn_pkg },
};

const attn_inter_seq_pkg = spec.DeviceImport{
    .name = "attn_inter_seq",
    .path = "src/attn/inter_seq/root.zig",
    .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, attn_pkg },
};

const mma_sync_fwd_pkg = spec.DeviceImport{
    .name = "mma_sync_fwd",
    .path = "src/kernels/attn/mma_sync/fwd.zig",
    .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, attn_pkg },
};

const mma_sync_bwd_pkg = spec.DeviceImport{
    .name = "mma_sync_bwd",
    .path = "src/kernels/attn/mma_sync/bwd.zig",
    .imports = &[_]spec.DeviceImport{ spec.hw, attn_pkg },
};

const mma_sync_tma_storage_pkg = spec.DeviceImport{
    .name = "mma_sync_tma_storage",
    .path = "src/kernels/attn/mma_sync/tma_storage.zig",
    .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, attn_pkg },
};

const tcgen05_f32x2_pkg = spec.DeviceImport{
    .name = "f32x2",
    .path = "src/kernels/attn/tcgen05/f32x2.zig",
    .imports = &[_]spec.DeviceImport{ spec.hw, attn_pkg },
};

const tcgen05_bwd_dkdv_pkg = spec.DeviceImport{
    .name = "tcgen05_bwd_dkdv",
    .path = "src/kernels/attn/tcgen05/bwd_dkdv.zig",
    .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, spec.tcgen05, attn_pkg, tcgen05_f32x2_pkg },
};

const tcgen05_bwd_dq_pkg = spec.DeviceImport{
    .name = "tcgen05_bwd_dq",
    .path = "src/kernels/attn/tcgen05/bwd_dq.zig",
    .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, spec.tcgen05, attn_pkg, tcgen05_f32x2_pkg },
};

fn device(comptime source: Source, comptime hd: u32, comptime index: usize) spec.DeviceImport {
    const kernel_pkg: spec.DeviceImport = switch (source) {
        .flash_fwd_sm80 => .{
            .name = "kernel",
            .path = "src/kernels/attn/mma_sync/fwd.zig",
            .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, attn_pkg },
        },
        .flash_fwd_sm120 => .{
            .name = "kernel",
            .path = "src/kernels/attn/mma_sync/fwd_sm120.zig",
            .imports = &[_]spec.DeviceImport{ mma_sync_fwd_pkg, mma_sync_tma_storage_pkg },
        },
        .flash_fwd_sm90 => .{
            .name = "kernel",
            .path = "src/kernels/attn/wgmma/fwd.zig",
            .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, spec.wgmma, attn_pkg },
        },
        .flash_fwd_sm100 => .{
            .name = "kernel",
            .path = "src/kernels/attn/tcgen05/fwd.zig",
            .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, spec.tcgen05, attn_pkg, tcgen05_f32x2_pkg },
        },
        .flash_bwd_sm80 => .{
            .name = "kernel",
            .path = "src/kernels/attn/mma_sync/bwd.zig",
            .imports = &[_]spec.DeviceImport{ spec.hw, attn_pkg },
        },
        .flash_bwd_sm120 => .{
            .name = "kernel",
            .path = "src/kernels/attn/mma_sync/bwd_sm120.zig",
            .imports = &[_]spec.DeviceImport{ mma_sync_bwd_pkg, mma_sync_tma_storage_pkg },
        },
        .flash_bwd_sm90 => .{
            .name = "kernel",
            .path = "src/kernels/attn/wgmma/bwd.zig",
            .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, spec.wgmma, attn_pkg },
        },
        .flash_bwd_sm100 => blk: {
            const t = variants(.flash_bwd_sm100, hd)[index].tiling;
            if (t.dq_block_m != 0) break :blk .{
                .name = "kernel",
                .path = "src/kernels/attn/tcgen05/bwd_split.zig",
                .imports = &[_]spec.DeviceImport{ tcgen05_bwd_dkdv_pkg, tcgen05_bwd_dq_pkg },
            };
            if (t.use_2cta_instrs) break :blk .{
                .name = "kernel",
                .path = "src/kernels/attn/tcgen05/bwd_2cta.zig",
                .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, spec.tcgen05, attn_pkg, tcgen05_f32x2_pkg },
            };
            break :blk .{
                .name = "kernel",
                .path = "src/kernels/attn/tcgen05/bwd.zig",
                .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, spec.tcgen05, attn_pkg, tcgen05_f32x2_pkg },
            };
        },
        .flash_fwd_persistent_sm80 => .{
            .name = "kernel",
            .path = if (inter_sequence.inter_sequence_persistent.largeHeadDim(hd))
                "src/kernels/attn/mma_sync/inter_seq_cp_async_large_head_dim.zig"
            else
                "src/kernels/attn/mma_sync/inter_seq_cp_async.zig",
            .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, attn_pkg, attn_inter_seq_pkg },
        },
        .flash_fwd_persistent_sm90 => .{
            .name = "kernel",
            .path = "src/kernels/attn/wgmma/inter_seq_fwd.zig",
            .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, spec.wgmma, attn_pkg, attn_inter_seq_pkg },
        },
        .flash_fwd_persistent_sm100 => .{
            .name = "kernel",
            .path = "src/kernels/attn/tcgen05/inter_seq_fwd.zig",
            .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, spec.tcgen05, attn_pkg, attn_inter_seq_pkg, tcgen05_f32x2_pkg },
        },
        .flash_fwd_persistent_sm120 => .{
            .name = "kernel",
            .path = "src/kernels/attn/mma_sync/inter_seq_tma.zig",
            .imports = &[_]spec.DeviceImport{ spec.hw, spec.async_hw, attn_pkg, attn_inter_seq_pkg },
        },
    };
    if (source.isBackward()) return .{
        .name = "attention",
        .path = "src/kernels/attn/backward_body.zig",
        .imports = &.{ kernel_pkg, attn_pkg, attn_bwd_aux_pkg },
    };
    if (source.isPersistent()) return .{
        .name = "attention",
        .path = "src/kernels/attn/persistent_body.zig",
        .imports = &.{ kernel_pkg, attn_pkg, attn_inter_seq_pkg },
    };
    return .{
        .name = "attention",
        .path = "src/kernels/attn/forward_body.zig",
        .imports = &.{ kernel_pkg, attn_pkg },
    };
}

pub fn Key(comptime inst: Instance, comptime role: AttnKernelKind) type {
    return struct {
        pub const kind = role;
        pub const symbol = role.symbolSlice();
        pub fn Body(comptime pkg: type) type {
            return pkg.Body(inst, role);
        }
    };
}

fn kernelSpec(comptime inst: Instance, comptime role: AttnKernelKind) spec.KernelSpec {
    const fields = @import("attn/fields.zig");
    const info = inst.launch;
    const main = role.usesDynamicSmem();
    const meta = types.kernelLaunchMeta(info, role);
    const limit = tiling.maxRegistersPerThread(meta.threads);
    const regs: ?u32 = if (!main) null else switch (inst.source) {
        .flash_bwd_sm80, .flash_bwd_sm120 => null,
        .flash_fwd_sm80, .flash_fwd_sm120 => variants(inst.source, inst.head_dim)[inst.variant_index].tiling.max_registers,
        .flash_fwd_persistent_sm80 => if (inter_sequence.inter_sequence_persistent.largeHeadDim(inst.head_dim)) null else sm80.forwardSm80(inst.head_dim).max_registers,
        .flash_fwd_sm90 => @min(limit, 248),
        else => limit,
    };
    return .{
        .Key = Key(inst, role),
        .KernelAbi = fields.KernelAbi(inst, role),
        .block = .required,
        .max_registers = regs,
        .cluster = if (main and info.cluster_ctas != 0) info.cluster_ctas else null,
        .min_blocks = if (role == .bwd_postprocess and info.arch == 90) 8 else null,
        .launch = meta,
    };
}

pub fn instanceOf(comptime source: Source, comptime hd: u32, comptime index: usize) Instance {
    const info = launch(source, hd, index);
    const v = variants(source, hd)[index].specialization.name();
    return .{
        .source = source,
        .head_dim = hd,
        .variant_index = @intCast(index),
        .variant_name = v,
        .launch = info,
    };
}

pub fn moduleName(comptime source: Source, comptime hd: u32, comptime index: usize) []const u8 {
    const v = variants(source, hd)[index].specialization.name();
    return std.fmt.comptimePrint("{s}{s}_hd{d}", .{ @tagName(source), v, hd });
}

pub fn deviceModule(comptime source: Source, comptime hd: u32, comptime index: usize) spec.DeviceModule {
    @setEvalBranchQuota(2_000_000);
    const inst = instanceOf(source, hd, index);
    const roles = types.kernelRoles(source, inst.launch);
    var ks: [roles.len]spec.KernelSpec = undefined;
    for (roles, 0..) |role, i| ks[i] = kernelSpec(inst, role);
    const final_ks = ks;
    return .{
        .name = moduleName(source, hd, index),
        .package = device(source, hd, index),
        .arch = source.arch(),
        .kernels = &final_ks,
    };
}

pub const module_count: usize = blk: {
    @setEvalBranchQuota(4_000_000);
    var n: usize = 0;
    for (std.enums.values(Source)) |src| {
        for (src.headDims()) |hd| n += variants(src, hd).len;
    }
    break :blk n;
};

pub const AttnCatalogEntry = struct {
    device: spec.DeviceModule,
    instance: Instance,
};

pub const catalog_entries: [module_count]AttnCatalogEntry = blk: {
    @setEvalBranchQuota(20_000_000);
    var entries: [module_count]AttnCatalogEntry = undefined;
    var idx: usize = 0;
    for (std.enums.values(Source)) |src| {
        for (src.headDims()) |hd| {
            for (0..variants(src, hd).len) |i| {
                entries[idx] = .{
                    .device = deviceModule(src, hd, i),
                    .instance = instanceOf(src, hd, i),
                };
                idx += 1;
            }
        }
    }
    break :blk entries;
};

pub const modules: []const spec.DeviceModule = blk: {
    @setEvalBranchQuota(20_000_000);
    var out: [module_count]spec.DeviceModule = undefined;
    for (catalog_entries, 0..) |e, i| out[i] = e.device;
    const final = out;
    break :blk &final;
};

pub const BuildTables = struct {
    modules: [module_count]spec.BuildModule,
    launches: [module_count]Launch,
};

/// Pure-runtime build records for attention modules, derived without instantiating `attn/fields.zig`.
pub const build_tables: BuildTables = blk: {
    @setEvalBranchQuota(20_000_000);
    var mods: [module_count]spec.BuildModule = undefined;
    var launches: [module_count]Launch = undefined;
    var idx: usize = 0;
    for (std.enums.values(Source)) |src| {
        const ptx_cpu = src.ptxTarget();
        const c_targets = src.cubinTargets();
        const d_targets = src.defaultTargets();
        for (src.headDims()) |hd| {
            for (0..variants(src, hd).len) |i| {
                const pkg = device(src, hd, i);
                const info = launch(src, hd, i);
                const roles = types.kernelRoles(src, info);
                var ks: [roles.len]spec.BuildKernel = undefined;
                for (roles, 0..) |role, r| {
                    ks[r] = .{
                        .symbol = role.symbolSlice(),
                        .launch = types.kernelLaunchMeta(info, role),
                    };
                }
                const final_ks = ks;
                launches[idx] = info;
                mods[idx] = .{
                    .name = moduleName(src, hd, i),
                    .family = "attn",
                    .config_source = "src/configs/attn.zig",
                    .package = pkg,
                    .arch = src.arch(),
                    .own_cpu = ptx_cpu,
                    .fixed_ptx_cpu = ptx_cpu,
                    .explicit_targets = src.arch() != 80,
                    .cubin_targets = c_targets,
                    .default_targets = d_targets,
                    .kernels = &final_ks,
                    .attn = .{
                        .source = @tagName(src),
                        .head_dim = hd,
                        .variant_index = i,
                        .launch_index = idx,
                    },
                };
                idx += 1;
            }
        }
    }
    break :blk .{ .modules = mods, .launches = launches };
};
