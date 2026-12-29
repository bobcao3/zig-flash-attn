const std = @import("std");
const policy = @import("../policy.zig");
const swizzle = @import("../swizzle.zig");
const sm80 = @import("sm80.zig");
const sm90 = @import("sm90.zig");
const sm100 = @import("sm100.zig");
const sm120 = @import("sm120.zig");
const inter_sequence = @import("inter_sequence.zig");

const Inputs = policy.Inputs;
const SchedulingMode = policy.SchedulingMode;
const Variants = policy.Variants;

pub const KernelFamily = enum { mma_sync, wgmma, tcgen05 };

pub const Source = enum {
    flash_fwd_sm80,
    flash_fwd_persistent_sm80,
    flash_bwd_sm80,
    flash_fwd_sm120,
    flash_fwd_sm90,
    flash_bwd_sm90,
    flash_fwd_sm100,
    flash_bwd_sm100,
    flash_bwd_sm120,
    flash_fwd_persistent_sm120,
    flash_fwd_persistent_sm90,
    flash_fwd_persistent_sm100,

    pub fn arch(source: Source) u32 {
        return switch (source) {
            .flash_fwd_sm80, .flash_fwd_persistent_sm80, .flash_bwd_sm80 => 80,
            .flash_fwd_sm120, .flash_bwd_sm120, .flash_fwd_persistent_sm120 => 120,
            .flash_fwd_sm90, .flash_bwd_sm90, .flash_fwd_persistent_sm90 => 90,
            .flash_fwd_sm100, .flash_bwd_sm100, .flash_fwd_persistent_sm100 => 100,
        };
    }

    pub fn family(source: Source) KernelFamily {
        return switch (source.arch()) {
            80, 120 => .mma_sync,
            90 => .wgmma,
            100 => .tcgen05,
            else => unreachable,
        };
    }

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

    pub fn headDims(comptime source: Source) []const u32 {
        return switch (source) {
            .flash_fwd_persistent_sm80 => &inter_sequence.inter_sequence_persistent.supported_head_dims,
            .flash_fwd_persistent_sm120 => &inter_sequence.inter_sequence_sm120.supported_head_dims,
            .flash_fwd_persistent_sm90 => &inter_sequence.inter_sequence_sm90.supported_head_dims,
            .flash_fwd_persistent_sm100 => &inter_sequence.inter_sequence_sm100.supported_head_dims,
            else => &swizzle.head_dims,
        };
    }
};

pub const Launch = struct {
    threads: u32,
    shared_bytes: u32,
    block_m: u32,
    block_n: u32,
    box_columns: u32 = 0,
    swizzle_bytes: u32 = 0,
    scheduling_mode: SchedulingMode = .single_tile,
    grid_per_tile_when_windowed: u32 = 0,
    q_box_rows: u32 = 0,
    dq_accum_box_rows: u32 = 0,
    bulk_reduce: u32 = 0,
    cluster_ctas: u32 = 0,
    dq_block_m: u32 = 0,
    dq_accum_box_columns: u32 = 0,
    pdl: u32 = 0,
    min_qhead_per_split: u32 = 0,
    dq_accum_interleave: u32 = 0,
    max_qhead_splits: u32 = 0,
    qhead_split_bounded_only: u32 = 0,
    qhead_split_by_waves: u32 = 0,
    scheduler_metadata: u32 = 0,
    pack_gqa: u32 = 0,
    head_split: u32 = 0,
    min_seqlen_q: u32 = 0,
    max_seqlen_q: u32 = 0,
    max_seqlen_k: u32 = 0,
    max_window_size: u32 = 0,
    dkv_box_rows: u32 = 0,
    two_sided_window: u32 = 0,
    masks: u32 = 0,
    inputs: Inputs = .any,
    grouped: u32 = 0,
    inter_sequence: u32 = 0,
    split_kv: u32 = 0,
    arch: u32,
};

pub fn variants(comptime source: Source, comptime head_dim: u32) Variants(source.Tiling()) {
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
            const swizzle_bytes = swizzle.swizzleBytes(pitch);
            result.box_columns = swizzle.boxChunks(pitch, swizzle_bytes) * swizzle.chunk_elements;
            result.swizzle_bytes = swizzle.swizzleBytes(tile.rowChunks());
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

pub const vertical = true;
const contract = @import("../contract.zig");
const wire = @import("../wire.zig");
const abi = @import("fields.zig");
pub const Instance = struct { source: Source, head_dim: u32, variant_index: u16, variant_name: []const u8, launch: Launch };
const attn = contract.DeviceImport{ .name = "attn", .path = "zig/attn/root.zig", .imports = &[_]contract.DeviceImport{ contract.hw, contract.async_hw } };
fn device(comptime source: Source) contract.DeviceImport {
    const pkg = contract.DeviceImport{ .name = "kernels", .path = "zig/kernels/attn/" ++ @tagName(source.family()) ++ "/root.zig", .imports = &[_]contract.DeviceImport{ contract.hw, contract.async_hw, attn } ++ switch (source.family()) {
        .mma_sync => .{},
        .wgmma => .{contract.wgmma},
        .tcgen05 => .{contract.tcgen05},
    } };
    return .{ .name = "attention", .path = "zig/kernels/attn/body.zig", .imports = &.{ pkg, attn } };
}
pub fn Key(comptime inst: Instance, comptime role: AttnKernelKind) type {
    return struct {
        pub const kind = role;
        pub const symbol = std.mem.span(role.symbolName());
        pub fn Body(comptime pkg: type) type {
            return pkg.Body(inst, role);
        }
    };
}
fn spec(comptime inst: Instance, comptime role: AttnKernelKind) contract.KernelSpec {
    const info = inst.launch;
    const main = role.usesDynamicSmem();
    const threads = if (main) info.threads else switch (role) {
        .inter_seq_count, .fwd_prepare, .bwd_prepare => 1024,
        else => 256,
    };
    const limit = swizzle.maxRegistersPerThread(threads);
    const regs: ?u32 = if (!main) null else switch (inst.source) {
        .flash_bwd_sm80, .flash_bwd_sm120 => null,
        .flash_fwd_sm80, .flash_fwd_sm120 => variants(inst.source, inst.head_dim)[inst.variant_index].tiling.max_registers,
        .flash_fwd_persistent_sm80 => if (inter_sequence.inter_sequence_persistent.largeHeadDim(inst.head_dim)) null else sm80.forwardSm80(inst.head_dim).max_registers,
        .flash_fwd_sm90 => @min(limit, 248),
        else => limit,
    };
    return .{ .Key = Key(inst, role), .Contract = abi.Contract(inst, role), .block = .required, .max_registers = regs, .cluster = if (main and info.cluster_ctas != 0) info.cluster_ctas else null, .min_blocks = if (role == .bwd_postprocess and info.arch == 90) 8 else null, .launch = .{ .threads = threads, .shared_bytes = if (main) info.shared_bytes else 0 } };
}
pub fn deviceModule(comptime source: Source, comptime hd: u32, comptime index: usize) contract.DeviceModule {
    @setEvalBranchQuota(2_000_000);
    const info = launch(source, hd, index);
    const v = variants(source, hd)[index].specialization.name();
    const inst = Instance{ .source = source, .head_dim = hd, .variant_index = @intCast(index), .variant_name = v, .launch = info };
    const bwd = std.mem.startsWith(u8, @tagName(source), "flash_bwd");
    const persistent = std.mem.startsWith(u8, @tagName(source), "flash_fwd_persistent");
    const ks: []const contract.KernelSpec = if (bwd)
        &[_]contract.KernelSpec{ spec(inst, .bwd), spec(inst, .bwd_preprocess) } ++
            (if (info.dq_block_m != 0) .{spec(inst, .bwd_dq)} else .{ spec(inst, .bwd_postprocess), spec(inst, .bwd_fix_dk), spec(inst, .bwd_clear) }) ++
            (if (info.scheduler_metadata != 0) .{spec(inst, .bwd_prepare)} else .{})
    else
        &[_]contract.KernelSpec{spec(inst, .fwd)} ++
            (if (info.scheduler_metadata != 0) .{spec(inst, .fwd_prepare)} else .{}) ++
            (if (persistent or (source == .flash_fwd_sm80 and info.inter_sequence != 0)) .{ spec(inst, .inter_seq_transpose), spec(inst, .inter_seq_count), spec(inst, .inter_seq_block_table) } else .{});
    return .{ .name = std.fmt.comptimePrint("{s}{s}_hd{d}", .{ @tagName(source), v, hd }), .package = device(source), .arch = source.arch(), .kernels = ks, .attention = inst };
}
pub const modules: []const contract.DeviceModule = blk: {
    @setEvalBranchQuota(20_000_000);
    var result: []const contract.DeviceModule = &.{};
    for (std.enums.values(Source)) |src| for (src.headDims()) |hd| for (0..variants(src, hd).len) |i| {
        result = result ++ .{deviceModule(src, hd, i)};
    };
    break :blk result;
};
