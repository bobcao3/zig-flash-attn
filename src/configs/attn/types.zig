const std = @import("std");
const policy = @import("../policy.zig");
const tiling = @import("tiling.zig");
const spec = @import("../device_spec.zig");

const Inputs = policy.Inputs;
const SchedulingMode = policy.SchedulingMode;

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

    pub fn isBackward(source: Source) bool {
        return switch (source) {
            .flash_bwd_sm80, .flash_bwd_sm90, .flash_bwd_sm100, .flash_bwd_sm120 => true,
            else => false,
        };
    }

    pub fn isPersistent(source: Source) bool {
        return switch (source) {
            .flash_fwd_persistent_sm80,
            .flash_fwd_persistent_sm90,
            .flash_fwd_persistent_sm100,
            .flash_fwd_persistent_sm120,
            => true,
            else => false,
        };
    }

    pub fn headDims(comptime source: Source) []const u32 {
        return switch (source) {
            .flash_fwd_persistent_sm80 => &tiling.persistent_sm80_head_dims,
            .flash_fwd_persistent_sm120,
            .flash_fwd_persistent_sm90,
            .flash_fwd_persistent_sm100,
            => &tiling.persistent_tma_head_dims,
            else => &tiling.head_dims,
        };
    }

    pub fn ptxTarget(source: Source) []const u8 {
        return switch (source.arch()) {
            80 => "sm_80",
            90 => "sm_90a",
            100 => "sm_100f",
            else => "sm_120f",
        };
    }

    pub fn defaultTargets(source: Source) []const []const u8 {
        if (source.arch() == 80) {
            return &.{ "sm_80", "sm_89", "sm_90", "sm_100f", "sm_120f", "ptx_80" };
        }
        return switch (source.arch()) {
            90 => &.{"sm_90a"},
            100 => &.{"sm_100f"},
            else => &.{"sm_120f"},
        };
    }

    pub fn cubinTargets(source: Source) []const []const u8 {
        if (source.arch() == 80) {
            return &.{ "sm_80", "sm_86", "sm_89", "sm_90", "sm_90a", "sm_100", "sm_100f", "sm_120", "sm_120f", "ptx_80" };
        }
        return source.defaultTargets();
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

    pub fn symbolSlice(self: AttnKernelKind) []const u8 {
        return std.mem.span(self.symbolName());
    }

    pub fn usesDynamicSmem(self: AttnKernelKind) bool {
        return switch (self) {
            .fwd, .bwd, .bwd_dq => true,
            else => false,
        };
    }
};

pub const Instance = struct {
    source: Source,
    head_dim: u32,
    variant_index: u16,
    variant_name: []const u8,
    launch: Launch,
};

pub fn kernelRoles(comptime source: Source, comptime info: Launch) []const AttnKernelKind {
    if (source.isBackward()) {
        return &[_]AttnKernelKind{ .bwd, .bwd_preprocess } ++
            (if (info.dq_block_m != 0) .{.bwd_dq} else .{ .bwd_postprocess, .bwd_fix_dk, .bwd_clear }) ++
            (if (info.scheduler_metadata != 0) .{.bwd_prepare} else .{});
    }
    return &[_]AttnKernelKind{.fwd} ++
        (if (info.scheduler_metadata != 0) .{.fwd_prepare} else .{}) ++
        (if (source.isPersistent() or (source == .flash_fwd_sm80 and info.inter_sequence != 0))
            .{ .inter_seq_transpose, .inter_seq_count, .inter_seq_block_table }
        else
            .{});
}

pub fn kernelLaunchMeta(info: Launch, role: AttnKernelKind) spec.LaunchMeta {
    const main = role.usesDynamicSmem();
    const threads: u32 = if (main) info.threads else switch (role) {
        .inter_seq_count, .fwd_prepare, .bwd_prepare => 1024,
        else => 256,
    };
    return .{
        .threads = threads,
        .shared_bytes = if (main) info.shared_bytes else 0,
    };
}
