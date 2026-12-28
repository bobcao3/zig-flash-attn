//! Pure CPU kernel selector and launch planner for `rms_norm` (SM80/SM89 register engine)
//! and `qk_rms_norm_rope` (SM89+).

const std = @import("std");
const configs = @import("configs");
const abi = configs.ops.abi;
const types = @import("types.zig");

const rms_norm = configs.ops.rms_norm;

pub const Element = rms_norm.Element;
pub const Weight = rms_norm.Weight;
pub const Residual = rms_norm.Residual;
pub const Output = rms_norm.Output;
pub const Options = rms_norm.Options;
pub const Size = rms_norm.Size;
pub const instances = rms_norm.instances;
pub const sizesOf = rms_norm.sizesOf;
pub const kernelName = rms_norm.kernelName;

pub const Fp8Scaling = NormScaling;
pub const NormScaling = enum(i64) { none = 0, tensorwise = 1, rowwise = 2, block128_f32 = 3, block128_e8m0 = 4, mxfp8 = 5, rowwise_e8m0 = 6 };
pub const VarlenNormScaling = enum(i64) { none = 0, rowwise = 2, block128_f32 = 3, block128_e8m0 = 4, mxfp8 = 5, rowwise_e8m0 = 6 };
pub const ResidualFp8Scaling = enum(i64) {
    none = 0,
    tensorwise = 1,
    rowwise = 2,
    block128_f32 = 3,
    block128_e8m0 = 4,
};

pub const RmsNormPlan = struct {
    kernel: types.Kernel(abi.RmsNorm),
    instance_idx: u16,
    chunks_per_thread: u32,
    launch: types.LaunchConfig,
};

const max_sizes: usize = blk: {
    var m: usize = 0;
    for (instances) |opts| {
        m = @max(m, sizesOf(opts).len);
    }
    break :blk m;
};

/// Comptime lookup table verifying every `rms_norm` kernel exists in `ops_kernels`.
const kernel_table: [instances.len][max_sizes]?types.Kernel(abi.RmsNorm) = blk: {
    @setEvalBranchQuota(2_000_000);
    var table: [instances.len][max_sizes]?types.Kernel(abi.RmsNorm) = @splat(@splat(null));
    for (instances, 0..) |opts, i_idx| {
        const opts_sizes = sizesOf(opts);
        for (opts_sizes, 0..) |size, s_idx| {
            table[i_idx][s_idx] = types.kernel(.rms_norm, kernelName(opts, size));
        }
    }
    break :blk table;
};

/// Returns the total number of `rms_norm` kernels verified in `kernel_table`.
pub const verified_kernel_count: usize = blk: {
    var total: usize = 0;
    for (instances) |opts| {
        total += sizesOf(opts).len;
    }
    break :blk total;
};

pub fn lookupKernel(instance_idx: u16, size_idx: usize) types.Kernel(abi.RmsNorm) {
    return kernel_table[instance_idx][size_idx].?;
}

pub fn findInstance(opts: Options) ?u16 {
    for (instances, 0..) |cand, i| {
        if (cand.x == opts.x and
            cand.weight == opts.weight and
            cand.residual == opts.residual and
            cand.output == opts.output)
        {
            return @intCast(i);
        }
    }
    return null;
}

const RowLayout = struct {
    threads_per_row: u32,
    rows_per_wg: u32,
};

pub fn rowLayout(width: u32, chunks_per_thread: u32) RowLayout {
    const chunks = width / rms_norm.values_per_chunk;
    const t = types.ceilDiv(chunks, chunks_per_thread);
    const threads_per_row: u32 = if (t <= 32)
        std.math.ceilPowerOfTwo(u32, @max(1, t)) catch 32
    else
        types.alignUp(t, 32);
    const rows_per_wg: u32 = @max(1, 128 / threads_per_row);
    return .{
        .threads_per_row = threads_per_row,
        .rows_per_wg = rows_per_wg,
    };
}

/// Explicit SM-generation preferred `chunks_per_thread` table. Never depends on `rows`.
/// Separates datacenter Blackwell (`sm100`: 64 warps/SM, HBM3e, hardware `f32x2`, `.maxnreg 96`)
/// from workstation/consumer Blackwell (`sm120`: 48 warps/SM, GDDR7, scalarized `f32x2`)
/// and prevents Ada (`sm89`) `fp8_tensorwise` from landing on 128-reg `c8` (33% occupancy).
pub fn preferredChunks(gen: types.SmGen, opts: Options, width: u32) ?u32 {
    if (!rms_norm.isFp8(opts.output)) {
        return switch (gen) {
            .sm100 => if (width >= 128 and width < 256) 2 else null,
            .sm80, .sm86, .sm89, .sm90, .sm120 => null,
        };
    }
    if (!gen.resources().has_fp8) return null;
    if (opts.residual != .none) return 4;

    const chunks = width / rms_norm.values_per_chunk;
    const is_blockwise = opts.output == .fp8_blockwise or opts.output == .fp8_blockwise_e8m0;
    const candidates: []const u32 = switch (gen) {
        .sm100 => &.{ 8, 4, 6, 2 },
        .sm89, .sm90, .sm120 => &.{ 4, 6, 2 },
        .sm80, .sm86 => return null,
    };

    for (candidates) |c| {
        if (chunks % c != 0) continue;
        const layout = rowLayout(width, c);
        if (c >= 8 and layout.threads_per_row < 16) continue;
        if (is_blockwise and layout.threads_per_row % 16 != 0) continue;
        if (opts.output == .mxfp8 and layout.threads_per_row % 4 != 0) continue;
        return c;
    }
    return 4;
}

fn pickSize(sizes: []const Size, gen: types.SmGen, opts: Options, width: u32) !usize {
    const is_blockwise = opts.output == .fp8_blockwise or opts.output == .fp8_blockwise_e8m0;
    const min_chunks: u32 = if (width >= 256) 2 else 1;
    const pref = preferredChunks(gen, opts, width);

    if (pref) |target_c| {
        for (sizes, 0..) |sz, idx| {
            if (sz.chunks_per_thread != target_c or sz.maxWidth() < width) continue;
            const layout = rowLayout(width, sz.chunks_per_thread);
            if (is_blockwise and layout.threads_per_row % 16 != 0) continue;
            if (opts.output == .mxfp8 and layout.threads_per_row % 4 != 0) continue;
            return idx;
        }
    }

    for (sizes, 0..) |sz, idx| {
        if (sz.chunks_per_thread < min_chunks or sz.maxWidth() < width) continue;
        const layout = rowLayout(width, sz.chunks_per_thread);
        if (is_blockwise and layout.threads_per_row % 16 != 0) continue;
        if (opts.output == .mxfp8 and layout.threads_per_row % 4 != 0) continue;
        return idx;
    }

    for (sizes, 0..) |sz, idx| {
        if (sz.maxWidth() < width) continue;
        const layout = rowLayout(width, sz.chunks_per_thread);
        if (is_blockwise and layout.threads_per_row % 16 != 0) continue;
        if (opts.output == .mxfp8 and layout.threads_per_row % 4 != 0) continue;
        return idx;
    }

    return error.WidthExceedsKernelLimit;
}

fn pickSizeForInstance(instance_idx: u16, gen: types.SmGen, opts: Options, width: u32) !struct { size_idx: usize, size: Size } {
    inline for (instances, 0..) |inst_opts, i| {
        if (i == instance_idx) {
            const opts_sizes = sizesOf(inst_opts);
            const idx = try pickSize(opts_sizes, gen, opts, width);
            return .{ .size_idx = idx, .size = opts_sizes[idx] };
        }
    }
    return error.UnsupportedOptions;
}

pub fn selectRmsNorm(
    dev: types.DeviceInfo,
    opts: Options,
    rows: u32,
    width: u32,
) !RmsNormPlan {
    const instance_idx = findInstance(opts) orelse return error.UnsupportedOptions;
    const gen = dev.smGen() orelse return error.UnsupportedArch;
    if (rms_norm.isFp8(opts.output) and !gen.resources().has_fp8) return error.UnsupportedArch;

    const is_blockwise = opts.output == .fp8_blockwise or opts.output == .fp8_blockwise_e8m0;
    if (width == 0 or width % rms_norm.values_per_chunk != 0) return error.InvalidWidth;
    if ((is_blockwise or opts.output == .mxfp8) and width % rms_norm.scale_group != 0) return error.InvalidWidth;

    const chosen = try pickSizeForInstance(instance_idx, gen, opts, width);
    const layout = rowLayout(width, chosen.size.chunks_per_thread);

    const gx = try types.toGridDim(types.ceilDiv(@as(u64, rows), layout.rows_per_wg));
    if (@as(u64, gx) * layout.rows_per_wg > std.math.maxInt(u32)) return error.GridDimOverflow;

    const x_bytes: u64 = if (opts.x == .f32) 4 else 2;
    const r_bytes: u64 = switch (opts.residual) {
        .none => 0,
        .bf16 => 2,
        .f32 => 4,
    };
    const y_bytes: u64 = switch (opts.output) {
        .bf16 => 2,
        .f32 => 4,
        .fp8_tensorwise, .fp8_rowwise, .fp8_blockwise, .fp8_blockwise_e8m0, .fp8_rowwise_e8m0, .mxfp8 => 1,
    };
    const total_io: u64 = @as(u64, rows) * @as(u64, width) * (x_bytes + r_bytes + y_bytes);

    // SM-generation concurrency policy:
    // - sm80, sm90, sm100, sm120: unthrottled (0 dynamic SMEM).
    // - sm86, sm89 (GDDR6): once total I/O exceeds L2, cap streaming CTAs/SM to 1 for
    //   residual norms (2 rows/CTA) and 2 for non-residual norms (measured +2.5% to +5.0%
    //   on RTX 6000 Ada vs unthrottled).
    const dyn_smem: u32 = switch (gen) {
        .sm80, .sm90, .sm100, .sm120 => 0,
        .sm86, .sm89 => if (dev.l2_cache_bytes > 0 and total_io > dev.l2_cache_bytes)
            gen.resources().smemCapForCtas(if (opts.residual != .none) 1 else 2)
        else
            0,
    };
    return .{
        .kernel = lookupKernel(instance_idx, chosen.size_idx),
        .instance_idx = instance_idx,
        .chunks_per_thread = chosen.size.chunks_per_thread,
        .launch = .{
            .grid = .{ gx, 1, 1 },
            .block = .{ layout.threads_per_row, layout.rows_per_wg, 1 },
            .cluster = .{ 1, 1, 1 },
            .shared_bytes = dyn_smem,
            .pdl = gen.resources().has_pdl,
        },
    };
}

pub const RmsNormVarlenPlan = struct {
    kernel: types.Kernel(abi.RmsNormVarlen),
    instance_idx: u16,
    chunks_per_thread: u32,
    launch: types.LaunchConfig,
};

pub fn selectRmsNormVarlen(dev: types.DeviceInfo, opts: Options, rows: u32, width: u32) !RmsNormVarlenPlan {
    @setEvalBranchQuota(2_000_000);
    const packed_norm = configs.ops.rms_norm_varlen;
    const plan = try selectRmsNorm(dev, opts, rows, width);
    inline for (packed_norm.instances, 0..) |instance, i| {
        if (std.meta.eql(instance, opts)) {
            inline for (comptime sizesOf(instance)) |size| {
                if (plan.chunks_per_thread == size.chunks_per_thread) {
                    return .{
                        .kernel = types.kernel(.rms_norm_varlen, packed_norm.kernelName(instance, size)),
                        .instance_idx = i,
                        .chunks_per_thread = plan.chunks_per_thread,
                        .launch = plan.launch,
                    };
                }
            }
        }
    }
    return error.UnsupportedOptions;
}

pub const qk_rope_threads: u32 = configs.ops.qk_rms_norm_rope.threads;

pub fn ropeWidth(rope_numel: u64, rows: u64, head_dim: u64) !u32 {
    if (rows == 0 or rope_numel == 0 or rope_numel % rows != 0) return error.InvalidRopeShape;
    const width = rope_numel / rows;
    if (width > head_dim or width % 2 != 0) return error.InvalidRopeWidth;
    return types.toU32(width);
}

pub const QkRmsNormRopePlan = struct {
    kernel: types.Kernel(abi.QkRope),
    launch: types.LaunchConfig,
};

fn qkRmsNormRopeKernel(head_dim: i64) !types.Kernel(abi.QkRope) {
    const cfg = configs.ops.qk_rms_norm_rope;
    inline for (cfg.head_dims) |d| {
        if (head_dim == d) return types.kernel(.qk_rms_norm_rope, cfg.kernelName(d));
    }
    return error.UnsupportedHeadDim;
}

pub fn selectQkRmsNormRope(
    dev: types.DeviceInfo,
    head_dim: i64,
    rows: u64,
    attn_dim: u64,
) !QkRmsNormRopePlan {
    const gen = dev.smGen() orelse return error.UnsupportedArch;
    if (!gen.resources().has_fp8) return error.UnsupportedArch;
    const kernel = try qkRmsNormRopeKernel(head_dim);
    _ = try types.toU32(rows);
    _ = try types.toU32(attn_dim);
    if (attn_dim % @as(u64, @intCast(head_dim)) != 0) return error.InvalidAttnDimAlignment;
    const gx = try types.chunkGrid(rows * 3 * (attn_dim / 8), qk_rope_threads);
    return .{
        .kernel = kernel,
        .launch = .{
            .grid = .{ gx, 1, 1 },
            .block = .{ qk_rope_threads, 1, 1 },
            .pdl = gen.resources().has_pdl,
        },
    };
}
