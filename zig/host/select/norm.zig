//! Pure CPU kernel selector and launch planner for `rms_norm` (SM80/SM89 register engine)
//! and `qk_rms_norm_rope` (SM89+).

const std = @import("std");
const configs = @import("configs");
const types = @import("types.zig");
const chunkGrid = @import("quantize.zig").chunkGrid;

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

pub const Fp8Scaling = enum(i64) {
    none = 0,
    tensorwise = 1,
    rowwise = 2,
    block128_f32 = 3,
    block128_e8m0 = 4,
};

pub const RmsNormPlan = struct {
    kernel_id: u16,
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

const invalid_kernel_id: u16 = std.math.maxInt(u16);

/// Comptime lookup table verifying every `rms_norm` kernel exists in `ops_kernels`.
const kernel_id_table: [instances.len][max_sizes]u16 = blk: {
    @setEvalBranchQuota(2_000_000);
    var table: [instances.len][max_sizes]u16 = @splat(@splat(invalid_kernel_id));
    for (instances, 0..) |opts, i_idx| {
        const opts_sizes = sizesOf(opts);
        for (opts_sizes, 0..) |size, s_idx| {
            table[i_idx][s_idx] = types.opsKernelId(kernelName(opts, size));
        }
    }
    break :blk table;
};

/// Returns the total number of `rms_norm` kernels verified in `kernel_id_table`.
pub const verified_kernel_count: usize = blk: {
    var total: usize = 0;
    for (instances) |opts| {
        total += sizesOf(opts).len;
    }
    break :blk total;
};

pub fn lookupKernelId(instance_idx: u16, size_idx: usize) u16 {
    return kernel_id_table[instance_idx][size_idx];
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

/// Batch-invariant preferred `chunks_per_thread` heuristic. Never depends on `rows`.
pub fn preferredChunks(sm_arch: u32, opts: Options, width: u32) ?u32 {
    if (!rms_norm.isFp8(opts.output)) {
        if (sm_arch >= 100 and width >= 128 and width < 256) return 2;
        return null;
    }
    if (sm_arch < 89) return null;
    if (opts.residual != .none) return 4;

    const chunks = width / rms_norm.values_per_chunk;
    const is_blockwise = opts.output == .fp8_blockwise or opts.output == .fp8_blockwise_e8m0;
    const candidates: []const u32 = if (sm_arch >= 100 or opts.output == .fp8_tensorwise)
        &.{ 8, 4, 6, 2 }
    else
        &.{ 4, 6, 2 };

    for (candidates) |c| {
        if (chunks % c != 0) continue;
        const layout = rowLayout(width, c);
        if (c >= 8 and layout.threads_per_row < 16) continue;
        if (is_blockwise and layout.threads_per_row % 16 != 0) continue;
        return c;
    }
    return 4;
}

fn elementBytes(elem: Element) u32 {
    return switch (elem) {
        .bf16 => 2,
        .f32 => 4,
    };
}

fn outputBytes(output: Output) u32 {
    return switch (output) {
        .bf16 => 2,
        .f32 => 4,
        .fp8_tensorwise, .fp8_rowwise, .fp8_blockwise, .fp8_blockwise_e8m0 => 1,
    };
}

fn pickSize(sizes: []const Size, sm_arch: u32, opts: Options, width: u32) !usize {
    const is_blockwise = opts.output == .fp8_blockwise or opts.output == .fp8_blockwise_e8m0;
    const min_chunks: u32 = if (width >= 256) 2 else 1;
    const pref = preferredChunks(sm_arch, opts, width);

    if (pref) |target_c| {
        for (sizes, 0..) |sz, idx| {
            if (sz.chunks_per_thread != target_c or sz.maxWidth() < width) continue;
            const layout = rowLayout(width, sz.chunks_per_thread);
            if (is_blockwise and layout.threads_per_row % 16 != 0) continue;
            return idx;
        }
    }

    for (sizes, 0..) |sz, idx| {
        if (sz.chunks_per_thread < min_chunks or sz.maxWidth() < width) continue;
        const layout = rowLayout(width, sz.chunks_per_thread);
        if (is_blockwise and layout.threads_per_row % 16 != 0) continue;
        return idx;
    }

    for (sizes, 0..) |sz, idx| {
        if (sz.maxWidth() < width) continue;
        const layout = rowLayout(width, sz.chunks_per_thread);
        if (is_blockwise and layout.threads_per_row % 16 != 0) continue;
        return idx;
    }

    return error.WidthExceedsKernelLimit;
}

fn pickSizeForInstance(instance_idx: u16, sm_arch: u32, opts: Options, width: u32) !struct { size_idx: usize, size: Size } {
    inline for (instances, 0..) |inst_opts, i| {
        if (i == instance_idx) {
            const opts_sizes = sizesOf(inst_opts);
            const idx = try pickSize(opts_sizes, sm_arch, opts, width);
            return .{ .size_idx = idx, .size = opts_sizes[idx] };
        }
    }
    return error.UnsupportedOptions;
}

fn registersDynamicSmem(
    dev: types.DeviceInfo,
    opts: Options,
    rows: u32,
    row_input_bytes: u64,
    row_output_bytes: u64,
    rows_per_wg: u32,
) u32 {
    if (dev.sm_arch >= 90 or dev.max_shared_mem_per_sm == 0) return 0;
    const total_io: u64 = @as(u64, rows) * (row_input_bytes + row_output_bytes);
    if (total_io <= dev.l2_cache_bytes) return 0;

    const wg_input_bytes: u64 = @as(u64, rows_per_wg) * row_input_bytes;
    const is_fp8 = rms_norm.isFp8(opts.output);
    const is_blockwise = opts.output == .fp8_blockwise or opts.output == .fp8_blockwise_e8m0;
    const in_flight_bytes: u64 = if (is_blockwise or (opts.residual != .none and !is_fp8) or wg_input_bytes > 4096)
        16384
    else if (is_fp8)
        8192
    else
        4096;

    const target_ctas: u32 = @intCast(@max(1, types.ceilDiv(in_flight_bytes, @max(1, wg_input_bytes))));
    const smem_cap: u32 = types.alignUp(dev.max_shared_mem_per_sm / (target_ctas + 1) + 1, 16);
    if (smem_cap > dev.max_shared_mem_optin) return dev.max_shared_mem_optin;
    return smem_cap;
}

pub fn selectRmsNorm(
    dev: types.DeviceInfo,
    opts: Options,
    rows: u32,
    width: u32,
) !RmsNormPlan {
    const instance_idx = findInstance(opts) orelse return error.UnsupportedOptions;
    const min_arch: u32 = if (rms_norm.isFp8(opts.output)) 89 else 80;
    if (dev.sm_arch < min_arch) return error.UnsupportedArch;

    const is_blockwise = opts.output == .fp8_blockwise or opts.output == .fp8_blockwise_e8m0;
    if (width == 0 or width % rms_norm.values_per_chunk != 0) return error.InvalidWidth;
    if (is_blockwise and width % rms_norm.scale_group != 0) return error.InvalidWidth;

    const chosen = try pickSizeForInstance(instance_idx, dev.sm_arch, opts, width);
    const layout = rowLayout(width, chosen.size.chunks_per_thread);

    const gx = try types.toGridDim(types.ceilDiv(@as(u64, rows), layout.rows_per_wg));
    if (@as(u64, gx) * layout.rows_per_wg > std.math.maxInt(u32)) return error.GridDimOverflow;
    const x_bytes: u64 = elementBytes(opts.x);
    const r_bytes: u64 = switch (opts.residual) {
        .none => 0,
        .bf16 => 2,
        .f32 => 4,
    };
    const y_bytes: u64 = outputBytes(opts.output);
    const row_input_bytes: u64 = @as(u64, width) * (x_bytes + r_bytes);
    const row_output_bytes: u64 = @as(u64, width) * y_bytes;

    const dyn_smem = registersDynamicSmem(
        dev,
        opts,
        rows,
        row_input_bytes,
        row_output_bytes,
        layout.rows_per_wg,
    );
    return .{
        .kernel_id = lookupKernelId(instance_idx, chosen.size_idx),
        .instance_idx = instance_idx,
        .chunks_per_thread = chosen.size.chunks_per_thread,
        .launch = .{
            .grid = .{ gx, 1, 1 },
            .block = .{ layout.threads_per_row, layout.rows_per_wg, 1 },
            .cluster = .{ 1, 1, 1 },
            .shared_bytes = dyn_smem,
            .pdl = false,
        },
    };
}

pub const qk_rope_threads: u32 = configs.ops.qk_rms_norm_rope.threads;

pub fn ropeWidth(rope_numel: u64, rows: u64, head_dim: u64) !u32 {
    if (rows == 0 or rope_numel == 0 or rope_numel % rows != 0) return error.InvalidRopeShape;
    const width = rope_numel / rows;
    if (width > head_dim or width % 2 != 0) return error.InvalidRopeWidth;
    return types.toU32(width);
}

pub const QkRmsNormRopePlan = struct {
    kernel_id: u16,
    launch: types.LaunchConfig,
};

fn qkRmsNormRopeKernelId(head_dim: i64) !u16 {
    return switch (head_dim) {
        64 => types.opsKernelId("qk_rms_norm_rope_d64"),
        128 => types.opsKernelId("qk_rms_norm_rope_d128"),
        256 => types.opsKernelId("qk_rms_norm_rope_d256"),
        else => error.UnsupportedHeadDim,
    };
}

pub fn selectQkRmsNormRope(
    dev: types.DeviceInfo,
    head_dim: i64,
    rows: u64,
    attn_dim: u64,
) !QkRmsNormRopePlan {
    if (dev.sm_arch < 89) return error.UnsupportedArch;
    const kernel_id = try qkRmsNormRopeKernelId(head_dim);
    _ = try types.toU32(rows);
    _ = try types.toU32(attn_dim);
    if (attn_dim % @as(u64, @intCast(head_dim)) != 0) return error.InvalidAttnDimAlignment;
    const gx = try chunkGrid(rows * 3 * (attn_dim / 8), qk_rope_threads);
    return .{
        .kernel_id = kernel_id,
        .launch = .{
            .grid = .{ gx, 1, 1 },
            .block = .{ qk_rope_threads, 1, 1 },
        },
    };
}
