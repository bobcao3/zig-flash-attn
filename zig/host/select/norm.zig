//! Pure CPU kernel selector and launch planner for `rms_norm` (registers SM80/SM89 + bulk SM90).

const std = @import("std");
const configs = @import("configs");
const types = @import("types.zig");

const rms_norm = configs.ops.rms_norm;

pub const Element = rms_norm.Element;
pub const Weight = rms_norm.Weight;
pub const Residual = rms_norm.Residual;
pub const Output = rms_norm.Output;
pub const Options = rms_norm.Options;
pub const Engine = rms_norm.Engine;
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
    engine: Engine,
    instance_idx: u16,
    chunks_per_thread: u32,
    stages: u32,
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
const kernel_id_table: [std.enums.values(Engine).len][instances.len][max_sizes]u16 = blk: {
    @setEvalBranchQuota(2_000_000);
    var table: [std.enums.values(Engine).len][instances.len][max_sizes]u16 =
        @splat(@splat(@splat(invalid_kernel_id)));
    for (std.enums.values(Engine)) |engine| {
        const e_idx = @backingInt(engine);
        for (instances, 0..) |opts, i_idx| {
            const opts_sizes = sizesOf(opts);
            for (opts_sizes, 0..) |size, s_idx| {
                table[e_idx][i_idx][s_idx] = types.opsKernelId(kernelName(opts, size, engine));
            }
        }
    }
    break :blk table;
};

/// Returns the total number of `rms_norm` kernels verified in `kernel_id_table`.
pub const verified_kernel_count: usize = blk: {
    var total: usize = 0;
    for (std.enums.values(Engine)) |_| {
        for (instances) |opts| {
            total += sizesOf(opts).len;
        }
    }
    break :blk total;
};

pub fn lookupKernelId(engine: Engine, instance_idx: u16, size_idx: usize) u16 {
    return kernel_id_table[@backingInt(engine)][instance_idx][size_idx];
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
    if (sm_arch < 90) return null;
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
    prefer_bulk: bool,
) !RmsNormPlan {
    const instance_idx = findInstance(opts) orelse return error.UnsupportedOptions;
    const min_arch: u32 = if (rms_norm.isFp8(opts.output)) 89 else 80;
    if (dev.sm_arch < min_arch) return error.UnsupportedArch;

    const is_blockwise = opts.output == .fp8_blockwise or opts.output == .fp8_blockwise_e8m0;
    if (width == 0 or width % rms_norm.values_per_chunk != 0) return error.InvalidWidth;
    if (is_blockwise and width % rms_norm.scale_group != 0) return error.InvalidWidth;

    const chosen = try pickSizeForInstance(instance_idx, dev.sm_arch, opts, width);
    const layout = rowLayout(width, chosen.size.chunks_per_thread);

    const x_bytes: u64 = elementBytes(opts.x);
    const r_bytes: u64 = switch (opts.residual) {
        .none => 0,
        .bf16 => 2,
        .f32 => 4,
    };
    const y_bytes: u64 = outputBytes(opts.output);
    const row_input_bytes: u64 = @as(u64, width) * (x_bytes + r_bytes);
    const row_output_bytes: u64 = @as(u64, width) * y_bytes;

    // Bulk engine stages only X in shared memory.
    const bulk_row_bytes: u64 = @as(u64, width) * x_bytes;
    if (prefer_bulk and dev.sm_arch >= 90 and bulk_row_bytes > 0) {
        // Reserve 4 KiB headroom for static shared memory (partials + mbarrier array).
        const smem_headroom: u32 = 4096;
        if (dev.max_shared_mem_optin > smem_headroom) {
            const smem_budget: u32 = dev.max_shared_mem_optin - smem_headroom;
            var tile_rows: u32 = @max(1, @min(@as(u32, 512), chosen.size.threads) / layout.threads_per_row);
            while (tile_rows > 1) {
                const candidate_stage: u64 = @as(u64, tile_rows) * bulk_row_bytes;
                if (candidate_stage * 2 <= smem_budget) break;
                tile_rows -= 1;
            }
            const stage_bytes: u64 = @as(u64, tile_rows) * bulk_row_bytes;
            if (stage_bytes * 2 <= smem_budget) {
                const stages: u32 = @intCast(@min(@as(u64, rms_norm.max_stages), @as(u64, smem_budget) / stage_bytes));
                if (stages >= 2) {
                    const tiles = types.ceilDiv(rows, tile_rows);
                    const max_resident_ctas = @max(1, dev.sm_count) * 2;
                    const grid_x = if (tiles == 0) 0 else @min(tiles, max_resident_ctas);
                    return .{
                        .kernel_id = lookupKernelId(.bulk, instance_idx, chosen.size_idx),
                        .engine = .bulk,
                        .instance_idx = instance_idx,
                        .chunks_per_thread = chosen.size.chunks_per_thread,
                        .stages = stages,
                        .launch = .{
                            .grid = .{ grid_x, 1, 1 },
                            .block = .{ layout.threads_per_row, tile_rows, 1 },
                            .cluster = .{ 1, 1, 1 },
                            .shared_bytes = @intCast(@as(u64, stages) * stage_bytes),
                            .pdl = false,
                        },
                    };
                }
            }
        }
    }

    const dyn_smem = registersDynamicSmem(
        dev,
        opts,
        rows,
        row_input_bytes,
        row_output_bytes,
        layout.rows_per_wg,
    );
    return .{
        .kernel_id = lookupKernelId(.registers, instance_idx, chosen.size_idx),
        .engine = .registers,
        .instance_idx = instance_idx,
        .chunks_per_thread = chosen.size.chunks_per_thread,
        .stages = 0,
        .launch = .{
            .grid = .{ types.ceilDiv(rows, layout.rows_per_wg), 1, 1 },
            .block = .{ layout.threads_per_row, layout.rows_per_wg, 1 },
            .cluster = .{ 1, 1, 1 },
            .shared_bytes = dyn_smem,
            .pdl = false,
        },
    };
}
