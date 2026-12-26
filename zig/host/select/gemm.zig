//! Pure CPU host selector and workspace planner for all BF16 and FP8 GEMM,
//! decode, fused-GLU, and fused-QK-RMSNorm-RoPE families across SM80/SM89/SM90/SM100/SM120.
//! Contains zero CUDA driver imports.

const std = @import("std");
const types = @import("types.zig");

pub const GemmKind = enum(u8) { store_bf16 = 0, store_f32 = 1, gated = 2 };
pub const Activation = enum(i64) { none = 0, silu = 1, gelu_tanh = 2, gelu = 3 };
pub const GemmFp8Scaling = enum(u8) { tensorwise = 0, rowwise = 1, block128 = 2, mxfp8 = 3 };
pub const Recipe = enum(i64) { mxfp8 = 0, fp8_block128_e8m0 = 1, fp8_block128_f32 = 2, fp8_rowwise = 3 };
pub const GluAct = enum(i64) { swiglu = 0, geglu_tanh = 1 };

pub const ReduceEpilogue = enum(u8) { store = 0, bias = 1, residual = 2 };

pub const ArchPath = enum(u8) {
    sm89_tiled = 0,
    sm90_decode = 1,
    sm90_tiled = 2,
    sm90_split = 3,
    sm100_decode = 4,
    sm100_tiled = 5,
    sm120_decode = 6,
    sm120_tiled = 7,
    sm120_split = 8,
};

pub const GemmSm80Plan = struct {
    kernel_id: u16,
    kind: GemmKind,
    is_few_rows: bool,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    tiles_m: u32,
    tiles_n: u32,
    splits: u32,
    dp_tiles: u32,
    panel: u32,
    by_columns: u32,
    launch: types.LaunchConfig,
    tail_n: u32 = 0,
    tail_kernel_id: u16 = 0,
    tail_tiles_m: u32 = 0,
    tail_tiles_n: u32 = 0,
    tail_panel: u32 = 1,
    tail_by_columns: u32 = 0,
    tail_launch: types.LaunchConfig = .{ .grid = .{ 1, 1, 1 }, .block = .{ 1, 1, 1 } },
    partials_bytes: u64,
    counters_offset: u64,
    total_workspace_bytes: u64,
};

pub const GemmFp8Kind = enum(u8) { store = 0, gated = 1, glu = 2 };

pub const GemmFp8Sm89Plan = struct {
    kernel_id: u16,
    low_rank_kernel_id: u16,
    scaling: GemmFp8Scaling,
    kind: GemmFp8Kind,
    fast_accum: bool,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    tiles_m: u32,
    tiles_n: u32,
    work_groups: u32,
    data_parallel_tiles: u32,
    panel: u32,
    along_m: u32,
    launch: types.LaunchConfig,
    tail_n: u32 = 0,
    tail_kernel_id: u16 = 0,
    tail_tiles_m: u32 = 0,
    tail_tiles_n: u32 = 0,
    tail_panel: u32 = 1,
    tail_along_m: u32 = 0,
    tail_launch: types.LaunchConfig = .{ .grid = .{ 1, 1, 1 }, .block = .{ 1, 1, 1 } },
    partials_bytes: u64,
    counters_offset: u64,
    total_workspace_bytes: u64,
};

pub const GemmFp8Plan = struct {
    path: ArchPath,
    recipe: Recipe,
    kernel_id: u16,
    tail_kernel_id: u16, // sm120 square tail kernel if tail_bands > 0
    reduce_kernel_id: u16,
    has_reduce: bool,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    token_tile: u32,
    ctas: u32,
    whole: u32, // sm90 split whole cluster tiles
    splits: u32, // sm90/sm120 split tail splits
    tail_bands: u32, // sm120 square tail row bands
    bands: u32, // sm120 total 128-row bands
    panel: u32 = 1,
    by_columns: u32 = 0,
    tail_panel: u32 = 1,
    tail_by_columns: u32 = 0,
    transpose_a: bool,
    has_low_rank: bool,
    launch: types.LaunchConfig,
    sm89_plan: ?GemmFp8Sm89Plan,
    partials_bytes: u64,
    counters_offset: u64,
    total_workspace_bytes: u64,
};

pub const GemmGluQuantizePlan = struct {
    fused: bool,
    recipe: Recipe,
    act: GluAct,
    kernel_id: u16,
    quant_kernel_id: u16, // quantize_fp8_rowwise_bf16 / glu_quantize fallback
    use_rowwise_post_quant: bool,
    use_one_pass_rowwise_glu: bool,
    panel: u32 = 1,
    by_columns: u32 = 0,
    launch: types.LaunchConfig,
    sm89_plan: ?GemmFp8Sm89Plan,
    mm_plan: ?GemmFp8Plan,
    z_offset: u64,
    z_bytes: u64,
    h_offset: u64,
    h_bytes: u64,
    mm_ws_offset: u64,
    mm_ws_bytes: u64,
    total_workspace_bytes: u64,
};

pub const GemmMxfp8QkRmsNormRopePlan = struct {
    fused: bool,
    kernel_id: u16,
    prep_kernel_id: u16,
    panel: u32 = 1,
    by_columns: u32 = 0,
    launch: types.LaunchConfig,
    sm89_plan: ?GemmFp8Sm89Plan = null,
    mm_plan: ?GemmFp8Plan,
    z_offset: u64,
    z_bytes: u64,
    mm_ws_offset: u64,
    mm_ws_bytes: u64,
    total_workspace_bytes: u64,
};

const Sm80Tile = struct {
    kernel_id: u16,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    shared_bytes: u32,
    threads: u32,
};

const sm80_store_bf16_tiles = [_]Sm80Tile{
    sm80Tile("gemm_bf16_store_bf16_128x256x32"),
    sm80Tile("gemm_bf16_store_bf16_192x192x32"),
    sm80Tile("gemm_bf16_store_bf16_128x128x32"),
    sm80Tile("gemm_bf16_store_bf16_256x128x32"),
    sm80Tile("gemm_bf16_store_bf16_64x64x64"),
};

const sm80_gated_tiles = [_]Sm80Tile{
    sm80Tile("gemm_bf16_gated_128x256x32"),
    sm80Tile("gemm_bf16_gated_192x192x32"),
    sm80Tile("gemm_bf16_gated_128x128x32"),
    sm80Tile("gemm_bf16_gated_256x128x32"),
    sm80Tile("gemm_bf16_gated_64x64x64"),
};

const sm80_store_f32_tiles = [_]Sm80Tile{
    sm80Tile("gemm_bf16_store_f32_128x128x64"),
    sm80Tile("gemm_bf16_store_f32_64x64x64"),
};

fn sm80Tile(comptime name: []const u8) Sm80Tile {
    const id = types.opsKernelId(name);
    const l = types.ops_kernels[id].launch;
    return .{
        .kernel_id = id,
        .tile_m = l.tile_m,
        .tile_n = l.tile_n,
        .tile_k = l.tile_k,
        .shared_bytes = l.shared_bytes,
        .threads = l.threads,
    };
}

fn sm80FewRowsId(kind: GemmKind, m: u32) u16 {
    return if (m <= 8) switch (kind) {
        .store_bf16 => types.opsKernelId("gemm_bf16_store_bf16_m8"),
        .store_f32 => types.opsKernelId("gemm_bf16_store_f32_m8"),
        .gated => types.opsKernelId("gemm_bf16_gated_m8"),
    } else switch (kind) {
        .store_bf16 => types.opsKernelId("gemm_bf16_store_bf16_m32"),
        .store_f32 => types.opsKernelId("gemm_bf16_store_f32_m32"),
        .gated => types.opsKernelId("gemm_bf16_gated_m32"),
    };
}

const RasterChoice = struct { panel: u32, by_columns: u32 };

/// Chooses serpentine L2 rasterization `(panel, by_columns)` minimizing estimated DRAM reads
/// subject to keeping `panel` tiles of the pinned operand plus one streaming tile within
/// `budget_num / budget_den` of L2, with a 4% wave-alignment preference.
/// When `by_columns == 0`, visits panels of `panel` tile rows sweeping along N (keeping A hot).
/// When `by_columns == 1`, visits panels of `panel` tile columns sweeping along M (keeping B hot).
fn chooseRaster(
    l2_bytes: u32,
    sm_count: u32,
    tiles_m: u32,
    tiles_n: u32,
    tile_m: u32,
    tile_n: u32,
    k: u32,
    elem_bytes: u32,
    budget_num: u64,
    budget_den: u64,
    max_panel: u32,
) RasterChoice {
    if (tiles_m <= 1 or tiles_n <= 1) return .{ .panel = 1, .by_columns = 0 };
    const budget: u64 = (@as(u64, l2_bytes) * budget_num) / budget_den;
    const row_bytes_a: u64 = @as(u64, tile_m) * k * elem_bytes;
    const row_bytes_b: u64 = @as(u64, tile_n) * k * elem_bytes;

    var best_panel: u32 = 1;
    var best_by_col: u32 = 0;
    var best_score: f64 = std.math.inf(f64);
    var best_ws: u64 = std.math.maxInt(u64);
    const wave: u64 = @max(@as(u64, 1), sm_count);

    for ([_]u32{ 0, 1 }) |by_col| {
        const major_tiles = if (by_col == 1) tiles_n else tiles_m;
        const other_tiles = if (by_col == 1) tiles_m else tiles_n;
        const panel_bytes = if (by_col == 1) row_bytes_b else row_bytes_a;
        const other_bytes = if (by_col == 1) row_bytes_a else row_bytes_b;

        const max_p: u32 = @max(@as(u32, 1), @min(major_tiles, max_panel));
        var p: u32 = 1;
        while (p <= max_p) : (p += 1) {
            const ws: u64 = @as(u64, p) * panel_bytes + other_bytes;
            if (ws > budget and p > 1) break;
            const panels = types.ceilDiv(major_tiles, p);
            const total_reads: f64 = @as(f64, @floatFromInt(major_tiles)) * @as(f64, @floatFromInt(panel_bytes)) +
                @as(f64, @floatFromInt(panels)) * @as(f64, @floatFromInt(other_tiles)) * @as(f64, @floatFromInt(other_bytes));
            const aligned_bonus: f64 = if ((@as(u64, p) * other_tiles) % wave == 0) 0.96 else 1.0;
            const score = total_reads * aligned_bonus;
            if (score < best_score or (score == best_score and ws < best_ws)) {
                best_score = score;
                best_ws = ws;
                best_panel = p;
                best_by_col = by_col;
            }
        }
    }
    return .{ .panel = best_panel, .by_columns = best_by_col };
}

pub fn selectGemmSm80(dev: types.DeviceInfo, kind: GemmKind, m: u32, n: u32, k: u32) GemmSm80Plan {
    return selectGemmSm80Core(dev, kind, m, n, k, true);
}

fn selectGemmSm80Core(
    dev: types.DeviceInfo,
    kind: GemmKind,
    m: u32,
    n: u32,
    k: u32,
    allow_n_tail: bool,
) GemmSm80Plan {
    if (m <= 32) {
        const kid = sm80FewRowsId(kind, m);
        const kl = types.ops_kernels[kid].launch;
        const tiles_n = types.ceilDiv(n, kl.tile_n);
        return .{
            .kernel_id = kid,
            .kind = kind,
            .is_few_rows = true,
            .tile_m = kl.tile_m,
            .tile_n = kl.tile_n,
            .tile_k = kl.tile_k,
            .tiles_m = 1,
            .tiles_n = tiles_n,
            .splits = 1,
            .dp_tiles = tiles_n,
            .panel = 1,
            .by_columns = 0,
            .launch = .{
                .grid = .{ @max(1, tiles_n), 1, 1 },
                .block = .{ kl.threads, 1, 1 },
                .shared_bytes = kl.shared_bytes,
            },
            .partials_bytes = 0,
            .counters_offset = 0,
            .total_workspace_bytes = 0,
        };
    }

    const candidates: []const Sm80Tile = switch (kind) {
        .store_bf16 => &sm80_store_bf16_tiles,
        .gated => &sm80_gated_tiles,
        .store_f32 => &sm80_store_f32_tiles,
    };

    var best_tile = candidates[candidates.len - 1];
    var best_splits: u32 = 1;
    var best_dp_tiles: u32 = 0;
    var best_sk_ctas: u32 = 0;
    var best_cost: f64 = std.math.inf(f64);
    var best_body_tn: u32 = 0;
    var best_tail: ?GemmSm80Plan = null;
    const sms = @max(@as(u32, 1), dev.sm_count);

    for (candidates) |t| {
        const block_cols = if (kind == .gated) t.tile_n / 2 else t.tile_n;
        const tm = types.ceilDiv(m, t.tile_m);
        const tn = types.ceilDiv(n, block_cols);
        const tiles = tm * tn;
        if (t.shared_bytes > dev.max_shared_mem_per_sm) continue;
        // Allow 192x192 whenever it fills >= 1 wave (or can serve as a 1-wave N-split body).
        if (t.tile_m == 192 and t.tile_n == 192) {
            if (tiles < sms) continue;
            if (kind == .gated and m < 4096) continue;
        }
        const k_steps = types.ceilDiv(k, t.tile_k);
        const tile_area: f64 = @floatFromInt(@as(u64, t.tile_m) * @as(u64, t.tile_n));
        // L2 bytes per FMA scales with tile perimeter/area: 192x192 reads 11% less from L2 than 128x256.
        const reuse_factor: f64 = 1.0 + 24.0 * @as(f64, @floatFromInt(t.tile_m + t.tile_n)) / tile_area;

        for ([_]u32{ 1, 2, 4, 8 }) |sp| {
            if (sp > 1 and k_steps / sp < 8) continue;
            const total_ctas = tiles * sp;
            const waves = types.ceilDiv(total_ctas, sms);
            const per_cta_k: f64 = @floatFromInt(types.ceilDiv(k_steps, sp) * t.tile_k);
            // Split-K adds FP32 partial store + load + atomic sync per split, heavily penalized if exceeding L2.
            const partials_bytes: u64 = if (sp > 1) @as(u64, tiles) * sp * t.tile_m * t.tile_n * 4 else 0;
            const macs_per_elem_split: f64 = if (partials_bytes > dev.l2_cache_bytes) 1400.0 else 600.0;
            const split_overhead: f64 = if (sp > 1)
                @as(f64, @floatFromInt(waves)) * tile_area * macs_per_elem_split
            else
                0.0;
            const cost = @as(f64, @floatFromInt(waves)) * tile_area * per_cta_k * reuse_factor + split_overhead;
            if (cost < best_cost) {
                best_cost = cost;
                best_tile = t;
                best_splits = sp;
                best_dp_tiles = tiles;
                best_sk_ctas = 0;
                best_body_tn = 0;
                best_tail = null;
            }
        }

        // Persistent 1-wave-per-SM hybrid DP + owner-reduces Stream-K:
        if (tiles > sms and tiles % sms != 0 and @as(u64, tiles) * k_steps >= 4 * @as(u64, sms)) {
            const full_waves = tiles / sms;
            const dp_tiles: u32 = if (full_waves >= 2) (full_waves - 1) * sms else 0;
            const sk_tiles = tiles - dp_tiles;
            const dp_waves = dp_tiles / sms;
            const sk_k_per_sm = types.ceilDiv(@as(u64, sk_tiles) * k_steps, sms);
            const eff_k: f64 = @floatFromInt((@as(u64, dp_waves) * k_steps + sk_k_per_sm) * t.tile_k);
            const sk_partials: u64 = @as(u64, sms) * t.tile_m * t.tile_n * 4;
            const sk_overhead_macs: f64 = if (sk_partials > dev.l2_cache_bytes) 1800.0 else 1200.0;
            const cost = tile_area * eff_k * reuse_factor + tile_area * sk_overhead_macs;
            if (cost < best_cost) {
                best_cost = cost;
                best_tile = t;
                best_splits = 1;
                best_dp_tiles = dp_tiles;
                best_sk_ctas = sms;
                best_body_tn = 0;
                best_tail = null;
            }
        }

        // Zero-workspace two-launch pure-DP N-tail split for `store_bf16`:
        // When a large tile has a wave overhang, peel whole `tile_n`-wide column strips to fit
        // cleanly into `full_waves` waves, and run the remaining columns with a smaller pure-DP
        // tile (reading A hot from L2, zero partials/atomics).
        if (allow_n_tail and kind == .store_bf16 and t.tile_n >= 192 and tiles > sms and tiles % sms != 0) {
            const full_waves = tiles / sms;
            const max_body_tn = (full_waves * sms) / tm;
            const min_body_tn = if (max_body_tn > 2) max_body_tn - 2 else 1;
            var body_tn: u32 = max_body_tn;
            while (body_tn >= min_body_tn) : (body_tn -= 1) {
                if (body_tn == 0 or body_tn >= tn) continue;
                const body_n = body_tn * t.tile_n;
                if (body_n >= n) continue;
                const rem_n = n - body_n;
                const body_tiles = tm * body_tn;
                const body_waves = types.ceilDiv(body_tiles, sms);
                if (body_waves >= types.ceilDiv(tiles, sms)) continue;
                const tp = selectGemmSm80Core(dev, .store_bf16, m, rem_n, k, false);
                if (tp.splits != 1 or tp.dp_tiles != tp.tiles_m * tp.tiles_n) continue;
                const tail_waves = types.ceilDiv(tp.tiles_m * tp.tiles_n, sms);
                const tail_area: f64 = @floatFromInt(@as(u64, tp.tile_m) * @as(u64, tp.tile_n));
                const tail_reuse: f64 = 1.0 + 24.0 * @as(f64, @floatFromInt(tp.tile_m + tp.tile_n)) / tail_area;
                const aligned_tail_bonus: f64 = if (rem_n % tp.tile_n == 0) 0.98 else 1.0;
                const body_cost = @as(f64, @floatFromInt(body_waves)) * tile_area * @as(f64, @floatFromInt(k)) * reuse_factor;
                const tail_cost = @as(f64, @floatFromInt(tail_waves)) * tail_area * @as(f64, @floatFromInt(k)) * tail_reuse * aligned_tail_bonus;
                // Small fixed cost (~3 us equivalent) for the second kernel launch.
                const launch_cost = tile_area * 120.0;
                const cost = body_cost + tail_cost + launch_cost;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_tile = t;
                    best_splits = 1;
                    best_dp_tiles = body_tiles;
                    best_sk_ctas = 0;
                    best_body_tn = body_tn;
                    best_tail = tp;
                }
                if (body_tn == 1) break;
            }
        }
    }

    const block_cols = if (kind == .gated) best_tile.tile_n / 2 else best_tile.tile_n;
    const tiles_m = types.ceilDiv(m, best_tile.tile_m);
    const tiles_n = if (best_body_tn > 0) best_body_tn else types.ceilDiv(n, block_cols);
    const tiles = tiles_m * tiles_n;
    const raster = chooseRaster(dev.l2_cache_bytes, sms, tiles_m, tiles_n, best_tile.tile_m, best_tile.tile_n, k, 2, 3, 5, 64);

    var partials_bytes: u64 = 0;
    var counters_offset: u64 = 0;
    var total_ws: u64 = 0;
    var grid_x: u32 = @max(1, tiles * best_splits);
    if (best_splits > 1) {
        partials_bytes = @as(u64, tiles) * best_splits * best_tile.tile_m * best_tile.tile_n * 4;
        counters_offset = types.alignUp(partials_bytes, 16);
        total_ws = counters_offset + @as(u64, tiles) * 4;
    } else if (best_sk_ctas > 0) {
        const sk_tiles = tiles - best_dp_tiles;
        partials_bytes = @as(u64, best_sk_ctas) * best_tile.tile_m * best_tile.tile_n * 4;
        counters_offset = types.alignUp(partials_bytes, 16);
        total_ws = counters_offset + @as(u64, sk_tiles) * 4;
        grid_x = best_sk_ctas;
    }

    const tail_n: u32 = if (best_tail != null) n - best_body_tn * best_tile.tile_n else 0;
    const tail_plan = best_tail orelse GemmSm80Plan{
        .kernel_id = 0,
        .kind = kind,
        .is_few_rows = false,
        .tile_m = 0,
        .tile_n = 0,
        .tile_k = 0,
        .tiles_m = 0,
        .tiles_n = 0,
        .splits = 1,
        .dp_tiles = 0,
        .panel = 1,
        .by_columns = 0,
        .launch = .{ .grid = .{ 1, 1, 1 }, .block = .{ 1, 1, 1 } },
        .partials_bytes = 0,
        .counters_offset = 0,
        .total_workspace_bytes = 0,
    };

    return .{
        .kernel_id = best_tile.kernel_id,
        .kind = kind,
        .is_few_rows = false,
        .tile_m = best_tile.tile_m,
        .tile_n = best_tile.tile_n,
        .tile_k = best_tile.tile_k,
        .tiles_m = tiles_m,
        .tiles_n = tiles_n,
        .splits = best_splits,
        .dp_tiles = best_dp_tiles,
        .panel = raster.panel,
        .by_columns = raster.by_columns,
        .launch = .{
            .grid = .{ grid_x, 1, 1 },
            .block = .{ best_tile.threads, 1, 1 },
            .shared_bytes = best_tile.shared_bytes,
        },
        .tail_n = tail_n,
        .tail_kernel_id = tail_plan.kernel_id,
        .tail_tiles_m = tail_plan.tiles_m,
        .tail_tiles_n = tail_plan.tiles_n,
        .tail_panel = tail_plan.panel,
        .tail_by_columns = tail_plan.by_columns,
        .tail_launch = tail_plan.launch,
        .partials_bytes = partials_bytes,
        .counters_offset = counters_offset,
        .total_workspace_bytes = total_ws,
    };
}

pub fn gemmWorkspaceBytes(dev: types.DeviceInfo, kind: GemmKind, m: u32, n: u32, k: u32) u64 {
    return selectGemmSm80(dev, kind, m, n, k).total_workspace_bytes;
}

const Sm89Tile = struct {
    kernel_id: u16,
    low_rank_kernel_id: u16,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    shared_bytes: u32,
    threads: u32,
};

fn sm89Tile(comptime name: []const u8, comptime lr_name: ?[]const u8) Sm89Tile {
    const id = types.opsKernelId(name);
    const l = types.ops_kernels[id].launch;
    return .{
        .kernel_id = id,
        .low_rank_kernel_id = if (lr_name) |ln| types.opsKernelId(ln) else id,
        .tile_m = l.tile_m,
        .tile_n = l.tile_n,
        .tile_k = l.tile_k,
        .shared_bytes = l.shared_bytes,
        .threads = l.threads,
    };
}

const sm89_rowwise_store = [_]Sm89Tile{
    sm89Tile("gemm_fp8_rowwise_sm89_128x256", null),
    sm89Tile("gemm_fp8_rowwise_sm89_64x128", null),
    sm89Tile("gemm_fp8_rowwise_sm89_32x64", null),
    sm89Tile("gemm_fp8_rowwise_sm89_128x128", null),
    sm89Tile("gemm_fp8_rowwise_sm89_128x64", null),
};
const sm89_rowwise_gated = [_]Sm89Tile{
    sm89Tile("gemm_fp8_rowwise_gated_sm89_128x256", null),
    sm89Tile("gemm_fp8_rowwise_gated_sm89_64x128", null),
    sm89Tile("gemm_fp8_rowwise_gated_sm89_32x64", null),
    sm89Tile("gemm_fp8_rowwise_gated_sm89_128x128", null),
    sm89Tile("gemm_fp8_rowwise_gated_sm89_128x64", null),
};
const sm89_rowwise_fast_store = [_]Sm89Tile{
    sm89Tile("gemm_fp8_rowwise_sm89_128x256_fast_accum", null),
    sm89Tile("gemm_fp8_rowwise_sm89_64x128_fast_accum", null),
    sm89Tile("gemm_fp8_rowwise_sm89_32x64_fast_accum", null),
    sm89Tile("gemm_fp8_rowwise_sm89_128x128_fast_accum", null),
    sm89Tile("gemm_fp8_rowwise_sm89_128x64_fast_accum", null),
};
const sm89_rowwise_fast_gated = [_]Sm89Tile{
    sm89Tile("gemm_fp8_rowwise_gated_sm89_128x256_fast_accum", null),
    sm89Tile("gemm_fp8_rowwise_gated_sm89_64x128_fast_accum", null),
    sm89Tile("gemm_fp8_rowwise_gated_sm89_32x64_fast_accum", null),
    sm89Tile("gemm_fp8_rowwise_gated_sm89_128x128_fast_accum", null),
    sm89Tile("gemm_fp8_rowwise_gated_sm89_128x64_fast_accum", null),
};
const sm89_block128_store = [_]Sm89Tile{
    sm89Tile("gemm_fp8_block128_sm89_128x256", null),
    sm89Tile("gemm_fp8_block128_sm89_64x128", null),
    sm89Tile("gemm_fp8_block128_sm89_32x64", null),
    sm89Tile("gemm_fp8_block128_sm89_128x128", null),
    sm89Tile("gemm_fp8_block128_sm89_128x64", null),
};
const sm89_block128_gated = [_]Sm89Tile{
    sm89Tile("gemm_fp8_block128_gated_sm89_128x256", null),
    sm89Tile("gemm_fp8_block128_gated_sm89_64x128", null),
    sm89Tile("gemm_fp8_block128_gated_sm89_32x64", null),
    sm89Tile("gemm_fp8_block128_gated_sm89_128x128", null),
    sm89Tile("gemm_fp8_block128_gated_sm89_128x64", null),
};
const sm89_block128_fast_store = [_]Sm89Tile{
    sm89Tile("gemm_fp8_block128_sm89_128x256_fast_accum", null),
    sm89Tile("gemm_fp8_block128_sm89_64x128_fast_accum", null),
    sm89Tile("gemm_fp8_block128_sm89_32x64_fast_accum", null),
    sm89Tile("gemm_fp8_block128_sm89_128x128_fast_accum", null),
    sm89Tile("gemm_fp8_block128_sm89_128x64_fast_accum", null),
};
const sm89_block128_fast_gated = [_]Sm89Tile{
    sm89Tile("gemm_fp8_block128_gated_sm89_128x256_fast_accum", null),
    sm89Tile("gemm_fp8_block128_gated_sm89_64x128_fast_accum", null),
    sm89Tile("gemm_fp8_block128_gated_sm89_32x64_fast_accum", null),
    sm89Tile("gemm_fp8_block128_gated_sm89_128x128_fast_accum", null),
    sm89Tile("gemm_fp8_block128_gated_sm89_128x64_fast_accum", null),
};
const sm89_mxfp8_store = [_]Sm89Tile{
    sm89Tile("gemm_mxfp8_sm89_128x256", "gemm_mxfp8_low_rank_sm89_128x256"),
    sm89Tile("gemm_mxfp8_sm89_128x128", "gemm_mxfp8_low_rank_sm89_128x128"),
    sm89Tile("gemm_mxfp8_sm89_64x128", "gemm_mxfp8_low_rank_sm89_64x128"),
    sm89Tile("gemm_mxfp8_sm89_32x64", "gemm_mxfp8_low_rank_sm89_32x64"),
    sm89Tile("gemm_mxfp8_sm89_32x32", "gemm_mxfp8_low_rank_sm89_32x32"),
};
const sm89_mxfp8_fast_store = [_]Sm89Tile{
    sm89Tile("gemm_mxfp8_sm89_128x256_fast_accum", "gemm_mxfp8_low_rank_sm89_128x256_fast_accum"),
    sm89Tile("gemm_mxfp8_sm89_128x128_fast_accum", "gemm_mxfp8_low_rank_sm89_128x128_fast_accum"),
    sm89Tile("gemm_mxfp8_sm89_64x128_fast_accum", "gemm_mxfp8_low_rank_sm89_64x128_fast_accum"),
    sm89Tile("gemm_mxfp8_sm89_32x64_fast_accum", "gemm_mxfp8_low_rank_sm89_32x64_fast_accum"),
    sm89Tile("gemm_mxfp8_sm89_32x32_fast_accum", "gemm_mxfp8_low_rank_sm89_32x32_fast_accum"),
};

const sm89_mxfp8_few_rows = sm89Tile("gemm_mxfp8_sm89_m16", null);

fn selectMxfp8FewRowsSm89(m: u32, n: u32) GemmFp8Sm89Plan {
    const t = sm89_mxfp8_few_rows;
    const tn = types.ceilDiv(n, t.tile_n);
    const wg = @max(@as(u32, 1), tn);
    return .{
        .kernel_id = t.kernel_id,
        .low_rank_kernel_id = t.kernel_id,
        .scaling = .mxfp8,
        .kind = .store,
        .fast_accum = false,
        .tile_m = t.tile_m,
        .tile_n = t.tile_n,
        .tile_k = t.tile_k,
        .tiles_m = if (m > 0) 1 else 0,
        .tiles_n = tn,
        .work_groups = wg,
        .data_parallel_tiles = tn,
        .panel = 1,
        .along_m = 0,
        .launch = .{
            .grid = .{ wg, 1, 1 },
            .block = .{ t.threads, 1, 1 },
            .shared_bytes = t.shared_bytes,
        },
        .partials_bytes = 0,
        .counters_offset = 0,
        .total_workspace_bytes = 0,
    };
}

/// Chooses the DP tile boundary for Hybrid DP + Stream-K tail-wave balancing on SM89 MXFP8.
/// When the final wave is sparse (`rem < sms / 2`), absorbs one full wave into Stream-K so
/// tiles split <= 2-way and all SMs share partial reduction in parallel.
fn chooseMxfp8HybridDpTiles(tiles: u32, k_tiles: u32, sms: u32) u32 {
    if (tiles <= sms or k_tiles < 2) return tiles;
    const rem = tiles % sms;
    if (rem == 0) return tiles;
    const full_waves = tiles / sms;
    const dp_tiles = if (rem * 2 < sms and full_waves >= 2)
        (full_waves - 1) * sms
    else
        full_waves * sms;
    const sk_tiles = tiles - dp_tiles;
    const sk_k_tiles: u64 = @as(u64, sk_tiles) * k_tiles;
    if (sk_k_tiles < sms or sk_k_tiles * (@as(u64, sms) + 1) >= (@as(u64, 1) << 32)) return tiles;
    const dp_only_k: u64 = @as(u64, full_waves + 1) * k_tiles;
    const hybrid_k: u64 = @as(u64, dp_tiles / sms) * k_tiles + types.ceilDiv(sk_k_tiles, sms);
    // Require saving >= 9 k-tiles (and >= 2% total work) so compute savings comfortably beat
    // cold-L2 partial workspace traffic + memset launch overhead.
    if (dp_only_k <= hybrid_k + 8) return tiles;
    if ((dp_only_k - hybrid_k) * 50 < dp_only_k) return tiles;
    return dp_tiles;
}

pub fn sm89GluKernelId(scaling: GemmFp8Scaling, fast_accum: bool) ?u16 {
    return switch (scaling) {
        .mxfp8 => if (fast_accum) types.opsKernelId("gemm_mxfp8_glu_quantize_sm89_128x256_fast_accum") else types.opsKernelId("gemm_mxfp8_glu_quantize_sm89_128x256"),
        .block128 => if (fast_accum) types.opsKernelId("gemm_fp8_block128_glu_quantize_sm89_128x256_fast_accum") else types.opsKernelId("gemm_fp8_block128_glu_quantize_sm89_128x256"),
        .rowwise, .tensorwise => if (fast_accum) types.opsKernelId("gemm_fp8_rowwise_glu_quantize_sm89_128x256_fast_accum") else types.opsKernelId("gemm_fp8_rowwise_glu_quantize_sm89_128x256"),
    };
}

pub fn selectGemmFp8Sm89(
    dev: types.DeviceInfo,
    scaling: GemmFp8Scaling,
    kind: GemmFp8Kind,
    fast_accum: bool,
    allow_stream_k: bool,
    m: u32,
    n: u32,
    k: u32,
) GemmFp8Sm89Plan {
    const sms = @max(@as(u32, 1), dev.sm_count);
    const effective_scaling: GemmFp8Scaling = if (scaling == .tensorwise) .rowwise else scaling;
    const is_gated = (kind == .gated or kind == .glu);
    const use_fast = fast_accum;

    // Dedicated skinny-M (`m <= 16`) FP8 decode kernels:
    // - `m <= 4`: 1-warp-per-row contiguous `ld.global.cs.v4.u32` streaming B with pre-scaled A in SMEM.
    // - `5 <= m <= 16`: direct register-to-MMA streaming B with L2::evict_first and L1-cached A.
    if (effective_scaling != .mxfp8 and kind == .store and m > 0 and m <= 16 and k >= 128 and k % 128 == 0 and n % 8 == 0) {
        const kid: u16 = switch (effective_scaling) {
            .block128 => if (m <= 4)
                types.opsKernelId("gemm_fp8_block128_sm89_m4")
            else if (m <= 8)
                types.opsKernelId("gemm_fp8_block128_sm89_m8")
            else
                types.opsKernelId("gemm_fp8_block128_sm89_m16"),
            .rowwise, .tensorwise => if (m <= 4)
                types.opsKernelId("gemm_fp8_rowwise_sm89_m4")
            else if (m <= 8)
                types.opsKernelId("gemm_fp8_rowwise_sm89_m8")
            else
                types.opsKernelId("gemm_fp8_rowwise_sm89_m16"),
            .mxfp8 => unreachable,
        };
        const kl = types.ops_kernels[kid].launch;
        const tn = n / kl.tile_n;
        const wg = if (m <= 4) @max(@as(u32, 1), @min(tn, sms * 3)) else @max(@as(u32, 1), tn);
        return .{
            .kernel_id = kid,
            .low_rank_kernel_id = kid,
            .scaling = scaling,
            .kind = .store,
            .fast_accum = use_fast,
            .tile_m = kl.tile_m,
            .tile_n = kl.tile_n,
            .tile_k = kl.tile_k,
            .tiles_m = 1,
            .tiles_n = tn,
            .work_groups = wg,
            .data_parallel_tiles = tn,
            .panel = 1,
            .along_m = 0,
            .launch = .{
                .grid = .{ wg, 1, 1 },
                .block = .{ kl.threads, 1, 1 },
                .shared_bytes = kl.shared_bytes,
            },
            .partials_bytes = 0,
            .counters_offset = 0,
            .total_workspace_bytes = 0,
        };
    }

    if (kind == .glu) {
        const kid = sm89GluKernelId(effective_scaling, use_fast) orelse types.opsKernelId("gemm_fp8_rowwise_glu_quantize_sm89_128x256");
        const kl = types.ops_kernels[kid].launch;
        const block_n = kl.tile_n / 2;
        const tm = types.ceilDiv(m, kl.tile_m);
        const tn = types.ceilDiv(n, block_n);
        const tiles = tm * tn;
        const wg = @max(@as(u32, 1), @min(tiles, sms));
        const k_tiles = types.ceilDiv(k, kl.tile_k);
        const dp_tiles = if (effective_scaling == .mxfp8 and allow_stream_k)
            chooseMxfp8HybridDpTiles(tiles, k_tiles, sms)
        else
            tiles;
        var partials_bytes: u64 = 0;
        var counters_offset: u64 = 0;
        var total_ws: u64 = 0;
        if (dp_tiles < tiles) {
            partials_bytes = @as(u64, 2) * wg * kl.tile_m * kl.tile_n * 4;
            counters_offset = types.alignUp(partials_bytes, 16);
            total_ws = counters_offset + @as(u64, tiles - dp_tiles) * 4;
        }
        const raster = if (effective_scaling == .mxfp8)
            chooseRaster(dev.l2_cache_bytes, sms, tm, tn, kl.tile_m, kl.tile_n, k, 1, 3, 4, 16)
        else
            chooseRaster(dev.l2_cache_bytes, sms, tm, tn, kl.tile_m, kl.tile_n, k, 1, 3, 5, 128);
        return .{
            .kernel_id = kid,
            .low_rank_kernel_id = kid,
            .scaling = scaling,
            .kind = .glu,
            .fast_accum = use_fast,
            .tile_m = kl.tile_m,
            .tile_n = kl.tile_n,
            .tile_k = kl.tile_k,
            .tiles_m = tm,
            .tiles_n = tn,
            .work_groups = wg,
            .data_parallel_tiles = dp_tiles,
            .panel = raster.panel,
            .along_m = raster.by_columns,
            .launch = .{
                .grid = .{ wg, 1, 1 },
                .block = .{ kl.threads, 1, 1 },
                .shared_bytes = kl.shared_bytes,
            },
            .partials_bytes = partials_bytes,
            .counters_offset = counters_offset,
            .total_workspace_bytes = total_ws,
        };
    }

    const candidates: []const Sm89Tile = switch (effective_scaling) {
        .mxfp8 => if (use_fast) &sm89_mxfp8_fast_store else &sm89_mxfp8_store,
        .block128 => if (use_fast)
            (if (is_gated) &sm89_block128_fast_gated else &sm89_block128_fast_store)
        else
            (if (is_gated) &sm89_block128_gated else &sm89_block128_store),
        .rowwise, .tensorwise => if (use_fast)
            (if (is_gated) &sm89_rowwise_fast_gated else &sm89_rowwise_fast_store)
        else
            (if (is_gated) &sm89_rowwise_gated else &sm89_rowwise_store),
    };

    var best_tile = candidates[0];
    var best_wg: u32 = 1;
    var best_dp: u32 = 1;
    var best_score: f64 = std.math.inf(f64);

    for (candidates) |t| {
        if (effective_scaling == .mxfp8 and t.tile_n == 32 and m > 32) continue;
        const block_n = if (is_gated) t.tile_n / 2 else t.tile_n;
        const tm = types.ceilDiv(m, t.tile_m);
        const tn = types.ceilDiv(n, block_n);
        const tiles = tm * tn;
        if (tiles == 0) continue;
        const k_tiles = types.ceilDiv(k, t.tile_k);
        const total_k_tiles = tiles * k_tiles;
        const tile_area: f64 = @floatFromInt(@as(u64, t.tile_m) * @as(u64, t.tile_n));
        const reuse: f64 = 1.0 + 96.0 / @as(f64, @floatFromInt(t.tile_m + t.tile_n));

        // Pure data-parallel candidate
        {
            const wg = @min(tiles, sms);
            const waves = types.ceilDiv(tiles, sms);
            const score = @as(f64, @floatFromInt(waves)) * tile_area * @as(f64, @floatFromInt(k)) * reuse;
            if (score < best_score) {
                best_score = score;
                best_tile = t;
                best_wg = wg;
                best_dp = tiles;
            }
        }

        // Stream-K candidates
        if (allow_stream_k and tiles < sms and k_tiles >= 2) {
            const max_share = @min(@as(u32, 4), sms / tiles);
            var share: u32 = 2;
            while (share <= max_share) : (share += 1) {
                const wg = @min(share * tiles, total_k_tiles);
                if (wg <= tiles) continue;
                const avg_k: f64 = @as(f64, @floatFromInt(total_k_tiles)) / @as(f64, @floatFromInt(wg));
                const sk_overhead: f64 = 1.08;
                const score = avg_k * @as(f64, @floatFromInt(t.tile_k)) * tile_area * reuse * sk_overhead;
                if (score < best_score) {
                    best_score = score;
                    best_tile = t;
                    best_wg = wg;
                    best_dp = 0;
                }
            }
        }
    }

    const block_n = if (is_gated) best_tile.tile_n / 2 else best_tile.tile_n;
    const tm = types.ceilDiv(m, best_tile.tile_m);
    var tn = types.ceilDiv(n, block_n);
    var tiles = tm * tn;

    // Hybrid DP + Stream-K tail-wave balancing for MXFP8 store GEMMs.
    if (effective_scaling == .mxfp8 and allow_stream_k and best_dp == tiles and tiles > sms) {
        const k_tiles = types.ceilDiv(k, best_tile.tile_k);
        const hybrid_dp = chooseMxfp8HybridDpTiles(tiles, k_tiles, sms);
        if (hybrid_dp < tiles) {
            best_dp = hybrid_dp;
            best_wg = sms;
        }
    }

    // Zero-workspace N-tail split: when a small final-wave overhang on a pure-DP 128x256 GEMM
    // can be eliminated by peeling off `c` 256-column strips (exact 128-col scale boundaries) and
    // running the narrow N-tail with a smaller pure-DP tile (reading A hot from L2, zero redundant
    // B reads, zero extra workspace).
    var tail_n: u32 = 0;
    var tail_kernel_id: u16 = 0;
    var tail_tiles_m: u32 = 0;
    var tail_tiles_n: u32 = 0;
    var tail_panel: u32 = 1;
    var tail_along_m: u32 = 0;
    var tail_launch: types.LaunchConfig = .{ .grid = .{ 1, 1, 1 }, .block = .{ 1, 1, 1 } };
    if (effective_scaling != .mxfp8 and kind == .store and best_tile.tile_n == 256 and best_dp == tiles and tiles > sms and tiles % sms != 0) {
        const overhang = tiles % sms;
        const peel_cols = types.ceilDiv(overhang, tm);
        if (peel_cols > 0 and peel_cols < tn) {
            const body_tn = tn - peel_cols;
            const split_n = body_tn * 256;
            if (split_n < n) {
                const rem_n = n - split_n;
                const body_tiles = tm * body_tn;
                if (types.ceilDiv(body_tiles, sms) < types.ceilDiv(tiles, sms)) {
                    const tail_plan = selectGemmFp8Sm89(dev, scaling, .store, fast_accum, false, m, rem_n, k);
                    const main_wave_work: f64 = @as(f64, @floatFromInt(@as(u64, best_tile.tile_m) * best_tile.tile_n)) *
                        (1.0 + 96.0 / @as(f64, @floatFromInt(best_tile.tile_m + best_tile.tile_n)));
                    const tail_waves = types.ceilDiv(tail_plan.tiles_m * tail_plan.tiles_n, sms);
                    const tail_work: f64 = @as(f64, @floatFromInt(tail_waves)) *
                        @as(f64, @floatFromInt(@as(u64, tail_plan.tile_m) * tail_plan.tile_n)) *
                        (1.0 + 96.0 / @as(f64, @floatFromInt(tail_plan.tile_m + tail_plan.tile_n)));
                    if (tail_work < 0.65 * main_wave_work) {
                        tn = body_tn;
                        tiles = body_tiles;
                        best_dp = body_tiles;
                        best_wg = @min(body_tiles, sms);
                        tail_n = rem_n;
                        tail_kernel_id = tail_plan.kernel_id;
                        tail_tiles_m = tail_plan.tiles_m;
                        tail_tiles_n = tail_plan.tiles_n;
                        tail_panel = tail_plan.panel;
                        tail_along_m = tail_plan.along_m;
                        tail_launch = tail_plan.launch;
                    }
                }
            }
        }
    }

    const raster = if (effective_scaling == .mxfp8)
        chooseRaster(dev.l2_cache_bytes, sms, tm, tn, best_tile.tile_m, best_tile.tile_n, k, 1, 3, 4, 16)
    else
        chooseRaster(dev.l2_cache_bytes, sms, tm, tn, best_tile.tile_m, best_tile.tile_n, k, 1, 3, 5, 128);
    const raster_panel = raster.panel;
    const raster_along_m = raster.by_columns;

    var partials_bytes: u64 = 0;
    var counters_offset: u64 = 0;
    var total_ws: u64 = 0;
    if (best_dp < tiles) {
        partials_bytes = @as(u64, 2) * best_wg * best_tile.tile_m * best_tile.tile_n * 4;
        counters_offset = types.alignUp(partials_bytes, 16);
        total_ws = counters_offset + @as(u64, tiles - best_dp) * 4;
    }

    return .{
        .kernel_id = best_tile.kernel_id,
        .low_rank_kernel_id = best_tile.low_rank_kernel_id,
        .scaling = scaling,
        .kind = kind,
        .fast_accum = use_fast,
        .tile_m = best_tile.tile_m,
        .tile_n = best_tile.tile_n,
        .tile_k = best_tile.tile_k,
        .tiles_m = tm,
        .tiles_n = tn,
        .work_groups = @max(1, best_wg),
        .data_parallel_tiles = best_dp,
        .panel = raster_panel,
        .along_m = raster_along_m,
        .launch = .{
            .grid = .{ @max(1, best_wg), 1, 1 },
            .block = .{ best_tile.threads, 1, 1 },
            .shared_bytes = best_tile.shared_bytes,
        },
        .tail_n = tail_n,
        .tail_kernel_id = tail_kernel_id,
        .tail_tiles_m = tail_tiles_m,
        .tail_tiles_n = tail_tiles_n,
        .tail_panel = tail_panel,
        .tail_along_m = tail_along_m,
        .tail_launch = tail_launch,
        .partials_bytes = partials_bytes,
        .counters_offset = counters_offset,
        .total_workspace_bytes = total_ws,
    };
}

pub fn gemmFp8Sm89WorkspaceBytes(
    dev: types.DeviceInfo,
    scaling: GemmFp8Scaling,
    gated: bool,
    fast_accum: bool,
    m: u32,
    n: u32,
    k: u32,
) u64 {
    const kind: GemmFp8Kind = if (gated) .gated else .store;
    return selectGemmFp8Sm89(dev, scaling, kind, fast_accum, true, m, n, k).total_workspace_bytes;
}

/// Returns true if any weight tile in `[0, tiles)` is split across more than one CTA.
pub fn hasSharedTiles(tiles: u32, k_blocks: u32, ctas: u32) bool {
    if (tiles == 0 or k_blocks == 0 or ctas == 0) return false;
    const units: u64 = @as(u64, tiles) * k_blocks;
    var tile: u32 = 0;
    while (tile < tiles) : (tile += 1) {
        const u_first: u64 = @as(u64, tile) * k_blocks;
        const u_last: u64 = u_first + k_blocks - 1;
        const first = ((u_first + 1) * ctas - 1) / units;
        const last = ((u_last + 1) * ctas - 1) / units;
        if (first != last) return true;
    }
    return false;
}

fn partialCount(tiles: u32, k_blocks: u32, ctas: u32) u32 {
    if (tiles == 0 or k_blocks == 0 or ctas == 0) return 0;
    const units: u64 = @as(u64, tiles) * k_blocks;
    var total: u32 = 0;
    var tile: u32 = 0;
    while (tile < tiles) : (tile += 1) {
        const u_first: u64 = @as(u64, tile) * k_blocks;
        const u_last: u64 = u_first + k_blocks - 1;
        const first: u32 = @intCast(((u_first + 1) * ctas - 1) / units);
        const last: u32 = @intCast(((u_last + 1) * ctas - 1) / units);
        if (first != last) total += (last - first + 1);
    }
    return total;
}

pub fn decodeReduceKernelId(recipe: Recipe, epilogue: ReduceEpilogue) u16 {
    return switch (recipe) {
        .mxfp8 => switch (epilogue) {
            .store => types.opsKernelId("gemm_decode_reduce_mxfp8_store"),
            .bias => types.opsKernelId("gemm_decode_reduce_mxfp8_bias"),
            .residual => types.opsKernelId("gemm_decode_reduce_mxfp8_residual"),
        },
        .fp8_block128_e8m0 => switch (epilogue) {
            .store => types.opsKernelId("gemm_decode_reduce_fp8_block128_e8m0_store"),
            .bias => types.opsKernelId("gemm_decode_reduce_fp8_block128_e8m0_bias"),
            .residual => types.opsKernelId("gemm_decode_reduce_fp8_block128_e8m0_residual"),
        },
        .fp8_block128_f32 => switch (epilogue) {
            .store => types.opsKernelId("gemm_decode_reduce_fp8_block128_f32_store"),
            .bias => types.opsKernelId("gemm_decode_reduce_fp8_block128_f32_bias"),
            .residual => types.opsKernelId("gemm_decode_reduce_fp8_block128_f32_residual"),
        },
        .fp8_rowwise => switch (epilogue) {
            .store => types.opsKernelId("gemm_decode_reduce_fp8_rowwise_store"),
            .bias => types.opsKernelId("gemm_decode_reduce_fp8_rowwise_bias"),
            .residual => types.opsKernelId("gemm_decode_reduce_fp8_rowwise_residual"),
        },
    };
}

fn recipeToSm89Scaling(recipe: Recipe) GemmFp8Scaling {
    return switch (recipe) {
        .mxfp8 => .mxfp8,
        .fp8_block128_e8m0, .fp8_block128_f32 => .block128,
        .fp8_rowwise => .rowwise,
    };
}

fn decodeSm90KernelId(recipe: Recipe, token_tile: u32, has_bias: bool) u16 {
    return switch (recipe) {
        .fp8_block128_e8m0 => switch (token_tile) {
            8 => types.opsKernelId("gemm_decode_fp8_block128_e8m0_sm90_t8"),
            16 => types.opsKernelId("gemm_decode_fp8_block128_e8m0_sm90_t16"),
            32 => types.opsKernelId("gemm_decode_fp8_block128_e8m0_sm90_t32"),
            64 => types.opsKernelId("gemm_decode_fp8_block128_e8m0_sm90_t64"),
            else => types.opsKernelId("gemm_decode_fp8_block128_e8m0_sm90_t128"),
        },
        .fp8_block128_f32 => switch (token_tile) {
            8 => types.opsKernelId("gemm_decode_fp8_block128_f32_sm90_t8"),
            16 => types.opsKernelId("gemm_decode_fp8_block128_f32_sm90_t16"),
            32 => types.opsKernelId("gemm_decode_fp8_block128_f32_sm90_t32"),
            64 => types.opsKernelId("gemm_decode_fp8_block128_f32_sm90_t64"),
            else => types.opsKernelId("gemm_decode_fp8_block128_f32_sm90_t128"),
        },
        .fp8_rowwise => if (has_bias) switch (token_tile) {
            8 => types.opsKernelId("gemm_decode_fp8_rowwise_sm90_t8_bias"),
            16 => types.opsKernelId("gemm_decode_fp8_rowwise_sm90_t16_bias"),
            32 => types.opsKernelId("gemm_decode_fp8_rowwise_sm90_t32_bias"),
            64 => types.opsKernelId("gemm_decode_fp8_rowwise_sm90_t64_bias"),
            else => types.opsKernelId("gemm_decode_fp8_rowwise_sm90_t128_bias"),
        } else switch (token_tile) {
            8 => types.opsKernelId("gemm_decode_fp8_rowwise_sm90_t8"),
            16 => types.opsKernelId("gemm_decode_fp8_rowwise_sm90_t16"),
            32 => types.opsKernelId("gemm_decode_fp8_rowwise_sm90_t32"),
            64 => types.opsKernelId("gemm_decode_fp8_rowwise_sm90_t64"),
            else => types.opsKernelId("gemm_decode_fp8_rowwise_sm90_t128"),
        },
        .mxfp8 => unreachable,
    };
}

fn gemmFp8Sm90KernelId(recipe: Recipe, has_bias: bool, fast_accum: bool, split: bool) u16 {
    return switch (recipe) {
        .fp8_block128_e8m0 => if (split)
            types.opsKernelId("gemm_fp8_block128_e8m0_sm90_split")
        else if (has_bias)
            types.opsKernelId("gemm_fp8_block128_e8m0_sm90_bias")
        else
            types.opsKernelId("gemm_fp8_block128_e8m0_sm90"),
        .fp8_block128_f32 => if (split)
            types.opsKernelId("gemm_fp8_block128_f32_sm90_split")
        else if (has_bias)
            types.opsKernelId("gemm_fp8_block128_f32_sm90_bias")
        else
            types.opsKernelId("gemm_fp8_block128_f32_sm90"),
        .fp8_rowwise => if (has_bias)
            types.opsKernelId("gemm_fp8_rowwise_sm90_bias")
        else if (fast_accum)
            types.opsKernelId("gemm_fp8_rowwise_sm90_fast_accum")
        else
            types.opsKernelId("gemm_fp8_rowwise_sm90"),
        .mxfp8 => unreachable,
    };
}

fn decodeSm100KernelId(recipe: Recipe, token_tile: u32) u16 {
    return switch (recipe) {
        .mxfp8 => switch (token_tile) {
            16 => types.opsKernelId("gemm_decode_mxfp8_sm100_t16"),
            32 => types.opsKernelId("gemm_decode_mxfp8_sm100_t32"),
            64 => types.opsKernelId("gemm_decode_mxfp8_sm100_t64"),
            else => types.opsKernelId("gemm_decode_mxfp8_sm100_t128"),
        },
        .fp8_block128_e8m0 => switch (token_tile) {
            16 => types.opsKernelId("gemm_decode_fp8_block128_sm100_t16"),
            32 => types.opsKernelId("gemm_decode_fp8_block128_sm100_t32"),
            64 => types.opsKernelId("gemm_decode_fp8_block128_sm100_t64"),
            else => types.opsKernelId("gemm_decode_fp8_block128_sm100_t128"),
        },
        .fp8_rowwise => switch (token_tile) {
            16 => types.opsKernelId("gemm_decode_fp8_rowwise_sm100_t16"),
            32 => types.opsKernelId("gemm_decode_fp8_rowwise_sm100_t32"),
            64 => types.opsKernelId("gemm_decode_fp8_rowwise_sm100_t64"),
            else => types.opsKernelId("gemm_decode_fp8_rowwise_sm100_t128"),
        },
        .fp8_block128_f32 => unreachable,
    };
}

fn gemmFp8Sm100KernelId(recipe: Recipe, transpose_a: bool, has_low_rank: bool) u16 {
    if (transpose_a) return types.opsKernelId("gemm_mxfp8_tn_sm100");
    if (has_low_rank) return types.opsKernelId("gemm_mxfp8_low_rank_sm100");
    return switch (recipe) {
        .mxfp8 => types.opsKernelId("gemm_mxfp8_sm100"),
        .fp8_block128_e8m0 => types.opsKernelId("gemm_fp8_block128_sm100"),
        .fp8_rowwise => types.opsKernelId("gemm_fp8_rowwise_sm100"),
        .fp8_block128_f32 => unreachable,
    };
}

fn decodeSm120KernelId(recipe: Recipe, token_tile: u32) u16 {
    return switch (recipe) {
        .mxfp8 => switch (token_tile) {
            16 => types.opsKernelId("gemm_decode_mxfp8_sm120_t16"),
            32 => types.opsKernelId("gemm_decode_mxfp8_sm120_t32"),
            64 => types.opsKernelId("gemm_decode_mxfp8_sm120_t64"),
            else => types.opsKernelId("gemm_decode_mxfp8_sm120_t128"),
        },
        .fp8_block128_e8m0 => switch (token_tile) {
            16 => types.opsKernelId("gemm_decode_fp8_block128_e8m0_sm120_t16"),
            32 => types.opsKernelId("gemm_decode_fp8_block128_e8m0_sm120_t32"),
            64 => types.opsKernelId("gemm_decode_fp8_block128_e8m0_sm120_t64"),
            else => types.opsKernelId("gemm_decode_fp8_block128_e8m0_sm120_t128"),
        },
        .fp8_block128_f32 => switch (token_tile) {
            16 => types.opsKernelId("gemm_decode_fp8_block128_f32_sm120_t16"),
            32 => types.opsKernelId("gemm_decode_fp8_block128_f32_sm120_t32"),
            64 => types.opsKernelId("gemm_decode_fp8_block128_f32_sm120_t64"),
            else => types.opsKernelId("gemm_decode_fp8_block128_f32_sm120_t128"),
        },
        .fp8_rowwise => switch (token_tile) {
            16 => types.opsKernelId("gemm_decode_fp8_rowwise_sm120_t16"),
            32 => types.opsKernelId("gemm_decode_fp8_rowwise_sm120_t32"),
            64 => types.opsKernelId("gemm_decode_fp8_rowwise_sm120_t64"),
            else => types.opsKernelId("gemm_decode_fp8_rowwise_sm120_t128"),
        },
    };
}

fn gemmFp8Sm120WideId(recipe: Recipe, has_low_rank: bool, split: bool) u16 {
    if (has_low_rank) return types.opsKernelId("gemm_mxfp8_low_rank_sm120_128x256x128");
    if (split) return switch (recipe) {
        .mxfp8 => types.opsKernelId("gemm_mxfp8_split_sm120_128x256x128"),
        .fp8_block128_e8m0 => types.opsKernelId("gemm_fp8_block128_e8m0_split_sm120_128x256x128"),
        .fp8_block128_f32 => types.opsKernelId("gemm_fp8_block128_f32_split_sm120_128x256x128"),
        .fp8_rowwise => types.opsKernelId("gemm_fp8_rowwise_split_sm120_128x256x128"),
    };
    return switch (recipe) {
        .mxfp8 => types.opsKernelId("gemm_mxfp8_sm120_128x256x128"),
        .fp8_block128_e8m0 => types.opsKernelId("gemm_fp8_block128_e8m0_sm120_128x256x128"),
        .fp8_block128_f32 => types.opsKernelId("gemm_fp8_block128_f32_sm120_128x256x128"),
        .fp8_rowwise => types.opsKernelId("gemm_fp8_rowwise_sm120_128x256x128"),
    };
}

fn gemmFp8Sm120SquareId(recipe: Recipe, has_low_rank: bool) u16 {
    if (has_low_rank) return types.opsKernelId("gemm_mxfp8_low_rank_sm120_128x128x128");
    return switch (recipe) {
        .mxfp8 => types.opsKernelId("gemm_mxfp8_sm120_128x128x128"),
        .fp8_block128_e8m0 => types.opsKernelId("gemm_fp8_block128_e8m0_sm120_128x128x128"),
        .fp8_block128_f32 => types.opsKernelId("gemm_fp8_block128_f32_sm120_128x128x128"),
        .fp8_rowwise => types.opsKernelId("gemm_fp8_rowwise_sm120_128x128x128"),
    };
}

fn tokenTileSm90(m: u32) u32 {
    if (m <= 8) return 8;
    if (m <= 16) return 16;
    if (m <= 32) return 32;
    if (m <= 64) return 64;
    return 128;
}

fn tokenTile16(m: u32) u32 {
    if (m <= 16) return 16;
    if (m <= 32) return 32;
    if (m <= 64) return 64;
    return 128;
}

fn sm120TailCost(bands: u32, wide_cols: u32, sq_cols: u32, sms: u32, tail: u32) f64 {
    const w_waves = types.ceilDiv((bands - tail) * wide_cols, sms);
    const s_waves = if (tail > 0) types.ceilDiv(tail * sq_cols, sms) else 0;
    return @as(f64, @floatFromInt(w_waves)) + 0.56 * @as(f64, @floatFromInt(s_waves)) + if (tail > 0) @as(f64, 0.1) else 0.0;
}

pub fn selectGemmFp8(
    dev: types.DeviceInfo,
    recipe: Recipe,
    m: u32,
    n: u32,
    padded_n: u32,
    k: u32,
    has_bias: bool,
    has_residual: bool,
    has_low_rank: bool,
    transpose_a: bool,
    fast_accum: bool,
) !GemmFp8Plan {
    const sms = @max(@as(u32, 1), dev.sm_count);
    const epilogue: ReduceEpilogue = if (has_residual) .residual else if (has_bias) .bias else .store;

    // SM89 (Ada) fallback / native path
    if (dev.cc_major == 8) {
        if (transpose_a) return error.UnsupportedOnArch;
        const s89 = if (recipe == .mxfp8 and !has_low_rank and m > 0 and m <= 16 and n % 8 == 0)
            selectMxfp8FewRowsSm89(m, n)
        else blk: {
            const allow_sk = (recipe == .mxfp8) or (m >= 65 and m <= 256);
            break :blk selectGemmFp8Sm89(dev, recipeToSm89Scaling(recipe), .store, fast_accum, allow_sk, m, padded_n, k);
        };
        const kid = if (has_low_rank and recipe == .mxfp8) s89.low_rank_kernel_id else s89.kernel_id;
        return .{
            .path = .sm89_tiled,
            .recipe = recipe,
            .kernel_id = kid,
            .tail_kernel_id = kid,
            .reduce_kernel_id = 0,
            .has_reduce = false,
            .tile_m = s89.tile_m,
            .tile_n = s89.tile_n,
            .tile_k = s89.tile_k,
            .token_tile = 0,
            .ctas = s89.work_groups,
            .whole = 0,
            .splits = 1,
            .tail_bands = 0,
            .bands = s89.tiles_m,
            .transpose_a = false,
            .has_low_rank = has_low_rank,
            .launch = s89.launch,
            .sm89_plan = s89,
            .partials_bytes = s89.partials_bytes,
            .counters_offset = s89.counters_offset,
            .total_workspace_bytes = s89.total_workspace_bytes,
        };
    }

    // SM90a (Hopper)
    if (dev.cc_major == 9 and dev.cc_minor == 0) {
        if (recipe == .mxfp8 or has_residual or has_low_rank or transpose_a) return error.UnsupportedOnArch;
        const k_blocks = types.ceilDiv(k, 128);
        const decode_ok = m > 0 and m <= 128 and k % 128 == 0 and padded_n % 128 == 0 and (recipe == .fp8_rowwise or !has_bias);
        if (decode_ok) {
            const tt = tokenTileSm90(m);
            const tiles = padded_n / 128;
            const units = tiles * k_blocks;
            const upper = @max(@as(u32, 1), @min(sms, units));
            const lower = @max(@as(u32, 1), (upper * 9) / 10);
            var best_ctas = upper;
            var best_score: f64 = std.math.inf(f64);
            const t_f: f64 = @floatFromInt(tt);
            const units_f: f64 = @floatFromInt(units);
            var c = lower;
            while (c <= upper) : (c += 1) {
                const waves_f: f64 = @floatFromInt(types.ceilDiv(units, c));
                const compute = @max(units_f * 16384.0 / 2.605e6, waves_f * (0.30 + 0.0026 * t_f));
                const reduce_cost: f64 = @as(f64, @floatFromInt(partialCount(tiles, k_blocks, c))) * 2.0 * t_f * 512.0 / 3.025e6;
                const score = compute + reduce_cost;
                if (score < best_score) {
                    best_score = score;
                    best_ctas = c;
                }
            }
            const kid = decodeSm90KernelId(recipe, tt, has_bias);
            const kl = types.ops_kernels[kid].launch;
            const ws: u64 = @as(u64, best_ctas) * 2 * tt * 128 * 4;
            const red_id = decodeReduceKernelId(recipe, if (has_bias) .bias else .store);
            return .{
                .path = .sm90_decode,
                .recipe = recipe,
                .kernel_id = kid,
                .tail_kernel_id = kid,
                .reduce_kernel_id = red_id,
                .has_reduce = hasSharedTiles(tiles, k_blocks, best_ctas),
                .tile_m = 128,
                .tile_n = tt,
                .tile_k = 128,
                .token_tile = tt,
                .ctas = best_ctas,
                .whole = 0,
                .splits = 1,
                .tail_bands = 0,
                .bands = 0,
                .transpose_a = false,
                .has_low_rank = false,
                .launch = .{
                    .grid = .{ best_ctas, 1, 1 },
                    .block = .{ kl.threads, 1, 1 },
                    .shared_bytes = kl.shared_bytes,
                    .pdl = true,
                },
                .sm89_plan = null,
                .partials_bytes = ws,
                .counters_offset = 0,
                .total_workspace_bytes = ws,
            };
        }

        const base_kid = gemmFp8Sm90KernelId(recipe, has_bias, fast_accum, false);
        const base_kl = types.ops_kernels[base_kid].launch;
        const pairs_m = types.ceilDiv(m, 2 * base_kl.tile_m);
        const tiles_n = types.ceilDiv(padded_n, base_kl.tile_n);
        const tiles = pairs_m * tiles_n;
        const slots = @max(@as(u32, 1), sms / 2);

        if (recipe != .fp8_rowwise and !has_bias and !fast_accum and tiles > slots) {
            const tail = tiles % slots;
            if (tail > 0) {
                const max_sp = @min(slots / tail, k_blocks / 4);
                const splits = @max(@as(u32, 1), @min(max_sp, 8));
                if (splits > 1) {
                    const gain = (1.0 - 1.0 / @as(f64, @floatFromInt(splits))) / @as(f64, @floatFromInt(types.ceilDiv(tiles, slots)));
                    if (gain >= 0.06) {
                        const skid = gemmFp8Sm90KernelId(recipe, false, false, true);
                        const skl = types.ops_kernels[skid].launch;
                        const whole = tiles - tail;
                        const groups: u64 = @as(u64, tail) * 2 * (skl.tile_m / 64);
                        const partials_bytes: u64 = groups * splits * (skl.tile_n / 8) * 128 * 16;
                        const counters_offset = types.alignUp(partials_bytes, 16);
                        const total_ws = counters_offset + groups * 4;
                        const clusters = @max(@as(u32, 1), @min(whole + tail * splits, slots));
                        const raster = chooseRaster(dev.l2_cache_bytes, slots, pairs_m, tiles_n, 2 * skl.tile_m, skl.tile_n, k, 1, 3, 4, 128);
                        return .{
                            .path = .sm90_split,
                            .recipe = recipe,
                            .kernel_id = skid,
                            .tail_kernel_id = skid,
                            .reduce_kernel_id = 0,
                            .has_reduce = false,
                            .tile_m = skl.tile_m,
                            .tile_n = skl.tile_n,
                            .tile_k = skl.tile_k,
                            .token_tile = 0,
                            .ctas = 2 * clusters,
                            .whole = whole,
                            .splits = splits,
                            .tail_bands = 0,
                            .bands = pairs_m,
                            .panel = raster.panel,
                            .by_columns = raster.by_columns,
                            .transpose_a = false,
                            .has_low_rank = false,
                            .launch = .{
                                .grid = .{ 2 * clusters, 1, 1 },
                                .block = .{ skl.threads, 1, 1 },
                                .cluster = .{ 2, 1, 1 },
                                .shared_bytes = skl.shared_bytes,
                            },
                            .sm89_plan = null,
                            .partials_bytes = partials_bytes,
                            .counters_offset = counters_offset,
                            .total_workspace_bytes = total_ws,
                        };
                    }
                }
            }
        }

        const clusters = @max(@as(u32, 1), @min(tiles, slots));
        const raster = chooseRaster(dev.l2_cache_bytes, slots, pairs_m, tiles_n, 2 * base_kl.tile_m, base_kl.tile_n, k, 1, 3, 4, 128);
        return .{
            .path = .sm90_tiled,
            .recipe = recipe,
            .kernel_id = base_kid,
            .tail_kernel_id = base_kid,
            .reduce_kernel_id = 0,
            .has_reduce = false,
            .tile_m = base_kl.tile_m,
            .tile_n = base_kl.tile_n,
            .tile_k = base_kl.tile_k,
            .token_tile = 0,
            .ctas = 2 * clusters,
            .whole = 0,
            .splits = 1,
            .tail_bands = 0,
            .bands = pairs_m,
            .panel = raster.panel,
            .by_columns = raster.by_columns,
            .transpose_a = false,
            .has_low_rank = false,
            .launch = .{
                .grid = .{ 2 * clusters, 1, 1 },
                .block = .{ base_kl.threads, 1, 1 },
                .cluster = .{ 2, 1, 1 },
                .shared_bytes = base_kl.shared_bytes,
            },
            .sm89_plan = null,
            .partials_bytes = 0,
            .counters_offset = 0,
            .total_workspace_bytes = 0,
        };
    }

    // SM100f (Blackwell tcgen05)
    if (dev.cc_major == 10) {
        if (recipe == .fp8_block128_f32) {
            if (transpose_a or has_low_rank) return error.UnsupportedOnArch;
            const s89 = selectGemmFp8Sm89(dev, .block128, .store, fast_accum, false, m, padded_n, k);
            return .{
                .path = .sm89_tiled,
                .recipe = recipe,
                .kernel_id = s89.kernel_id,
                .tail_kernel_id = s89.kernel_id,
                .reduce_kernel_id = 0,
                .has_reduce = false,
                .tile_m = s89.tile_m,
                .tile_n = s89.tile_n,
                .tile_k = s89.tile_k,
                .token_tile = 0,
                .ctas = s89.work_groups,
                .whole = 0,
                .splits = 1,
                .tail_bands = 0,
                .bands = s89.tiles_m,
                .transpose_a = false,
                .has_low_rank = false,
                .launch = s89.launch,
                .sm89_plan = s89,
                .partials_bytes = s89.partials_bytes,
                .counters_offset = s89.counters_offset,
                .total_workspace_bytes = s89.total_workspace_bytes,
            };
        }
        if (recipe == .fp8_block128_e8m0 and k > 45056) return error.UnsupportedShape;
        if (transpose_a and (recipe != .mxfp8 or has_bias or has_residual or has_low_rank)) return error.UnsupportedOnArch;
        if (has_low_rank and (recipe != .mxfp8 or has_residual)) return error.UnsupportedOnArch;

        const k_blocks = types.ceilDiv(k, 128);
        if (!transpose_a and !has_low_rank and m > 0 and m <= 128 and k % 128 == 0 and padded_n % 128 == 0) {
            const tiles = padded_n / 128;
            const handoff_to_tiled = m > 64 and @as(f64, @floatFromInt(tiles)) >= 0.85 * @as(f64, @floatFromInt(sms));
            if (!handoff_to_tiled) {
                const tt = tokenTile16(m);
                const units = tiles * k_blocks;
                const mult = if (tiles > 0) tiles * (sms / tiles) else 0;
                const base_ctas = if (@as(f64, @floatFromInt(mult)) >= 0.85 * @as(f64, @floatFromInt(sms))) mult else sms;
                const ctas = @max(@as(u32, 1), @min(base_ctas, units));
                const kid = decodeSm100KernelId(recipe, tt);
                const kl = types.ops_kernels[kid].launch;
                const ws: u64 = @as(u64, ctas) * 2 * tt * 128 * 4;
                return .{
                    .path = .sm100_decode,
                    .recipe = recipe,
                    .kernel_id = kid,
                    .tail_kernel_id = kid,
                    .reduce_kernel_id = decodeReduceKernelId(recipe, epilogue),
                    .has_reduce = hasSharedTiles(tiles, k_blocks, ctas),
                    .tile_m = 128,
                    .tile_n = tt,
                    .tile_k = 128,
                    .token_tile = tt,
                    .ctas = ctas,
                    .whole = 0,
                    .splits = 1,
                    .tail_bands = 0,
                    .bands = 0,
                    .transpose_a = false,
                    .has_low_rank = false,
                    .launch = .{
                        .grid = .{ ctas, 1, 1 },
                        .block = .{ kl.threads, 1, 1 },
                        .shared_bytes = kl.shared_bytes,
                        .pdl = true,
                    },
                    .sm89_plan = null,
                    .partials_bytes = ws,
                    .counters_offset = 0,
                    .total_workspace_bytes = ws,
                };
            }
        }

        const kid = gemmFp8Sm100KernelId(recipe, transpose_a, has_low_rank);
        const kl = types.ops_kernels[kid].launch;
        const tiles_m = types.ceilDiv(m, 256);
        const tiles_n = types.ceilDiv(n, 256);
        const total_tiles = tiles_m * tiles_n;
        const slots = @max(@as(u32, 1), sms / 2);
        const clusters = if (recipe == .fp8_block128_e8m0)
            @max(@as(u32, 1), total_tiles)
        else
            @max(@as(u32, 1), @min(total_tiles, slots));
        const raster = chooseRaster(dev.l2_cache_bytes, slots, tiles_m, tiles_n, 256, 256, k, 1, 3, 4, 128);
        return .{
            .path = .sm100_tiled,
            .recipe = recipe,
            .kernel_id = kid,
            .tail_kernel_id = kid,
            .reduce_kernel_id = 0,
            .has_reduce = false,
            .tile_m = 256,
            .tile_n = 256,
            .tile_k = 128,
            .token_tile = 0,
            .ctas = 2 * clusters,
            .whole = 0,
            .splits = 1,
            .tail_bands = 0,
            .bands = tiles_m,
            .panel = raster.panel,
            .by_columns = raster.by_columns,
            .transpose_a = transpose_a,
            .has_low_rank = has_low_rank,
            .launch = .{
                .grid = .{ 2 * clusters, 1, 1 },
                .block = .{ kl.threads, 1, 1 },
                .cluster = .{ 2, 1, 1 },
                .shared_bytes = kl.shared_bytes,
            },
            .sm89_plan = null,
            .partials_bytes = 0,
            .counters_offset = 0,
            .total_workspace_bytes = 0,
        };
    }

    // SM120f (GeForce/Workstation Blackwell)
    if (dev.cc_major == 12) {
        if (transpose_a) return error.UnsupportedOnArch;
        if (has_low_rank and recipe != .mxfp8) return error.UnsupportedOnArch;

        const k_blocks = types.ceilDiv(k, 128);
        if (!has_low_rank and m > 0 and m <= 128 and k % 128 == 0 and padded_n % 128 == 0) {
            const tt = tokenTile16(m);
            const tiles = padded_n / 128;
            const ctas = @max(@as(u32, 1), @min(sms, tiles * k_blocks));
            const kid = decodeSm120KernelId(recipe, tt);
            const kl = types.ops_kernels[kid].launch;
            const ws: u64 = @as(u64, ctas) * 2 * tt * 128 * 4;
            return .{
                .path = .sm120_decode,
                .recipe = recipe,
                .kernel_id = kid,
                .tail_kernel_id = kid,
                .reduce_kernel_id = decodeReduceKernelId(recipe, epilogue),
                .has_reduce = hasSharedTiles(tiles, k_blocks, ctas),
                .tile_m = 128,
                .tile_n = tt,
                .tile_k = 128,
                .token_tile = tt,
                .ctas = ctas,
                .whole = 0,
                .splits = 1,
                .tail_bands = 0,
                .bands = 0,
                .transpose_a = false,
                .has_low_rank = false,
                .launch = .{
                    .grid = .{ ctas, 1, 1 },
                    .block = .{ kl.threads, 1, 1 },
                    .shared_bytes = kl.shared_bytes,
                    .pdl = true,
                },
                .sm89_plan = null,
                .partials_bytes = ws,
                .counters_offset = 0,
                .total_workspace_bytes = ws,
            };
        }

        const bands = types.ceilDiv(m, 128);
        const wide_cols = types.ceilDiv(n, 256);
        const sq_cols = types.ceilDiv(n, 128);
        const wide_id = gemmFp8Sm120WideId(recipe, has_low_rank, false);
        const sq_id = gemmFp8Sm120SquareId(recipe, has_low_rank);
        const wkl = types.ops_kernels[wide_id].launch;

        if (bands * wide_cols > sms and !has_low_rank) {
            var best_tail: u32 = 0;
            var best_tail_cost: f64 = sm120TailCost(bands, wide_cols, sq_cols, sms, 0);
            var t: u32 = 1;
            while (t < bands) : (t += 1) {
                const c = sm120TailCost(bands, wide_cols, sq_cols, sms, t);
                if (c < best_tail_cost) {
                    best_tail_cost = c;
                    best_tail = t;
                }
            }

            if ((recipe == .mxfp8 or recipe == .fp8_rowwise) and k % 128 == 0 and padded_n % 128 == 0 and n % 8 == 0 and bands >= 1 and k_blocks >= 2) {
                const max_sp = @min(k_blocks, 8);
                var best_sp: u32 = 0;
                var best_sp_cost: f64 = best_tail_cost;
                var sp: u32 = 2;
                while (sp <= max_sp) : (sp += 1) {
                    const body_waves = types.ceilDiv((bands - 1) * wide_cols, sms);
                    const split_waves = types.ceilDiv(sp * wide_cols, sms);
                    const cost = @as(f64, @floatFromInt(body_waves)) + @as(f64, @floatFromInt(split_waves)) * (1.0 / @as(f64, @floatFromInt(sp)) + 0.05) + 0.03 * @as(f64, @floatFromInt(sp)) + 0.24;
                    if (cost < best_sp_cost) {
                        best_sp_cost = cost;
                        best_sp = sp;
                    }
                }
                if (best_sp >= 2) {
                    const skid = gemmFp8Sm120WideId(recipe, false, true);
                    const skl = types.ops_kernels[skid].launch;
                    const ws: u64 = @as(u64, padded_n / 128) * best_sp * 2 * 128 * 128 * 4;
                    const split_raster = chooseRaster(dev.l2_cache_bytes, sms, bands - 1, wide_cols, 128, 256, k, 1, 3, 4, 128);
                    return .{
                        .path = .sm120_split,
                        .recipe = recipe,
                        .kernel_id = skid,
                        .tail_kernel_id = skid,
                        .reduce_kernel_id = decodeReduceKernelId(recipe, epilogue),
                        .has_reduce = true,
                        .tile_m = 128,
                        .tile_n = 256,
                        .tile_k = 128,
                        .token_tile = 128,
                        .ctas = (padded_n / 128) * best_sp,
                        .whole = 0,
                        .splits = best_sp,
                        .tail_bands = 0,
                        .bands = bands,
                        .panel = split_raster.panel,
                        .by_columns = split_raster.by_columns,
                        .transpose_a = false,
                        .has_low_rank = false,
                        .launch = .{
                            .grid = .{ (bands - 1 + best_sp) * wide_cols, 1, 1 },
                            .block = .{ skl.threads, 1, 1 },
                            .shared_bytes = skl.shared_bytes,
                        },
                        .sm89_plan = null,
                        .partials_bytes = ws,
                        .counters_offset = 0,
                        .total_workspace_bytes = ws,
                    };
                }
            }

            const wide_bands = bands - best_tail;
            const raster = chooseRaster(dev.l2_cache_bytes, sms, wide_bands, wide_cols, 128, 256, k, 1, 3, 4, 128);
            const tail_raster = chooseRaster(dev.l2_cache_bytes, sms, best_tail, sq_cols, 128, 128, k, 1, 3, 4, 128);
            return .{
                .path = .sm120_tiled,
                .recipe = recipe,
                .kernel_id = wide_id,
                .tail_kernel_id = sq_id,
                .reduce_kernel_id = 0,
                .has_reduce = false,
                .tile_m = 128,
                .tile_n = 256,
                .tile_k = 128,
                .token_tile = 0,
                .ctas = 0,
                .whole = 0,
                .splits = 1,
                .tail_bands = best_tail,
                .bands = bands,
                .panel = raster.panel,
                .by_columns = raster.by_columns,
                .tail_panel = tail_raster.panel,
                .tail_by_columns = tail_raster.by_columns,
                .transpose_a = false,
                .has_low_rank = has_low_rank,
                .launch = .{
                    .grid = .{ wide_bands * wide_cols, 1, 1 },
                    .block = .{ wkl.threads, 1, 1 },
                    .shared_bytes = wkl.shared_bytes,
                },
                .sm89_plan = null,
                .partials_bytes = 0,
                .counters_offset = 0,
                .total_workspace_bytes = 0,
            };
        }

        const raster = chooseRaster(dev.l2_cache_bytes, sms, bands, wide_cols, 128, 256, k, 1, 3, 4, 128);
        return .{
            .path = .sm120_tiled,
            .recipe = recipe,
            .kernel_id = wide_id,
            .tail_kernel_id = sq_id,
            .reduce_kernel_id = 0,
            .has_reduce = false,
            .tile_m = 128,
            .tile_n = 256,
            .tile_k = 128,
            .token_tile = 0,
            .ctas = 0,
            .whole = 0,
            .splits = 1,
            .tail_bands = 0,
            .bands = bands,
            .panel = raster.panel,
            .by_columns = raster.by_columns,
            .transpose_a = false,
            .has_low_rank = has_low_rank,
            .launch = .{
                .grid = .{ bands * wide_cols, 1, 1 },
                .block = .{ wkl.threads, 1, 1 },
                .shared_bytes = wkl.shared_bytes,
            },
            .sm89_plan = null,
            .partials_bytes = 0,
            .counters_offset = 0,
            .total_workspace_bytes = 0,
        };
    }

    return error.UnsupportedOnArch;
}

pub fn gemmFp8WorkspaceBytes(
    dev: types.DeviceInfo,
    recipe: Recipe,
    m: u32,
    n: u32,
    padded_n: u32,
    k: u32,
    has_bias: bool,
    has_residual: bool,
    has_low_rank: bool,
    transpose_a: bool,
    fast_accum: bool,
) u64 {
    const plan = selectGemmFp8(dev, recipe, m, n, padded_n, k, has_bias, has_residual, has_low_rank, transpose_a, fast_accum) catch return 0;
    return plan.total_workspace_bytes;
}

fn gluQuantizeKernelId(recipe: Recipe, act: GluAct, hidden: u32) struct { id: u16, one_pass: bool } {
    return switch (recipe) {
        .mxfp8 => .{
            .id = if (act == .swiglu) types.opsKernelId("glu_quantize_mxfp8_swiglu") else types.opsKernelId("glu_quantize_mxfp8_geglu_tanh"),
            .one_pass = true,
        },
        .fp8_block128_e8m0 => .{
            .id = if (act == .swiglu) types.opsKernelId("glu_quantize_fp8_block128_e8m0_swiglu") else types.opsKernelId("glu_quantize_fp8_block128_e8m0_geglu_tanh"),
            .one_pass = true,
        },
        .fp8_block128_f32 => .{
            .id = if (act == .swiglu) types.opsKernelId("glu_quantize_fp8_block128_f32_swiglu") else types.opsKernelId("glu_quantize_fp8_block128_f32_geglu_tanh"),
            .one_pass = true,
        },
        .fp8_rowwise => if (act == .swiglu and hidden <= 24576)
            .{ .id = types.opsKernelId("glu_quantize_fp8_rowwise_swiglu"), .one_pass = true }
        else
            .{
                .id = if (act == .swiglu) types.opsKernelId("glu_bf16_swiglu") else types.opsKernelId("glu_bf16_geglu_tanh"),
                .one_pass = false,
            },
    };
}

fn gemmFp8Sm90GluKernelId(recipe: Recipe, act: GluAct) u16 {
    return switch (recipe) {
        .fp8_block128_e8m0 => if (act == .swiglu) types.opsKernelId("gemm_fp8_block128_e8m0_glu_quantize_swiglu_sm90") else types.opsKernelId("gemm_fp8_block128_e8m0_glu_quantize_geglu_tanh_sm90"),
        .fp8_block128_f32 => if (act == .swiglu) types.opsKernelId("gemm_fp8_block128_f32_glu_quantize_swiglu_sm90") else types.opsKernelId("gemm_fp8_block128_f32_glu_quantize_geglu_tanh_sm90"),
        .fp8_rowwise => if (act == .swiglu) types.opsKernelId("gemm_fp8_rowwise_glu_quantize_swiglu_sm90") else types.opsKernelId("gemm_fp8_rowwise_glu_quantize_geglu_tanh_sm90"),
        .mxfp8 => unreachable,
    };
}

fn gemmFp8Sm120GluKernelId(recipe: Recipe, act: GluAct) u16 {
    return switch (recipe) {
        .mxfp8 => if (act == .swiglu) types.opsKernelId("gemm_mxfp8_glu_quantize_swiglu_sm120_128x256x128") else types.opsKernelId("gemm_mxfp8_glu_quantize_geglu_tanh_sm120_128x256x128"),
        .fp8_block128_e8m0 => if (act == .swiglu) types.opsKernelId("gemm_fp8_block128_e8m0_glu_quantize_swiglu_sm120_128x256x128") else types.opsKernelId("gemm_fp8_block128_e8m0_glu_quantize_geglu_tanh_sm120_128x256x128"),
        .fp8_block128_f32 => if (act == .swiglu) types.opsKernelId("gemm_fp8_block128_f32_glu_quantize_swiglu_sm120_128x256x128") else types.opsKernelId("gemm_fp8_block128_f32_glu_quantize_geglu_tanh_sm120_128x256x128"),
        .fp8_rowwise => if (act == .swiglu) types.opsKernelId("gemm_fp8_rowwise_glu_quantize_swiglu_sm120_128x256x128") else types.opsKernelId("gemm_fp8_rowwise_glu_quantize_geglu_tanh_sm120_128x256x128"),
    };
}

pub fn selectGemmGluQuantize(
    dev: types.DeviceInfo,
    recipe: Recipe,
    act: GluAct,
    m: u32,
    half: u32,
    hidden: u32,
    k: u32,
    has_z_out: bool,
    fast_accum: bool,
) !GemmGluQuantizePlan {
    const sms = @max(@as(u32, 1), dev.sm_count);
    const row_quant_id = types.opsKernelId("quantize_fp8_rowwise_bf16");

    // SM89 fused GLU check
    if (dev.cc_major == 8 and !has_z_out and half % 128 == 0 and m > 0) {
        const scaling = recipeToSm89Scaling(recipe);
        const store_plan = selectGemmFp8Sm89(dev, scaling, .store, fast_accum, true, m, 2 * half, k);
        const glu_id = sm89GluKernelId(scaling, fast_accum).?;
        const glu_l = types.ops_kernels[glu_id].launch;
        const no_sk = store_plan.data_parallel_tiles == store_plan.tiles_m * store_plan.tiles_n;
        const use_fused = if (recipe == .mxfp8)
            true
        else
            (no_sk and store_plan.tile_m == glu_l.tile_m and store_plan.tile_n == glu_l.tile_n);
        if (use_fused) {
            const gplan = selectGemmFp8Sm89(dev, scaling, .glu, fast_accum, recipe == .mxfp8, m, half, k);
            const h_bytes: u64 = if (recipe == .fp8_rowwise) types.alignUp(@as(u64, m) * hidden * 2, 16) else 0;
            return .{
                .fused = true,
                .recipe = recipe,
                .act = act,
                .kernel_id = gplan.kernel_id,
                .quant_kernel_id = row_quant_id,
                .use_rowwise_post_quant = (recipe == .fp8_rowwise),
                .use_one_pass_rowwise_glu = false,
                .launch = gplan.launch,
                .sm89_plan = gplan,
                .mm_plan = null,
                .z_offset = 0,
                .z_bytes = 0,
                .h_offset = 0,
                .h_bytes = h_bytes,
                .mm_ws_offset = h_bytes,
                .mm_ws_bytes = gplan.total_workspace_bytes,
                .total_workspace_bytes = h_bytes + gplan.total_workspace_bytes,
            };
        }
    }

    // SM90a fused GLU check (fp8_block128_* only when hidden == half)
    if (dev.cc_major == 9 and dev.cc_minor == 0 and (recipe == .fp8_block128_e8m0 or recipe == .fp8_block128_f32) and m > 0 and half % 128 == 0 and hidden == half) {
        const kid = gemmFp8Sm90GluKernelId(recipe, act);
        const kl = types.ops_kernels[kid].launch;
        const pairs_m = types.ceilDiv(m, 2 * kl.tile_m);
        const tiles_n = half / 128;
        const slots = @max(@as(u32, 1), sms / 2);
        const clusters = @max(@as(u32, 1), @min(pairs_m * tiles_n, slots));
        const raster = chooseRaster(dev.l2_cache_bytes, slots, pairs_m, tiles_n, 2 * kl.tile_m, kl.tile_n, k, 1, 3, 4, 128);
        return .{
            .fused = true,
            .recipe = recipe,
            .act = act,
            .kernel_id = kid,
            .quant_kernel_id = 0,
            .use_rowwise_post_quant = false,
            .use_one_pass_rowwise_glu = false,
            .panel = raster.panel,
            .by_columns = raster.by_columns,
            .launch = .{
                .grid = .{ 2 * clusters, 1, 1 },
                .block = .{ kl.threads, 1, 1 },
                .cluster = .{ 2, 1, 1 },
                .shared_bytes = kl.shared_bytes,
            },
            .sm89_plan = null,
            .mm_plan = null,
            .z_offset = 0,
            .z_bytes = 0,
            .h_offset = 0,
            .h_bytes = 0,
            .mm_ws_offset = 0,
            .mm_ws_bytes = 0,
            .total_workspace_bytes = 0,
        };
    }

    // SM100f fused GLU check (mxfp8 only)
    if (dev.cc_major == 10 and recipe == .mxfp8 and m > 0 and half % 128 == 0 and (!has_z_out or hidden % 8 == 0)) {
        const kid = if (act == .swiglu) types.opsKernelId("gemm_mxfp8_glu_quantize_swiglu_sm100") else types.opsKernelId("gemm_mxfp8_glu_quantize_geglu_tanh_sm100");
        const kl = types.ops_kernels[kid].launch;
        const tiles_m = types.ceilDiv(m, 256);
        const tiles_n = half / 128;
        const slots = @max(@as(u32, 1), sms / 2);
        const clusters = @max(@as(u32, 1), @min(tiles_m * tiles_n, slots));
        const raster = chooseRaster(dev.l2_cache_bytes, slots, tiles_m, tiles_n, 256, 256, k, 1, 3, 4, 128);
        return .{
            .fused = true,
            .recipe = recipe,
            .act = act,
            .kernel_id = kid,
            .quant_kernel_id = 0,
            .use_rowwise_post_quant = false,
            .use_one_pass_rowwise_glu = false,
            .panel = raster.panel,
            .by_columns = raster.by_columns,
            .launch = .{
                .grid = .{ 2 * clusters, 1, 1 },
                .block = .{ kl.threads, 1, 1 },
                .cluster = .{ 2, 1, 1 },
                .shared_bytes = kl.shared_bytes,
            },
            .sm89_plan = null,
            .mm_plan = null,
            .z_offset = 0,
            .z_bytes = 0,
            .h_offset = 0,
            .h_bytes = 0,
            .mm_ws_offset = 0,
            .mm_ws_bytes = 0,
            .total_workspace_bytes = 0,
        };
    }

    // SM120f fused GLU check (all except fp8_rowwise with z_out)
    if (dev.cc_major == 12 and !(recipe == .fp8_rowwise and has_z_out) and m > 0 and half % 128 == 0) {
        const kid = gemmFp8Sm120GluKernelId(recipe, act);
        const kl = types.ops_kernels[kid].launch;
        const h_bytes: u64 = if (recipe == .fp8_rowwise) types.alignUp(@as(u64, m) * hidden * 2, 16) else 0;
        const tiles_m = types.ceilDiv(m, 128);
        const tiles_n = half / 128;
        // Each GLU tile loads `2 * 128 = 256` rows of `W1` (128 gate + 128 up).
        const raster = chooseRaster(dev.l2_cache_bytes, sms, tiles_m, tiles_n, 128, 256, k, 1, 3, 4, 128);
        return .{
            .fused = true,
            .recipe = recipe,
            .act = act,
            .kernel_id = kid,
            .quant_kernel_id = row_quant_id,
            .use_rowwise_post_quant = (recipe == .fp8_rowwise),
            .use_one_pass_rowwise_glu = false,
            .panel = raster.panel,
            .by_columns = raster.by_columns,
            .launch = .{
                .grid = .{ tiles_m * tiles_n, 1, 1 },
                .block = .{ kl.threads, 1, 1 },
                .shared_bytes = kl.shared_bytes,
            },
            .sm89_plan = null,
            .mm_plan = null,
            .z_offset = 0,
            .z_bytes = 0,
            .h_offset = 0,
            .h_bytes = h_bytes,
            .mm_ws_offset = h_bytes,
            .mm_ws_bytes = 0,
            .total_workspace_bytes = h_bytes,
        };
    }

    // Composed fallback: gemm_fp8 + glu_quantize (+ optional quantize_fp8_rowwise_bf16)
    const mm_plan = try selectGemmFp8(dev, recipe, m, 2 * half, 2 * half, k, false, false, false, false, fast_accum);
    const gq = gluQuantizeKernelId(recipe, act, hidden);
    const z_bytes: u64 = if (has_z_out) 0 else types.alignUp(@as(u64, m) * 2 * half * 2, 16);
    const h_bytes: u64 = if (recipe == .fp8_rowwise and !gq.one_pass) types.alignUp(@as(u64, m) * hidden * 2, 16) else 0;
    const mm_ws_offset = z_bytes + h_bytes;
    const total_ws = mm_ws_offset + mm_plan.total_workspace_bytes;

    return .{
        .fused = false,
        .recipe = recipe,
        .act = act,
        .kernel_id = mm_plan.kernel_id,
        .quant_kernel_id = gq.id,
        .use_rowwise_post_quant = (recipe == .fp8_rowwise and !gq.one_pass),
        .use_one_pass_rowwise_glu = (recipe == .fp8_rowwise and gq.one_pass),
        .launch = mm_plan.launch,
        .sm89_plan = mm_plan.sm89_plan,
        .mm_plan = mm_plan,
        .z_offset = 0,
        .z_bytes = z_bytes,
        .h_offset = z_bytes,
        .h_bytes = h_bytes,
        .mm_ws_offset = mm_ws_offset,
        .mm_ws_bytes = mm_plan.total_workspace_bytes,
        .total_workspace_bytes = total_ws,
    };
}

pub fn gemmGluQuantizeWorkspaceBytes(
    dev: types.DeviceInfo,
    recipe: Recipe,
    act: GluAct,
    m: u32,
    half: u32,
    hidden: u32,
    k: u32,
    has_z_out: bool,
    fast_accum: bool,
) u64 {
    const plan = selectGemmGluQuantize(dev, recipe, act, m, half, hidden, k, has_z_out, fast_accum) catch return 0;
    return plan.total_workspace_bytes;
}

fn qkRmsNormRopeKernelId(head_dim: u32) !u16 {
    return switch (head_dim) {
        64 => types.opsKernelId("qk_rms_norm_rope_d64"),
        128 => types.opsKernelId("qk_rms_norm_rope_d128"),
        256 => types.opsKernelId("qk_rms_norm_rope_d256"),
        else => error.UnsupportedHeadDim,
    };
}

pub fn selectGemmMxfp8QkRmsNormRope(
    dev: types.DeviceInfo,
    m: u32,
    attn_dim: u32,
    k: u32,
    head_dim: u32,
    has_saved_qkv: bool,
    fast_accum: bool,
) !GemmMxfp8QkRmsNormRopePlan {
    const prep_id = try qkRmsNormRopeKernelId(head_dim);
    if (dev.cc_major == 8 and head_dim == 128 and m > 0 and attn_dim % 256 == 0 and k % 128 == 0) {
        const kid = if (fast_accum)
            types.opsKernelId("gemm_mxfp8_qk_rms_norm_rope_d128_sm89_128x256_fast_accum")
        else
            types.opsKernelId("gemm_mxfp8_qk_rms_norm_rope_d128_sm89_128x256");
        const kl = types.ops_kernels[kid].launch;
        const sms = @max(@as(u32, 1), dev.sm_count);
        const tm = types.ceilDiv(m, kl.tile_m);
        const tn = types.ceilDiv(3 * attn_dim, kl.tile_n);
        const tiles = tm * tn;
        const wg = @max(@as(u32, 1), @min(tiles, sms));
        const k_tiles = types.ceilDiv(k, kl.tile_k);
        const dp_tiles = chooseMxfp8HybridDpTiles(tiles, k_tiles, sms);
        var partials_bytes: u64 = 0;
        var counters_offset: u64 = 0;
        var total_ws: u64 = 0;
        if (dp_tiles < tiles) {
            partials_bytes = @as(u64, 2) * wg * kl.tile_m * kl.tile_n * 4;
            counters_offset = types.alignUp(partials_bytes, 16);
            total_ws = counters_offset + @as(u64, tiles - dp_tiles) * 4;
        }
        const raster = chooseRaster(dev.l2_cache_bytes, sms, tm, tn, kl.tile_m, kl.tile_n, k, 1, 3, 4, 32);
        const sp: GemmFp8Sm89Plan = .{
            .kernel_id = kid,
            .low_rank_kernel_id = kid,
            .scaling = .mxfp8,
            .kind = .store,
            .fast_accum = fast_accum,
            .tile_m = kl.tile_m,
            .tile_n = kl.tile_n,
            .tile_k = kl.tile_k,
            .tiles_m = tm,
            .tiles_n = tn,
            .work_groups = wg,
            .data_parallel_tiles = dp_tiles,
            .panel = raster.panel,
            .along_m = raster.by_columns,
            .launch = .{
                .grid = .{ wg, 1, 1 },
                .block = .{ kl.threads, 1, 1 },
                .shared_bytes = kl.shared_bytes,
            },
            .partials_bytes = partials_bytes,
            .counters_offset = counters_offset,
            .total_workspace_bytes = total_ws,
        };
        return .{
            .fused = true,
            .kernel_id = kid,
            .prep_kernel_id = prep_id,
            .launch = sp.launch,
            .sm89_plan = sp,
            .mm_plan = null,
            .z_offset = 0,
            .z_bytes = 0,
            .mm_ws_offset = 0,
            .mm_ws_bytes = total_ws,
            .total_workspace_bytes = total_ws,
        };
    }
    if (dev.cc_major == 10 and head_dim == 128 and m > 0 and attn_dim % 128 == 0 and k % 128 == 0) {
        const kid = types.opsKernelId("gemm_mxfp8_qk_rms_norm_rope_d128_sm100");
        const kl = types.ops_kernels[kid].launch;
        const sms = @max(@as(u32, 1), dev.sm_count);
        const tiles_m = types.ceilDiv(m, 256);
        const tiles_n = types.ceilDiv(3 * attn_dim, 256);
        const slots = @max(@as(u32, 1), sms / 2);
        const clusters = @max(@as(u32, 1), @min(tiles_m * tiles_n, slots));
        const raster = chooseRaster(dev.l2_cache_bytes, slots, tiles_m, tiles_n, 256, 256, k, 1, 3, 4, 128);
        return .{
            .fused = true,
            .kernel_id = kid,
            .prep_kernel_id = prep_id,
            .panel = raster.panel,
            .by_columns = raster.by_columns,
            .launch = .{
                .grid = .{ 2 * clusters, 1, 1 },
                .block = .{ kl.threads, 1, 1 },
                .cluster = .{ 2, 1, 1 },
                .shared_bytes = kl.shared_bytes,
            },
            .mm_plan = null,
            .z_offset = 0,
            .z_bytes = 0,
            .mm_ws_offset = 0,
            .mm_ws_bytes = 0,
            .total_workspace_bytes = 0,
        };
    }
    if (dev.cc_major == 12 and head_dim == 128 and m > 0 and attn_dim % 256 == 0) {
        const kid = types.opsKernelId("gemm_mxfp8_qk_rms_norm_rope_d128_sm120_128x256x128");
        const kl = types.ops_kernels[kid].launch;
        const sms = @max(@as(u32, 1), dev.sm_count);
        const tiles_m = types.ceilDiv(m, 128);
        const tiles_n = types.ceilDiv(3 * attn_dim, 256);
        const raster = chooseRaster(dev.l2_cache_bytes, sms, tiles_m, tiles_n, 128, 256, k, 1, 3, 4, 128);
        return .{
            .fused = true,
            .kernel_id = kid,
            .prep_kernel_id = prep_id,
            .panel = raster.panel,
            .by_columns = raster.by_columns,
            .launch = .{
                .grid = .{ tiles_m * tiles_n, 1, 1 },
                .block = .{ kl.threads, 1, 1 },
                .shared_bytes = kl.shared_bytes,
            },
            .mm_plan = null,
            .z_offset = 0,
            .z_bytes = 0,
            .mm_ws_offset = 0,
            .mm_ws_bytes = 0,
            .total_workspace_bytes = 0,
        };
    }

    const mm_plan = if (dev.cc_major == 8) blk: {
        const s89 = selectGemmFp8Sm89(dev, .mxfp8, .store, fast_accum, false, m, 3 * attn_dim, k);
        break :blk GemmFp8Plan{
            .path = .sm89_tiled,
            .recipe = .mxfp8,
            .kernel_id = s89.kernel_id,
            .tail_kernel_id = s89.kernel_id,
            .reduce_kernel_id = 0,
            .has_reduce = false,
            .tile_m = s89.tile_m,
            .tile_n = s89.tile_n,
            .tile_k = s89.tile_k,
            .token_tile = 0,
            .ctas = s89.work_groups,
            .whole = 0,
            .splits = 1,
            .tail_bands = 0,
            .bands = s89.tiles_m,
            .transpose_a = false,
            .has_low_rank = false,
            .launch = s89.launch,
            .sm89_plan = s89,
            .partials_bytes = 0,
            .counters_offset = 0,
            .total_workspace_bytes = 0,
        };
    } else try selectGemmFp8(dev, .mxfp8, m, 3 * attn_dim, 3 * attn_dim, k, false, false, false, false, fast_accum);
    const z_bytes: u64 = if (has_saved_qkv) 0 else types.alignUp(@as(u64, m) * 3 * attn_dim * 2, 16);
    const total_ws = z_bytes + mm_plan.total_workspace_bytes;
    return .{
        .fused = false,
        .kernel_id = mm_plan.kernel_id,
        .prep_kernel_id = prep_id,
        .launch = mm_plan.launch,
        .mm_plan = mm_plan,
        .z_offset = 0,
        .z_bytes = z_bytes,
        .mm_ws_offset = z_bytes,
        .mm_ws_bytes = mm_plan.total_workspace_bytes,
        .total_workspace_bytes = total_ws,
    };
}

pub fn gemmMxfp8QkRmsNormRopeWorkspaceBytes(
    dev: types.DeviceInfo,
    m: u32,
    attn_dim: u32,
    k: u32,
    head_dim: u32,
    has_saved_qkv: bool,
    fast_accum: bool,
) u64 {
    const plan = selectGemmMxfp8QkRmsNormRope(dev, m, attn_dim, k, head_dim, has_saved_qkv, fast_accum) catch return 0;
    return plan.total_workspace_bytes;
}
