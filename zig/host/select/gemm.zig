//! Pure CPU host selector and workspace planner for all BF16 and FP8 GEMM,
//! decode, fused-GLU, and fused-QK-RMSNorm-RoPE families across SM80/SM89/SM90/SM100/SM120.
//! Contains zero CUDA driver imports.

const std = @import("std");
const ops = @import("configs").ops;
const activations = @import("activations.zig");
const norm = @import("norm.zig");
const types = @import("types.zig");

pub const GemmKind = enum(u8) { store_bf16 = 0, store_f32 = 1, gated = 2 };
pub const Activation = enum(i64) { none = 0, silu = 1, gelu_tanh = 2, gelu = 3 };
pub const GemmFp8Scaling = enum(u8) { tensorwise = 0, rowwise = 1, block128 = 2, mxfp8 = 3 };
pub const Recipe = activations.GluFormat;
pub const GluAct = activations.GluAct;

pub const ReduceEpilogue = ops.gemm_decode_reduce.Epilogue;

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
    reduce_kernel_id: u16 = 0,
    has_reduce: bool = false,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    token_tile: u32 = 0,
    ctas: u32,
    whole: u32 = 0, // sm90 split whole cluster tiles
    splits: u32 = 1, // sm90/sm120 split tail splits
    tail_bands: u32 = 0, // sm120 square tail row bands
    bands: u32 = 0, // sm120 total 128-row bands
    panel: u32 = 1,
    by_columns: u32 = 0,
    tail_panel: u32 = 1,
    tail_by_columns: u32 = 0,
    transpose_a: bool = false,
    has_low_rank: bool = false,
    launch: types.LaunchConfig,
    sm89_plan: ?GemmFp8Sm89Plan = null,
    partials_bytes: u64 = 0,
    counters_offset: u64 = 0,
    total_workspace_bytes: u64 = 0,
};

/// A composed launch stores Z first, then optional BF16 H, then GEMM scratch.
/// Fused launches omit Z and may still need the rowwise H buffer.
pub const ProjectionPlan = struct {
    fused: bool,
    kernel_id: u16,
    panel: u32 = 1,
    by_columns: u32 = 0,
    launch: types.LaunchConfig,
    sm89_plan: ?GemmFp8Sm89Plan = null,
    mm_plan: ?GemmFp8Plan = null,
    z_bytes: u64 = 0,
    h_bytes: u64 = 0,
    total_workspace_bytes: u64 = 0,

    pub fn scratchOffset(self: ProjectionPlan) u64 {
        return self.z_bytes + self.h_bytes;
    }

    fn composed(mm: GemmFp8Plan, z: u64, h: u64) !ProjectionPlan {
        return .{
            .fused = false,
            .kernel_id = mm.kernel_id,
            .launch = mm.launch,
            .mm_plan = mm,
            .z_bytes = z,
            .h_bytes = h,
            .total_workspace_bytes = try std.math.add(u64, try std.math.add(u64, z, h), mm.total_workspace_bytes),
        };
    }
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
    const has_pdl = if (dev.smGen()) |g| g.resources().has_pdl else false;
    if (m <= 32) {
        const kid = sm80FewRowsId(kind, m);
        const kl = types.ops_kernels[kid].launch;
        // A gated projection computes both the gate and up weights per CTA.
        const columns = if (kind == .gated) kl.tile_n / 2 else kl.tile_n;
        const tiles_n = types.ceilDiv(n, columns);
        return .{
            .kernel_id = kid,
            .kind = kind,
            .is_few_rows = true,
            .tile_m = kl.tile_m,
            .tile_n = columns,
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
                .pdl = has_pdl,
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
            .pdl = has_pdl,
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

const sm89 = ops.gemm_fp8_sm89;

fn sm89Tiles(comptime variant: sm89.Variant, comptime kind: sm89.Kind) []const Sm89Tile {
    return comptime blk: {
        const tilings = sm89.tilingsOf(variant);
        var tiles: [tilings.len]Sm89Tile = undefined;
        for (tilings, &tiles) |t, *tile| {
            const lr = if (variant.scaling == .mxfp8) sm89.lowRankName(variant, t) else null;
            tile.* = sm89Tile(sm89.gemmName(variant, kind, t), lr);
        }
        const result = tiles;
        break :blk &result;
    };
}

fn sm89Candidates(scaling: GemmFp8Scaling, fast: bool, gated: bool) []const Sm89Tile {
    inline for (sm89.variants) |v| {
        if (scaling == @field(GemmFp8Scaling, @tagName(v.scaling)) and fast == (v.accumulation == .fast)) {
            if (comptime v.scaling != .mxfp8) {
                if (gated) return sm89Tiles(v, .gated);
            }
            return sm89Tiles(v, .store);
        }
    }
    unreachable;
}

const sm89_mxfp8_few_rows = sm89Tile(sm89.mxfp8_few_rows_name, null);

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

fn sm89GluKernelId(scaling: GemmFp8Scaling, fast_accum: bool) u16 {
    return switch (scaling) {
        .mxfp8 => if (fast_accum) types.opsKernelId("gemm_mxfp8_glu_quantize_sm89_128x256_fast_accum") else types.opsKernelId("gemm_mxfp8_glu_quantize_sm89_128x256"),
        .block128 => if (fast_accum) types.opsKernelId("gemm_fp8_block128_glu_quantize_sm89_128x256_fast_accum") else types.opsKernelId("gemm_fp8_block128_glu_quantize_sm89_128x256"),
        .rowwise, .tensorwise => if (fast_accum) types.opsKernelId("gemm_fp8_rowwise_glu_quantize_sm89_128x256_fast_accum") else types.opsKernelId("gemm_fp8_rowwise_glu_quantize_sm89_128x256"),
    };
}

fn sm89Projection(dev: types.DeviceInfo, kid: u16, scaling: GemmFp8Scaling, kind: GemmFp8Kind, fast_accum: bool, allow_stream_k: bool, m: u32, cols: u32, k: u32) !GemmFp8Sm89Plan {
    const sms = @max(@as(u32, 1), dev.sm_count);
    const has_pdl = if (dev.smGen()) |g| g.resources().has_pdl else false;
    const kl = types.ops_kernels[kid].launch;
    const tm = types.ceilDiv(m, kl.tile_m);
    const tn = types.ceilDiv(cols, kl.tile_n);
    const tiles = try types.toGridDim(@as(u64, tm) * tn);
    const wg = @max(@as(u32, 1), @min(tiles, sms));
    const k_tiles = types.ceilDiv(k, kl.tile_k);
    const dp_tiles = if (scaling == .mxfp8 and allow_stream_k)
        chooseMxfp8HybridDpTiles(tiles, k_tiles, sms)
    else
        tiles;
    var partials_bytes: u64 = 0;
    var counters_offset: u64 = 0;
    var total_ws: u64 = 0;
    if (dp_tiles < tiles) {
        partials_bytes = 2 * @as(u64, wg) * kl.tile_m * kl.tile_n * 4;
        counters_offset = types.alignUp(partials_bytes, 16);
        total_ws = counters_offset + @as(u64, tiles - dp_tiles) * 4;
    }
    const raster = if (scaling == .mxfp8)
        chooseRaster(dev.l2_cache_bytes, sms, tm, tn, kl.tile_m, kl.tile_n, k, 1, 3, 4, if (kind == .glu) 16 else 32)
    else
        chooseRaster(dev.l2_cache_bytes, sms, tm, tn, kl.tile_m, kl.tile_n, k, 1, 3, 5, 128);
    return .{
        .kernel_id = kid,
        .low_rank_kernel_id = kid,
        .scaling = scaling,
        .kind = kind,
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
            .pdl = has_pdl,
        },
        .partials_bytes = partials_bytes,
        .counters_offset = counters_offset,
        .total_workspace_bytes = total_ws,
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
) error{ UnsupportedOnArch, UnsupportedScaling, GridDimOverflow }!GemmFp8Sm89Plan {
    const gen = dev.smGen() orelse return error.UnsupportedOnArch;
    const has_pdl = gen.resources().has_pdl;
    if (!gen.resources().has_fp8) return error.UnsupportedOnArch;
    if (kind == .gated and scaling == .mxfp8) return error.UnsupportedScaling;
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
                .pdl = has_pdl,
            },
            .partials_bytes = 0,
            .counters_offset = 0,
            .total_workspace_bytes = 0,
        };
    }

    if (kind == .glu) {
        if (n > std.math.maxInt(u32) / 2) return error.GridDimOverflow;
        const kid = sm89GluKernelId(effective_scaling, use_fast);
        return sm89Projection(dev, kid, effective_scaling, kind, use_fast, allow_stream_k, m, 2 * n, k);
    }

    const candidates = sm89Candidates(effective_scaling, use_fast, is_gated);
    var best_tile = candidates[0];
    var best_wg: u32 = 1;
    var best_dp: u32 = 1;
    var best_score: f64 = std.math.inf(f64);

    for (candidates) |t| {
        if (effective_scaling == .mxfp8 and t.tile_n == 32 and m > 32) continue;
        const block_n = if (is_gated) t.tile_n / 2 else t.tile_n;
        const tm = types.ceilDiv(m, t.tile_m);
        const tn = types.ceilDiv(n, block_n);
        const tiles = try types.toGridDim(@as(u64, tm) * tn);
        if (tiles == 0) continue;
        const k_tiles = types.ceilDiv(k, t.tile_k);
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
            const total_k_tiles = @as(u64, tiles) * k_tiles;
            if (total_k_tiles * (sms + 1) > std.math.maxInt(u32)) continue;
            const max_share = @min(@as(u32, 4), sms / tiles);
            var share: u32 = 2;
            while (share <= max_share) : (share += 1) {
                const wg: u32 = @intCast(@min(share * tiles, total_k_tiles));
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
                    const tail_plan = try selectGemmFp8Sm89(dev, scaling, .store, fast_accum, false, m, rem_n, k);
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
        partials_bytes = 2 * @as(u64, best_wg) * best_tile.tile_m * best_tile.tile_n * 4;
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
            .pdl = has_pdl,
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

/// Returns true if any weight tile in `[0, tiles)` is split across more than one CTA.
pub fn hasSharedTiles(tiles: u32, k_blocks: u32, ctas: u32) bool {
    // A one-block tile is indivisible. Otherwise every CTA boundary
    // falls between tiles exactly when each CTA gets an integral tile count.
    return k_blocks > 1 and ctas > 0 and tiles % ctas != 0;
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
    const reduce = ops.gemm_decode_reduce;
    return switch (recipe) {
        inline else => |r| switch (epilogue) {
            inline else => |e| types.opsKernelId(reduce.kernelName(@field(reduce.Recipe, @tagName(r)), e)),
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
    const cfg = ops.gemm_decode_sm90;
    inline for (cfg.variants) |v| {
        if (recipe == @field(Recipe, @tagName(v.recipe)) and token_tile == v.tokens and has_bias == (v.epilogue == .bias))
            return types.opsKernelId(cfg.kernelName(v));
    }
    unreachable;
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
    const cfg = ops.gemm_decode_sm100;
    inline for (cfg.recipes) |r| {
        const format = if (r == .fp8_block128) .fp8_block128_e8m0 else @field(Recipe, @tagName(r));
        if (recipe == format) {
            inline for (cfg.token_tiles) |t| if (t == token_tile) return types.opsKernelId(cfg.name(r, t));
        }
    }
    unreachable;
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
    const cfg = ops.gemm_decode_sm120;
    inline for (cfg.token_tiles) |t| {
        if (t == token_tile) return switch (recipe) {
            inline else => |r| types.opsKernelId(cfg.kernelName(@field(cfg.Recipe, @tagName(r)), t)),
        };
    }
    unreachable;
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

pub fn fromSm89(s89: GemmFp8Sm89Plan, recipe: Recipe, has_low_rank: bool) GemmFp8Plan {
    const kid = if (has_low_rank) s89.low_rank_kernel_id else s89.kernel_id;
    return .{
        .path = .sm89_tiled,
        .recipe = recipe,
        .kernel_id = kid,
        .tail_kernel_id = kid,
        .tile_m = s89.tile_m,
        .tile_n = s89.tile_n,
        .tile_k = s89.tile_k,
        .ctas = s89.work_groups,
        .bands = s89.tiles_m,
        .has_low_rank = has_low_rank,
        .launch = s89.launch,
        .sm89_plan = s89,
        .partials_bytes = s89.partials_bytes,
        .counters_offset = s89.counters_offset,
        .total_workspace_bytes = s89.total_workspace_bytes,
    };
}

fn decodePlan(path: ArchPath, recipe: Recipe, epilogue: ReduceEpilogue, kid: u16, tiles: u32, blocks: u32, ctas: u32) GemmFp8Plan {
    const kl = types.ops_kernels[kid].launch;
    const reduce = hasSharedTiles(tiles, blocks, ctas);
    const ws: u64 = if (reduce) @as(u64, ctas) * 2 * kl.tile_n * kl.tile_m * @sizeOf(f32) else 0;
    return .{
        .path = path,
        .recipe = recipe,
        .kernel_id = kid,
        .tail_kernel_id = kid,
        .reduce_kernel_id = decodeReduceKernelId(recipe, epilogue),
        .has_reduce = reduce,
        .tile_m = kl.tile_m,
        .tile_n = kl.tile_n,
        .tile_k = kl.tile_k,
        .token_tile = kl.tile_n,
        .ctas = ctas,
        .launch = .{
            .grid = .{ ctas, 1, 1 },
            .block = .{ kl.threads, 1, 1 },
            .shared_bytes = kl.shared_bytes,
            .pdl = true,
        },
        .partials_bytes = ws,
        .total_workspace_bytes = ws,
    };
}

fn blackwellDecode(comptime path: ArchPath, recipe: Recipe, epilogue: ReduceEpilogue, sms: u32, m: u32, n: u32, padded_n: u32, k: u32) ?GemmFp8Plan {
    if (m == 0 or m > 128 or k % 128 != 0 or padded_n % 128 != 0 or padded_n == 0 or n % 8 != 0) return null;
    const tiles = padded_n / 128;
    if (m > 64 and @as(u64, tiles) * 100 >= 85 * sms) return null;
    const blocks = k / 128;
    // Snap to a multiple of the weight tile count if at least 85% of SMs stay busy.
    const multiple = tiles * (sms / tiles);
    const target = if (@as(u64, multiple) * 100 >= 85 * sms) multiple else sms;
    const ctas = @max(1, @min(target, tiles * blocks));
    const tt = tokenTile16(m);
    const kid = if (path == .sm100_decode) decodeSm100KernelId(recipe, tt) else decodeSm120KernelId(recipe, tt);
    return decodePlan(path, recipe, epilogue, kid, tiles, blocks, ctas);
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
    const gen = dev.smGen() orelse return error.UnsupportedOnArch;
    const has_pdl = gen.resources().has_pdl;
    if (!gen.resources().has_fp8) return error.UnsupportedOnArch;
    if (has_low_rank and recipe != .mxfp8) return error.UnsupportedOnArch;
    if (n > padded_n) return error.UnsupportedShape;
    if (@as(u64, padded_n / 128) * (k / 128) > std.math.maxInt(u32)) return error.UnsupportedShape;
    const epilogue: ReduceEpilogue = if (has_residual) .residual else if (has_bias) .bias else .store;

    switch (gen) {
        .sm80, .sm86 => return error.UnsupportedOnArch,
        .sm89 => {
            if (transpose_a) return error.UnsupportedOnArch;
            const s89 = if (recipe == .mxfp8 and !has_low_rank and m > 0 and m <= 16 and n % 8 == 0)
                selectMxfp8FewRowsSm89(m, n)
            else blk: {
                const allow_sk = (recipe == .mxfp8) or (m >= 65 and m <= 256);
                break :blk try selectGemmFp8Sm89(dev, recipeToSm89Scaling(recipe), .store, fast_accum, allow_sk, m, n, k);
            };
            return fromSm89(s89, recipe, has_low_rank);
        },
        .sm90 => {
            if (!dev.isSm90a()) return error.UnsupportedOnArch;
            if (recipe == .mxfp8 or has_residual or has_low_rank or transpose_a) return error.UnsupportedOnArch;
            const k_blocks = types.ceilDiv(k, 128);
            const decode_ok = m > 0 and m <= 128 and k % 128 == 0 and padded_n % 128 == 0 and n % 8 == 0 and (recipe == .fp8_rowwise or !has_bias);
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
                return decodePlan(.sm90_decode, recipe, epilogue, kid, tiles, k_blocks, best_ctas);
            }
            if (n % 2 != 0) return error.UnsupportedShape;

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
                                .tile_m = skl.tile_m,
                                .tile_n = skl.tile_n,
                                .tile_k = skl.tile_k,
                                .ctas = 2 * clusters,
                                .whole = whole,
                                .splits = splits,
                                .bands = pairs_m,
                                .panel = raster.panel,
                                .by_columns = raster.by_columns,
                                .launch = .{
                                    .grid = .{ 2 * clusters, 1, 1 },
                                    .block = .{ skl.threads, 1, 1 },
                                    .cluster = .{ 2, 1, 1 },
                                    .shared_bytes = skl.shared_bytes,
                                    .pdl = has_pdl,
                                },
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
                .tile_m = base_kl.tile_m,
                .tile_n = base_kl.tile_n,
                .tile_k = base_kl.tile_k,
                .ctas = 2 * clusters,
                .bands = pairs_m,
                .panel = raster.panel,
                .by_columns = raster.by_columns,
                .launch = .{
                    .grid = .{ 2 * clusters, 1, 1 },
                    .block = .{ base_kl.threads, 1, 1 },
                    .cluster = .{ 2, 1, 1 },
                    .shared_bytes = base_kl.shared_bytes,
                    .pdl = has_pdl,
                },
            };
        },
        .sm100 => {
            if (recipe == .fp8_block128_f32) {
                if (transpose_a or has_low_rank) return error.UnsupportedOnArch;
                const s89 = try selectGemmFp8Sm89(dev, .block128, .store, fast_accum, false, m, n, k);
                return fromSm89(s89, recipe, false);
            }
            if (recipe == .fp8_block128_e8m0 and k > 45056) return error.UnsupportedShape;
            if (transpose_a and (recipe != .mxfp8 or has_bias or has_residual or has_low_rank)) return error.UnsupportedOnArch;
            if (has_low_rank and (recipe != .mxfp8 or has_residual)) return error.UnsupportedOnArch;

            if (!transpose_a and !has_low_rank) {
                if (blackwellDecode(.sm100_decode, recipe, epilogue, sms, m, n, padded_n, k)) |plan| return plan;
            }
            if (n % 8 != 0 and (recipe == .fp8_rowwise or has_bias or has_residual)) return error.UnsupportedShape;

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
                .tile_m = 256,
                .tile_n = 256,
                .tile_k = 128,
                .ctas = 2 * clusters,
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
                    .pdl = has_pdl,
                },
            };
        },
        .sm120 => {
            if (transpose_a) return error.UnsupportedOnArch;

            const k_blocks = types.ceilDiv(k, 128);
            if (!has_low_rank) {
                if (blackwellDecode(.sm120_decode, recipe, epilogue, sms, m, n, padded_n, k)) |plan| return plan;
            }
            if (n % 2 != 0) return error.UnsupportedShape;

            const bands = types.ceilDiv(m, 128);
            const wide_cols = types.ceilDiv(n, 256);
            const sq_cols = types.ceilDiv(n, 128);
            const wide_id = gemmFp8Sm120WideId(recipe, has_low_rank, false);
            const sq_id = gemmFp8Sm120SquareId(recipe, has_low_rank);
            const wkl = types.ops_kernels[wide_id].launch;

            var best_tail: u32 = 0;
            if (bands * wide_cols > sms and !has_low_rank) {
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
                            .splits = best_sp,
                            .bands = bands,
                            .panel = split_raster.panel,
                            .by_columns = split_raster.by_columns,
                            .launch = .{
                                .grid = .{ (bands - 1 + best_sp) * wide_cols, 1, 1 },
                                .block = .{ skl.threads, 1, 1 },
                                .shared_bytes = skl.shared_bytes,
                                .pdl = has_pdl,
                            },
                            .partials_bytes = ws,
                            .total_workspace_bytes = ws,
                        };
                    }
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
                .tile_m = 128,
                .tile_n = 256,
                .tile_k = 128,
                .ctas = 0,
                .tail_bands = best_tail,
                .bands = bands,
                .panel = raster.panel,
                .by_columns = raster.by_columns,
                .tail_panel = tail_raster.panel,
                .tail_by_columns = tail_raster.by_columns,
                .has_low_rank = has_low_rank,
                .launch = .{
                    .grid = .{ wide_bands * wide_cols, 1, 1 },
                    .block = .{ wkl.threads, 1, 1 },
                    .shared_bytes = wkl.shared_bytes,
                    .pdl = has_pdl,
                },
            };
        },
    }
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

/// GLU and QKV both schedule the full projection. Hopper's tile_m is per
/// CTA, SM100's is per cluster and SM120 uses one CTA per tile.
fn fusedProjection(dev: types.DeviceInfo, gen: types.SmGen, kid: u16, m: u32, cols: u32, k: u32, h_bytes: u64) !ProjectionPlan {
    const kl = types.ops_kernels[kid].launch;
    const res = gen.resources();
    const cluster: u32 = res.fused_proj_cluster_ctas;
    const slots = @max(@as(u32, 1), dev.sm_count / cluster);
    const tile_m = res.fused_proj_tile_m_factor * kl.tile_m;
    const tm = types.ceilDiv(m, tile_m);
    const tn = types.ceilDiv(cols, kl.tile_n);
    const tiles = try types.toGridDim(@as(u64, tm) * tn);
    const grid = if (cluster == 1) tiles else cluster * @min(tiles, slots);
    const raster = chooseRaster(dev.l2_cache_bytes, slots, tm, tn, tile_m, kl.tile_n, k, 1, 3, 4, 128);
    return .{
        .fused = true,
        .kernel_id = kid,
        .panel = raster.panel,
        .by_columns = raster.by_columns,
        .launch = .{
            .grid = .{ grid, 1, 1 },
            .block = .{ kl.threads, 1, 1 },
            .cluster = .{ cluster, 1, 1 },
            .shared_bytes = kl.shared_bytes,
            .pdl = res.has_pdl,
        },
        .h_bytes = h_bytes,
        .total_workspace_bytes = h_bytes,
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
) !ProjectionPlan {
    const gen = dev.smGen() orelse return error.UnsupportedOnArch;
    if (!gen.resources().has_fp8) return error.UnsupportedOnArch;
    if (half > std.math.maxInt(u32) / 2) return error.InvalidShape;
    if (hidden == 0) return error.InvalidHidden;
    // Fused stores own a complete 128-column block. For a logical tail,
    // project the full padded Z and let the standalone GLU mask the tail.
    const full = m > 0 and hidden == half and half % 128 == 0;

    const h_scratch: u64 = if (full and recipe == .fp8_rowwise) @as(u64, m) * hidden * 2 else 0;

    // SM89 fused GLU check
    if (gen == .sm89 and !has_z_out and full) {
        const scaling = recipeToSm89Scaling(recipe);
        const store_plan = try selectGemmFp8Sm89(dev, scaling, .store, fast_accum, true, m, 2 * half, k);
        const glu_id = sm89GluKernelId(scaling, fast_accum);
        const glu_l = types.ops_kernels[glu_id].launch;
        const no_sk = store_plan.data_parallel_tiles == store_plan.tiles_m * store_plan.tiles_n;
        const use_fused = if (recipe == .mxfp8)
            true
        else
            (no_sk and store_plan.tile_m == glu_l.tile_m and store_plan.tile_n == glu_l.tile_n);
        if (use_fused) {
            const gplan = try selectGemmFp8Sm89(dev, scaling, .glu, fast_accum, recipe == .mxfp8, m, half, k);
            return .{
                .fused = true,
                .kernel_id = gplan.kernel_id,
                .launch = gplan.launch,
                .sm89_plan = gplan,
                .h_bytes = h_scratch,
                .total_workspace_bytes = try std.math.add(u64, h_scratch, gplan.total_workspace_bytes),
            };
        }
    }

    if (full) {
        const kid: ?u16 = switch (gen) {
            .sm90 => if (dev.isSm90a() and (recipe == .fp8_block128_e8m0 or recipe == .fp8_block128_f32))
                gemmFp8Sm90GluKernelId(recipe, act)
            else
                null,
            .sm100 => if (recipe != .mxfp8) null else if (act == .swiglu)
                types.opsKernelId("gemm_mxfp8_glu_quantize_swiglu_sm100")
            else
                types.opsKernelId("gemm_mxfp8_glu_quantize_geglu_tanh_sm100"),
            .sm120 => if (recipe == .fp8_rowwise and has_z_out) null else gemmFp8Sm120GluKernelId(recipe, act),
            .sm80, .sm86, .sm89 => null,
        };
        if (kid) |id| return fusedProjection(dev, gen, id, m, 2 * half, k, h_scratch);
    }

    // Composed fallback: gemm_fp8 + glu_quantize (+ optional quantize_fp8_rowwise_bf16)
    const gq = try activations.selectGluQuantize(dev, recipe, act, m, half, hidden);
    const mm_plan = try selectGemmFp8(dev, recipe, m, 2 * half, 2 * half, k, false, false, false, false, fast_accum);
    const z_bytes: u64 = if (has_z_out) 0 else types.alignUp(@as(u64, m) * 2 * half * 2, 16);
    const h_bytes: u64 = types.alignUp(gq.workspace_bytes, 16);
    return ProjectionPlan.composed(mm_plan, z_bytes, h_bytes);
}

pub fn selectGemmMxfp8QkRmsNormRope(
    dev: types.DeviceInfo,
    m: u32,
    attn_dim: u32,
    k: u32,
    head_dim: u32,
    has_saved_qkv: bool,
    fast_accum: bool,
) !ProjectionPlan {
    const gen = dev.smGen() orelse return error.UnsupportedOnArch;
    if (!gen.resources().has_fp8) return error.UnsupportedOnArch;
    if (attn_dim > std.math.maxInt(u32) / 3) return error.InvalidShape;
    _ = try norm.selectQkRmsNormRope(dev, head_dim, m, attn_dim);
    if (head_dim == 128 and m > 0 and k % 128 == 0) {
        switch (gen) {
            .sm89 => if (attn_dim % 256 == 0) {
                const kid = if (fast_accum)
                    types.opsKernelId("gemm_mxfp8_qk_rms_norm_rope_d128_sm89_128x256_fast_accum")
                else
                    types.opsKernelId("gemm_mxfp8_qk_rms_norm_rope_d128_sm89_128x256");
                const sp = try sm89Projection(dev, kid, .mxfp8, .store, fast_accum, true, m, 3 * attn_dim, k);
                return .{
                    .fused = true,
                    .kernel_id = kid,
                    .launch = sp.launch,
                    .sm89_plan = sp,
                    .total_workspace_bytes = sp.total_workspace_bytes,
                };
            },
            .sm100 => if (attn_dim % 128 == 0)
                return fusedProjection(dev, gen, types.opsKernelId("gemm_mxfp8_qk_rms_norm_rope_d128_sm100"), m, 3 * attn_dim, k, 0),
            .sm120 => if (attn_dim % 256 == 0)
                return fusedProjection(dev, gen, types.opsKernelId("gemm_mxfp8_qk_rms_norm_rope_d128_sm120_128x256x128"), m, 3 * attn_dim, k, 0),
            .sm80, .sm86, .sm90 => {},
        }
    }

    const mm_plan = if (gen == .sm89) blk: {
        const s89 = try selectGemmFp8Sm89(dev, .mxfp8, .store, fast_accum, false, m, 3 * attn_dim, k);
        break :blk fromSm89(s89, .mxfp8, false);
    } else try selectGemmFp8(dev, .mxfp8, m, 3 * attn_dim, 3 * attn_dim, k, false, false, false, false, fast_accum);
    const z_bytes: u64 = if (has_saved_qkv) 0 else types.alignUp(@as(u64, m) * 3 * attn_dim * 2, 16);
    return ProjectionPlan.composed(mm_plan, z_bytes, 0);
}

/// Only the SM100 tiled store and unsplit SM100 decode carry explicit strides.
/// The shared reduction indexes both tensors with the logical width.
pub fn validateStrides(plan: GemmFp8Plan, n: u32, out: u32, residual: u32) !void {
    if (plan.path == .sm89_tiled) return;
    if (plan.path == .sm100_tiled or (plan.path == .sm100_decode and !plan.has_reduce)) {
        if (out < n or out % 8 != 0 or (residual != 0 and (residual < n or residual % 8 != 0)))
            return error.InvalidStride;
    } else if (out != n or (residual != 0 and residual != n)) return error.InvalidStride;
}
