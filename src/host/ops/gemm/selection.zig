const std = @import("std");
const host = @import("host");
const dt = host.device_table;
const configs = @import("configs");
const ops = configs.device_module;

pub const GemmKind = enum(u8) { store_bf16 = 0, store_f32 = 1, gated = 2 };
pub const Activation = enum(i64) { none = 0, silu = 1, gelu_tanh = 2, gelu = 3 };
pub const GemmFp8Scaling = enum(u8) {
    tensorwise = 0,
    rowwise = 1,
    block128_f32 = 2,
    block128_e8m0 = 3,
    mxfp8 = 4,

    pub fn isBlock128(self: GemmFp8Scaling) bool {
        return self == .block128_f32 or self == .block128_e8m0;
    }
};
pub const Fp8Format = ops.Fp8Format;
pub const GluActivation = ops.GluActivation;

pub const ReduceEpilogue = configs.gemm.gemm_decode_reduce.Epilogue;

/// Bit 1 of `by_columns` signals a disjoint SM120 two-launch tail kernel (`tile.n == 128`)
/// to skip PDL `ACQBULK`/`PREEXIT` and emit `fence.acq_rel.gpu` instead so free SMs can run
/// Launch 2 concurrently with Launch 1.
pub const sm120_skip_acqbulk_flag: u32 = 2;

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

pub const Sm80Kernel = union(enum) {
    bf16: dt.Slots(configs.gemm.Sm80Bf16),
    f32: dt.Slots(configs.gemm.Sm80F32),
    gated: dt.Slots(configs.gemm.Sm80Gated),

    pub fn id(self: Sm80Kernel) u16 {
        return switch (self) {
            inline else => |kern| @backingInt(kern),
        };
    }

    pub fn name(self: Sm80Kernel) []const u8 {
        return switch (self) {
            inline else => |kern| dt.metadata(kern).name,
        };
    }

    pub fn launchMeta(self: Sm80Kernel) ops.LaunchMeta {
        return switch (self) {
            inline else => |kern| dt.metadata(kern).launch,
        };
    }
};

pub const Sm89Kernel = union(enum) {
    store: dt.Slots(configs.gemm.Sm89StoreHost),
    gated: dt.Slots(configs.gemm.Sm89GatedHost),
    glu: dt.Slots(configs.gemm.Sm89GluHost),
    qkv: dt.Slots(configs.gemm.Sm89Qkv),

    pub fn id(self: Sm89Kernel) u16 {
        return switch (self) {
            inline else => |kern| @backingInt(kern),
        };
    }

    pub fn name(self: Sm89Kernel) []const u8 {
        return switch (self) {
            inline else => |kern| dt.metadata(kern).name,
        };
    }

    pub fn launchMeta(self: Sm89Kernel) ops.LaunchMeta {
        return switch (self) {
            inline else => |kern| dt.metadata(kern).launch,
        };
    }
};

pub const GemmFp8Kernel = union(enum) {
    sm89_store: dt.Slots(configs.gemm.Sm89StoreHost),
    sm89_gated: dt.Slots(configs.gemm.Sm89GatedHost),
    sm89_low_rank: dt.Slots(configs.gemm.Sm89LowRank),
    sm90_decode: dt.Slots(configs.gemm.Sm90DecodeHost),
    sm90_store: dt.Slots(configs.gemm.Sm90StoreHost),
    sm90_split: dt.Slots(configs.gemm.Sm90SplitHost),
    sm100_decode: dt.Slots(configs.gemm.Sm100Decode),
    sm100_store: dt.Slots(configs.gemm.Sm100Store),
    sm100_low_rank: dt.Slots(configs.gemm.Sm100LowRank),
    sm120_decode: dt.Slots(configs.gemm.Sm120DecodeHost),
    sm120_store: dt.Slots(configs.gemm.Sm120StoreHost),
    sm120_split: dt.Slots(configs.gemm.Sm120SplitHost),
    sm120_low_rank: dt.Slots(configs.gemm.Sm120LowRank),

    pub fn id(self: GemmFp8Kernel) u16 {
        return switch (self) {
            inline else => |kern| @backingInt(kern),
        };
    }

    pub fn name(self: GemmFp8Kernel) []const u8 {
        return switch (self) {
            inline else => |kern| dt.metadata(kern).name,
        };
    }

    pub fn launchMeta(self: GemmFp8Kernel) ops.LaunchMeta {
        return switch (self) {
            inline else => |kern| dt.metadata(kern).launch,
        };
    }
};

pub const ProjectionKernel = union(enum) {
    composed: GemmFp8Kernel,
    sm89_glu: dt.Slots(configs.gemm.Sm89GluHost),
    sm90_glu: dt.Slots(configs.gemm.Sm90GluHost),
    sm100_glu: dt.Slots(configs.gemm.Sm100Glu),
    sm120_glu: dt.Slots(configs.gemm.Sm120GluHost),
    sm89_qkv: dt.Slots(configs.gemm.Sm89Qkv),
    sm100_qkv: dt.Slots(configs.gemm.Sm100Qkv),
    sm120_qkv: dt.Slots(configs.gemm.Sm120Qkv),

    pub fn id(self: ProjectionKernel) u16 {
        return switch (self) {
            .composed => |kern| kern.id(),
            inline else => |kern| @backingInt(kern),
        };
    }

    pub fn name(self: ProjectionKernel) []const u8 {
        return switch (self) {
            .composed => |kern| kern.name(),
            inline else => |kern| dt.metadata(kern).name,
        };
    }

    pub fn launchMeta(self: ProjectionKernel) ops.LaunchMeta {
        return switch (self) {
            .composed => |kern| kern.launchMeta(),
            inline else => |kern| dt.metadata(kern).launch,
        };
    }
};

pub const GemmSm80Plan = struct {
    kernel: Sm80Kernel,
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
    launch: dt.LaunchConfig,
    tail_n: u32 = 0,
    tail_kernel: ?dt.Slots(configs.gemm.Sm80Bf16) = null,
    tail_tiles_m: u32 = 0,
    tail_tiles_n: u32 = 0,
    tail_panel: u32 = 1,
    tail_by_columns: u32 = 0,
    tail_launch: dt.LaunchConfig = .{ .grid = .{ 1, 1, 1 }, .block = .{ 1, 1, 1 } },
    partials_bytes: u64,
    counters_offset: u64,
    total_workspace_bytes: u64,
};

pub const GemmFp8Kind = enum(u8) { store = 0, gated = 1, glu = 2 };

pub const GemmFp8Sm89Plan = struct {
    kernel: Sm89Kernel,
    low_rank_kernel: ?dt.Slots(configs.gemm.Sm89LowRank) = null,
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
    launch: dt.LaunchConfig,
    tail_n: u32 = 0,
    tail_kernel: ?dt.Slots(configs.gemm.Sm89StoreHost) = null,
    tail_tiles_m: u32 = 0,
    tail_tiles_n: u32 = 0,
    tail_panel: u32 = 1,
    tail_along_m: u32 = 0,
    tail_launch: dt.LaunchConfig = .{ .grid = .{ 1, 1, 1 }, .block = .{ 1, 1, 1 } },
    partials_bytes: u64,
    counters_offset: u64,
    total_workspace_bytes: u64,
};

pub const GemmFp8Plan = struct {
    path: ArchPath,
    recipe: Fp8Format,
    kernel: GemmFp8Kernel,
    tail_kernel: ?dt.Slots(configs.gemm.Sm120StoreHost) = null, // sm120 square tail kernel if tail_bands > 0
    reduce_kernel: ?dt.Slots(configs.gemm.Reduce) = null,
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
    launch: dt.LaunchConfig,
    sm89_plan: ?GemmFp8Sm89Plan = null,
    partials_bytes: u64 = 0,
    counters_offset: u64 = 0,
    total_workspace_bytes: u64 = 0,
};

/// A composed launch stores Z first, then optional BF16 H, then GEMM scratch.
/// Fused launches omit Z and may still need the rowwise H buffer.
pub const ProjectionPlan = struct {
    fused: bool,
    kernel: ProjectionKernel,
    tail_kernel: ?ProjectionKernel = null,
    tail_bands: u32 = 0,
    panel: u32 = 1,
    by_columns: u32 = 0,
    tail_panel: u32 = 1,
    tail_by_columns: u32 = 0,
    launch: dt.LaunchConfig,
    tail_launch: dt.LaunchConfig = .{ .grid = .{ 1, 1, 1 }, .block = .{ 1, 1, 1 } },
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
            .kernel = .{ .composed = mm.kernel },
            .launch = mm.launch,
            .mm_plan = mm,
            .z_bytes = z,
            .h_bytes = h,
            .total_workspace_bytes = try std.math.add(u64, try std.math.add(u64, z, h), mm.total_workspace_bytes),
        };
    }
};

const Sm80Tile = struct {
    kernel: Sm80Kernel,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    shared_bytes: u32,
    threads: u32,
};

const sm80 = configs.gemm.gemm_bf16_sm80;

fn toSm80Act(act: Activation) sm80.Activation {
    return switch (act) {
        .none => .none,
        .silu => .silu,
        .gelu_tanh => .gelu_tanh,
        .gelu => .gelu,
    };
}

fn sm80Kernel(comptime kind: sm80.Kind, comptime Key: type) Sm80Kernel {
    const kern = dt.slot(Key);
    return switch (kind) {
        .store_bf16 => .{ .bf16 = kern },
        .store_f32 => .{ .f32 = kern },
        .gated => .{ .gated = kern },
    };
}

fn sm80Tile(comptime kind: sm80.Kind, comptime Key: type) Sm80Tile {
    const kern = sm80Kernel(kind, Key);
    const l = kern.launchMeta();
    return .{
        .kernel = kern,
        .tile_m = l.tile_m,
        .tile_n = l.tile_n,
        .tile_k = l.tile_k,
        .shared_bytes = l.shared_bytes,
        .threads = l.threads,
    };
}

fn sm80TilesFor(comptime kind: sm80.Kind, comptime act: sm80.Activation) []const Sm80Tile {
    return comptime blk: {
        const ts = sm80.tilingsOf(kind);
        var tiles: [ts.len]Sm80Tile = undefined;
        for (ts, &tiles) |t, *tile| tile.* = sm80Tile(kind, sm80.Key(kind, act, t));
        const final = tiles;
        break :blk &final;
    };
}

fn sm80Candidates(kind: GemmKind, activation: Activation) []const Sm80Tile {
    const act = toSm80Act(activation);
    return switch (kind) {
        .store_f32 => sm80TilesFor(.store_f32, .none),
        .store_bf16 => switch (act) {
            inline else => |a| sm80TilesFor(.store_bf16, a),
        },
        .gated => switch (act) {
            inline else => |a| sm80TilesFor(.gated, a),
        },
    };
}

fn sm80FewRowsKernel(kind: GemmKind, activation: Activation, m: u32) Sm80Kernel {
    const act = toSm80Act(activation);
    if (m <= 8) {
        return switch (kind) {
            .store_f32 => sm80Kernel(.store_f32, sm80.fewRowsKey(.store_f32, .none, sm80.few_rows[0])),
            .store_bf16 => switch (act) {
                inline else => |a| sm80Kernel(.store_bf16, sm80.fewRowsKey(.store_bf16, a, sm80.few_rows[0])),
            },
            .gated => switch (act) {
                inline else => |a| sm80Kernel(.gated, sm80.fewRowsKey(.gated, a, sm80.few_rows[0])),
            },
        };
    }
    return switch (kind) {
        .store_f32 => sm80Kernel(.store_f32, sm80.fewRowsKey(.store_f32, .none, sm80.few_rows[1])),
        .store_bf16 => switch (act) {
            inline else => |a| sm80Kernel(.store_bf16, sm80.fewRowsKey(.store_bf16, a, sm80.few_rows[1])),
        },
        .gated => switch (act) {
            inline else => |a| sm80Kernel(.gated, sm80.fewRowsKey(.gated, a, sm80.few_rows[1])),
        },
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
            const panels = dt.ceilDiv(major_tiles, p);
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
    std.debug.assert(best_by_col <= 1);
    const chosen_major = if (best_by_col == 1) tiles_n else tiles_m;
    std.debug.assert(best_panel >= 1);
    std.debug.assert(best_panel <= @max(@as(u32, 1), chosen_major));
    return .{ .panel = best_panel, .by_columns = best_by_col };
}

pub fn selectGemmSm80(
    dev: dt.DeviceInfo,
    kind: GemmKind,
    activation: Activation,
    m: u32,
    n: u32,
    k: u32,
    max_workspace_bytes: u64,
) !GemmSm80Plan {
    return selectGemmSm80Core(dev, kind, activation, m, n, k, true, max_workspace_bytes);
}

fn selectGemmSm80Core(
    dev: dt.DeviceInfo,
    kind: GemmKind,
    activation: Activation,
    m: u32,
    n: u32,
    k: u32,
    allow_n_tail: bool,
    max_workspace_bytes: u64,
) !GemmSm80Plan {
    const has_pdl = if (dev.smGen()) |g| g.resources().has_pdl else false;
    if (m <= 32) {
        const kern = sm80FewRowsKernel(kind, activation, m);
        const kl = kern.launchMeta();
        if (kl.shared_bytes > dev.max_shared_mem_per_sm) return error.UnsupportedArch;
        // A gated projection computes both the gate and up weights per CTA.
        const columns = if (kind == .gated) kl.tile_n / 2 else kl.tile_n;
        const tiles_n = dt.ceilDiv(n, columns);
        const gx = try dt.toGridDim(@max(@as(u64, 1), tiles_n));
        std.debug.assert(@as(u64, tiles_n) * columns >= n);
        return .{
            .kernel = kern,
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
                .grid = .{ gx, 1, 1 },
                .block = .{ kl.threads, 1, 1 },
                .shared_bytes = kl.shared_bytes,
                .pdl = has_pdl,
            },
            .partials_bytes = 0,
            .counters_offset = 0,
            .total_workspace_bytes = 0,
        };
    }

    const candidates = sm80Candidates(kind, activation);

    var found = false;
    var saw_smem_fit = false;
    var best_tile = candidates[candidates.len - 1];
    var best_splits: u32 = 1;
    var best_dp_tiles: u32 = 0;
    var best_sk_ctas: u32 = 0;
    var best_cost: f64 = std.math.inf(f64);
    var best_body_tn: u32 = 0;
    var best_tail: ?GemmSm80Plan = null;
    const sms = @max(@as(u32, 1), dev.sm_count);

    for (candidates) |t| {
        if (t.shared_bytes > dev.max_shared_mem_per_sm) continue;
        saw_smem_fit = true;
        const block_cols = if (kind == .gated) t.tile_n / 2 else t.tile_n;
        const tm = dt.ceilDiv(m, t.tile_m);
        const tn = dt.ceilDiv(n, block_cols);
        const tiles = dt.toGridDim(@as(u64, tm) * tn) catch continue;
        // Allow 192x192 whenever it fills >= 1 wave (or can serve as a 1-wave N-split body).
        if (t.tile_m == 192 and t.tile_n == 192) {
            if (tiles < sms) continue;
            if (kind == .gated and m < 4096) continue;
        }
        const k_steps = dt.ceilDiv(k, t.tile_k);
        const tile_area: f64 = @floatFromInt(@as(u64, t.tile_m) * @as(u64, t.tile_n));
        // L2 bytes per FMA scales with tile perimeter/area: 192x192 reads 11% less from L2 than 128x256.
        const reuse_factor: f64 = 1.0 + 24.0 * @as(f64, @floatFromInt(t.tile_m + t.tile_n)) / tile_area;

        for ([_]u32{ 1, 2, 4, 8 }) |sp| {
            if (sp > 1 and k_steps / sp < 8) continue;
            const total_ctas = dt.toGridDim(@as(u64, tiles) * sp) catch continue;
            const waves = dt.ceilDiv(total_ctas, sms);
            const per_cta_k: f64 = @floatFromInt(@as(u64, dt.ceilDiv(k_steps, sp)) * t.tile_k);
            // Split-K adds FP32 partial store + load + atomic sync per split, heavily penalized if exceeding L2.
            const partials_bytes: u64 = if (sp > 1) @as(u64, tiles) * sp * t.tile_m * t.tile_n * 4 else 0;
            if (sp > 1) {
                const ws_bytes: u64 = dt.alignUp(partials_bytes, 16) + @as(u64, tiles) * 4;
                if (ws_bytes > max_workspace_bytes) continue;
            }
            const macs_per_elem_split: f64 = if (partials_bytes > dev.l2_cache_bytes) 1400.0 else 600.0;
            const split_overhead: f64 = if (sp > 1)
                @as(f64, @floatFromInt(waves)) * tile_area * macs_per_elem_split
            else
                0.0;
            const cost = @as(f64, @floatFromInt(waves)) * tile_area * per_cta_k * reuse_factor + split_overhead;
            if (cost < best_cost) {
                found = true;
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
            const sk_partials: u64 = @as(u64, sms) * t.tile_m * t.tile_n * 4;
            const sk_ws: u64 = dt.alignUp(sk_partials, 16) + @as(u64, sk_tiles) * 4;
            if (sk_ws <= max_workspace_bytes) {
                const dp_waves = dp_tiles / sms;
                const sk_k_per_sm = dt.ceilDiv(@as(u64, sk_tiles) * k_steps, sms);
                const eff_k: f64 = @floatFromInt((@as(u64, dp_waves) * k_steps + sk_k_per_sm) * t.tile_k);
                const sk_overhead_macs: f64 = if (sk_partials > dev.l2_cache_bytes) 1800.0 else 1200.0;
                const cost = tile_area * eff_k * reuse_factor + tile_area * sk_overhead_macs;
                if (cost < best_cost) {
                    found = true;
                    best_cost = cost;
                    best_tile = t;
                    best_splits = 1;
                    best_dp_tiles = dp_tiles;
                    best_sk_ctas = sms;
                    best_body_tn = 0;
                    best_tail = null;
                }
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
                const body_waves = dt.ceilDiv(body_tiles, sms);
                if (body_waves >= dt.ceilDiv(tiles, sms)) continue;
                const tp = selectGemmSm80Core(dev, .store_bf16, activation, m, rem_n, k, false, 0) catch continue;
                if (tp.splits != 1 or tp.dp_tiles != tp.tiles_m * tp.tiles_n) continue;
                const tail_waves = dt.ceilDiv(tp.tiles_m * tp.tiles_n, sms);
                const tail_area: f64 = @floatFromInt(@as(u64, tp.tile_m) * @as(u64, tp.tile_n));
                const tail_reuse: f64 = 1.0 + 24.0 * @as(f64, @floatFromInt(tp.tile_m + tp.tile_n)) / tail_area;
                const aligned_tail_bonus: f64 = if (rem_n % tp.tile_n == 0) 0.98 else 1.0;
                const body_cost = @as(f64, @floatFromInt(body_waves)) * tile_area * @as(f64, @floatFromInt(k)) * reuse_factor;
                const tail_cost = @as(f64, @floatFromInt(tail_waves)) * tail_area * @as(f64, @floatFromInt(k)) * tail_reuse * aligned_tail_bonus;
                // Small fixed cost (~3 us equivalent) for the second kernel launch.
                const launch_cost = tile_area * 120.0;
                const cost = body_cost + tail_cost + launch_cost;
                if (cost < best_cost) {
                    found = true;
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

    if (!found) return if (!saw_smem_fit) error.UnsupportedArch else error.GridDimOverflow;

    const block_cols = if (kind == .gated) best_tile.tile_n / 2 else best_tile.tile_n;
    const tiles_m = dt.ceilDiv(m, best_tile.tile_m);
    const tiles_n = if (best_body_tn > 0) best_body_tn else dt.ceilDiv(n, block_cols);
    const tiles = try dt.toGridDim(@as(u64, tiles_m) * tiles_n);
    const raster = chooseRaster(dev.l2_cache_bytes, sms, tiles_m, tiles_n, best_tile.tile_m, best_tile.tile_n, k, 2, 3, 5, 64);

    var partials_bytes: u64 = 0;
    var counters_offset: u64 = 0;
    var total_ws: u64 = 0;
    var grid_x: u32 = try dt.toGridDim(@max(@as(u64, 1), @as(u64, tiles) * best_splits));
    if (best_splits > 1) {
        partials_bytes = @as(u64, tiles) * best_splits * best_tile.tile_m * best_tile.tile_n * 4;
        counters_offset = dt.alignUp(partials_bytes, 16);
        total_ws = counters_offset + @as(u64, tiles) * 4;
    } else if (best_sk_ctas > 0) {
        const sk_tiles = tiles - best_dp_tiles;
        partials_bytes = @as(u64, best_sk_ctas) * best_tile.tile_m * best_tile.tile_n * 4;
        counters_offset = dt.alignUp(partials_bytes, 16);
        total_ws = counters_offset + @as(u64, sk_tiles) * 4;
        grid_x = best_sk_ctas;
    }

    const tail_n: u32 = if (best_tail != null) n - best_body_tn * best_tile.tile_n else 0;
    std.debug.assert(total_ws <= max_workspace_bytes);
    std.debug.assert(@as(u64, tiles_m) * best_tile.tile_m >= m);
    std.debug.assert(@as(u64, tiles_n) * block_cols + tail_n >= n);
    return .{
        .kernel = best_tile.kernel,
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
        .tail_kernel = if (best_tail) |tp| tp.kernel.bf16 else null,
        .tail_tiles_m = if (best_tail) |tp| tp.tiles_m else 0,
        .tail_tiles_n = if (best_tail) |tp| tp.tiles_n else 0,
        .tail_panel = if (best_tail) |tp| tp.panel else 1,
        .tail_by_columns = if (best_tail) |tp| tp.by_columns else 0,
        .tail_launch = if (best_tail) |tp| tp.launch else .{ .grid = .{ 1, 1, 1 }, .block = .{ 1, 1, 1 } },
        .partials_bytes = partials_bytes,
        .counters_offset = counters_offset,
        .total_workspace_bytes = total_ws,
    };
}

pub fn gemmWorkspaceBytes(dev: dt.DeviceInfo, kind: GemmKind, m: u32, n: u32, k: u32, max_workspace_bytes: u64) !u64 {
    return (try selectGemmSm80(dev, kind, .none, m, n, k, max_workspace_bytes)).total_workspace_bytes;
}

const Sm89Tile = struct {
    kernel: Sm89Kernel,
    low_rank_kernel: ?dt.Slots(configs.gemm.Sm89LowRank),
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    stages: u32,
    k_warps: u32,
    shared_bytes: u32,
    threads: u32,
};

fn sm89Kernel(comptime kind: sm89.Kind, comptime Key: type) Sm89Kernel {
    const kern = dt.slot(Key);
    return switch (kind) {
        .store => .{ .store = kern },
        .gated => .{ .gated = kern },
        .glu => .{ .glu = kern },
        .qk_rms_norm_rope => .{ .qkv = kern },
    };
}

fn sm89Tile(comptime kern: Sm89Kernel, comptime low_rank_key: ?type, comptime k_warps: u32) Sm89Tile {
    const l = kern.launchMeta();
    return .{
        .kernel = kern,
        .low_rank_kernel = if (low_rank_key) |ln| dt.slot(ln) else null,
        .tile_m = l.tile_m,
        .tile_n = l.tile_n,
        .tile_k = l.tile_k,
        .stages = l.stages,
        .k_warps = k_warps,
        .shared_bytes = l.shared_bytes,
        .threads = l.threads,
    };
}

const sm89 = configs.gemm.gemm_fp8_sm89;

/// Maps `(device FP8 F32 Tensor Core rate, scaling format, fast_accum)` to the canonical
/// `sm_89` accumulation policy. Full-rate `sm_89` uses unpromoted `QMMA.F32` (`.fast_f32`)
/// for `rowwise`/`tensorwise` and keeps `block128`/`mxfp8` on `.promoted`; consumer `sm_89`
/// (`fp8_f32_full_rate == false`) uses 2x-rate preshifted `QMMA.F16` (`.fast_f16`).
pub fn resolveSm89Accumulation(dev: dt.DeviceInfo, scaling: GemmFp8Scaling, fast_accum: bool) sm89.Accumulation {
    if (!fast_accum) return .promoted;
    if (!dev.fp8_f32_full_rate) return .fast_f16;
    return switch (scaling) {
        .rowwise, .tensorwise => .fast_f32,
        .block128_f32, .block128_e8m0, .mxfp8 => .promoted,
    };
}

/// Analytical per-CTA work cost (in MAC equivalents) for an SM89 FP8/MXFP8 tile executing
/// `k_tiles_f` K-stages. Accounts for K-padding (`ceilDiv(k, tile_k)`), per-warp FP32 promotion
/// FMA tax (`7.68 / (tile_k / k_warps)` for promoted rowwise/block128), per-stage barrier cost
/// (`bar.sync + cp.async.wait_group`), split-K warp epilogue reduction, `cp.async` pipeline depth,
/// and L2 tile perimeter-to-area reuse.
fn sm89TileWork(t: Sm89Tile, scaling: GemmFp8Scaling, accum: sm89.Accumulation, k_tiles_f: f64) f64 {
    const tile_area: f64 = @floatFromInt(@as(u64, t.tile_m) * @as(u64, t.tile_n));
    const reuse: f64 = 1.0 + 96.0 / @as(f64, @floatFromInt(t.tile_m + t.tile_n));
    const fma_tax: f64 = switch (accum) {
        .fast_f32 => 0.0,
        .fast_f16 => 0.16,
        .promoted => if (scaling == .mxfp8)
            0.14
        else
            7.68 / @as(f64, @floatFromInt(t.tile_k / t.k_warps)),
    };
    const bar_cost: f64 = 4.5;
    const k_warp_epilogue: f64 = if (t.k_warps > 1)
        18.0 * @as(f64, @floatFromInt(t.k_warps - 1))
    else
        0.0;
    const pipe_factor: f64 = if (t.stages >= 4) 0.98 else if (t.stages == 3) 0.99 else 1.0;
    const per_stage: f64 = @as(f64, @floatFromInt(t.tile_k)) * (1.0 + fma_tax) + bar_cost;
    const eff_k: f64 = (k_tiles_f * per_stage + k_warp_epilogue) * pipe_factor;
    return tile_area * eff_k * reuse;
}

fn toSm89Act(act: Activation) sm89.Activation {
    return switch (act) {
        .none => .none,
        .silu => .silu,
        .gelu_tanh => .gelu_tanh,
        .gelu => .gelu,
    };
}

fn sm89Tiles(comptime variant: sm89.Variant, comptime kind: sm89.Kind, comptime act: sm89.Activation) []const Sm89Tile {
    return comptime blk: {
        @setEvalBranchQuota(1_000_000);
        const tilings = sm89.tilingsOf(variant);
        var tiles: [tilings.len]Sm89Tile = undefined;
        for (tilings, &tiles) |t, *tile| {
            const lr = if (variant.scaling == .mxfp8 and act == .none) sm89.lowRankKey(variant, t) else null;
            tile.* = sm89Tile(sm89Kernel(kind, sm89.gemmKey(variant, kind, act, t)), lr, t.k_warps);
        }
        const result = tiles;
        break :blk &result;
    };
}

fn sm89Candidates(scaling: GemmFp8Scaling, accum: sm89.Accumulation, gated: bool, activation: Activation) []const Sm89Tile {
    const act = toSm89Act(activation);
    inline for (sm89.variants) |v| {
        if (scaling == @field(GemmFp8Scaling, @tagName(v.scaling)) and accum == v.accumulation) {
            return switch (act) {
                inline else => |a| if (comptime v.scaling != .mxfp8)
                    if (gated) sm89Tiles(v, .gated, a) else sm89Tiles(v, .store, a)
                else
                    sm89Tiles(v, .store, a),
            };
        }
    }
    unreachable;
}

fn sm89DecodeKernel(scaling: GemmFp8Scaling, activation: Activation, m: u32) dt.Slots(configs.gemm.Sm89StoreHost) {
    std.debug.assert(scaling != .mxfp8);
    const act = toSm89Act(activation);
    return switch (scaling) {
        .block128_f32 => switch (act) {
            inline else => |a| if (m <= 4)
                dt.slot(sm89.decodeContigKey(.block128_f32, a))
            else if (m <= 8)
                dt.slot(sm89.decodeKey(.block128_f32, a, 8))
            else
                dt.slot(sm89.decodeKey(.block128_f32, a, 16)),
        },
        .block128_e8m0 => switch (act) {
            inline else => |a| if (m <= 4)
                dt.slot(sm89.decodeContigKey(.block128_e8m0, a))
            else if (m <= 8)
                dt.slot(sm89.decodeKey(.block128_e8m0, a, 8))
            else
                dt.slot(sm89.decodeKey(.block128_e8m0, a, 16)),
        },
        .rowwise, .tensorwise => switch (act) {
            inline else => |a| if (m <= 4)
                dt.slot(sm89.decodeContigKey(.rowwise, a))
            else if (m <= 8)
                dt.slot(sm89.decodeKey(.rowwise, a, 8))
            else
                dt.slot(sm89.decodeKey(.rowwise, a, 16)),
        },
        .mxfp8 => unreachable,
    };
}

fn selectMxfp8FewRowsSm89(activation: Activation, m: u32, n: u32) GemmFp8Sm89Plan {
    const act = toSm89Act(activation);
    const t: Sm89Tile = switch (act) {
        inline else => |a| sm89Tile(.{ .store = dt.slot(sm89.mxfp8FewRowsKey(a)) }, null, 1),
    };
    const tn = dt.ceilDiv(n, t.tile_n);
    const wg = @max(@as(u32, 1), tn);
    return .{
        .kernel = t.kernel,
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
    const hybrid_k: u64 = @as(u64, dp_tiles / sms) * k_tiles + dt.ceilDiv(sk_k_tiles, sms);
    // Require saving >= 9 k-tiles (and >= 2% total work) so compute savings comfortably beat
    // cold-L2 partial workspace traffic + memset launch overhead.
    if (dp_only_k <= hybrid_k + 8) return tiles;
    if ((dp_only_k - hybrid_k) * 50 < dp_only_k) return tiles;
    return dp_tiles;
}

fn sm89GluTiles(
    comptime variant: sm89.Variant,
    comptime glu_act: sm89.GluActivation,
) []const Sm89Tile {
    return comptime blk: {
        @setEvalBranchQuota(1_000_000);
        const tilings = sm89.gluTilingsOf(variant.scaling);
        var tiles: [tilings.len]Sm89Tile = undefined;
        for (tilings, &tiles) |t, *tile| {
            tile.* = sm89Tile(.{ .glu = dt.slot(sm89.gluKey(variant, glu_act, t)) }, null, t.k_warps);
        }
        const result = tiles;
        break :blk &result;
    };
}

fn sm89GluCandidates(recipe: Fp8Format, act: GluActivation, accum: sm89.Accumulation) []const Sm89Tile {
    const scaling: sm89.Scaling = switch (recipe) {
        .mxfp8 => .mxfp8,
        .fp8_block128_e8m0 => .block128_e8m0,
        .fp8_block128_f32 => .block128_f32,
        .fp8_rowwise => .rowwise,
    };
    inline for (sm89.variants) |v| {
        if (v.scaling == scaling and v.accumulation == accum) {
            inline for (std.enums.values(sm89.GluActivation)) |ga| {
                if (ga == act) return sm89GluTiles(v, ga);
            }
        }
    }
    unreachable;
}

fn sm89GluKernel(dev: dt.DeviceInfo, recipe: Fp8Format, act: GluActivation, accum: sm89.Accumulation, m: u32, cols: u32, k: u32) dt.Slots(configs.gemm.Sm89GluHost) {
    const scaling = recipeToSm89Scaling(recipe);
    const candidates = sm89GluCandidates(recipe, act, accum);
    const sms = @max(@as(u32, 1), dev.sm_count);
    var best = candidates[0].kernel.glu;
    var best_score: f64 = std.math.inf(f64);
    for (candidates) |t| {
        const tm = dt.ceilDiv(m, t.tile_m);
        const tn = dt.ceilDiv(cols, t.tile_n);
        const tiles = @as(u64, tm) * tn;
        const waves = @max(@as(u64, 1), dt.ceilDiv(tiles, sms));
        const k_tiles = @max(@as(u32, 1), dt.ceilDiv(k, t.tile_k));
        const score = @as(f64, @floatFromInt(waves)) * sm89TileWork(t, scaling, accum, @floatFromInt(k_tiles));
        if (score < best_score) {
            best_score = score;
            best = t.kernel.glu;
        }
    }
    return best;
}

pub fn selectGemmFp8GluSm89(
    dev: dt.DeviceInfo,
    recipe: Fp8Format,
    act: GluActivation,
    fast_accum: bool,
    allow_stream_k: bool,
    m: u32,
    half: u32,
    k: u32,
    max_workspace_bytes: u64,
) error{ UnsupportedOnArch, GridDimOverflow }!GemmFp8Sm89Plan {
    const gen = dev.smGen() orelse return error.UnsupportedOnArch;
    if (!gen.resources().has_fp8) return error.UnsupportedOnArch;
    if (half > std.math.maxInt(u32) / 2) return error.GridDimOverflow;
    const scaling = recipeToSm89Scaling(recipe);
    const accum = resolveSm89Accumulation(dev, scaling, fast_accum);
    const kern = sm89GluKernel(dev, recipe, act, accum, m, 2 * half, k);
    return sm89Projection(dev, .{ .glu = kern }, scaling, .glu, accum != .promoted, allow_stream_k, m, 2 * half, k, max_workspace_bytes);
}

fn sm89Projection(dev: dt.DeviceInfo, kern: Sm89Kernel, scaling: GemmFp8Scaling, kind: GemmFp8Kind, fast_accum: bool, allow_stream_k: bool, m: u32, cols: u32, k: u32, max_workspace_bytes: u64) !GemmFp8Sm89Plan {
    const sms = @max(@as(u32, 1), dev.sm_count);
    const has_pdl = if (dev.smGen()) |g| g.resources().has_pdl else false;
    const kl = kern.launchMeta();
    const tm = dt.ceilDiv(m, kl.tile_m);
    const tn = dt.ceilDiv(cols, kl.tile_n);
    const tiles = try dt.toGridDim(@as(u64, tm) * tn);
    const wg = @max(@as(u32, 1), @min(tiles, sms));
    const k_tiles = dt.ceilDiv(k, kl.tile_k);
    var dp_tiles = if (scaling == .mxfp8 and allow_stream_k)
        chooseMxfp8HybridDpTiles(tiles, k_tiles, sms)
    else
        tiles;
    var partials_bytes: u64 = 0;
    var counters_offset: u64 = 0;
    var total_ws: u64 = 0;
    if (dp_tiles < tiles) {
        const cand_partials = 2 * @as(u64, wg) * kl.tile_m * kl.tile_n * 4;
        const cand_counters = dt.alignUp(cand_partials, 16);
        const cand_ws = cand_counters + @as(u64, tiles - dp_tiles) * 4;
        if (cand_ws <= max_workspace_bytes) {
            partials_bytes = cand_partials;
            counters_offset = cand_counters;
            total_ws = cand_ws;
        } else {
            dp_tiles = tiles;
        }
    }
    const raster = if (scaling == .mxfp8)
        chooseRaster(dev.l2_cache_bytes, sms, tm, tn, kl.tile_m, kl.tile_n, k, 1, 3, 4, if (kind == .glu) 16 else 32)
    else
        chooseRaster(dev.l2_cache_bytes, sms, tm, tn, kl.tile_m, kl.tile_n, k, 1, 3, 5, 128);
    return .{
        .kernel = kern,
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
    dev: dt.DeviceInfo,
    scaling: GemmFp8Scaling,
    kind: GemmFp8Kind,
    activation: Activation,
    fast_accum: bool,
    allow_stream_k: bool,
    m: u32,
    n: u32,
    k: u32,
    max_workspace_bytes: u64,
) error{ UnsupportedOnArch, UnsupportedScaling, GridDimOverflow }!GemmFp8Sm89Plan {
    const gen = dev.smGen() orelse return error.UnsupportedOnArch;
    const has_pdl = gen.resources().has_pdl;
    if (!gen.resources().has_fp8) return error.UnsupportedOnArch;
    if (kind == .gated and scaling == .mxfp8) return error.UnsupportedScaling;
    if (kind == .glu) return error.UnsupportedScaling;
    const sms = @max(@as(u32, 1), dev.sm_count);
    const effective_scaling: GemmFp8Scaling = if (scaling == .tensorwise) .rowwise else scaling;
    const is_gated = (kind == .gated);
    const accum = resolveSm89Accumulation(dev, effective_scaling, fast_accum);

    // Dedicated skinny-M (`m <= 16`) FP8 decode kernels:
    // - `m <= 4`: 1-warp-per-row contiguous `ld.global.cs.v4.u32` streaming B with pre-scaled A in SMEM.
    // - `5 <= m <= 16`: direct register-to-MMA streaming B with L2::evict_first and L1-cached A.
    if (effective_scaling != .mxfp8 and kind == .store and m > 0 and m <= 16 and k >= 128 and k % 128 == 0 and n % 8 == 0) {
        const kern = sm89DecodeKernel(effective_scaling, activation, m);
        const kl = dt.metadata(kern).launch;
        const tn = n / kl.tile_n;
        const wg = if (m <= 4) @max(@as(u32, 1), @min(tn, sms * 3)) else @max(@as(u32, 1), tn);
        return .{
            .kernel = .{ .store = kern },
            .scaling = scaling,
            .kind = .store,
            .fast_accum = false,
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

    const candidates = sm89Candidates(effective_scaling, accum, is_gated, activation);
    var best_tile = candidates[0];
    var best_wg: u32 = 1;
    var best_dp: u32 = 1;
    var best_score: f64 = std.math.inf(f64);

    for (candidates) |t| {
        if (effective_scaling == .mxfp8 and t.tile_n == 32 and m > 32) continue;
        const block_n = if (is_gated) t.tile_n / 2 else t.tile_n;
        const tm = dt.ceilDiv(m, t.tile_m);
        const tn = dt.ceilDiv(n, block_n);
        const tiles = try dt.toGridDim(@as(u64, tm) * tn);
        if (tiles == 0) continue;
        const k_tiles = dt.ceilDiv(k, t.tile_k);
        // 128-thread tiles (4 warps) can co-reside at 2 CTAs/SM when SMEM allows, restoring
        // 8 warps/SM; both CTAs share the SM's Tensor Cores, so per-SM work still scales with
        // `ceilDiv(tiles, sms)`.
        const max_ctas_per_sm: u32 = if (t.threads <= 128 and 2 * t.shared_bytes <= dev.max_shared_mem_optin) 2 else 1;

        // Pure data-parallel candidate
        {
            const wg = @min(tiles, sms * max_ctas_per_sm);
            const waves = dt.ceilDiv(tiles, sms);
            const score = @as(f64, @floatFromInt(waves)) * sm89TileWork(t, effective_scaling, accum, @floatFromInt(k_tiles));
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
                const cand_partials: u64 = 2 * @as(u64, wg) * t.tile_m * t.tile_n * 4;
                const cand_ws: u64 = dt.alignUp(cand_partials, 16) + @as(u64, tiles) * 4;
                if (cand_ws > max_workspace_bytes) continue;
                const avg_k_tiles: f64 = @as(f64, @floatFromInt(total_k_tiles)) / @as(f64, @floatFromInt(wg));
                const sk_overhead: f64 = 1.08;
                const score = sm89TileWork(t, effective_scaling, accum, avg_k_tiles) * sk_overhead;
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
    const tm = dt.ceilDiv(m, best_tile.tile_m);
    var tn = dt.ceilDiv(n, block_n);
    var tiles = tm * tn;

    // Hybrid DP + Stream-K tail-wave balancing for MXFP8 store GEMMs.
    if (effective_scaling == .mxfp8 and allow_stream_k and best_dp == tiles and tiles > sms) {
        const k_tiles = dt.ceilDiv(k, best_tile.tile_k);
        const hybrid_dp = chooseMxfp8HybridDpTiles(tiles, k_tiles, sms);
        if (hybrid_dp < tiles) {
            const cand_partials: u64 = 2 * @as(u64, sms) * best_tile.tile_m * best_tile.tile_n * 4;
            const cand_ws: u64 = dt.alignUp(cand_partials, 16) + @as(u64, tiles - hybrid_dp) * 4;
            if (cand_ws <= max_workspace_bytes) {
                best_dp = hybrid_dp;
                best_wg = sms;
            }
        }
    }

    // Zero-workspace N-tail split: when a small final-wave overhang on a pure-DP 128x256 GEMM
    // can be eliminated by peeling off `c` 256-column strips (exact 128-col scale boundaries) and
    // running the narrow N-tail with a smaller pure-DP tile (reading A hot from L2, zero redundant
    // B reads, zero extra workspace).
    var tail_n: u32 = 0;
    var tail_kernel: ?dt.Slots(configs.gemm.Sm89StoreHost) = null;
    var tail_tiles_m: u32 = 0;
    var tail_tiles_n: u32 = 0;
    var tail_panel: u32 = 1;
    var tail_along_m: u32 = 0;
    var tail_launch: dt.LaunchConfig = .{ .grid = .{ 1, 1, 1 }, .block = .{ 1, 1, 1 } };
    if (effective_scaling != .mxfp8 and kind == .store and best_tile.tile_n == 256 and best_dp == tiles and tiles > sms and tiles % sms != 0) {
        const overhang = tiles % sms;
        const peel_cols = dt.ceilDiv(overhang, tm);
        if (peel_cols > 0 and peel_cols < tn) {
            const body_tn = tn - peel_cols;
            const split_n = body_tn * 256;
            if (split_n < n) {
                const rem_n = n - split_n;
                const body_tiles = tm * body_tn;
                if (dt.ceilDiv(body_tiles, sms) < dt.ceilDiv(tiles, sms)) {
                    const tail_plan = try selectGemmFp8Sm89(dev, scaling, .store, activation, fast_accum, false, m, rem_n, k, 0);
                    const main_wave_work: f64 = @as(f64, @floatFromInt(@as(u64, best_tile.tile_m) * best_tile.tile_n)) *
                        (1.0 + 96.0 / @as(f64, @floatFromInt(best_tile.tile_m + best_tile.tile_n)));
                    const tail_waves = dt.ceilDiv(tail_plan.tiles_m * tail_plan.tiles_n, sms);
                    const tail_work: f64 = @as(f64, @floatFromInt(tail_waves)) *
                        @as(f64, @floatFromInt(@as(u64, tail_plan.tile_m) * tail_plan.tile_n)) *
                        (1.0 + 96.0 / @as(f64, @floatFromInt(tail_plan.tile_m + tail_plan.tile_n)));
                    if (tail_work < 0.65 * main_wave_work) {
                        tn = body_tn;
                        tiles = body_tiles;
                        best_dp = body_tiles;
                        best_wg = @min(body_tiles, sms);
                        tail_n = rem_n;
                        tail_kernel = tail_plan.kernel.store;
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
        counters_offset = dt.alignUp(partials_bytes, 16);
        total_ws = counters_offset + @as(u64, tiles - best_dp) * 4;
    }

    std.debug.assert(total_ws <= max_workspace_bytes);
    std.debug.assert(@as(u64, tm) * best_tile.tile_m >= m);
    std.debug.assert(@as(u64, tn) * block_n + tail_n >= n);
    return .{
        .kernel = best_tile.kernel,
        .low_rank_kernel = best_tile.low_rank_kernel,
        .scaling = scaling,
        .kind = kind,
        .fast_accum = accum != .promoted,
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
        .tail_kernel = tail_kernel,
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

pub fn decodeReduceKernel(recipe: Fp8Format, epilogue: ReduceEpilogue) dt.Slots(configs.gemm.Reduce) {
    const reduce = configs.gemm.gemm_decode_reduce;
    return switch (recipe) {
        inline else => |r| switch (epilogue) {
            inline else => |e| dt.slot(reduce.Key(@field(reduce.Recipe, @tagName(r)), e)),
        },
    };
}

fn recipeToSm89Scaling(recipe: Fp8Format) GemmFp8Scaling {
    return switch (recipe) {
        .mxfp8 => .mxfp8,
        .fp8_block128_e8m0 => .block128_e8m0,
        .fp8_block128_f32 => .block128_f32,
        .fp8_rowwise => .rowwise,
    };
}

fn decodeSm90Kernel(recipe: Fp8Format, token_tile: u32, has_bias: bool) dt.Slots(configs.gemm.Sm90DecodeHost) {
    const cfg = configs.gemm.gemm_decode_sm90;
    inline for (cfg.variants) |v| {
        if (recipe == @field(Fp8Format, @tagName(v.recipe)) and token_tile == v.tokens and has_bias == (v.epilogue == .bias))
            return dt.slot(cfg.Key(v));
    }
    unreachable;
}

fn gemmFp8Sm90StoreKernel(recipe: Fp8Format, has_bias: bool, fast_accum: bool) dt.Slots(configs.gemm.Sm90StoreHost) {
    const cfg = configs.gemm.gemm_fp8_sm90;
    const want_ep: cfg.Epilogue = if (has_bias) .bias else .store;
    const want_promoted = !(recipe == .fp8_rowwise and !has_bias and fast_accum);
    inline for (cfg.variants) |v| {
        if (comptime !v.glu() and !v.split_tail and v.consumers == 2) {
            if (recipe == @field(Fp8Format, @tagName(v.recipe)) and v.epilogue == want_ep and v.promoted == want_promoted) {
                return dt.slot(cfg.Key(v));
            }
        }
    }
    unreachable;
}

fn gemmFp8Sm90SplitKernel(recipe: Fp8Format) dt.Slots(configs.gemm.Sm90SplitHost) {
    const cfg = configs.gemm.gemm_fp8_sm90;
    inline for (cfg.variants) |v| {
        if (comptime v.split_tail) {
            if (recipe == @field(Fp8Format, @tagName(v.recipe))) {
                return dt.slot(cfg.Key(v));
            }
        }
    }
    unreachable;
}

fn decodeSm100Kernel(recipe: Fp8Format, token_tile: u32) dt.Slots(configs.gemm.Sm100Decode) {
    const cfg = configs.gemm.gemm_decode_sm100;
    inline for (cfg.recipes) |r| {
        const format = if (r == .fp8_block128) .fp8_block128_e8m0 else @field(Fp8Format, @tagName(r));
        if (recipe == format) {
            inline for (cfg.token_tiles) |t| if (t == token_tile) return dt.slot(cfg.Key(r, t));
        }
    }
    unreachable;
}

fn gemmFp8Sm100Kernel(recipe: Fp8Format, transpose_a: bool, has_low_rank: bool) GemmFp8Kernel {
    std.debug.assert(recipe != .fp8_block128_f32);
    const cfg = configs.gemm.gemm_fp8_sm100;
    if (transpose_a) return .{ .sm100_store = dt.slot(cfg.Key(.mxfp8, .gemm_tn)) };
    if (has_low_rank) return .{ .sm100_low_rank = dt.slot(cfg.Key(.mxfp8, .gemm_low_rank)) };
    return .{ .sm100_store = switch (recipe) {
        .mxfp8 => dt.slot(cfg.Key(.mxfp8, .gemm)),
        .fp8_block128_e8m0 => dt.slot(cfg.Key(.fp8_block128, .gemm)),
        .fp8_rowwise => dt.slot(cfg.Key(.fp8_rowwise, .gemm)),
        .fp8_block128_f32 => unreachable,
    } };
}

fn decodeSm120Kernel(recipe: Fp8Format, token_tile: u32) dt.Slots(configs.gemm.Sm120DecodeHost) {
    const cfg = configs.gemm.gemm_decode_sm120;
    inline for (cfg.token_tiles) |t| {
        if (t == token_tile) return switch (recipe) {
            inline else => |r| dt.slot(cfg.Key(@field(cfg.Recipe, @tagName(r)), t)),
        };
    }
    unreachable;
}

fn gemmFp8Sm120WideKernel(recipe: Fp8Format, has_low_rank: bool) GemmFp8Kernel {
    const cfg = configs.gemm.gemm_fp8_sm120;
    if (has_low_rank) return .{ .sm120_low_rank = dt.slot(cfg.lowRankKernelKey(cfg.wideTile(.mxfp8))) };
    return .{ .sm120_store = switch (recipe) {
        inline else => |r| blk: {
            const rec = @field(cfg.Recipe, @tagName(r));
            break :blk dt.slot(cfg.Key(rec, cfg.wideTile(rec)));
        },
    } };
}

fn gemmFp8Sm120SplitKernel(recipe: Fp8Format) dt.Slots(configs.gemm.Sm120SplitHost) {
    const cfg = configs.gemm.gemm_fp8_sm120;
    return switch (recipe) {
        inline else => |r| blk: {
            const rec = @field(cfg.Recipe, @tagName(r));
            break :blk dt.slot(cfg.splitKernelKey(rec, cfg.wideTile(rec)));
        },
    };
}

fn gemmFp8Sm120SquareStoreKernel(recipe: Fp8Format) dt.Slots(configs.gemm.Sm120StoreHost) {
    const cfg = configs.gemm.gemm_fp8_sm120;
    return switch (recipe) {
        inline else => |r| dt.slot(cfg.Key(@field(cfg.Recipe, @tagName(r)), cfg.square)),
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
    const w_waves = dt.ceilDiv((bands - tail) * wide_cols, sms);
    const s_waves = if (tail > 0) dt.ceilDiv(tail * sq_cols, sms) else 0;
    return @as(f64, @floatFromInt(w_waves)) + 0.56 * @as(f64, @floatFromInt(s_waves)) + if (tail > 0) @as(f64, 0.1) else 0.0;
}

fn sm120WideWaveCost(tiles: u32, sms: u32) f64 {
    if (tiles == 0) return 0.0;
    const full = tiles / sms;
    const rem = tiles % sms;
    if (rem == 0) return @floatFromInt(full);
    const avg = @as(f64, @floatFromInt(tiles)) / @as(f64, @floatFromInt(sms));
    const quant = @as(f64, @floatFromInt(sms - rem)) / @as(f64, @floatFromInt(sms));
    // CLC dynamic work-stealing smooths final-wave quantization across preceding full waves.
    const decay = 1.0 / (1.0 + 0.05 * @as(f64, @floatFromInt(full)));
    return avg + quant * decay;
}

/// Wave-tail cost model for SM120 fused QKV / GLU projections (`dense_wide` CLC main launch
/// plus optional `square_proj` 128x128 tail launch). Accounts for CLC tail smoothing on the
/// wide grid, actual SM occupancy of the `square_proj` tail wave, second-launch sync overhead,
/// and cold weight re-read traffic when the main launch exceeds 3/4 of L2.
fn sm120ProjTailCost(
    bands: u32,
    wide_cols: u32,
    sq_cols: u32,
    sms: u32,
    l2_bytes: u32,
    cols: u32,
    k: u32,
    tail: u32,
) f64 {
    const w_tiles = (bands - tail) * wide_cols;
    const w_cost = sm120WideWaveCost(w_tiles, sms);
    if (tail == 0) return w_cost;
    const sq_tiles = tail * sq_cols;
    const s_waves = dt.ceilDiv(sq_tiles, sms);
    const sq_occ = @as(f64, @floatFromInt(sq_tiles)) /
        @as(f64, @floatFromInt(@as(u64, s_waves) * sms));
    const sq_cost = @as(f64, @floatFromInt(s_waves)) * (0.48 + 0.28 * sq_occ) + 0.10;
    const a_main: f64 = @floatFromInt(@as(u64, bands - tail) * 128 * k);
    const b_bytes: f64 = @floatFromInt(@as(u64, cols) * k);
    const l2: f64 = @floatFromInt(@max(@as(u32, 1), l2_bytes));
    const ws_ratio = (a_main + b_bytes) / l2;
    const cold_pen: f64 = if (ws_ratio > 0.75)
        0.35 * @min(1.0, ws_ratio - 0.75) * @min(1.0, b_bytes / l2)
    else
        0.0;
    return w_cost + sq_cost + cold_pen;
}

pub fn fromSm89(s89: GemmFp8Sm89Plan, recipe: Fp8Format, has_low_rank: bool) GemmFp8Plan {
    const kern: GemmFp8Kernel = if (has_low_rank)
        .{ .sm89_low_rank = s89.low_rank_kernel.? }
    else switch (s89.kernel) {
        .store => |sk| .{ .sm89_store = sk },
        .gated => |gk| .{ .sm89_gated = gk },
        .glu, .qkv => unreachable,
    };
    return .{
        .path = .sm89_tiled,
        .recipe = recipe,
        .kernel = kern,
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

fn decodePlan(path: ArchPath, recipe: Fp8Format, epilogue: ReduceEpilogue, kern: GemmFp8Kernel, tiles: u32, blocks: u32, ctas: u32) GemmFp8Plan {
    const kl = kern.launchMeta();
    const reduce = hasSharedTiles(tiles, blocks, ctas);
    const ws: u64 = if (reduce) @as(u64, ctas) * 2 * kl.tile_n * kl.tile_m * @sizeOf(f32) else 0;
    return .{
        .path = path,
        .recipe = recipe,
        .kernel = kern,
        .reduce_kernel = if (reduce) decodeReduceKernel(recipe, epilogue) else null,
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

fn largestDivisorAtMost(n: u32, cap: u32) u32 {
    if (n == 0 or cap == 0) return 1;
    if (n <= cap) return n;
    var d: u32 = cap;
    while (d > 1) : (d -= 1) {
        if (n % d == 0) return d;
    }
    return 1;
}

fn decodeWorkspaceBytes(tiles: u32, blocks: u32, ctas: u32, token_tile: u32) u64 {
    if (!hasSharedTiles(tiles, blocks, ctas)) return 0;
    return @as(u64, ctas) * 2 * token_tile * 128 * @sizeOf(f32);
}

fn blackwellDecode(
    comptime path: ArchPath,
    recipe: Fp8Format,
    epilogue: ReduceEpilogue,
    sms: u32,
    m: u32,
    n: u32,
    padded_n: u32,
    k: u32,
    max_workspace_bytes: u64,
) ?GemmFp8Plan {
    if (m == 0 or m > 128 or k % 128 != 0 or padded_n % 128 != 0 or padded_n == 0 or n % 8 != 0) return null;
    const tiles = padded_n / 128;
    if (m > 64 and @as(u64, tiles) * 100 >= 85 * sms) return null;
    const blocks = k / 128;
    // Snap to a multiple of the weight tile count if at least 85% of SMs stay busy.
    const multiple = tiles * (sms / tiles);
    const target = if (@as(u64, multiple) * 100 >= 85 * sms) multiple else sms;
    const preferred_ctas = @max(1, @min(target, tiles * blocks));
    const tt = tokenTile16(m);
    const kern: GemmFp8Kernel = if (path == .sm100_decode)
        .{ .sm100_decode = decodeSm100Kernel(recipe, tt) }
    else
        .{ .sm120_decode = decodeSm120Kernel(recipe, tt) };

    if (decodeWorkspaceBytes(tiles, blocks, preferred_ctas, tt) <= max_workspace_bytes) {
        return decodePlan(path, recipe, epilogue, kern, tiles, blocks, preferred_ctas);
    }

    const upper = @max(@as(u32, 1), @min(sms, tiles * blocks));
    const zero_ws_ctas = largestDivisorAtMost(tiles, upper);
    const bytes_per_cta: u64 = @as(u64, 2) * tt * 128 * @sizeOf(f32);
    const max_fit_ctas: u32 = @intCast(@min(@as(u64, preferred_ctas), max_workspace_bytes / bytes_per_cta));
    if (max_fit_ctas > zero_ws_ctas) {
        var c_fit = max_fit_ctas;
        if (c_fit >= tiles) {
            const snapped = tiles * (c_fit / tiles);
            if (@as(u64, snapped) * 100 >= 85 * @as(u64, c_fit)) c_fit = snapped;
        }
        return decodePlan(path, recipe, epilogue, kern, tiles, blocks, c_fit);
    }
    if (zero_ws_ctas == tiles or @as(u64, zero_ws_ctas) * 2 >= sms) {
        return decodePlan(path, recipe, epilogue, kern, tiles, blocks, zero_ws_ctas);
    }
    return null;
}

pub fn selectGemmFp8(
    dev: dt.DeviceInfo,
    recipe: Fp8Format,
    m: u32,
    n: u32,
    padded_n: u32,
    k: u32,
    has_bias: bool,
    has_residual: bool,
    has_low_rank: bool,
    transpose_a: bool,
    fast_accum: bool,
    max_workspace_bytes: u64,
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
                selectMxfp8FewRowsSm89(.none, m, n)
            else blk: {
                const allow_sk = (recipe == .mxfp8) or (m >= 65 and m <= 256);
                break :blk try selectGemmFp8Sm89(dev, recipeToSm89Scaling(recipe), .store, .none, fast_accum, allow_sk, m, n, k, max_workspace_bytes);
            };
            return fromSm89(s89, recipe, has_low_rank);
        },
        .sm90 => {
            if (!dev.isSm90a()) return error.UnsupportedOnArch;
            if (recipe == .mxfp8 or has_residual or has_low_rank or transpose_a) return error.UnsupportedOnArch;
            const k_blocks = dt.ceilDiv(k, 128);
            const decode_ok = m > 0 and m <= 128 and k % 128 == 0 and padded_n % 128 == 0 and n % 8 == 0 and (recipe == .fp8_rowwise or !has_bias);
            if (decode_ok) {
                const tt = tokenTileSm90(m);
                const tiles = padded_n / 128;
                const units = tiles * k_blocks;
                const upper = @max(@as(u32, 1), @min(sms, units));
                const lower = @max(@as(u32, 1), (upper * 9) / 10);
                var best_ctas: ?u32 = null;
                var best_score: f64 = std.math.inf(f64);
                const t_f: f64 = @floatFromInt(tt);
                const units_f: f64 = @floatFromInt(units);
                var c = lower;
                while (c <= upper) : (c += 1) {
                    if (decodeWorkspaceBytes(tiles, k_blocks, c, tt) > max_workspace_bytes) continue;
                    const waves_f: f64 = @floatFromInt(dt.ceilDiv(units, c));
                    const compute = @max(units_f * 16384.0 / 2.605e6, waves_f * (0.30 + 0.0026 * t_f));
                    const reduce_cost: f64 = @as(f64, @floatFromInt(partialCount(tiles, k_blocks, c))) * 2.0 * t_f * 512.0 / 3.025e6;
                    const score = compute + reduce_cost;
                    if (score < best_score) {
                        best_score = score;
                        best_ctas = c;
                    }
                }
                const kern: GemmFp8Kernel = .{ .sm90_decode = decodeSm90Kernel(recipe, tt, has_bias) };
                if (best_ctas) |chosen_c| {
                    return decodePlan(.sm90_decode, recipe, epilogue, kern, tiles, k_blocks, chosen_c);
                }
                const zero_ws_ctas = largestDivisorAtMost(tiles, upper);
                const bytes_per_cta: u64 = @as(u64, 2) * tt * 128 * @sizeOf(f32);
                const max_fit_ctas: u32 = @intCast(@min(@as(u64, upper), max_workspace_bytes / bytes_per_cta));
                if (max_fit_ctas > zero_ws_ctas) {
                    return decodePlan(.sm90_decode, recipe, epilogue, kern, tiles, k_blocks, max_fit_ctas);
                }
                if (zero_ws_ctas == tiles or @as(u64, zero_ws_ctas) * 2 >= sms) {
                    return decodePlan(.sm90_decode, recipe, epilogue, kern, tiles, k_blocks, zero_ws_ctas);
                }
            }
            if (n % 2 != 0) return error.UnsupportedShape;

            const base_kern = gemmFp8Sm90StoreKernel(recipe, has_bias, fast_accum);
            const base_kl = dt.metadata(base_kern).launch;
            const pairs_m = dt.ceilDiv(m, 2 * base_kl.tile_m);
            const tiles_n = dt.ceilDiv(padded_n, base_kl.tile_n);
            const tiles = try dt.toGridDim(@as(u64, pairs_m) * tiles_n);
            const slots = @max(@as(u32, 1), sms / 2);

            if (recipe != .fp8_rowwise and !has_bias and !fast_accum and tiles > slots) {
                const tail = tiles % slots;
                if (tail > 0) {
                    const max_sp = @min(@min(slots / tail, k_blocks / 4), 8);
                    const split_kern = gemmFp8Sm90SplitKernel(recipe);
                    const skl = dt.metadata(split_kern).launch;
                    const whole = tiles - tail;
                    const groups: u64 = @as(u64, tail) * 2 * (skl.tile_m / 64);
                    var sp: u32 = max_sp;
                    while (sp >= 2) : (sp -= 1) {
                        const partials_bytes: u64 = groups * sp * (skl.tile_n / 8) * 128 * 16;
                        const counters_offset = dt.alignUp(partials_bytes, 16);
                        const total_ws = counters_offset + groups * 4;
                        if (total_ws > max_workspace_bytes) continue;
                        const gain = (1.0 - 1.0 / @as(f64, @floatFromInt(sp))) / @as(f64, @floatFromInt(dt.ceilDiv(tiles, slots)));
                        if (gain < 0.06) break;
                        const clusters = @max(@as(u32, 1), @min(whole + tail * sp, slots));
                        const ctas = try dt.toGridDim(@as(u64, 2) * clusters);
                        const raster = chooseRaster(dev.l2_cache_bytes, slots, pairs_m, tiles_n, 2 * skl.tile_m, skl.tile_n, k, 1, 3, 4, 128);
                        return .{
                            .path = .sm90_split,
                            .recipe = recipe,
                            .kernel = .{ .sm90_split = split_kern },
                            .tile_m = skl.tile_m,
                            .tile_n = skl.tile_n,
                            .tile_k = skl.tile_k,
                            .ctas = ctas,
                            .whole = whole,
                            .splits = sp,
                            .bands = pairs_m,
                            .panel = raster.panel,
                            .by_columns = raster.by_columns,
                            .launch = .{
                                .grid = .{ ctas, 1, 1 },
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

            const clusters = @max(@as(u32, 1), @min(tiles, slots));
            const ctas = try dt.toGridDim(@as(u64, 2) * clusters);
            const raster = chooseRaster(dev.l2_cache_bytes, slots, pairs_m, tiles_n, 2 * base_kl.tile_m, base_kl.tile_n, k, 1, 3, 4, 128);
            return .{
                .path = .sm90_tiled,
                .recipe = recipe,
                .kernel = .{ .sm90_store = base_kern },
                .tile_m = base_kl.tile_m,
                .tile_n = base_kl.tile_n,
                .tile_k = base_kl.tile_k,
                .ctas = ctas,
                .bands = pairs_m,
                .panel = raster.panel,
                .by_columns = raster.by_columns,
                .launch = .{
                    .grid = .{ ctas, 1, 1 },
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
                const s89 = try selectGemmFp8Sm89(dev, .block128_f32, .store, .none, fast_accum, false, m, n, k, 0);
                return fromSm89(s89, recipe, false);
            }
            if (recipe == .fp8_block128_e8m0 and k > 45056) return error.UnsupportedShape;
            if (transpose_a and (recipe != .mxfp8 or has_bias or has_residual or has_low_rank)) return error.UnsupportedOnArch;
            if (has_low_rank and (recipe != .mxfp8 or has_residual)) return error.UnsupportedOnArch;

            if (!transpose_a and !has_low_rank) {
                if (blackwellDecode(.sm100_decode, recipe, epilogue, sms, m, n, padded_n, k, max_workspace_bytes)) |plan| return plan;
            }
            if (n % 8 != 0 and (recipe == .fp8_rowwise or has_bias or has_residual)) return error.UnsupportedShape;

            const kern = gemmFp8Sm100Kernel(recipe, transpose_a, has_low_rank);
            const kl = kern.launchMeta();
            const tiles_m = dt.ceilDiv(m, 256);
            const tiles_n = dt.ceilDiv(n, 256);
            const total_tiles = try dt.toGridDim(@as(u64, tiles_m) * tiles_n);
            const slots = @max(@as(u32, 1), sms / 2);
            const clusters = if (recipe == .fp8_block128_e8m0)
                @max(@as(u32, 1), total_tiles)
            else
                @max(@as(u32, 1), @min(total_tiles, slots));
            const ctas = try dt.toGridDim(@as(u64, 2) * clusters);
            const raster = chooseRaster(dev.l2_cache_bytes, slots, tiles_m, tiles_n, 256, 256, k, 1, 3, 4, 128);
            return .{
                .path = .sm100_tiled,
                .recipe = recipe,
                .kernel = kern,
                .tile_m = 256,
                .tile_n = 256,
                .tile_k = 128,
                .ctas = ctas,
                .bands = tiles_m,
                .panel = raster.panel,
                .by_columns = raster.by_columns,
                .transpose_a = transpose_a,
                .has_low_rank = has_low_rank,
                .launch = .{
                    .grid = .{ ctas, 1, 1 },
                    .block = .{ kl.threads, 1, 1 },
                    .cluster = .{ 2, 1, 1 },
                    .shared_bytes = kl.shared_bytes,
                    .pdl = has_pdl,
                },
            };
        },
        .sm120 => {
            if (transpose_a) return error.UnsupportedOnArch;

            const k_blocks = dt.ceilDiv(k, 128);
            if (!has_low_rank) {
                if (blackwellDecode(.sm120_decode, recipe, epilogue, sms, m, n, padded_n, k, max_workspace_bytes)) |plan| return plan;
            }
            if (n % 2 != 0) return error.UnsupportedShape;

            const bands = dt.ceilDiv(m, 128);
            const wide_cols = dt.ceilDiv(n, 256);
            const sq_cols = dt.ceilDiv(n, 128);
            const total_wide_tiles = try dt.toGridDim(@as(u64, bands) * wide_cols);
            const wide_kern = gemmFp8Sm120WideKernel(recipe, has_low_rank);
            const wkl = wide_kern.launchMeta();

            var best_tail: u32 = 0;
            if (total_wide_tiles > sms and !has_low_rank) {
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
                        const ws: u64 = @as(u64, padded_n / 128) * sp * 2 * 128 * 128 * 4;
                        if (ws > max_workspace_bytes) continue;
                        const body_waves = dt.ceilDiv((bands - 1) * wide_cols, sms);
                        const split_waves = dt.ceilDiv(sp * wide_cols, sms);
                        const cost = @as(f64, @floatFromInt(body_waves)) + @as(f64, @floatFromInt(split_waves)) * (1.0 / @as(f64, @floatFromInt(sp)) + 0.05) + 0.03 * @as(f64, @floatFromInt(sp)) + 0.24;
                        if (cost < best_sp_cost) {
                            best_sp_cost = cost;
                            best_sp = sp;
                        }
                    }
                    if (best_sp >= 2) {
                        const split_kern = gemmFp8Sm120SplitKernel(recipe);
                        const skl = dt.metadata(split_kern).launch;
                        const ws: u64 = @as(u64, padded_n / 128) * best_sp * 2 * 128 * 128 * 4;
                        const split_grid = try dt.toGridDim((@as(u64, bands) - 1 + best_sp) * wide_cols);
                        const split_raster = chooseRaster(dev.l2_cache_bytes, sms, bands - 1, wide_cols, 128, 256, k, 1, 3, 4, 128);
                        return .{
                            .path = .sm120_split,
                            .recipe = recipe,
                            .kernel = .{ .sm120_split = split_kern },
                            .reduce_kernel = decodeReduceKernel(recipe, epilogue),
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
                                .grid = .{ split_grid, 1, 1 },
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
                .kernel = wide_kern,
                .tail_kernel = if (best_tail > 0) gemmFp8Sm120SquareStoreKernel(recipe) else null,
                .tile_m = 128,
                .tile_n = 256,
                .tile_k = 128,
                .ctas = 0,
                .tail_bands = best_tail,
                .bands = bands,
                .panel = raster.panel,
                .by_columns = raster.by_columns,
                .tail_panel = tail_raster.panel,
                .tail_by_columns = if (best_tail > 0) tail_raster.by_columns | sm120_skip_acqbulk_flag else tail_raster.by_columns,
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

fn gemmFp8Sm90GluKernel(recipe: Fp8Format, act: GluActivation) dt.Slots(configs.gemm.Sm90GluHost) {
    const cfg = configs.gemm.gemm_fp8_sm90;
    const ep: cfg.Epilogue = if (act == .swiglu) .swiglu else .geglu_tanh;
    inline for (cfg.variants) |v| {
        if (comptime v.glu()) {
            if (recipe == @field(Fp8Format, @tagName(v.recipe)) and v.epilogue == ep) {
                return dt.slot(cfg.Key(v));
            }
        }
    }
    unreachable;
}

fn gemmFp8Sm120GluKernel(recipe: Fp8Format, act: GluActivation) dt.Slots(configs.gemm.Sm120GluHost) {
    const cfg = configs.gemm.gemm_fp8_sm120;
    const ep: cfg.Epilogue = if (act == .swiglu) .swiglu else .geglu_tanh;
    return switch (recipe) {
        inline else => |r| blk: {
            const rec = @field(cfg.Recipe, @tagName(r));
            const tile = comptime cfg.wideTile(rec);
            break :blk switch (ep) {
                .swiglu => dt.slot(cfg.gluKernelKey(rec, .swiglu, tile)),
                .geglu_tanh => dt.slot(cfg.gluKernelKey(rec, .geglu_tanh, tile)),
                else => unreachable,
            };
        },
    };
}

fn gemmFp8Sm120SquareGluKernel(recipe: Fp8Format, act: GluActivation) ?dt.Slots(configs.gemm.Sm120GluHost) {
    const cfg = configs.gemm.gemm_fp8_sm120;
    const ep: cfg.Epilogue = if (act == .swiglu) .swiglu else .geglu_tanh;
    return switch (recipe) {
        .mxfp8 => switch (ep) {
            .swiglu => dt.slot(cfg.gluKernelKey(.mxfp8, .swiglu, cfg.square_proj)),
            .geglu_tanh => dt.slot(cfg.gluKernelKey(.mxfp8, .geglu_tanh, cfg.square_proj)),
            else => unreachable,
        },
        .fp8_rowwise => switch (ep) {
            .swiglu => dt.slot(cfg.gluKernelKey(.fp8_rowwise, .swiglu, cfg.square_proj)),
            .geglu_tanh => dt.slot(cfg.gluKernelKey(.fp8_rowwise, .geglu_tanh, cfg.square_proj)),
            else => unreachable,
        },
        .fp8_block128_e8m0, .fp8_block128_f32 => null,
    };
}

/// GLU and QKV both schedule the full projection. Hopper's tile_m is per
/// CTA, SM100's is per cluster and SM120 uses one CTA per tile.
fn fusedProjection(dev: dt.DeviceInfo, gen: dt.SmGen, kern: ProjectionKernel, m: u32, cols: u32, k: u32, h_bytes: u64) !ProjectionPlan {
    const kl = kern.launchMeta();
    const res = gen.resources();
    const cluster: u32 = res.fused_proj_cluster_ctas;
    const slots = @max(@as(u32, 1), dev.sm_count / cluster);
    const tile_m = res.fused_proj_tile_m_factor * kl.tile_m;
    const tm = dt.ceilDiv(m, tile_m);
    const tn = dt.ceilDiv(cols, kl.tile_n);
    const tiles = try dt.toGridDim(@as(u64, tm) * tn);
    const grid = if (cluster == 1) tiles else cluster * @min(tiles, slots);
    const raster = chooseRaster(dev.l2_cache_bytes, slots, tm, tn, tile_m, kl.tile_n, k, 1, 3, 4, 128);
    return .{
        .fused = true,
        .kernel = kern,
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

/// Zero-workspace SM120 wave-tail planner for fused QKV and GLU projections.
/// Peels `tail_bands` 128-row bands onto `square_proj` (`128x128x128`) whenever `sm120ProjTailCost`
/// improves over an all-wide launch, or launches `square_proj` alone when all square tiles fit
/// in a single wave (doubling active SMs on small grids).
fn fusedProjectionSm120(
    dev: dt.DeviceInfo,
    wide_kern: ProjectionKernel,
    sq_kern: ?ProjectionKernel,
    m: u32,
    cols: u32,
    k: u32,
    h_bytes: u64,
) !ProjectionPlan {
    const gen = dt.SmGen.sm120;
    const sms = @max(@as(u32, 1), dev.sm_count);
    const has_pdl = gen.resources().has_pdl;
    const wkl = wide_kern.launchMeta();
    const bands = dt.ceilDiv(m, wkl.tile_m);
    const wide_cols = dt.ceilDiv(cols, wkl.tile_n);
    const total_wide_tiles = try dt.toGridDim(@as(u64, bands) * wide_cols);

    if (sq_kern) |sk| {
        const skl = sk.launchMeta();
        const sq_cols = dt.ceilDiv(cols, skl.tile_n);
        if (total_wide_tiles <= sms and @as(u64, bands) * sq_cols <= sms) {
            return fusedProjection(dev, gen, sk, m, cols, k, h_bytes);
        }
        if (total_wide_tiles > sms and bands > 1) {
            var best_tail: u32 = 0;
            var best_cost = sm120ProjTailCost(bands, wide_cols, sq_cols, sms, dev.l2_cache_bytes, cols, k, 0);
            var t: u32 = 1;
            while (t < bands) : (t += 1) {
                _ = dt.toGridDim(@as(u64, t) * sq_cols) catch continue;
                const c = sm120ProjTailCost(bands, wide_cols, sq_cols, sms, dev.l2_cache_bytes, cols, k, t);
                if (c < best_cost) {
                    best_cost = c;
                    best_tail = t;
                }
            }
            if (best_tail > 0) {
                const wide_bands = bands - best_tail;
                const wide_grid = try dt.toGridDim(@as(u64, wide_bands) * wide_cols);
                const tail_grid = try dt.toGridDim(@as(u64, best_tail) * sq_cols);
                const raster = chooseRaster(dev.l2_cache_bytes, sms, wide_bands, wide_cols, wkl.tile_m, wkl.tile_n, k, 1, 3, 4, 128);
                const tail_raster = chooseRaster(dev.l2_cache_bytes, sms, best_tail, sq_cols, skl.tile_m, skl.tile_n, k, 1, 3, 4, 128);
                return .{
                    .fused = true,
                    .kernel = wide_kern,
                    .tail_kernel = sk,
                    .tail_bands = best_tail,
                    .panel = raster.panel,
                    .by_columns = raster.by_columns,
                    .tail_panel = tail_raster.panel,
                    .tail_by_columns = tail_raster.by_columns | sm120_skip_acqbulk_flag,
                    .launch = .{
                        .grid = .{ wide_grid, 1, 1 },
                        .block = .{ wkl.threads, 1, 1 },
                        .cluster = .{ 1, 1, 1 },
                        .shared_bytes = wkl.shared_bytes,
                        .pdl = has_pdl,
                    },
                    .tail_launch = .{
                        .grid = .{ tail_grid, 1, 1 },
                        .block = .{ skl.threads, 1, 1 },
                        .cluster = .{ 1, 1, 1 },
                        .shared_bytes = skl.shared_bytes,
                        .pdl = has_pdl,
                    },
                    .h_bytes = h_bytes,
                    .total_workspace_bytes = h_bytes,
                };
            }
        }
    }
    return fusedProjection(dev, gen, wide_kern, m, cols, k, h_bytes);
}

pub fn selectGemmGluQuantize(
    dev: dt.DeviceInfo,
    recipe: Fp8Format,
    act: GluActivation,
    m: u32,
    half: u32,
    hidden: u32,
    k: u32,
    has_z_out: bool,
    fast_accum: bool,
    max_workspace_bytes: u64,
) !ProjectionPlan {
    return selectGemmGluQuantizeEx(dev, recipe, act, m, half, hidden, k, has_z_out, fast_accum, false, max_workspace_bytes);
}

pub fn selectGemmGluQuantizeEx(
    dev: dt.DeviceInfo,
    recipe: Fp8Format,
    act: GluActivation,
    m: u32,
    half: u32,
    hidden: u32,
    k: u32,
    has_z_out: bool,
    fast_accum: bool,
    two_view: bool,
    max_workspace_bytes: u64,
) !ProjectionPlan {
    const gen = dev.smGen() orelse return error.UnsupportedOnArch;
    if (!gen.resources().has_fp8) return error.UnsupportedOnArch;
    if (half > std.math.maxInt(u32) / 2) return error.InvalidShape;
    if (hidden == 0) return error.InvalidHidden;
    if (two_view and has_z_out) return error.UnsupportedOptions;
    // Fused stores own a complete 128-column block. For a logical tail,
    // project the full padded Z and let the standalone GLU mask the tail.
    const full = m > 0 and hidden == half and half % 128 == 0;

    const h_scratch: u64 = if (full and recipe == .fp8_rowwise) @as(u64, m) * hidden * 2 else 0;

    if (gen == .sm89 and !has_z_out and full and h_scratch <= max_workspace_bytes) {
        const scaling = recipeToSm89Scaling(recipe);
        const accum = resolveSm89Accumulation(dev, scaling, fast_accum);
        const rem_ws = max_workspace_bytes - h_scratch;
        const z_fallback_bytes = dt.alignUp(@as(u64, m) * 2 * half * 2, 16);
        const proj_n: u32 = if (two_view) half else 2 * half;
        const store_plan = try selectGemmFp8Sm89(dev, scaling, .store, .none, fast_accum, true, m, proj_n, k, max_workspace_bytes);
        const glu_kern = sm89GluKernel(dev, recipe, act, accum, m, proj_n, k);
        const glu_l = dt.metadata(glu_kern).launch;
        const no_sk = store_plan.data_parallel_tiles == store_plan.tiles_m * store_plan.tiles_n;
        const force_fused_for_budget = (z_fallback_bytes > max_workspace_bytes);
        const use_fused = if (recipe == .mxfp8)
            true
        else
            force_fused_for_budget or (no_sk and store_plan.tile_m == glu_l.tile_m and store_plan.tile_n == glu_l.tile_n);
        if (use_fused) {
            const gplan = try selectGemmFp8GluSm89(dev, recipe, act, fast_accum, recipe == .mxfp8, m, half, k, rem_ws);
            return .{
                .fused = true,
                .kernel = .{ .sm89_glu = gplan.kernel.glu },
                .launch = gplan.launch,
                .sm89_plan = gplan,
                .h_bytes = h_scratch,
                .total_workspace_bytes = try std.math.add(u64, h_scratch, gplan.total_workspace_bytes),
            };
        }
    }

    if (full) {
        if (gen == .sm120 and !(recipe == .fp8_rowwise and has_z_out)) {
            if (h_scratch > max_workspace_bytes) {
                return if (max_workspace_bytes == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
            }
            const wide_glu: ProjectionKernel = .{ .sm120_glu = gemmFp8Sm120GluKernel(recipe, act) };
            const sq_glu: ?ProjectionKernel = if (gemmFp8Sm120SquareGluKernel(recipe, act)) |sk|
                .{ .sm120_glu = sk }
            else
                null;
            return fusedProjectionSm120(dev, wide_glu, sq_glu, m, 2 * half, k, h_scratch);
        }
        const kern: ?ProjectionKernel = switch (gen) {
            .sm90 => if (!two_view and dev.isSm90a() and (recipe == .fp8_block128_e8m0 or recipe == .fp8_block128_f32))
                .{ .sm90_glu = gemmFp8Sm90GluKernel(recipe, act) }
            else
                null,
            .sm100 => if (two_view or recipe != .mxfp8) null else .{ .sm100_glu = if (act == .swiglu)
                dt.slot(configs.gemm.gemm_fp8_sm100.Key(.mxfp8, .gemm_glu_quantize_swiglu))
            else
                dt.slot(configs.gemm.gemm_fp8_sm100.Key(.mxfp8, .gemm_glu_quantize_geglu_tanh)) },
            .sm80, .sm86, .sm89, .sm120 => null,
        };
        if (kern) |chosen| {
            if (h_scratch > max_workspace_bytes) {
                return if (max_workspace_bytes == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
            }
            return fusedProjection(dev, gen, chosen, m, 2 * half, k, h_scratch);
        }
    }

    const gq = try @import("activations").selection.selectGluQuantize(dev, recipe, act, m, half, hidden, std.math.maxInt(u64));
    const z_bytes: u64 = if (has_z_out) 0 else dt.alignUp(@as(u64, m) * 2 * half * 2, 16);
    const h_bytes: u64 = dt.alignUp(gq.workspace_bytes, 16);
    const fixed_bytes = try std.math.add(u64, z_bytes, h_bytes);
    if (fixed_bytes > max_workspace_bytes) {
        return if (max_workspace_bytes == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
    }
    const mm_n: u32 = if (two_view) half else 2 * half;
    const mm_plan = try selectGemmFp8(dev, recipe, m, mm_n, mm_n, k, false, false, false, false, fast_accum, max_workspace_bytes - fixed_bytes);
    return ProjectionPlan.composed(mm_plan, z_bytes, h_bytes);
}

pub fn selectGemmMxfp8QkRmsNormRope(
    dev: dt.DeviceInfo,
    m: u32,
    attn_dim: u32,
    k: u32,
    head_dim: u32,
    has_saved_qkv: bool,
    fast_accum: bool,
    max_workspace_bytes: u64,
) !ProjectionPlan {
    const gen = dev.smGen() orelse return error.UnsupportedOnArch;
    if (!gen.resources().has_fp8) return error.UnsupportedOnArch;
    if (attn_dim > std.math.maxInt(u32) / 3) return error.InvalidShape;
    _ = try @import("norm").selection.selectQkRmsNormRope(dev, head_dim, m, attn_dim);
    if (head_dim == 128 and m > 0 and k % 128 == 0) {
        switch (gen) {
            .sm89 => if (attn_dim % 256 == 0) {
                const accum = resolveSm89Accumulation(dev, .mxfp8, fast_accum);
                const t = comptime sm89.mxfp8_tilings[0];
                const qkv_kern: dt.Slots(configs.gemm.Sm89Qkv) = switch (accum) {
                    .promoted => dt.slot(sm89.gemmKey(.{ .scaling = .mxfp8, .accumulation = .promoted }, .qk_rms_norm_rope, .none, t)),
                    .fast_f16 => dt.slot(sm89.gemmKey(.{ .scaling = .mxfp8, .accumulation = .fast_f16 }, .qk_rms_norm_rope, .none, t)),
                    .fast_f32 => unreachable,
                };
                const sp = try sm89Projection(dev, .{ .qkv = qkv_kern }, .mxfp8, .store, accum != .promoted, true, m, 3 * attn_dim, k, max_workspace_bytes);
                return .{
                    .fused = true,
                    .kernel = .{ .sm89_qkv = qkv_kern },
                    .launch = sp.launch,
                    .sm89_plan = sp,
                    .total_workspace_bytes = sp.total_workspace_bytes,
                };
            },
            .sm100 => if (attn_dim % 128 == 0)
                return fusedProjection(dev, gen, .{ .sm100_qkv = dt.slot(configs.gemm.gemm_fp8_sm100.Key(.mxfp8, .gemm_qk_rms_norm_rope)) }, m, 3 * attn_dim, k, 0),
            .sm120 => {
                const cfg = configs.gemm.gemm_fp8_sm120;
                const sq_qkv: ProjectionKernel = .{ .sm120_qkv = dt.slot(cfg.qkRmsNormRopeKernelKey(cfg.square_proj)) };
                if (attn_dim % 256 == 0) {
                    const wide_qkv: ProjectionKernel = .{ .sm120_qkv = dt.slot(cfg.qkRmsNormRopeKernelKey(cfg.wideTile(.mxfp8))) };
                    return fusedProjectionSm120(dev, wide_qkv, sq_qkv, m, 3 * attn_dim, k, 0);
                }
                if (attn_dim % 128 == 0) {
                    return fusedProjection(dev, gen, sq_qkv, m, 3 * attn_dim, k, 0);
                }
            },
            .sm80, .sm86, .sm90 => {},
        }
    }

    const z_bytes: u64 = if (has_saved_qkv) 0 else dt.alignUp(@as(u64, m) * 3 * attn_dim * 2, 16);
    if (z_bytes > max_workspace_bytes) {
        return if (max_workspace_bytes == 0) error.WorkspaceRequired else error.WorkspaceTooSmall;
    }
    const mm_budget = max_workspace_bytes - z_bytes;
    const mm_plan = if (gen == .sm89) blk: {
        const s89 = try selectGemmFp8Sm89(dev, .mxfp8, .store, .none, fast_accum, false, m, 3 * attn_dim, k, mm_budget);
        break :blk fromSm89(s89, .mxfp8, false);
    } else try selectGemmFp8(dev, .mxfp8, m, 3 * attn_dim, 3 * attn_dim, k, false, false, false, false, fast_accum, mm_budget);
    return ProjectionPlan.composed(mm_plan, z_bytes, 0);
}

/// Only the SM100 tiled store and unsplit SM100 decode carry explicit strides.
/// The shared reduction indexes both tensors with the logical width.
pub fn validateStrides(plan: GemmFp8Plan, n: u32, out: u32, residual: u32) !void {
    if (plan.path == .sm89_tiled) return;
    if (plan.path == .sm100_tiled or (plan.path == .sm100_decode and plan.reduce_kernel == null)) {
        if (out < n or out % 8 != 0 or (residual != 0 and (residual < n or residual % 8 != 0)))
            return error.InvalidStride;
    } else if (out != n or (residual != 0 and residual != n)) return error.InvalidStride;
}
