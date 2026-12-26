const std = @import("std");
const ops = @import("root.zig");

pub const k_block = 128;
pub const cluster_ctas = 2;
pub const wait_limit_ns = 1_000_000_000;

pub const Tile = struct { m: u32, n: u32 };

/// Serpentine cluster-pair rasterization for 2-CTA clusters on SM90. Both CTAs of a cluster
/// visit the exact same `(pair_row, tile_n)` cluster coordinate in lockstep, with `m = 2 *
/// pair_row + rank`. Panels of `panel` cluster rows (when `!by_columns`) or `panel` column tiles
/// (when `by_columns`) reverse sweep direction on odd panels to preserve L2 locality at panel
/// turns. Safely guards `panel >= 1` and clamps `panel` to the major dimension.
pub inline fn rasterTile(
    cluster_index: u32,
    pairs_m: u32,
    tiles_n: u32,
    panel: u32,
    by_columns: bool,
    rank: u32,
) Tile {
    if (!by_columns) {
        const p = @min(@max(panel, 1), pairs_m);
        const panel_size = p * tiles_n;
        const panel_idx = cluster_index / panel_size;
        const first = panel_idx * p;
        const height = @min(p, pairs_m - first);
        const within = cluster_index - first * tiles_n;
        const col = within / height;
        const tile_n = if (panel_idx & 1 == 1) tiles_n - 1 - col else col;
        const pair_row = first + within % height;
        return .{ .m = 2 * pair_row + rank, .n = tile_n };
    }
    const p = @min(@max(panel, 1), tiles_n);
    const panel_size = p * pairs_m;
    const panel_idx = cluster_index / panel_size;
    const first = panel_idx * p;
    const width = @min(p, tiles_n - first);
    const within = cluster_index - first * pairs_m;
    const row = within / width;
    const pair_row = if (panel_idx & 1 == 1) pairs_m - 1 - row else row;
    const tile_n = first + within % width;
    return .{ .m = 2 * pair_row + rank, .n = tile_n };
}

pub const Recipe = enum { fp8_block128_e8m0, fp8_block128_f32, fp8_rowwise };
pub const Epilogue = enum { store, bias, swiglu, geglu_tanh };

pub const Variant = struct {
    recipe: Recipe,
    epilogue: Epilogue,
    n: u32,
    stages: u32,
    /// A promoted kernel adds the product of each 128-deep K block to FP32 sums, and a fast kernel
    /// sums all of K in the `wgmma` accumulator.
    promoted: bool = true,
    /// An overlapped promoted kernel multiplies the next K block while it adds the previous one.
    overlapped: bool = false,
    /// A deferred promoted kernel decodes the scales of a K block after its `wgmma` wait.
    deferred: bool = true,
    /// An early kernel tests the full barrier of the next stage right after it issues the `wgmma`
    /// of a K block, and lane `i` of each consumer warp releases the stage to CTA `i` of the cluster.
    early: bool = false,
    /// A hoisted kernel computes the scale addresses of its rows and columns once per tile and
    /// advances the `wgmma` descriptors with 32-bit adds.
    hoisted: bool = false,
    /// The scale loads of an eager kernel run this many K blocks ahead of the block that uses them.
    scales_ahead: u32 = 1,
    /// The producer of a kernel with shared scales copies the scales of each K block into its stage.
    shared_scales: bool = false,
    /// A kernel with a split tail splits the K blocks of the cluster tiles of its last round into
    /// ranges, and the warpgroup that finishes a tile last adds the FP32 sums of all ranges.
    split_tail: bool = false,
    /// A kernel with a test wait tests the full barrier of the next stage with the non-blocking
    /// `mbarrier.test_wait`. PTX ISA 9.7.15.16.19.
    test_wait: bool = false,
    name_suffix: []const u8 = "",
    band_pairs: u32 = 8,
    consumers: u32 = 2,

    pub fn tileM(variant: Variant) u32 {
        return 64 * variant.consumers;
    }

    pub fn threads(variant: Variant) u32 {
        return 128 * (variant.consumers + 1);
    }

    /// The register file holds 65536 registers, and `setmaxnreg` counts in multiples of 8.
    pub fn registers(variant: Variant) Registers {
        return switch (variant.consumers) {
            2 => .{ .producer = 40, .consumer = 232 },
            3 => .{ .producer = 24, .consumer = 160 },
            else => unreachable,
        };
    }

    /// A GLU kernel multiplies the `lo` rows of `w1` for half of the tile columns and the `hi`
    /// rows for the other half.
    pub fn glu(variant: Variant) bool {
        return variant.epilogue == .swiglu or variant.epilogue == .geglu_tanh;
    }

    pub fn blockScaled(variant: Variant) bool {
        return variant.recipe != .fp8_rowwise;
    }

    pub fn stageBytes(variant: Variant) u32 {
        return (variant.tileM() + variant.n) * k_block;
    }

    /// One scale atom of `A` (128 rows by 4 K blocks) and the two column scales of `B` per stage.
    pub fn scaleStageBytes(variant: Variant) u32 {
        if (!variant.shared_scales) return 0;
        const scale_bytes: u32 = if (variant.recipe == .fp8_block128_e8m0) 1 else 4;
        return 512 * scale_bytes + 16;
    }

    /// The kernel aligns its tiles to 1024 bytes, the repeat of the 128-byte swizzle pattern.
    pub fn sharedBytes(variant: Variant) u32 {
        return variant.stages * (variant.stageBytes() + variant.scaleStageBytes()) + 1024;
    }
};

pub const Registers = struct { producer: u32, consumer: u32 };

pub const variants = [_]Variant{
    .{ .recipe = .fp8_block128_e8m0, .epilogue = .store, .n = 192, .stages = 5, .deferred = false, .early = true, .hoisted = true, .shared_scales = true, .test_wait = true },
    .{ .recipe = .fp8_block128_e8m0, .epilogue = .bias, .n = 192, .stages = 5, .deferred = false },
    .{ .recipe = .fp8_block128_f32, .epilogue = .store, .n = 192, .stages = 5, .deferred = false, .early = true, .hoisted = true, .shared_scales = true, .test_wait = true },
    .{ .recipe = .fp8_block128_f32, .epilogue = .bias, .n = 192, .stages = 5, .deferred = false },
    .{ .recipe = .fp8_rowwise, .epilogue = .store, .n = 192, .stages = 5, .early = true },
    .{ .recipe = .fp8_rowwise, .epilogue = .bias, .n = 192, .stages = 5 },
    .{ .recipe = .fp8_rowwise, .epilogue = .store, .n = 256, .stages = 4, .promoted = false },
    .{ .recipe = .fp8_rowwise, .epilogue = .store, .n = 128, .stages = 5, .deferred = false, .consumers = 3 },
    .{ .recipe = .fp8_block128_e8m0, .epilogue = .store, .n = 192, .stages = 5, .deferred = false, .early = true, .hoisted = true, .shared_scales = true, .split_tail = true, .test_wait = true, .name_suffix = "_split" },
    .{ .recipe = .fp8_block128_f32, .epilogue = .store, .n = 192, .stages = 5, .deferred = false, .early = true, .hoisted = true, .shared_scales = true, .split_tail = true, .test_wait = true, .name_suffix = "_split" },
} ++ gluVariants();

fn gluVariants() [6]Variant {
    var list: [6]Variant = undefined;
    for (std.enums.values(Recipe), 0..) |recipe, index| {
        list[2 * index] = .{ .recipe = recipe, .epilogue = .swiglu, .n = 256, .stages = 4 };
        list[2 * index + 1] = .{ .recipe = recipe, .epilogue = .geglu_tanh, .n = 256, .stages = 4 };
    }
    return list;
}

pub fn kernelName(comptime variant: Variant) []const u8 {
    if (variant.glu()) return std.fmt.comptimePrint(
        "gemm_{s}_glu_quantize_{s}_sm90",
        .{ @tagName(variant.recipe), @tagName(variant.epilogue) },
    );
    const suffix = switch (variant.epilogue) {
        .store => "",
        .bias => "_bias",
        .swiglu, .geglu_tanh => unreachable,
    };
    const accumulation = if (variant.promoted) "" else "_fast_accum";
    const band = if (variant.band_pairs == 8) "" else std.fmt.comptimePrint("_band{d}", .{variant.band_pairs});
    const consumers = if (variant.consumers == 2) "" else std.fmt.comptimePrint("_m{d}", .{variant.tileM()});
    return std.fmt.comptimePrint(
        "gemm_{s}_sm90{s}{s}{s}{s}{s}",
        .{ @tagName(variant.recipe), suffix, consumers, variant.name_suffix, band, accumulation },
    );
}

const kernels = kernels: {
    var list: [variants.len]ops.Kernel = undefined;
    for (variants, &list) |variant, *kernel| kernel.* = .{
        .name = kernelName(variant),
        .launch = .{
            .threads = variant.threads(),
            .shared_bytes = variant.sharedBytes(),
            .tile_m = variant.tileM(),
            .tile_n = variant.n,
            .tile_k = k_block,
            .stages = variant.stages,
        },
    };
    const final = list;
    break :kernels &final;
};

pub const modules: []const ops.Module = &.{.{
    .name = "gemm_fp8_sm90",
    .source = "gemm_fp8_sm90",
    .export_path = "zig/kernels/exports/sm90/gemm_fp8.zig",
    .family = .gemm_wgmma,
    .arch = 90,
    .targets = &.{"sm_90a"},
    .kernels = kernels,
}};
