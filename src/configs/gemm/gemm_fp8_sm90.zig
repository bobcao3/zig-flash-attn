const gemm = @import("../gemm.zig");
const ops = @import("../device_spec.zig");
const std = @import("std");

const tile_order = @import("../tile_order.zig");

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
    const t = tile_order.serpentineTile(cluster_index, pairs_m, tiles_n, panel, by_columns);
    return .{ .m = 2 * t.m + rank, .n = t.n };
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
    /// A kernel with a split tail splits the K blocks of the cluster tiles of its last round into
    /// ranges, and the warpgroup that finishes a tile last adds the FP32 sums of all ranges.
    split_tail: bool = false,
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
        if (!variant.blockScaled()) return 0;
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
    .{ .recipe = .fp8_block128_e8m0, .epilogue = .store, .n = 192, .stages = 5 },
    .{ .recipe = .fp8_block128_e8m0, .epilogue = .bias, .n = 192, .stages = 5 },
    .{ .recipe = .fp8_block128_f32, .epilogue = .store, .n = 192, .stages = 5 },
    .{ .recipe = .fp8_block128_f32, .epilogue = .bias, .n = 192, .stages = 5 },
    .{ .recipe = .fp8_rowwise, .epilogue = .store, .n = 192, .stages = 5 },
    .{ .recipe = .fp8_rowwise, .epilogue = .bias, .n = 192, .stages = 5 },
    .{ .recipe = .fp8_rowwise, .epilogue = .store, .n = 256, .stages = 4, .promoted = false },
    .{ .recipe = .fp8_rowwise, .epilogue = .store, .n = 128, .stages = 5, .consumers = 3 },
    .{ .recipe = .fp8_block128_e8m0, .epilogue = .store, .n = 192, .stages = 5, .split_tail = true, .name_suffix = "_split" },
    .{ .recipe = .fp8_block128_f32, .epilogue = .store, .n = 192, .stages = 5, .split_tail = true, .name_suffix = "_split" },
} ++ gluVariants();

fn gluVariants() [6]Variant {
    var list: [6]Variant = undefined;
    for (std.enums.values(Recipe), 0..) |recipe, index| {
        list[2 * index] = .{ .recipe = recipe, .epilogue = .swiglu, .n = 256, .stages = 4 };
        list[2 * index + 1] = .{ .recipe = recipe, .epilogue = .geglu_tanh, .n = 256, .stages = 4 };
    }
    return list;
}

pub fn Key(comptime variant: Variant) type {
    return struct {
        pub const symbol = kernelName(variant);

        pub fn Body(comptime pkg: type) type {
            const impl = pkg.gemm_fp8_sm90;
            return struct {
                pub const run = if (variant.glu()) impl.Kernel(variant).kernelGlu else if (variant.split_tail) impl.Kernel(variant).kernelSplit else impl.Kernel(variant).kernel;
            };
        }
    };
}
pub fn kernelName(comptime variant: Variant) []const u8 {
    if (variant.glu()) {
        const gate_act = switch (variant.epilogue) {
            .swiglu => ops.GluActivation.swiglu.gateActivationName(),
            .geglu_tanh => ops.GluActivation.geglu_tanh.gateActivationName(),
            else => unreachable,
        };
        return std.fmt.comptimePrint(
            "gemm_{s}_glu_{s}_quantize_sm90",
            .{ @tagName(variant.recipe), gate_act },
        );
    }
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
    var list: [variants.len]ops.KernelSpec = undefined;
    for (variants, &list) |variant, *kernel| {
        const Scale = if (variant.recipe == .fp8_block128_e8m0) u8 else f32;
        const block_scaled = variant.blockScaled();
        kernel.* = .{
            .Key = Key(variant),
            .block = .required,
            .cluster = cluster_ctas,
            .KernelAbi = if (variant.glu()) gemm.Sm90Glu(Scale, block_scaled) else if (variant.split_tail) gemm.Sm90Split(Scale) else gemm.Sm90Store(Scale, block_scaled),
            .launch = .{
                .threads = variant.threads(),
                .shared_bytes = variant.sharedBytes(),
                .tile_m = variant.tileM(),
                .tile_n = variant.n,
                .tile_k = k_block,
                .stages = variant.stages,
            },
        };
    }
    const final = list;
    break :kernels &final;
};

pub const modules: []const ops.DeviceModule = &.{.{
    .name = "gemm_fp8_sm90",

    .package = gemm.wgmma,
    .arch = 90,
    .targets = &.{"sm_90a"},
    .kernels = kernels,
}};
