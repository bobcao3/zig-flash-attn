const gemm = @import("../gemm.zig");
const ops = @import("../device_spec.zig");
const std = @import("std");

pub const Recipe = enum { mxfp8, fp8_block128_e8m0, fp8_block128_f32, fp8_rowwise };

pub const Epilogue = enum { store, low_rank, swiglu, geglu_tanh, qk_rms_norm_rope, split };
pub const qkv_head_dim = 128;

pub const Tile = struct {
    m: u32,
    n: u32,
    k: u32 = 128,
    stages: u32,
    warps_m: u32 = 2,
    warps_n: u32 = 4,
    producer_warp: bool = true,

    pub fn threads(tile: Tile) u32 {
        return (consumer_warps + @as(u32, @intFromBool(tile.producer_warp))) * 32;
    }

    pub fn stageBytes(tile: Tile) u32 {
        return (tile.m + tile.n) * tile.k;
    }

    pub fn sharedBytes(tile: Tile) u32 {
        return tile.stages * tile.stageBytes() + swizzle_alignment;
    }

    pub fn ringBytes(tile: Tile) u32 {
        return tile.stages * 2 * @sizeOf(std.nvptx.Mbarrier);
    }

    pub fn launch(tile: Tile) ops.LaunchMeta {
        return .{
            .threads = tile.threads(),
            .shared_bytes = tile.sharedBytes(),
            .tile_m = tile.m,
            .tile_n = tile.n,
            .tile_k = tile.k,
            .stages = tile.stages,
            .warp_m = tile.m / tile.warps_m,
            .warp_n = tile.n / tile.warps_n,
        };
    }
};

pub const square: Tile = .{ .m = 128, .n = 128, .stages = 3 };
pub const wide: Tile = .{ .m = 128, .n = 256, .stages = 2, .producer_warp = false };

pub const consumer_warps = 8;
pub const glu_box_rows = 32;
pub const swizzle_alignment = 1024;
pub const wait_limit_ns = 1_000_000_000;

pub const tiles: []const Tile = &.{ square, wide };

pub fn Key(comptime recipe: Recipe, comptime tile: Tile) type {
    return struct {
        pub const symbol = kernelName(recipe, tile);

        pub fn Body(comptime pkg: type) type {
            const impl = pkg.gemm_fp8_sm120;
            return struct {
                pub const run = impl.Gemm(tile, .store).Kernel(recipe).kernel;
            };
        }
    };
}
pub fn kernelName(comptime recipe: Recipe, comptime tile: Tile) []const u8 {
    return std.fmt.comptimePrint("gemm_{s}_sm120_{d}x{d}x{d}", .{
        @tagName(recipe),
        tile.m,
        tile.n,
        tile.k,
    });
}

pub fn splitKernelKey(comptime recipe: Recipe, comptime tile: Tile) type {
    return struct {
        pub const symbol = splitKernelName(recipe, tile);

        pub fn Body(comptime pkg: type) type {
            const impl = pkg.gemm_fp8_sm120;
            return struct {
                pub const run = impl.Gemm(tile, .split).Kernel(recipe).kernelSplit;
            };
        }
    };
}
pub fn splitKernelName(comptime recipe: Recipe, comptime tile: Tile) []const u8 {
    return std.fmt.comptimePrint("gemm_{s}_split_sm120_{d}x{d}x{d}", .{
        @tagName(recipe),
        tile.m,
        tile.n,
        tile.k,
    });
}

pub fn hasSplit(comptime tile: Tile) bool {
    return std.meta.eql(tile, wide);
}

pub fn lowRankKernelKey(comptime tile: Tile) type {
    return struct {
        pub const symbol = lowRankKernelName(tile);

        pub fn Body(comptime pkg: type) type {
            const impl = pkg.gemm_fp8_sm120;
            return struct {
                pub const run = impl.Gemm(tile, .low_rank).Kernel(.mxfp8).kernelLowRank;
            };
        }
    };
}
pub fn lowRankKernelName(comptime tile: Tile) []const u8 {
    return std.fmt.comptimePrint("gemm_mxfp8_low_rank_sm120_{d}x{d}x{d}", .{
        tile.m,
        tile.n,
        tile.k,
    });
}

/// The fused GLU epilogue needs warps that hold 32 columns of `lo` and 32 of `hi`.
pub fn hasGlu(comptime tile: Tile) bool {
    return tile.n / tile.warps_n == 64;
}

pub fn qkRmsNormRopeKernelKey(comptime tile: Tile) type {
    return struct {
        pub const symbol = qkRmsNormRopeKernelName(tile);

        pub fn Body(comptime pkg: type) type {
            const impl = pkg.gemm_fp8_sm120;
            return struct {
                pub const run = impl.Gemm(tile, .qk_rms_norm_rope).Kernel(.mxfp8).kernelQkv;
            };
        }
    };
}
pub fn qkRmsNormRopeKernelName(comptime tile: Tile) []const u8 {
    return std.fmt.comptimePrint("gemm_mxfp8_qk_rms_norm_rope_d{d}_sm120_{d}x{d}x{d}", .{
        qkv_head_dim,
        tile.m,
        tile.n,
        tile.k,
    });
}

pub fn gluKernelKey(
    comptime recipe: Recipe,
    comptime activation: Epilogue,
    comptime tile: Tile,
) type {
    return struct {
        pub const symbol = gluKernelName(recipe, activation, tile);

        pub fn Body(comptime pkg: type) type {
            const impl = pkg.gemm_fp8_sm120;
            return struct {
                pub const run = impl.Gemm(tile, activation).Kernel(recipe).kernelGlu;
            };
        }
    };
}
pub fn gluKernelName(
    comptime recipe: Recipe,
    comptime activation: Epilogue,
    comptime tile: Tile,
) []const u8 {
    const gate_act = switch (activation) {
        .swiglu => ops.GluActivation.swiglu.gateActivationName(),
        .geglu_tanh => ops.GluActivation.geglu_tanh.gateActivationName(),
        else => unreachable,
    };
    return std.fmt.comptimePrint("gemm_{s}_glu_{s}_quantize_sm120_{d}x{d}x{d}", .{
        @tagName(recipe),
        gate_act,
        tile.m,
        tile.n,
        tile.k,
    });
}

pub const module_recipes = std.enums.values(Recipe);

fn recipeKernels(comptime recipe: Recipe) []const ops.KernelSpec {
    var list: []const ops.KernelSpec = &.{};
    for (tiles) |tile| {
        list = list ++ .{ops.KernelSpec{
            .Key = Key(recipe, tile),
            .block = .required,
            .KernelAbi = gemm.Sm120Store(recipe),
            .launch = tile.launch(),
        }};
        if (hasSplit(tile)) {
            list = list ++ .{ops.KernelSpec{
                .Key = splitKernelKey(recipe, tile),
                .block = .required,
                .KernelAbi = gemm.Sm120Split(recipe),
                .launch = tile.launch(),
            }};
        }
        if (recipe == .mxfp8) {
            list = list ++ .{ops.KernelSpec{
                .Key = lowRankKernelKey(tile),
                .block = .required,
                .KernelAbi = gemm.Sm120LowRank,
                .launch = tile.launch(),
            }};
        }
        if (recipe == .mxfp8 and hasGlu(tile)) {
            list = list ++ .{ops.KernelSpec{
                .Key = qkRmsNormRopeKernelKey(tile),
                .block = .required,
                .KernelAbi = gemm.Sm120Qkv,
                .launch = tile.launch(),
            }};
        }
        if (hasGlu(tile)) {
            for ([_]Epilogue{ .swiglu, .geglu_tanh }) |activation| {
                list = list ++ .{ops.KernelSpec{
                    .Key = gluKernelKey(recipe, activation, tile),
                    .block = .required,
                    .KernelAbi = gemm.Sm120Glu(recipe),
                    .launch = tile.launch(),
                }};
            }
        }
    }
    return list;
}

pub const modules: []const ops.DeviceModule = modules: {
    var list: [module_recipes.len]ops.DeviceModule = undefined;
    for (module_recipes, 0..) |recipe, index| {
        list[index] = .{
            .name = std.fmt.comptimePrint("gemm_{s}_sm120", .{@tagName(recipe)}),

            .package = gemm.sm120,

            .arch = 120,
            .targets = &.{"sm_120f"},
            .kernels = recipeKernels(recipe),
        };
    }
    const final = list;
    break :modules &final;
};
