const std = @import("std");
const ops = @import("../device_spec.zig");
const conv = @import("../conv.zig");

pub const ConvLayout = conv.ConvLayout;

pub const prep_threads: u32 = 256;
pub const max_splits: u32 = 16;

pub const Tiling = struct {
    tile_n: u32,
    tile_c: u32,
    tile_m: u32,
    stages: u32,
    warp_n: u32,
    warp_c: u32,

    pub fn threads(self: Tiling) u32 {
        return (self.tile_n / self.warp_n) * (self.tile_c / self.warp_c) * 32;
    }

    pub fn sharedBytes(self: Tiling) u32 {
        const pipeline = self.stages * (self.tile_n + self.tile_c) * self.tile_m * 2;
        const staged_bf16 = self.tile_n * (self.tile_c + staged_padding) * 2;
        const staged_f32 = self.tile_n * self.tile_c * 4;
        return @max(pipeline, @max(staged_bf16, staged_f32));
    }
};

pub const staged_padding: u32 = 8;

/// 64 KiB SMEM (2 CTAs/SM on sm80, 1 CTA/SM on sm86/sm89/sm120) for wide 3x3 backward.
pub const tiling_128x128x32: Tiling = .{
    .tile_n = 128,
    .tile_c = 128,
    .tile_m = 32,
    .stages = 4,
    .warp_n = 64,
    .warp_c = 32,
};

/// 48 KiB SMEM (3 CTAs/SM on sm80, 2 CTAs/SM on sm86/sm89/sm120) for narrow C or 1x1 backward.
pub const tiling_64x64x32: Tiling = .{
    .tile_n = 64,
    .tile_c = 64,
    .tile_m = 32,
    .stages = 6,
    .warp_n = 32,
    .warp_c = 32,
};

pub const tilings: []const Tiling = &.{
    tiling_128x128x32,
    tiling_64x64x32,
};

pub const kernel_sizes: []const u32 = &.{ 1, 3 };
pub const layouts: []const ConvLayout = &.{ .rows, .space_to_depth, .depth_to_space };

pub fn layoutTag(comptime layout: ConvLayout) []const u8 {
    return switch (layout) {
        .rows => "rows",
        .space_to_depth => "s2d",
        .depth_to_space => "d2s",
    };
}

pub fn weightPackKernelName(comptime k: u32) []const u8 {
    return switch (k) {
        1 => "conv2d_varlen_weight_prep_1x1_bwd",
        3 => "conv2d_varlen_weight_prep_3x3_bwd",
        else => @compileError("unsupported conv2d kernel size"),
    };
}

pub fn gradWeightReduceKernelName() []const u8 {
    return "conv2d_varlen_grad_weight_reduce";
}

pub fn gradWeightKernelName(
    comptime k: u32,
    comptime a_layout: ConvLayout,
    comptime out_layout: ConvLayout,
    comptime tiling: Tiling,
) []const u8 {
    return std.fmt.comptimePrint("conv2d_varlen_grad_weight_k{d}_{s}_{s}_{d}x{d}x{d}", .{
        k,
        layoutTag(a_layout),
        layoutTag(out_layout),
        tiling.tile_n,
        tiling.tile_c,
        tiling.tile_m,
    });
}

pub fn WeightPackKey(comptime k: u32) type {
    return struct {
        pub const symbol = weightPackKernelName(k);
        pub fn Body(comptime pkg: type) type {
            return struct {
                pub const run = switch (k) {
                    3 => pkg.weight_pack_bwd.weightPack3x3,
                    1 => pkg.weight_pack_bwd.weightPack1x1,
                    else => @compileError("unsupported conv2d kernel size"),
                };
            };
        }
    };
}

pub const GradWeightReduceKey = struct {
    pub const symbol = gradWeightReduceKernelName();
    pub fn Body(comptime pkg: type) type {
        return struct {
            pub const run = pkg.weight_pack_bwd.gradWeightReduce;
        };
    }
};

pub fn GradWeightKey(
    comptime k: u32,
    comptime a_layout: ConvLayout,
    comptime out_layout: ConvLayout,
    comptime tiling: Tiling,
) type {
    return struct {
        pub const symbol = gradWeightKernelName(k, a_layout, out_layout, tiling);
        pub fn Body(comptime pkg: type) type {
            return struct {
                pub const run = pkg.conv2d_varlen_grad_weight_sm80.GradWeight(k, a_layout, out_layout, tiling).run;
            };
        }
    };
}

pub fn gradWeightModuleName(comptime out_layout: ConvLayout) []const u8 {
    return std.fmt.comptimePrint("conv2d_varlen_grad_weight_{s}_sm80", .{layoutTag(out_layout)});
}

pub const prep_module_name = "conv2d_varlen_bwd_prep_sm80";

const prep_kernels: []const ops.KernelSpec = &.{
    .{
        .Key = WeightPackKey(3),
        .KernelAbi = conv.Conv2dVarlenWeightPackBwd,
        .launch = .{ .threads = prep_threads },
        .block = .required,
    },
    .{
        .Key = WeightPackKey(1),
        .KernelAbi = conv.Conv2dVarlenWeightPackBwd,
        .launch = .{ .threads = prep_threads },
        .block = .required,
    },
    .{
        .Key = GradWeightReduceKey,
        .KernelAbi = conv.Conv2dVarlenGradWeightReduce,
        .launch = .{ .threads = prep_threads },
        .block = .required,
    },
};

fn gradWeightKernels(comptime out_layout: ConvLayout) []const ops.KernelSpec {
    var list: [layouts.len * kernel_sizes.len * tilings.len]ops.KernelSpec = undefined;
    var i: usize = 0;
    for (layouts) |a_layout| {
        for (kernel_sizes) |k| {
            for (tilings) |tiling| {
                list[i] = .{
                    .Key = GradWeightKey(k, a_layout, out_layout, tiling),
                    .KernelAbi = conv.Conv2dVarlenGradWeight,
                    .launch = .{
                        .threads = tiling.threads(),
                        .shared_bytes = tiling.sharedBytes(),
                        .tile_m = tiling.tile_m,
                        .tile_n = tiling.tile_n,
                        .tile_k = tiling.tile_c,
                        .stages = tiling.stages,
                        .warp_m = tiling.warp_n,
                        .warp_n = tiling.warp_c,
                        .max_splits = max_splits,
                    },
                    .block = .required,
                };
                i += 1;
            }
        }
    }
    const final = list;
    return &final;
}

/// Module 0 is `conv2d_varlen_bwd_prep_sm80`; modules 1..3 are the three `out_layout` grad_weight modules.
pub const modules: []const ops.DeviceModule = blk: {
    @setEvalBranchQuota(200_000);
    var list: [1 + layouts.len]ops.DeviceModule = undefined;
    list[0] = .{
        .name = prep_module_name,
        .package = conv.package,
        .arch = 80,
        .kernels = prep_kernels,
    };
    for (layouts, 0..) |out_layout, idx| {
        list[1 + idx] = .{
            .name = gradWeightModuleName(out_layout),
            .package = conv.package,
            .arch = 80,
            .kernels = gradWeightKernels(out_layout),
        };
    }
    const final = list;
    break :blk &final;
};
