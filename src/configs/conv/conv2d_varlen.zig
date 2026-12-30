//! Compile-time configurations for variable-size packed 2D convolution (`conv2d_varlen`)
//! forward kernels across all 9 `(a_layout, out_layout)` pairs, `kernel in {1, 3}`, and
//! `{none, silu}` epilogues. Every module stays at `<= 12 <= 16` kernels for parallel `ptxas`.

const std = @import("std");
const ops = @import("../device_spec.zig");
const conv = @import("../conv.zig");

pub const ConvLayout = conv.ConvLayout;
pub const ConvActivation = conv.ConvActivation;

pub const ModuleSpec = struct {
    kernel: u32,
    out_layout: ?ConvLayout, // non-null for k=3 (split per out_layout), null for k=1 (all 3 out_layouts)
    activation: ConvActivation,
};

pub const module_specs = [_]ModuleSpec{
    .{ .kernel = 3, .out_layout = .rows, .activation = .none },
    .{ .kernel = 3, .out_layout = .rows, .activation = .silu },
    .{ .kernel = 3, .out_layout = .space_to_depth, .activation = .none },
    .{ .kernel = 3, .out_layout = .space_to_depth, .activation = .silu },
    .{ .kernel = 3, .out_layout = .depth_to_space, .activation = .none },
    .{ .kernel = 3, .out_layout = .depth_to_space, .activation = .silu },
    .{ .kernel = 1, .out_layout = null, .activation = .none },
    .{ .kernel = 1, .out_layout = null, .activation = .silu },
};

pub const staged_padding: u32 = 8;

pub const Tiling = struct {
    kernel: u32,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    a_stages: u32,
    b_stages: u32,
    warp_m: u32,
    warp_n: u32,

    pub fn threads(tiling: Tiling) u32 {
        return (tiling.tile_m / tiling.warp_m) * (tiling.tile_n / tiling.warp_n) * 32;
    }

    pub fn sharedBytes(tiling: Tiling) u32 {
        const a_bytes = tiling.a_stages * tiling.tile_m * tiling.tile_k * 2;
        const b_bytes = tiling.b_stages * tiling.tile_n * tiling.tile_k * tiling.kernel * tiling.kernel * 2;
        const pipeline = a_bytes + b_bytes;
        const staged = tiling.tile_m * (tiling.tile_n + staged_padding) * 2;
        return @max(pipeline, staged);
    }
};

/// 160 KiB SMEM (`16 KiB` A + `144 KiB` B): unlocked on `sm80`, `sm90`, `sm100` (`smem_optin >= 163 KiB`).
pub const tiling_k3_128x256x16: Tiling = .{
    .kernel = 3,
    .tile_m = 128,
    .tile_n = 256,
    .tile_k = 16,
    .a_stages = 4,
    .b_stages = 2,
    .warp_m = 64,
    .warp_n = 64,
};

/// 96 KiB SMEM (`24 KiB` 6-stage 2-tap-batched A + `72 KiB` B): fits all architectures (`<= 99 KiB` on `sm86`, `sm89`, `sm120`).
pub const tiling_k3_128x128x16: Tiling = .{
    .kernel = 3,
    .tile_m = 128,
    .tile_n = 128,
    .tile_k = 16,
    .a_stages = 6,
    .b_stages = 2,
    .warp_m = 64,
    .warp_n = 32,
};

/// 78 KiB SMEM (`24 KiB` 6-stage 2-tap-batched A + `54 KiB` B): 1 CTA/SM with full L1 on
/// `sm86`/`sm89`/`sm120`, 2 CTAs/SM (`156 KiB <= 163 KiB`) on `sm80`/`sm90`/`sm100`; covers
/// `C_out = 192` in 2 full tiles with exact `96 = 4 * 24` fine-row alignment for `r = 8, c_fine = 3`.
pub const tiling_k3_128x96x16: Tiling = .{
    .kernel = 3,
    .tile_m = 128,
    .tile_n = 96,
    .tile_k = 16,
    .a_stages = 6,
    .b_stages = 2,
    .warp_m = 64,
    .warp_n = 24,
};

/// 48 KiB SMEM (`12 KiB` A + `36 KiB` B): 2 CTAs/SM on `sm86`/`sm89`/`sm120`, 3 CTAs/SM on `sm80`.
pub const tiling_k3_128x64x16: Tiling = .{
    .kernel = 3,
    .tile_m = 128,
    .tile_n = 64,
    .tile_k = 16,
    .a_stages = 3,
    .b_stages = 2,
    .warp_m = 64,
    .warp_n = 32,
};

/// 64 KiB SMEM (`4` stages of `128x32` A + `128x32` B): covers `1x1` conv with skip/layout/pre_act.
pub const tiling_k1_128x128x32: Tiling = .{
    .kernel = 1,
    .tile_m = 128,
    .tile_n = 128,
    .tile_k = 32,
    .a_stages = 4,
    .b_stages = 4,
    .warp_m = 64,
    .warp_n = 32,
};

pub const k3_tilings: []const Tiling = &.{
    tiling_k3_128x256x16,
    tiling_k3_128x128x16,
    tiling_k3_128x96x16,
    tiling_k3_128x64x16,
};

pub const k1_tilings: []const Tiling = &.{
    tiling_k1_128x128x32,
};

pub const all_layouts = [_]ConvLayout{ .rows, .space_to_depth, .depth_to_space };

fn activationSuffix(comptime activation: ConvActivation) []const u8 {
    return if (activation == .none) "" else "_" ++ @tagName(activation);
}

pub fn kernelName(
    comptime kernel: u32,
    comptime a_layout: ConvLayout,
    comptime out_layout: ConvLayout,
    comptime activation: ConvActivation,
    comptime tiling: Tiling,
) []const u8 {
    return std.fmt.comptimePrint("conv2d_varlen_k{d}_{s}_{s}{s}_{d}x{d}x{d}", .{
        kernel,
        @tagName(a_layout),
        @tagName(out_layout),
        activationSuffix(activation),
        tiling.tile_m,
        tiling.tile_n,
        tiling.tile_k,
    });
}

pub fn Key(
    comptime kernel: u32,
    comptime a_layout: ConvLayout,
    comptime out_layout: ConvLayout,
    comptime activation: ConvActivation,
    comptime tiling: Tiling,
) type {
    return struct {
        pub const symbol = kernelName(kernel, a_layout, out_layout, activation, tiling);
        pub fn Body(comptime pkg: type) type {
            return struct {
                pub const run = switch (kernel) {
                    3 => pkg.conv2d_varlen_sm80.Conv3x3(a_layout, out_layout, activation, tiling).kernel,
                    1 => pkg.conv2d_varlen_sm80.Conv1x1(a_layout, out_layout, activation, tiling).kernel,
                    else => @compileError("unsupported conv2d kernel size"),
                };
            };
        }
    };
}

pub fn moduleName(comptime spec: ModuleSpec) []const u8 {
    if (spec.out_layout) |ol| {
        return std.fmt.comptimePrint("conv2d_varlen_k{d}_{s}{s}_sm80", .{
            spec.kernel,
            @tagName(ol),
            activationSuffix(spec.activation),
        });
    }
    return std.fmt.comptimePrint("conv2d_varlen_k{d}{s}_sm80", .{
        spec.kernel,
        activationSuffix(spec.activation),
    });
}

fn makeLaunch(comptime tiling: Tiling) ops.LaunchMeta {
    return .{
        .threads = tiling.threads(),
        .shared_bytes = tiling.sharedBytes(),
        .tile_m = tiling.tile_m,
        .tile_n = tiling.tile_n,
        .tile_k = tiling.tile_k,
        .stages = tiling.a_stages,
        .warp_m = tiling.warp_m,
        .warp_n = tiling.warp_n,
        .max_splits = 1,
    };
}

fn specKernels(comptime spec: ModuleSpec) []const ops.KernelSpec {
    if (spec.kernel == 3) {
        const out_layout = spec.out_layout.?;
        var list: [all_layouts.len * k3_tilings.len]ops.KernelSpec = undefined;
        var i: usize = 0;
        for (all_layouts) |a_layout| {
            for (k3_tilings) |tiling| {
                list[i] = .{
                    .Key = Key(3, a_layout, out_layout, spec.activation, tiling),
                    .KernelAbi = conv.Conv2dVarlen,
                    .launch = makeLaunch(tiling),
                    .block = .required,
                };
                i += 1;
            }
        }
        const final = list;
        return &final;
    } else {
        var list: [all_layouts.len * all_layouts.len]ops.KernelSpec = undefined;
        var i: usize = 0;
        for (all_layouts) |a_layout| {
            for (all_layouts) |out_layout| {
                list[i] = .{
                    .Key = Key(1, a_layout, out_layout, spec.activation, tiling_k1_128x128x32),
                    .KernelAbi = conv.Conv2dVarlen,
                    .launch = makeLaunch(tiling_k1_128x128x32),
                    .block = .required,
                };
                i += 1;
            }
        }
        const final = list;
        return &final;
    }
}

pub const modules: []const ops.DeviceModule = modules: {
    @setEvalBranchQuota(200_000);
    var list: [module_specs.len]ops.DeviceModule = undefined;
    for (module_specs, 0..) |spec, index| {
        list[index] = .{
            .name = moduleName(spec),
            .package = conv.package,
            .arch = 80,
            .kernels = specKernels(spec),
        };
    }
    const final = list;
    break :modules &final;
};
