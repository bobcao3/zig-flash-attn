const gemm = @import("../gemm.zig");
const ops = @import("../device_spec.zig");
const std = @import("std");

pub const weight_rows = 128;
pub const k_block = 128;
pub const threads = 384;
pub const wait_limit_ns = 1_000_000_000;
pub const max_stages = 12;
pub const scale_atom_rows = 128;
/// The dynamic shared memory of a CTA on SM90 is at most 227 KiB.
pub const shared_limit = 227 * 1024;

pub const Recipe = enum { fp8_block128_e8m0, fp8_block128_f32, fp8_rowwise };
pub const Epilogue = enum { store, bias };

pub const Variant = struct {
    recipe: Recipe,
    epilogue: Epilogue,
    tokens: u32,

    pub fn blockScaled(variant: Variant) bool {
        return variant.recipe != .fp8_rowwise;
    }

    pub fn stageBytes(variant: Variant) u32 {
        return (weight_rows + variant.tokens) * k_block;
    }

    pub fn scaleBytes(variant: Variant) u32 {
        if (!variant.blockScaled()) return 0;
        const element: u32 = if (variant.recipe == .fp8_block128_e8m0) 1 else 4;
        return @min(scale_atom_rows * 4, 16 * variant.tokens) * element;
    }

    pub fn stages(variant: Variant) u32 {
        const bytes = variant.stageBytes() + variant.scaleBytes();
        return @min(max_stages, (shared_limit - 2048) / bytes);
    }

    /// The kernel aligns its stages to 1024 bytes, the repeat of the 128-byte swizzle pattern.
    pub fn sharedBytes(variant: Variant) u32 {
        return variant.stages() * (variant.stageBytes() + variant.scaleBytes()) + 1024;
    }
};

pub const token_tiles = [_]u32{ 8, 16, 32, 64, 128 };

pub const ModuleSpec = struct {
    recipe: Recipe,
    epilogue: Epilogue,
};

pub const module_specs = [_]ModuleSpec{
    .{ .recipe = .fp8_block128_e8m0, .epilogue = .store },
    .{ .recipe = .fp8_block128_f32, .epilogue = .store },
    .{ .recipe = .fp8_rowwise, .epilogue = .store },
    .{ .recipe = .fp8_rowwise, .epilogue = .bias },
};

pub const variants = variants: {
    var list: [module_specs.len * token_tiles.len]Variant = undefined;
    for (module_specs, 0..) |spec, index| {
        for (token_tiles, 0..) |tokens, within| list[index * token_tiles.len + within] = .{
            .recipe = spec.recipe,
            .epilogue = spec.epilogue,
            .tokens = tokens,
        };
    }
    break :variants list;
};

pub fn Key(comptime variant: Variant) type {
    return struct {
        pub const symbol = kernelName(variant);

        pub fn Body(comptime pkg: type) type {
            const impl = pkg.gemm_decode_sm90;
            return struct {
                pub const run = impl.Kernel(variant).kernel;
            };
        }
    };
}
pub fn kernelName(comptime variant: Variant) []const u8 {
    const suffix = if (variant.epilogue == .bias) "_bias" else "";
    return std.fmt.comptimePrint(
        "gemm_decode_{s}_sm90_t{d}{s}",
        .{ @tagName(variant.recipe), variant.tokens, suffix },
    );
}

pub fn moduleName(comptime spec: ModuleSpec) []const u8 {
    const suffix = if (spec.epilogue == .bias) "_bias" else "";
    return std.fmt.comptimePrint("gemm_decode_{s}{s}_sm90", .{ @tagName(spec.recipe), suffix });
}

fn specKernels(comptime spec: ModuleSpec) []const ops.KernelSpec {
    var list: [token_tiles.len]ops.KernelSpec = undefined;
    for (token_tiles, &list) |tokens, *kernel| {
        const variant: Variant = .{
            .recipe = spec.recipe,
            .epilogue = spec.epilogue,
            .tokens = tokens,
        };
        const Scale = if (variant.recipe == .fp8_block128_e8m0) u8 else f32;
        kernel.* = .{
            .Key = Key(variant),
            .block = .required,
            .KernelAbi = gemm.Sm90Decode(Scale, variant.blockScaled()),
            .launch = .{
                .threads = threads,
                .shared_bytes = variant.sharedBytes(),
                .tile_m = weight_rows,
                .tile_n = variant.tokens,
                .tile_k = k_block,
                .stages = variant.stages(),
            },
        };
    }
    const final = list;
    return &final;
}

pub const modules: []const ops.DeviceModule = modules: {
    var list: [module_specs.len]ops.DeviceModule = undefined;
    for (module_specs, 0..) |spec, index| {
        list[index] = .{
            .name = moduleName(spec),

            .package = gemm.wgmma,

            .arch = 90,
            .targets = &.{"sm_90a"},
            .kernels = specKernels(spec),
        };
    }
    const final = list;
    break :modules &final;
};
