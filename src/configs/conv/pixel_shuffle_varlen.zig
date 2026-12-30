const ops = @import("../device_spec.zig");
const conv = @import("../conv.zig");

pub const Direction = enum { to_fine, to_coarse };
pub const GridMode = enum { uniform, varlen };
pub const VectorMode = enum { vec8, scalar };

pub const max_images: u32 = 16384;
pub const scan_chunk_images: u32 = 256;

pub const threads_uniform: u32 = 64;
pub const threads_varlen: u32 = 256;
pub const items_per_thread_uniform: u32 = 1;
pub const items_per_thread_varlen: u32 = 1;

pub fn threadsFor(comptime grid_mode: GridMode) u32 {
    return switch (grid_mode) {
        .uniform => threads_uniform,
        .varlen => threads_varlen,
    };
}

pub fn itemsPerThreadFor(comptime grid_mode: GridMode) u32 {
    return switch (grid_mode) {
        .uniform => items_per_thread_uniform,
        .varlen => items_per_thread_varlen,
    };
}

pub fn kernelName(comptime dir: Direction, comptime grid_mode: GridMode, comptime vec_mode: VectorMode) []const u8 {
    const verb = switch (dir) {
        .to_fine => "pixel_shuffle_varlen",
        .to_coarse => "pixel_unshuffle_varlen",
    };
    return verb ++ "_" ++ @tagName(grid_mode) ++ "_" ++ @tagName(vec_mode);
}

pub fn Key(comptime dir: Direction, comptime grid_mode: GridMode, comptime vec_mode: VectorMode) type {
    return struct {
        pub const symbol = kernelName(dir, grid_mode, vec_mode);
        pub fn Body(comptime pkg: type) type {
            return struct {
                pub const run = pkg.pixel_shuffle.PixelShuffle(dir, grid_mode, vec_mode).kernel;
            };
        }
    };
}

fn launchFor(comptime grid_mode: GridMode) ops.LaunchMeta {
    return .{
        .threads = threadsFor(grid_mode),
        .chunks_per_thread = itemsPerThreadFor(grid_mode),
    };
}

fn abiFor(comptime vec_mode: VectorMode) type {
    return switch (vec_mode) {
        .vec8 => conv.PixelShuffleVarlen(@Vector(4, u32)),
        .scalar => conv.PixelShuffleVarlen(u16),
    };
}

fn spec(comptime dir: Direction, comptime grid_mode: GridMode, comptime vec_mode: VectorMode) ops.KernelSpec {
    return .{
        .Key = Key(dir, grid_mode, vec_mode),
        .KernelAbi = abiFor(vec_mode),
        .launch = launchFor(grid_mode),
        .block = .required,
    };
}

pub const modules: []const ops.DeviceModule = &.{.{
    .name = "pixel_shuffle_varlen_sm80",
    .package = conv.package,
    .arch = 80,
    .kernels = &.{
        spec(.to_fine, .uniform, .vec8),
        spec(.to_fine, .uniform, .scalar),
        spec(.to_fine, .varlen, .vec8),
        spec(.to_fine, .varlen, .scalar),
        spec(.to_coarse, .uniform, .vec8),
        spec(.to_coarse, .uniform, .scalar),
        spec(.to_coarse, .varlen, .vec8),
        spec(.to_coarse, .varlen, .scalar),
    },
}};
