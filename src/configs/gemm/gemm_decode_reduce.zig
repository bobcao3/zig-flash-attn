const gemm = @import("../gemm.zig");
const ops = @import("../device_spec.zig");
const std = @import("std");

pub const Recipe = enum { mxfp8, fp8_block128_e8m0, fp8_block128_f32, fp8_rowwise };

pub const Epilogue = enum {
    store,
    bias,
    residual,

    pub inline fn addsBias(self: Epilogue, bias: u64) bool {
        return self == .bias or (self == .residual and bias != 0);
    }
};

pub const threads = 128;
pub const tile_columns = 128;
pub const rows_per_work_group = 4;
pub const columns_per_thread = 4;

pub fn Key(comptime recipe: Recipe, comptime epilogue: Epilogue) type {
    return struct {
        pub const symbol = kernelName(recipe, epilogue);

        pub fn Body(comptime pkg: type) type {
            return struct {
                pub const run = pkg.Reduce(recipe, epilogue).kernel;
            };
        }
    };
}
pub fn kernelName(comptime recipe: Recipe, comptime epilogue: Epilogue) []const u8 {
    return "gemm_decode_reduce_" ++ @tagName(recipe) ++ "_" ++ @tagName(epilogue);
}

pub const modules: []const ops.DeviceModule = &.{.{
    .name = "gemm_decode_reduce",

    .package = gemm.decode_reduce,
    .arch = 89,
    .kernels = kernels(),
}};

fn kernels() []const ops.KernelSpec {
    var list: []const ops.KernelSpec = &.{};
    for (@typeInfo(Recipe).@"enum".field_names) |recipe| {
        for (@typeInfo(Epilogue).@"enum".field_names) |epilogue| {
            list = list ++ .{ops.KernelSpec{
                .Key = Key(@field(Recipe, recipe), @field(Epilogue, epilogue)),
                .block = .required,
                .KernelAbi = gemm.Reduce,
                .launch = .{ .threads = threads, .tile_n = tile_columns, .tile_m = rows_per_work_group },
            }};
        }
    }
    return list;
}
