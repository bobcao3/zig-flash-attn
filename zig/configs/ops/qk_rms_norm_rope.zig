const std = @import("std");
const ops = @import("root.zig");

pub const threads = 256;
pub const head_dims = [_]u32{ 64, 128, 256 };

pub fn kernelName(comptime head_dim: u32) []const u8 {
    return std.fmt.comptimePrint("qk_rms_norm_rope_d{d}", .{head_dim});
}

pub const modules: []const ops.Module = &.{.{
    .name = "qk_rms_norm_rope_sm89",
    .source = "qk_rms_norm_rope",
    .export_path = "zig/kernels/exports/sm89/qk_rms_norm_rope.zig",
    .family = .norm,
    .arch = 89,
    .kernels = kernels(),
}};

fn kernels() []const ops.Kernel {
    var list: []const ops.Kernel = &.{};
    for (head_dims) |head_dim| {
        list = list ++ .{ops.Kernel{
            .name = kernelName(head_dim),
            .abi = .qk_rope,
            .launch = .{ .threads = threads },
        }};
    }
    return list;
}
