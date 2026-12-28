const ops = @import("root.zig");

pub const Element = enum { bf16, f32 };

pub const threads = 64;
pub const chunks_per_thread = 4;

pub fn kernelName(comptime element: Element) []const u8 {
    return "axpby_" ++ @tagName(element);
}

pub const modules: []const ops.Module = &.{.{
    .name = "axpby_sm80",
    .source = "axpby",
    .export_path = "zig/kernels/exports/sm80/axpby.zig",
    .family = .elementwise,
    .arch = 80,
    .kernels = &.{
        .{ .name = kernelName(.bf16), .abi = .axpby, .launch = launch },
        .{ .name = kernelName(.f32), .abi = .axpby, .launch = launch },
    },
}};

const launch: ops.Launch = .{ .threads = threads, .chunks_per_thread = chunks_per_thread };
