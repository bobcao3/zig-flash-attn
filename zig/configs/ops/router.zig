const ops = @import("root.zig");

pub const ScoreMode = enum(i64) { softmax, softmax_renorm, sigmoid_renorm, sqrtsoftplus_renorm };
pub const PadAlign = enum(i64) { unaligned = 1, align128 = 128 };
pub const max_experts = 1024;
pub const select_threads = 128;
pub const tile = 256;
pub const small_limit = 512;

pub const Policy = struct {
    mode: ScoreMode,
    grouped: bool = false,

    pub fn name(comptime self: Policy) []const u8 {
        return "select_experts_" ++ @tagName(self.mode) ++ (if (self.grouped) "_group_top2_sum" else "");
    }
};
pub const policies = [_]Policy{
    .{ .mode = .softmax },
    .{ .mode = .softmax_renorm },
    .{ .mode = .sigmoid_renorm },
    .{ .mode = .sqrtsoftplus_renorm },
    .{ .mode = .sigmoid_renorm, .grouped = true },
};
pub const Stage = enum {
    small_cta,
    count_tiles,
    scan,
    scatter_stable,

    pub fn name(comptime self: Stage) []const u8 {
        return "sort_routing_" ++ @tagName(self);
    }
};
pub const stages = [_]Stage{ .small_cta, .count_tiles, .scan, .scatter_stable };

fn module(comptime op: []const u8, comptime specs: anytype, comptime kind: ops.abi.Kind, comptime threads: u32) ops.Module {
    var kernels: [specs.len]ops.Kernel = undefined;
    for (specs, 0..) |spec, i| {
        kernels[i] = .{ .name = spec.name(), .abi = kind, .launch = .{ .threads = threads } };
    }
    const final = kernels;
    return .{
        .name = op ++ "_sm80",
        .source = op,
        .arch = 80,
        .targets = null,
        .family = .moe,
        .export_path = "zig/kernels/exports/sm80/" ++ op ++ ".zig",
        .kernels = &final,
    };
}

pub const modules = [_]ops.Module{
    module("select_experts", policies, .select_experts, select_threads),
    module("sort_routing", stages, .sort_routing, tile),
};
