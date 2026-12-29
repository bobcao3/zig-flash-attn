const std = @import("std");
pub const ops = @import("ops_index");
const catalog = @import("configs").catalog;
pub const runtime = @import("runtime");
pub const bind = runtime.bind;
pub const tensor_layout = runtime.layout;
pub const Entry = struct { name: [:0]const u8, Op: type };
pub const bindings = blk: {
    var result: [catalog.operators.len]Entry = undefined;
    for (catalog.operators, &result) |op, *entry| {
        const family = @field(ops, op.family);
        entry.* = .{ .name = op.name, .Op = catalog.operator(family, op.name) };
    }
    break :blk result;
};
pub const all_ops = bindings[0..catalog.registered_ops.len].*;
pub fn findIndex(comptime name: []const u8) u32 {
    @setEvalBranchQuota(100000);
    inline for (all_ops, 0..) |entry, idx| {
        if (comptime std.mem.eql(u8, entry.name, name)) return @intCast(idx);
    }
    @compileError("Op not found in catalog.registered_ops: " ++ name);
}
