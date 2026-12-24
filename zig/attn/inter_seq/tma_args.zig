const std = @import("std");
const hw_async = @import("hw_async");
const common = @import("common.zig");

const tma = hw_async.tma;

pub const Args = struct {
    q: *const tma.TensorMap,
    k: *const tma.TensorMap,
    v: *const tma.TensorMap,
};

pub const names = names: {
    const maps = [_][:0]const u8{ "q_map", "k_map", "v_map" };
    var result: [maps.len + common.names.len - maps.len][:0]const u8 = undefined;
    result[0..maps.len].* = maps;
    var count = maps.len;
    for (common.names) |name| {
        if (std.mem.eql(u8, name, "q") or std.mem.eql(u8, name, "k") or
            std.mem.eql(u8, name, "v")) continue;
        result[count] = name;
        count += 1;
    }
    const final = result;
    break :names &final;
};

pub const Published = struct {
    work: common.Work,
    valid: bool,
};
