const std = @import("std");
const cfg = @import("configs");

const map_bindings = .{
    .{ "q_map", "q" },
    .{ "k_map", "k" },
    .{ "v_map", "v" },
    .{ "o_map", "o" },
    .{ "do_map", "do" },
    .{ "dq_accum_map", "dq_accum" },
    .{ "dk_map", "dk" },
    .{ "dv_map", "dv" },
};

fn mapArgName(comptime field_name: []const u8) []const u8 {
    inline for (map_bindings) |pair| {
        if (std.mem.eql(u8, pair[0], field_name)) return pair[1];
    }
    @compileError("unmapped TensorMap field in attention kernel ABI: " ++ field_name);
}

pub inline fn unpack(
    comptime Params: type,
    comptime Args: type,
    values: anytype,
) struct { params: Params, args: Args } {
    var params: Params = .{};
    var args: Args = undefined;
    inline for (@typeInfo(@TypeOf(values)).@"struct".field_names) |name| {
        const value = @field(values, name);
        const ValueType = @TypeOf(value);
        if (comptime ValueType == *const cfg.kernel_abi.TensorMap) {
            @field(args, mapArgName(name)) = value;
        } else if (@hasField(Params, name)) {
            if (comptime @typeInfo(ValueType) == .pointer and @FieldType(Params, name) == u64) {
                @field(params, name) = @intFromPtr(value);
            } else {
                @field(params, name) = value;
            }
        } else {
            if (comptime @typeInfo(ValueType) == .pointer and @FieldType(Args, name) == u64) {
                @field(args, name) = @intFromPtr(value);
            } else {
                @field(args, name) = value;
            }
        }
    }
    return .{ .params = params, .args = args };
}
