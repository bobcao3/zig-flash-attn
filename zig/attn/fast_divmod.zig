const std = @import("std");

pub const FastDivmodDivisor = struct {
    divisor: u32,
    multiplier: u32,
    shift: u32,

    pub fn init(divisor: u32) FastDivmodDivisor {
        if (divisor <= 1) return .{ .divisor = 1, .multiplier = 0, .shift = 0 };
        const p: u6 = @intCast(31 + 32 - @clz(divisor - 1));
        const multiplier = ((@as(u64, 1) << p) + divisor - 1) / divisor;
        return .{ .divisor = divisor, .multiplier = @intCast(multiplier), .shift = p - 32 };
    }

    pub fn divide(fast: FastDivmodDivisor, dividend: u32) u32 {
        const high: u32 = @intCast(std.math.mulWide(u32, dividend, fast.multiplier) >> 32);
        return if (fast.multiplier == 0) dividend else high >> @intCast(fast.shift);
    }
};
