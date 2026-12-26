const std = @import("std");
const nvptx = std.nvptx;

const full_clamp: nvptx.ShuffleClamp = .{ .clamp = 31, .segment_mask = 0 };

pub inline fn shuffleXor(x: anytype, mask: u32) @TypeOf(x) {
    return nvptx.shflSync(.bfly, @TypeOf(x), x, mask, full_clamp, .all);
}

pub inline fn shuffleIdx(x: anytype, src_lane: u32) @TypeOf(x) {
    return nvptx.shflSync(.idx, @TypeOf(x), x, src_lane, full_clamp, .all);
}

pub inline fn sum(x: f32) f32 {
    var total = x;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| total += shuffleXor(total, mask);
    return total;
}

pub inline fn max(x: f32) f32 {
    var result = x;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| result = @max(result, shuffleXor(result, mask));
    return result;
}
