const configs = @import("configs");
const hw_async = @import("hw_async");
const rms_norm = @import("rms_norm.zig");

pub const Options = configs.ops.rms_norm.Options;
pub const Size = configs.ops.rms_norm.Size;

pub fn Kernel(comptime options: Options, comptime size: Size) type {
    return rms_norm.RmsNorm(options, size).Bulk(hw_async.bulk);
}
