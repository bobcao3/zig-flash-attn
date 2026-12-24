//! Host library root for `libzigfa.so`.

pub const select = @import("select/root.zig");
pub const rng = @import("rng/randn.zig");
pub const tensor_layout = @import("abi/tensor_layout.zig");
pub const bind = @import("abi/bind.zig");
pub const ops_table = @import("abi/ops_table.zig");
pub const abi = @import("abi/ops.zig");

comptime {
    _ = abi;
}
