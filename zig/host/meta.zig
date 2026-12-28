//! Non-exporting host metadata, selector, RNG, layout, and launcher API
//! imported by build-time codegen tools and test/benchmark runners.

pub const select = @import("select/root.zig");
pub const rng = @import("rng/randn.zig");
pub const tensor_layout = @import("abi/tensor_layout.zig");
pub const bind = @import("abi/bind.zig");
pub const ops_table = @import("abi/ops_table.zig");
pub const cuda = struct {
    pub const driver = @import("cuda/driver.zig");
    pub const device = @import("cuda/device.zig");
    pub const registry = @import("cuda/registry.zig");
    pub const workspace = @import("cuda/workspace.zig");
};
pub const launch = struct {
    pub const elementwise = @import("launch/elementwise.zig");
    pub const norm = @import("launch/norm.zig");
    pub const quantize = @import("launch/quantize.zig");
    pub const activations = @import("launch/activations.zig");
    pub const moe = @import("launch/moe.zig");
    pub const gemm = @import("launch/gemm.zig");
    pub const attn = @import("launch/attn.zig");
};
