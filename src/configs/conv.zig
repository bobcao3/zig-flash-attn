pub const device_spec = @import("device_spec.zig");
pub const kernel_abi = @import("kernel_abi.zig");
pub const smem_layout = @import("smem_layout.zig");
pub const tile_order = @import("tile_order.zig");

const ops = device_spec;

pub const ConvLayout = enum(i64) {
    rows = 0,
    space_to_depth = 1,
    depth_to_space = 2,
};

pub const ConvActivation = enum(i64) {
    none = 0,
    silu = 1,
};

pub fn PixelShuffleVarlen(comptime Elem: type) type {
    return struct {
        a: [*]const Elem,
        out: [*]Elem,
        image_sizes: [*]const u32,
        num_images: u32,
        r: u32,
        c_fine: u32,
        uniform_width: u32,
        total_elems: u64,
    };
}
pub const PixelShuffleVarlenHost = kernel_abi.HostArgs(PixelShuffleVarlen(u16));

pub const Conv2dVarlen = struct {
    a: [*]const u16,
    weight: [*]const u16,
    skip: [*]allowzero const u16,
    out: [*]u16,
    pre_act: [*]allowzero u16,
    image_sizes: [*]const u32,
    num_images: u32,
    total_tiles: u32,
    c_a_seen: u32,
    c_b: u32,
    c_out: u32,
    a_r: u32,
    out_r: u32,
    uniform_h: u32,
    uniform_w: u32,
    panel: u32,
    by_columns: u32,
};

pub const Conv2dVarlenWeightPackBwd = struct {
    weight: [*]align(4) const u16,
    packed_out: [*]align(4) u16,
    c_out: u32,
    c_in: u32,
};

pub const Conv2dVarlenGradWeight = struct {
    grad_out: [*]align(16) const u16,
    a: [*]align(16) const u16,
    skip: [*]allowzero align(16) const u16,
    partials_or_out: [*]align(16) u8,
    image_sizes: [*]const u32,
    num_images: u32,
    total_tiles: u32,
    c_a_seen: u32,
    c_b: u32,
    c_out: u32,
    a_r: u32,
    out_r: u32,
    uniform_h: u32,
    uniform_w: u32,
    splits: u32,
};

pub const Conv2dVarlenGradWeightReduce = struct {
    partials: [*]align(16) const f32,
    grad_weight: [*]align(8) u16,
    splits: u32,
    numel: u32,
};

pub const pixel_shuffle_pkg = ops.DeviceImport{
    .name = "pixel_shuffle",
    .path = "src/kernels/conv/pixel_shuffle.zig",
    .imports = &.{ops.hw},
};
pub const conv2d_varlen_pkg = ops.DeviceImport{
    .name = "conv2d_varlen_sm80",
    .path = "src/kernels/conv/conv2d_varlen_sm80.zig",
    .imports = &.{ ops.hw, ops.pointwise },
};
pub const weight_pack_bwd_pkg = ops.DeviceImport{
    .name = "weight_pack_bwd",
    .path = "src/kernels/conv/weight_pack_bwd.zig",
    .imports = &.{ops.hw},
};
pub const grad_weight_pkg = ops.DeviceImport{
    .name = "conv2d_varlen_grad_weight_sm80",
    .path = "src/kernels/conv/conv2d_varlen_grad_weight_sm80.zig",
    .imports = &.{ops.hw},
};

pub const pixel_shuffle_varlen = @import("conv/pixel_shuffle_varlen.zig");
pub const conv2d_varlen = @import("conv/conv2d_varlen.zig");
pub const conv2d_varlen_bwd = @import("conv/conv2d_varlen_bwd.zig");

pub const modules: []const ops.DeviceModule = pixel_shuffle_varlen.modules ++ conv2d_varlen.modules ++ conv2d_varlen_bwd.modules;
