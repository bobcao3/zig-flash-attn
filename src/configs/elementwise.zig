pub const device_spec = @import("device_spec.zig");
pub const kernel_abi = @import("kernel_abi.zig");

const ops = device_spec;
const philox_import: ops.DeviceImport = .{ .name = "philox", .path = "src/kernels/elementwise/philox.zig" };

pub const Axpby = struct {
    x: [*]const @Vector(4, u32),
    y: [*]const @Vector(4, u32),
    out: [*]@Vector(4, u32),
    count: u64,
    alpha: f32,
    beta: f32,
};

pub fn Randn(comptime Elem: type) type {
    return struct {
        out: [*]Elem,
        count: u64,
        k0: u32,
        k1: u32,
        n0: u32,
        n1: u32,
        mean: f32,
        std_dev: f32,
    };
}

pub const RandnHost = kernel_abi.HostArgs(Randn(u8));

pub const axpby = struct {
    pub const Element = enum { bf16, f32 };

    pub const threads = 64;
    pub const chunks_per_thread = 4;

    pub fn Key(comptime element: Element) type {
        return struct {
            pub const symbol = kernelName(element);

            pub fn Body(comptime pkg: type) type {
                return struct {
                    pub const run = pkg.axpby.Axpby(element).kernel;
                };
            }
        };
    }

    pub fn kernelName(comptime element: Element) []const u8 {
        return "axpby_" ++ @tagName(element);
    }

    pub const modules: []const ops.DeviceModule = &.{.{
        .name = "axpby_sm80",
        .package = .{ .name = "elementwise", .path = "src/kernels/elementwise/root.zig", .imports = &.{ops.hw} },
        .arch = 80,
        .kernels = &.{
            .{ .Key = Key(.bf16), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Axpby, .launch = launch },
            .{ .Key = Key(.f32), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Axpby, .launch = launch },
        },
    }};

    const launch: ops.LaunchMeta = .{ .threads = threads, .chunks_per_thread = chunks_per_thread };
};

pub const randn = struct {
    pub const Dtype = enum(u8) {
        f32 = 0,
        bf16 = 1,
        f16 = 2,
        fp8_e4m3 = 3,
        fp8_e5m2 = 4,
    };

    pub const threads: u32 = 256;
    pub const quads_per_thread: u32 = 1;

    pub fn quadsPerThread(dtype: Dtype) u32 {
        return switch (dtype) {
            .f32 => 1,
            .bf16, .f16 => 2,
            .fp8_e4m3, .fp8_e5m2 => 4,
        };
    }

    pub fn Key(comptime dtype: Dtype) type {
        return struct {
            pub const symbol = kernelName(dtype);
            pub fn Body(comptime pkg: type) type {
                return struct {
                    pub const run = pkg.randn.Randn(dtype).kernel;
                };
            }
        };
    }

    pub fn kernelName(comptime dtype: Dtype) []const u8 {
        return "randn_" ++ @tagName(dtype);
    }

    pub const modules: []const ops.DeviceModule = &.{.{
        .name = "randn_sm80",
        .package = .{ .name = "elementwise", .path = "src/kernels/elementwise/root.zig", .imports = &.{ ops.hw, philox_import } },
        .arch = 80,
        .kernels = &.{
            .{ .Key = Key(.f32), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Randn(f32), .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.f32) } },
            .{ .Key = Key(.bf16), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Randn(u16), .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.bf16) } },
            .{ .Key = Key(.f16), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Randn(u16), .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.f16) } },
            .{ .Key = Key(.fp8_e4m3), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Randn(u8), .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.fp8_e4m3) } },
            .{ .Key = Key(.fp8_e5m2), .block = .required, .max_registers = if (ops.packed_float) 32 else null, .KernelAbi = Randn(u8), .launch = .{ .threads = threads, .chunks_per_thread = quadsPerThread(.fp8_e5m2) } },
        },
    }};
};

pub const modules: []const ops.DeviceModule = axpby.modules ++ randn.modules;

comptime {
    const assert = @import("std").debug.assert;
    assert(kernel_abi.HostArgs(Randn(f32)) == kernel_abi.HostArgs(Randn(u16)));
    assert(kernel_abi.HostArgs(Randn(u8)) == RandnHost);
    assert(kernel_abi.HostArgs(Randn(f32)) != kernel_abi.HostArgs(Axpby));
}
