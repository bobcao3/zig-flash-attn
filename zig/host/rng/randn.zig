//! Pure CPU implementation of deterministic keyed Gaussian tensor generation.
//! Shares `deriveSeed`, `philox4x32`, `Gaussian`, and pure-integer RNE converters with device
//! kernels through `configs.ops.randn`.

const std = @import("std");
const configs = @import("configs");
const randn = configs.ops.randn;

pub const Dtype = randn.Dtype;

const CpuMath = struct {
    pub inline fn add(a: f32, b: f32) f32 {
        return a + b;
    }
    pub inline fn sub(a: f32, b: f32) f32 {
        return a - b;
    }
    pub inline fn mul(a: f32, b: f32) f32 {
        return a * b;
    }
    pub inline fn fma(a: f32, b: f32, c: f32) f32 {
        return @mulAdd(f32, a, b, c);
    }
    pub inline fn div(a: f32, b: f32) f32 {
        return a / b;
    }
    pub inline fn sqrt(a: f32) f32 {
        return @sqrt(a);
    }
};

const Gen = randn.Gaussian(CpuMath);

inline fn storeElem(comptime dtype: Dtype, ptr: [*]u8, idx: usize, v: f32) void {
    switch (dtype) {
        .f32 => std.mem.writeInt(u32, ptr[idx * 4 ..][0..4], @bitCast(v), .little),
        .bf16 => std.mem.writeInt(u16, ptr[idx * 2 ..][0..2], randn.f32ToBf16(v), .little),
        .f16 => std.mem.writeInt(u16, ptr[idx * 2 ..][0..2], randn.f32ToF16(v), .little),
        .fp8_e4m3 => ptr[idx] = randn.f32ToFp8E4m3(v),
        .fp8_e5m2 => ptr[idx] = randn.f32ToFp8E5m2(v),
    }
}

fn fillTyped(
    comptime dtype: Dtype,
    ptr: [*]u8,
    count: u64,
    seed: randn.Seed,
    mean: f32,
    std_dev: f32,
) void {
    const philox_key = [2]u32{ seed.k0, seed.k1 };
    const full_quads = count / 4;
    const tail = count % 4;

    var q: u64 = 0;
    while (q < full_quads) : (q += 1) {
        const r = randn.philox4x32(.{ @truncate(q), @truncate(q >> 32), seed.n0, seed.n1 }, philox_key);
        const z = Gen.quad(r, mean, std_dev);
        const base: usize = @intCast(q * 4);
        inline for (0..4) |i| {
            storeElem(dtype, ptr, base + i, z[i]);
        }
    }
    if (tail > 0) {
        const r = randn.philox4x32(.{ @truncate(q), @truncate(q >> 32), seed.n0, seed.n1 }, philox_key);
        const z = Gen.quad(r, mean, std_dev);
        const base: usize = @intCast(q * 4);
        for (0..@intCast(tail)) |i| {
            storeElem(dtype, ptr, base + i, z[i]);
        }
    }
}

pub fn fillCpu(
    dtype: Dtype,
    ptr: [*]u8,
    dims: []const i64,
    key: u64,
    mean: f32,
    std_dev: f32,
) void {
    var count: u64 = 1;
    for (dims) |d| {
        if (d <= 0) return;
        count *= @intCast(d);
    }
    if (count == 0) return;

    const seed = randn.deriveSeed(key, dims);
    switch (dtype) {
        inline else => |dt| fillTyped(dt, ptr, count, seed, mean, std_dev),
    }
}
