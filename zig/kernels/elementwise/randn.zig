//! Deterministic Philox4x32-10 + exact IEEE-754 RNE non-FTZ Box-Muller Gaussian generator.
//! Every float instruction explicitly specifies `.rn` without `.ftz` or `.approx` so every SM
//! produces bit-identical output matching the CPU implementation in `zig/host/rng/randn.zig`.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const configurations = configs.ops.randn;

const Dtype = configurations.Dtype;
const threads = configurations.threads;

const GpuMath = struct {
    pub inline fn add(a: f32, b: f32) f32 {
        return nvptx.math.addF32(.nearest_even, .{}, a, b);
    }
    pub inline fn sub(a: f32, b: f32) f32 {
        return nvptx.math.subF32(.nearest_even, .{}, a, b);
    }
    pub inline fn mul(a: f32, b: f32) f32 {
        return nvptx.math.mulF32(.nearest_even, .{}, a, b);
    }
    pub inline fn fma(a: f32, b: f32, c: f32) f32 {
        return nvptx.math.fmaF32(.nearest_even, .{}, a, b, c);
    }
    pub inline fn div(a: f32, b: f32) f32 {
        return nvptx.math.divF32(.nearest_even, false, a, b);
    }
    pub inline fn sqrt(a: f32) f32 {
        return nvptx.math.sqrtF32(.nearest_even, false, a);
    }
};

const Gen = configurations.Gaussian(GpuMath);

pub fn Randn(comptime dtype: Dtype) type {
    return struct {
        const Elem = switch (dtype) {
            .f32 => f32,
            .bf16, .f16 => u16,
            .fp8_e4m3, .fp8_e5m2 => u8,
        };
        const vec_bytes: usize = 4 * @sizeOf(Elem);

        pub fn kernel(
            out: [*]addrspace(.global) Elem,
            count: u64,
            k0: u32,
            k1: u32,
            n0: u32,
            n1: u32,
            mean: f32,
            std_dev: f32,
        ) callconv(.{ .nvptx_kernel = .{
            .required_work_group_size = .{ .x = threads },
        } }) void {
            const q: u64 = @as(u64, @workGroupId(0)) * threads + @workItemId(0);
            const base: u64 = q * 4;
            if (base >= count) return;

            const r = configurations.philox4x32(
                .{ @truncate(q), @truncate(q >> 32), n0, n1 },
                .{ k0, k1 },
            );
            const z = Gen.quad(r, mean, std_dev);

            if (base + 4 <= count and (@intFromPtr(out) & (vec_bytes - 1)) == 0) {
                switch (dtype) {
                    .f32 => {
                        const vec_out: [*]addrspace(.global) @Vector(4, u32) = @ptrCast(@alignCast(out));
                        vec_out[q] = .{ @bitCast(z[0]), @bitCast(z[1]), @bitCast(z[2]), @bitCast(z[3]) };
                    },
                    .bf16 => {
                        const p0: u32 = @as(u32, configurations.f32ToBf16(z[0])) |
                            (@as(u32, configurations.f32ToBf16(z[1])) << 16);
                        const p1: u32 = @as(u32, configurations.f32ToBf16(z[2])) |
                            (@as(u32, configurations.f32ToBf16(z[3])) << 16);
                        const vec_out: [*]addrspace(.global) @Vector(2, u32) = @ptrCast(@alignCast(out));
                        vec_out[q] = .{ p0, p1 };
                    },
                    .f16 => {
                        const p0: u32 = @as(u32, configurations.f32ToF16(z[0])) |
                            (@as(u32, configurations.f32ToF16(z[1])) << 16);
                        const p1: u32 = @as(u32, configurations.f32ToF16(z[2])) |
                            (@as(u32, configurations.f32ToF16(z[3])) << 16);
                        const vec_out: [*]addrspace(.global) @Vector(2, u32) = @ptrCast(@alignCast(out));
                        vec_out[q] = .{ p0, p1 };
                    },
                    .fp8_e4m3 => {
                        const word: u32 = @as(u32, configurations.f32ToFp8E4m3(z[0])) |
                            (@as(u32, configurations.f32ToFp8E4m3(z[1])) << 8) |
                            (@as(u32, configurations.f32ToFp8E4m3(z[2])) << 16) |
                            (@as(u32, configurations.f32ToFp8E4m3(z[3])) << 24);
                        const vec_out: [*]addrspace(.global) u32 = @ptrCast(@alignCast(out));
                        vec_out[q] = word;
                    },
                    .fp8_e5m2 => {
                        const word: u32 = @as(u32, configurations.f32ToFp8E5m2(z[0])) |
                            (@as(u32, configurations.f32ToFp8E5m2(z[1])) << 8) |
                            (@as(u32, configurations.f32ToFp8E5m2(z[2])) << 16) |
                            (@as(u32, configurations.f32ToFp8E5m2(z[3])) << 24);
                        const vec_out: [*]addrspace(.global) u32 = @ptrCast(@alignCast(out));
                        vec_out[q] = word;
                    },
                }
                return;
            }

            const rem = count - base;
            const n = if (rem < 4) rem else 4;
            inline for (0..4) |i| {
                if (i < n) out[base + i] = encodeElem(z[i]);
            }
        }

        inline fn encodeElem(v: f32) Elem {
            return switch (dtype) {
                .f32 => v,
                .bf16 => configurations.f32ToBf16(v),
                .f16 => configurations.f32ToF16(v),
                .fp8_e4m3 => configurations.f32ToFp8E4m3(v),
                .fp8_e5m2 => configurations.f32ToFp8E5m2(v),
            };
        }
    };
}
