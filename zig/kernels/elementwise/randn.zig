//! Deterministic Philox4x32-10 + exact IEEE-754 RNE non-FTZ Box-Muller Gaussian generator.
//! Every float instruction explicitly specifies `.rn` without `.ftz` or `.approx` so every SM
//! produces bit-identical output matching the CPU implementation in `zig/host/rng/randn.zig`.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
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
        const quads_per_thread: usize = configurations.quadsPerThread(dtype);
        const elems_per_thread: usize = 4 * quads_per_thread;

        comptime {
            std.debug.assert(elems_per_thread * @sizeOf(Elem) == 16);
        }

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
            const tid: u64 = @as(u64, @workGroupId(0)) * threads + @workItemId(0);
            const base: u64 = tid * elems_per_thread;
            if (base >= count) return;

            const q0: u64 = tid * quads_per_thread;
            var words: @Vector(4, u32) = undefined;
            inline for (0..quads_per_thread) |qi| {
                const q = q0 + qi;
                const r = configurations.philox4x32(
                    .{ @truncate(q), @truncate(q >> 32), n0, n1 },
                    .{ k0, k1 },
                );
                const z = Gen.quad(r, mean, std_dev);
                switch (dtype) {
                    .f32 => {
                        words = .{ @bitCast(z[0]), @bitCast(z[1]), @bitCast(z[2]), @bitCast(z[3]) };
                    },
                    .bf16 => {
                        // PTX ISA 9.7.10.24: `cvt.rn.bf16x2.f32` matches `configurations.f32ToBf16` bitwise.
                        words[2 * qi] = bf16.pack(z[0], z[1]);
                        words[2 * qi + 1] = bf16.pack(z[2], z[3]);
                    },
                    .f16 => {
                        words[2 * qi] = @as(u32, configurations.f32ToF16(z[0])) |
                            (@as(u32, configurations.f32ToF16(z[1])) << 16);
                        words[2 * qi + 1] = @as(u32, configurations.f32ToF16(z[2])) |
                            (@as(u32, configurations.f32ToF16(z[3])) << 16);
                    },
                    .fp8_e4m3 => {
                        words[qi] = @as(u32, configurations.f32ToFp8E4m3(z[0])) |
                            (@as(u32, configurations.f32ToFp8E4m3(z[1])) << 8) |
                            (@as(u32, configurations.f32ToFp8E4m3(z[2])) << 16) |
                            (@as(u32, configurations.f32ToFp8E4m3(z[3])) << 24);
                    },
                    .fp8_e5m2 => {
                        words[qi] = @as(u32, configurations.f32ToFp8E5m2(z[0])) |
                            (@as(u32, configurations.f32ToFp8E5m2(z[1])) << 8) |
                            (@as(u32, configurations.f32ToFp8E5m2(z[2])) << 16) |
                            (@as(u32, configurations.f32ToFp8E5m2(z[3])) << 24);
                    },
                }
            }

            if (base + elems_per_thread <= count and (@intFromPtr(out) & 15) == 0) {
                const vec_out: [*]addrspace(.global) @Vector(4, u32) = @ptrCast(@alignCast(out));
                vec_out[tid] = words;
                return;
            }

            const elems: [elems_per_thread]Elem = @bitCast(words);
            const rem = count - base;
            const n = if (rem < elems_per_thread) rem else elems_per_thread;
            inline for (0..elems_per_thread) |i| {
                if (i < n) out[base + i] = elems[i];
            }
        }
    };
}
