//! Deterministic Philox4x32-10 + exact IEEE-754 RNE non-FTZ Box-Muller Gaussian generator.
//! Every float instruction explicitly specifies `.rn` without `.ftz` or `.approx` so every SM
//! produces bit-identical output matching the CPU implementation in `zig/host/rng/randn.zig`.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const arch = hw_base.arch;
const bf16 = hw_base.bf16;
const configurations = configs.ops.randn;

const Dtype = configurations.Dtype;
const threads = configurations.threads;

/// PTX ISA 9.7.10.24: `cvt.rn.f16x2.f32 d, hi, lo` matches `configurations.f32ToF16` bitwise
/// for all finite and infinite values (and Box-Muller never emits NaN for finite mean/std).
inline fn packF16(x0: f32, x1: f32) u32 {
    if (comptime arch.has_f16x2_cvt) {
        nvptx.require("cvt.rn.f16x2.f32", .{ .ptx = 70, .sm = .{ .base = 80 }, .threads = .thread });
        return asm ("cvt.rn.f16x2.f32 %[d], %[hi], %[lo];"
            : [d] "=r" (-> u32),
            : [lo] "f" (x0),
              [hi] "f" (x1),
        );
    }
    return @as(u32, configurations.f32ToF16(x0)) | (@as(u32, configurations.f32ToF16(x1)) << 16);
}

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
            .max_registers_per_work_item = if (arch.has_f32x2) 32 else null,
        } }) void {
            @setEvalBranchQuota(20_000);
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
                const z = configurations.gaussianQuad(arch.has_f32x2, r, mean, std_dev);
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
                        words[2 * qi] = packF16(z[0], z[1]);
                        words[2 * qi + 1] = packF16(z[2], z[3]);
                    },
                    .fp8_e4m3 => {
                        words[qi] = if (comptime arch.has_fp8_cvt)
                            @backingInt(nvptx.E4m3x4.fromF32(z[0], z[1], z[2], z[3]))
                        else
                            @as(u32, configurations.f32ToFp8E4m3(z[0])) |
                                (@as(u32, configurations.f32ToFp8E4m3(z[1])) << 8) |
                                (@as(u32, configurations.f32ToFp8E4m3(z[2])) << 16) |
                                (@as(u32, configurations.f32ToFp8E4m3(z[3])) << 24);
                    },
                    .fp8_e5m2 => {
                        words[qi] = if (comptime arch.has_fp8_cvt)
                            @backingInt(nvptx.E5m2x4.fromF32(z[0], z[1], z[2], z[3]))
                        else
                            @as(u32, configurations.f32ToFp8E5m2(z[0])) |
                                (@as(u32, configurations.f32ToFp8E5m2(z[1])) << 8) |
                                (@as(u32, configurations.f32ToFp8E5m2(z[2])) << 16) |
                                (@as(u32, configurations.f32ToFp8E5m2(z[3])) << 24);
                    },
                }
            }

            if (comptime arch.has_pdl) {
                nvptx.griddepcontrol(.wait);
                nvptx.griddepcontrol(.launch_dependents);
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
