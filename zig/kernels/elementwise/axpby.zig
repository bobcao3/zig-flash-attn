//! The kernels round `beta * y` to FP32 with `mul.rn.f32`, add `alpha * x` with one rounding by
//! `fma.rn.f32` and round a BF16 result with `cvt.rn` (PTX ISA 9.7.10.24). The code optimizer does
//! not fuse a `mul` that names its rounding (PTX ISA 9.7.3.5). `out` may be exactly `x` or `y`.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const arch = hw_base.arch;
const bf16 = hw_base.bf16;
const pair = hw_base.pair;
const vec256 = hw_base.vec256;
const configurations = configs.ops.axpby;

const Chunk = bf16.Chunk;
const Element = configurations.Element;
const threads = configurations.threads;
const chunks_per_thread = configurations.chunks_per_thread;

pub fn Axpby(comptime element: Element) type {
    return struct {
        const Scalar = switch (element) {
            .bf16 => u16,
            .f32 => f32,
        };
        const values_per_chunk = @sizeOf(Chunk) / @sizeOf(Scalar);

        /// Assumes 16-byte aligned `out`, `x` when `alpha != 0` and `y` when `beta != 0` (PTX ISA
        /// 6.4.1), and a grid of at least one work group that covers every chunk.
        pub fn kernel(
            x: [*]addrspace(.global) const Chunk,
            y: [*]addrspace(.global) const Chunk,
            out: [*]addrspace(.global) Chunk,
            count: u64,
            alpha: f32,
            beta: f32,
        ) callconv(.{ .nvptx_kernel = .{
            .required_work_group_size = .{ .x = threads },
            .max_registers_per_work_item = if (arch.has_f32x2) 32 else null,
        } }) void {
            const chunks = count / values_per_chunk;
            const first = @as(u64, @workGroupId(0)) * threads * chunks_per_thread + @workItemId(0);
            const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);
            const zero_chunk: Chunk = @splat(0);
            const has_x = alpha != 0;
            const has_y = beta != 0;
            const use_vec256 = if (comptime arch.has_vec256)
                (((if (has_x) @intFromPtr(x) else 0) |
                    (if (has_y) @intFromPtr(y) else 0) |
                    @intFromPtr(out)) & 31) == 0
            else
                false;
            if (comptime arch.has_pdl) {
                nvptx.griddepcontrol(.wait);
                nvptx.griddepcontrol(.launch_dependents);
            }
            if (use_vec256) {
                const pairs = chunks / 2;
                const first_pair = @as(u64, @workGroupId(0)) * threads * (chunks_per_thread / 2) + @workItemId(0);
                inline for (0..chunks_per_thread / 2) |b| {
                    const pair_index = first_pair + b * threads;
                    if (pair_index < pairs) {
                        const xs = if (has_x)
                            vec256.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, x + pair_index * 2, evict_first, true)
                        else
                            vec256.Pair{ zero_chunk, zero_chunk };
                        const ys = if (has_y)
                            vec256.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, y + pair_index * 2, evict_first, true)
                        else
                            vec256.Pair{ zero_chunk, zero_chunk };
                        vec256.store(
                            .{ .operator = .cache_streaming },
                            out + pair_index * 2,
                            .{ combineChunk(xs[0], ys[0], alpha, beta), combineChunk(xs[1], ys[1], alpha, beta) },
                            true,
                        );
                    }
                }
                if ((chunks & 1) != 0 and @workGroupId(0) + 1 == nvptx.nctaid(0) and @workItemId(0) == 0) {
                    const last = chunks - 1;
                    const xl = if (has_x)
                        nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &x[last], evict_first)
                    else
                        zero_chunk;
                    const yl = if (has_y)
                        nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &y[last], evict_first)
                    else
                        zero_chunk;
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &out[last], combineChunk(xl, yl, alpha, beta));
                }
            } else {
                // Stream in 2-chunk batches: halves register pressure vs holding all 4 chunks live
                // (unlocking 100% occupancy on SM90) while keeping 2x load ILP per thread.
                const batch_chunks = 2;
                comptime std.debug.assert(chunks_per_thread % batch_chunks == 0);
                inline for (0..chunks_per_thread / batch_chunks) |b| {
                    var xs: [batch_chunks]Chunk = undefined;
                    var ys: [batch_chunks]Chunk = undefined;
                    inline for (0..batch_chunks) |j| {
                        const index = first + (b * batch_chunks + j) * threads;
                        if (index < chunks) {
                            // PTX ISA 9.7.8.8: bypass L1 and mark L2 evict-first for read-once inputs.
                            xs[j] = if (has_x)
                                nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &x[index], evict_first)
                            else
                                zero_chunk;
                            ys[j] = if (has_y)
                                nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &y[index], evict_first)
                            else
                                zero_chunk;
                        }
                    }
                    inline for (0..batch_chunks) |j| {
                        const index = first + (b * batch_chunks + j) * threads;
                        if (index < chunks) {
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &out[index], combineChunk(xs[j], ys[j], alpha, beta));
                        }
                    }
                }
            }
            if (@workGroupId(0) + 1 == nvptx.nctaid(0)) {
                const tail = chunks * values_per_chunk + @workItemId(0);
                if (tail < count) {
                    const x_values: [*]addrspace(.global) const Scalar = @ptrCast(x);
                    const y_values: [*]addrspace(.global) const Scalar = @ptrCast(y);
                    const out_values: [*]addrspace(.global) Scalar = @ptrCast(out);
                    const x_value = if (alpha != 0) toF32(x_values[tail]) else 0;
                    const y_value = if (beta != 0) toF32(y_values[tail]) else 0;
                    const combined = nvptx.math.fmaF32(
                        .nearest_even,
                        .{},
                        alpha,
                        x_value,
                        nvptx.math.mulF32(.nearest_even, .{}, beta, y_value),
                    );
                    out_values[tail] = if (element == .bf16) nvptx.bf16FromF32(combined) else combined;
                }
            }
        }

        inline fn toF32(value: Scalar) f32 {
            return if (element == .bf16) bf16.toF32(value) else value;
        }

        inline fn combineChunk(x: Chunk, y: Chunk, alpha: f32, beta: f32) Chunk {
            const a: pair.Pair = @splat(alpha);
            const b: pair.Pair = @splat(beta);
            if (element == .f32) {
                const p0 = pair.fma(.nearest_even, a, .{ @bitCast(x[0]), @bitCast(x[1]) }, pair.mul(b, .{ @bitCast(y[0]), @bitCast(y[1]) }));
                const p1 = pair.fma(.nearest_even, a, .{ @bitCast(x[2]), @bitCast(x[3]) }, pair.mul(b, .{ @bitCast(y[2]), @bitCast(y[3]) }));
                return .{ @bitCast(p0[0]), @bitCast(p0[1]), @bitCast(p1[0]), @bitCast(p1[1]) };
            }
            var result: Chunk = undefined;
            inline for (0..4) |word| {
                const p = pair.fma(.nearest_even, a, bf16.unpack(x[word]), pair.mul(b, bf16.unpack(y[word])));
                result[word] = bf16.pack(p[0], p[1]);
            }
            return result;
        }
    };
}
