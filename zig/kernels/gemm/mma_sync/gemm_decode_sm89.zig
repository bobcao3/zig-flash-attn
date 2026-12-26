//! Dedicated skinny-M (`m <= 16`) FP8 decode GEMM kernels for sm_89 (`C = A B^T`).
//!
//! Streams read-once weight rows `B` (`[n, k]`) directly into registers with
//! `ld.global.L1::no_allocate.L2::cache_hint` (`L2::evict_first`) and caches tiny activations `A`
//! (`[m, k]`) in L1/L2 (`L1::evict_last`, `L2::evict_last`). Within each 128-element K block,
//! applying the same 4-byte K-chunk permutation to `A` and `B` feeds coalesced 128-bit loads
//! directly into `mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32` without shared memory staging for
//! `B` or barriers inside the K-loop.

const std = @import("std");
const nvptx = std.nvptx;
const cache = nvptx.cache;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const epilogue = @import("epilogue.zig");
const warp_functions = hw_base.warp;
const configurations = configs.ops.gemm_fp8_sm89;

const Chunk = bf16.Chunk;
const Scaling = configurations.Scaling;
const scale_group = configurations.scale_group;

const mma_options: nvptx.matrix.MmaOptions = .{
    .shape = .m16n8k32,
    .element = .e4m3,
    .accumulator = .f32,
};

inline fn e8m0ToF32Fast(byte: u8) f32 {
    const b: u32 = byte;
    const shifted = b << 23;
    const bits: u32 = if (b -% 1 >= 254) shifted | 0x0040_0000 else shifted;
    return @bitCast(bits);
}

inline fn atomIndex(row: u32, group: u32, spans: u32) u64 {
    const atom = @as(u64, row / 128) * spans + group / 4;
    return atom * 512 + (row % 32) * 16 + (row % 128) / 32 * 4 + group % 4;
}

inline fn loadBStreaming(ptr: [*]addrspace(.global) const u8, policy: cache.CachePolicy) @Vector(4, u32) {
    var x: u32 = undefined;
    var y: u32 = undefined;
    var z: u32 = undefined;
    var w: u32 = undefined;
    asm volatile ("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%[x], %[y], %[z], %[w]}, [%[p]], %[pol];"
        : [x] "=r" (x),
          [y] "=r" (y),
          [z] "=r" (z),
          [w] "=r" (w),
        : [p] "l" (ptr),
          [pol] "l" (@backingInt(policy)),
        : .{ .memory = true });
    return .{ x, y, z, w };
}

inline fn loadACached(ptr: [*]addrspace(.global) const u8, policy: cache.CachePolicy) @Vector(4, u32) {
    var x: u32 = undefined;
    var y: u32 = undefined;
    var z: u32 = undefined;
    var w: u32 = undefined;
    asm volatile ("ld.global.L1::evict_last.L2::cache_hint.v4.u32 {%[x], %[y], %[z], %[w]}, [%[p]], %[pol];"
        : [x] "=r" (x),
          [y] "=r" (y),
          [z] "=r" (z),
          [w] "=r" (w),
        : [p] "l" (ptr),
          [pol] "l" (@backingInt(policy)),
        : .{ .memory = true });
    return .{ x, y, z, w };
}

inline fn loadScale(base: u64, index: u64, is_e8m0: bool) f32 {
    if (is_e8m0) {
        const ptr: *addrspace(.global) const u8 = @ptrFromInt(base + index);
        return e8m0ToF32Fast(ptr.*);
    }
    const ptr: *addrspace(.global) const f32 = @ptrFromInt(base + index * 4);
    return ptr.*;
}

inline fn loadRowwiseScale(base: u64, index: u32, stride: u32) f32 {
    const ptr: *addrspace(.global) const f32 =
        @ptrFromInt(base + @as(u64, index) * stride * @sizeOf(f32));
    return ptr.*;
}

inline fn biasPair(bias: u64, column: u32, columns: u32) @Vector(2, f32) {
    if (bias == 0 or column >= columns) return @splat(0);
    const words: [*]addrspace(.global) const u32 = @ptrFromInt(bias);
    return bf16.unpack(words[column / 2]);
}

inline fn storeChunk(out: [*]addrspace(.global) Chunk, index: u64, chunk: Chunk) void {
    asm volatile ("st.global.cs.v4.u32 [%[p]], {%[x], %[y], %[z], %[w]};"
        :
        : [p] "l" (out + index),
          [x] "r" (chunk[0]),
          [y] "r" (chunk[1]),
          [z] "r" (chunk[2]),
          [w] "r" (chunk[3]),
        : .{ .memory = true });
}

inline fn activateChunk(comptime activation: epilogue.Activation, chunk: Chunk) Chunk {
    if (activation == .none) return chunk;
    var values = bf16.unpackChunk(chunk);
    inline for (&values) |*value| value.* = epilogue.activate(activation, value.*);
    return bf16.packChunk(values);
}

pub fn Decode(comptime scaling: Scaling, comptime max_m: u32, comptime k_warps: u32) type {
    comptime {
        if (scaling == .mxfp8) @compileError("Decode handles non-MXFP8 scaling only");
        if (max_m != 8 and max_m != 16) @compileError("max_m must be 8 or 16");
        if (k_warps < 2 or k_warps > 8) @compileError("k_warps must be in 2..8");
    }

    return struct {
        const threads = k_warps * 32;
        const block_scales = scaling == .block128;
        const rows_hi = max_m > 8;

        const kernel_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
            .required_work_group_size = .{ .x = threads },
            .min_work_groups_per_sm = 2,
        } };

        var warp_reduce: [k_warps - 1][32]@Vector(4, f32) addrspace(.shared) = undefined;

        /// Matches `Gemm.storeKernel` ABI exactly. Assumes `1 <= m <= max_m`, `n % 8 == 0`,
        /// `k >= 128`, `k % 128 == 0`, and 16-byte aligned A/B/out/residual rows.
        pub fn storeKernel(
            a: [*]addrspace(.global) const u8,
            b: [*]addrspace(.global) const u8,
            scale_a: u64,
            scale_b: u64,
            out: [*]addrspace(.global) Chunk,
            bias: u64,
            residual: u64,
            workspace: u64,
            counters: u64,
            a_stride: u32,
            b_stride: u32,
            scale_a_rows: u32,
            scale_a_blocks: u32,
            scale_b_rows: u32,
            scale_b_blocks: u32,
            e8m0: u32,
            out_stride: u32,
            residual_stride: u32,
            m: u32,
            n: u32,
            k: u32,
            activation: u32,
            panel: u32,
            along_m: u32,
            data_parallel_tiles: u32,
        ) callconv(kernel_convention) void {
            @setEvalBranchQuota(20_000);
            _ = workspace;
            _ = counters;
            _ = panel;
            _ = along_m;
            _ = data_parallel_tiles;

            const n_base = @workGroupId(0) * 8;
            if (n_base >= n) return;

            const tid = @workItemId(0);
            const warp_id = tid / 32;
            const lane = tid % 32;
            const group_id = lane / 4;
            const q = lane % 4;

            const k_blocks = k / scale_group;
            const b_row = n_base + group_id;
            const a_row0_valid = group_id < m;
            const a_row1_valid = rows_hi and (group_id + 8 < m);

            const b_base = b + @as(u64, b_row) * b_stride + q * 16;
            const a0_base = a + @as(u64, @min(group_id, m - 1)) * a_stride + q * 16;
            const a1_base = if (rows_hi)
                a + @as(u64, @min(group_id + 8, m - 1)) * a_stride + q * 16
            else
                a0_base;

            const a_e8m0 = (e8m0 & 1) != 0;
            const b_e8m0 = (e8m0 & 2) != 0;
            const a_atoms = (e8m0 & 16) != 0;
            const b_tile_row: u64 = (n_base / scale_group) * @as(u64, scale_b_rows);

            const evict_first = cache.createpolicy(.evict_first, null, 1.0);
            const evict_last = cache.createpolicy(.evict_last, null, 1.0);

            var sums: @Vector(4, f32) = @splat(0);

            if (warp_id < k_blocks) {
                var blk: u32 = warp_id;
                var cur_k_off: u64 = @as(u64, blk) * scale_group;
                var cur_b_lo = loadBStreaming(b_base + cur_k_off, evict_first);
                var cur_b_hi = loadBStreaming(b_base + cur_k_off + 64, evict_first);

                while (true) {
                    const next_blk = blk + k_warps;
                    const has_next = next_blk < k_blocks;
                    const next_k_off: u64 = @as(u64, next_blk) * scale_group;
                    var next_b_lo: @Vector(4, u32) = undefined;
                    var next_b_hi: @Vector(4, u32) = undefined;
                    if (has_next) {
                        next_b_lo = loadBStreaming(b_base + next_k_off, evict_first);
                        next_b_hi = loadBStreaming(b_base + next_k_off + 64, evict_first);
                    }

                    const a0_lo: @Vector(4, u32) = if (a_row0_valid)
                        loadACached(a0_base + cur_k_off, evict_last)
                    else
                        @splat(0);
                    const a0_hi: @Vector(4, u32) = if (a_row0_valid)
                        loadACached(a0_base + cur_k_off + 64, evict_last)
                    else
                        @splat(0);
                    const a1_lo: @Vector(4, u32) = if (a_row1_valid)
                        loadACached(a1_base + cur_k_off, evict_last)
                    else
                        @splat(0);
                    const a1_hi: @Vector(4, u32) = if (a_row1_valid)
                        loadACached(a1_base + cur_k_off + 64, evict_last)
                    else
                        @splat(0);

                    var f0: f32 = 1.0;
                    var f1: f32 = 1.0;
                    if (block_scales) {
                        const sb = loadScale(scale_b, b_tile_row + @as(u64, blk) * scale_b_blocks, b_e8m0);
                        if (a_row0_valid) {
                            const sa0_idx = if (a_atoms)
                                atomIndex(group_id, blk, scale_a_blocks)
                            else
                                @as(u64, blk) * scale_a_blocks + @as(u64, group_id) * scale_a_rows;
                            f0 = loadScale(scale_a, sa0_idx, a_e8m0) * sb;
                        } else {
                            f0 = 0.0;
                        }
                        if (rows_hi) {
                            if (a_row1_valid) {
                                const r1 = group_id + 8;
                                const sa1_idx = if (a_atoms)
                                    atomIndex(r1, blk, scale_a_blocks)
                                else
                                    @as(u64, blk) * scale_a_blocks + @as(u64, r1) * scale_a_rows;
                                f1 = loadScale(scale_a, sa1_idx, a_e8m0) * sb;
                            } else {
                                f1 = 0.0;
                            }
                        }
                    }

                    var partial: @Vector(4, f32) = @splat(0);
                    partial = nvptx.mmaSync(
                        mma_options,
                        @Vector(4, u32){ a0_lo[0], a1_lo[0], a0_lo[1], a1_lo[1] },
                        @Vector(2, u32){ cur_b_lo[0], cur_b_lo[1] },
                        partial,
                    );
                    partial = nvptx.mmaSync(
                        mma_options,
                        @Vector(4, u32){ a0_lo[2], a1_lo[2], a0_lo[3], a1_lo[3] },
                        @Vector(2, u32){ cur_b_lo[2], cur_b_lo[3] },
                        partial,
                    );
                    partial = nvptx.mmaSync(
                        mma_options,
                        @Vector(4, u32){ a0_hi[0], a1_hi[0], a0_hi[1], a1_hi[1] },
                        @Vector(2, u32){ cur_b_hi[0], cur_b_hi[1] },
                        partial,
                    );
                    partial = nvptx.mmaSync(
                        mma_options,
                        @Vector(4, u32){ a0_hi[2], a1_hi[2], a0_hi[3], a1_hi[3] },
                        @Vector(2, u32){ cur_b_hi[2], cur_b_hi[3] },
                        partial,
                    );

                    if (block_scales) {
                        sums[0] = @mulAdd(f32, partial[0], f0, sums[0]);
                        sums[1] = @mulAdd(f32, partial[1], f0, sums[1]);
                        if (rows_hi) {
                            sums[2] = @mulAdd(f32, partial[2], f1, sums[2]);
                            sums[3] = @mulAdd(f32, partial[3], f1, sums[3]);
                        }
                    } else {
                        sums += partial;
                    }

                    if (!has_next) break;
                    blk = next_blk;
                    cur_k_off = next_k_off;
                    cur_b_lo = next_b_lo;
                    cur_b_hi = next_b_hi;
                }
            }

            if (warp_id > 0) {
                warp_reduce[warp_id - 1][lane] = sums;
            }
            nvptx.barrierSyncAligned(.work_group, null);

            if (warp_id != 0) return;

            inline for (0..k_warps - 1) |w| {
                sums += warp_reduce[w][lane];
            }

            if (!block_scales) {
                const sa0 = if (a_row0_valid)
                    loadRowwiseScale(scale_a, group_id, scale_a_rows)
                else
                    0.0;
                const sb0 = loadRowwiseScale(scale_b, n_base + q * 2, scale_b_rows);
                const sb1 = loadRowwiseScale(scale_b, n_base + q * 2 + 1, scale_b_rows);
                sums[0] *= sa0 * sb0;
                sums[1] *= sa0 * sb1;
                if (rows_hi) {
                    const sa1 = if (a_row1_valid)
                        loadRowwiseScale(scale_a, group_id + 8, scale_a_rows)
                    else
                        0.0;
                    sums[2] *= sa1 * sb0;
                    sums[3] *= sa1 * sb1;
                }
            }

            const col = n_base + q * 2;
            const b_pair = biasPair(bias, col, n);
            const residual_ptr: [*]allowzero addrspace(.global) const Chunk = @ptrFromInt(residual);
            const act: epilogue.Activation = @fromBackingInt(@intCast(activation));
            const halves: u32 = if (rows_hi) 2 else 1;

            inline for (0..halves) |h| {
                const pair = bf16.pack(sums[h * 2] + b_pair[0], sums[h * 2 + 1] + b_pair[1]);
                const w0 = pair;
                const w1: u32 = @bitCast(warp_functions.shuffleXor(@as(f32, @bitCast(pair)), 1));
                const w2: u32 = @bitCast(warp_functions.shuffleXor(@as(f32, @bitCast(pair)), 2));
                const w3: u32 = @bitCast(warp_functions.shuffleXor(@as(f32, @bitCast(pair)), 3));
                const row = group_id + @as(u32, h) * 8;
                if (q == 0 and row < m) {
                    var chunk: Chunk = .{ w0, w1, w2, w3 };
                    switch (act) {
                        inline else => |a_tag| chunk = activateChunk(a_tag, chunk),
                    }
                    if (residual != 0) {
                        chunk = epilogue.addChunk(
                            chunk,
                            residual_ptr[(@as(u64, row) * residual_stride + n_base) / 8],
                        );
                    }
                    storeChunk(out, (@as(u64, row) * out_stride + n_base) / 8, chunk);
                }
            }
        }
    };
}

inline fn loadGlobalCsV4(ptr: [*]addrspace(.global) const u8) @Vector(4, u32) {
    var x: u32 = undefined;
    var y: u32 = undefined;
    var z: u32 = undefined;
    var w: u32 = undefined;
    asm volatile ("ld.global.cs.v4.u32 {%[x], %[y], %[z], %[w]}, [%[p]];"
        : [x] "=r" (x),
          [y] "=r" (y),
          [z] "=r" (z),
          [w] "=r" (w),
        : [p] "l" (ptr),
        : .{ .memory = true });
    return .{ x, y, z, w };
}

inline fn loadGlobalCaV4(ptr: [*]addrspace(.global) const u8) @Vector(4, u32) {
    var x: u32 = undefined;
    var y: u32 = undefined;
    var z: u32 = undefined;
    var w: u32 = undefined;
    asm volatile ("ld.global.ca.v4.u32 {%[x], %[y], %[z], %[w]}, [%[p]];"
        : [x] "=r" (x),
          [y] "=r" (y),
          [z] "=r" (z),
          [w] "=r" (w),
        : [p] "l" (ptr),
        : .{ .memory = true });
    return .{ x, y, z, w };
}

/// Converts four packed E4M3 bytes in one `u32` to `@Vector(4, f32)` using `sm_89`'s
/// `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16` (PTX ISA 9.7.10.24). E4M3 max (448) fits exactly in FP16.
inline fn e4m3x4ToF32x4(word: u32) @Vector(4, f32) {
    var f0: f32 = undefined;
    var f1: f32 = undefined;
    var f2: f32 = undefined;
    var f3: f32 = undefined;
    asm (
        \\{
        \\  .reg .b16 p0, p1, h0, h1, h2, h3;
        \\  .reg .b32 x0, x1;
        \\  mov.b32 {p0, p1}, %[w];
        \\  cvt.rn.f16x2.e4m3x2 x0, p0;
        \\  cvt.rn.f16x2.e4m3x2 x1, p1;
        \\  mov.b32 {h0, h1}, x0;
        \\  mov.b32 {h2, h3}, x1;
        \\  cvt.f32.f16 %[f0], h0;
        \\  cvt.f32.f16 %[f1], h1;
        \\  cvt.f32.f16 %[f2], h2;
        \\  cvt.f32.f16 %[f3], h3;
        \\}
        : [f0] "=f" (f0),
          [f1] "=f" (f1),
          [f2] "=f" (f2),
          [f3] "=f" (f3),
        : [w] "r" (word),
    );
    return .{ f0, f1, f2, f3 };
}

/// 1-warp-per-row contiguous streaming FP8 decode kernel for `1 <= m <= 4`.
///
/// Caches `A` (`<= 4` rows, up to `k_chunk = 4096` E4M3 bytes) + decoded `scale_a` in 16.5 KiB
/// bank-conflict-free SMEM so `A` is loaded once per CTA for `K <= 4096`. Each of the 8 warps
/// streams one contiguous row of `B` via 2x-pipelined 512-byte `ld.global.cs.v4.u32` loads
/// (1024 contiguous bytes in flight per warp, matching `sol_read_bw`), with low register usage
/// (`STACK:0`) for 3-5 CTAs/SM occupancy and zero wave tail on `grid = 3 * sm_count`.
pub fn DecodeContiguous(comptime scaling: Scaling) type {
    comptime {
        if (scaling == .mxfp8) @compileError("DecodeContiguous handles non-MXFP8 scaling only");
    }

    return struct {
        const threads: u32 = 256;
        const warps: u32 = 8;
        const max_m: u32 = 4;
        const k_chunk: u32 = 4096;
        const chunks_per_k_chunk: u32 = k_chunk / 512; // 8
        const blocks_per_k_chunk: u32 = k_chunk / scale_group; // 32
        const block_scales = scaling == .block128;

        const kernel_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
            .required_work_group_size = .{ .x = threads },
            .min_work_groups_per_sm = 3,
        } };

        var a_smem: [max_m][chunks_per_k_chunk][32]@Vector(4, u32) addrspace(.shared) = undefined;
        var sa_smem: [max_m][blocks_per_k_chunk]f32 addrspace(.shared) = undefined;
        var out_smem: [max_m][warps]f32 addrspace(.shared) = undefined;

        inline fn loadAChunk(
            a: [*]addrspace(.global) const u8,
            scale_a: u64,
            a_stride: u32,
            scale_a_rows: u32,
            scale_a_blocks: u32,
            a_e8m0: bool,
            a_atoms: bool,
            m: u32,
            k: u32,
            k_base: u32,
            tid: u32,
        ) void {
            const total_vecs = m * (chunks_per_k_chunk * 32);
            var idx: u32 = tid;
            while (idx < total_vecs) : (idx += threads) {
                const r = idx / (chunks_per_k_chunk * 32);
                const rem = idx % (chunks_per_k_chunk * 32);
                const s = rem / 32;
                const l = rem % 32;
                const k_off = k_base + s * 512 + l * 16;
                a_smem[r][s][l] = if (k_off < k)
                    loadGlobalCaV4(a + @as(u64, r) * a_stride + k_off)
                else
                    @splat(0);
            }
            if (block_scales and tid < m * blocks_per_k_chunk) {
                const r = tid / blocks_per_k_chunk;
                const lb = tid % blocks_per_k_chunk;
                const blk = k_base / scale_group + lb;
                const k_blocks = k / scale_group;
                sa_smem[r][lb] = if (blk < k_blocks) blk_sa: {
                    const sa_idx = if (a_atoms)
                        atomIndex(r, blk, scale_a_blocks)
                    else
                        @as(u64, blk) * scale_a_blocks + @as(u64, r) * scale_a_rows;
                    break :blk_sa loadScale(scale_a, sa_idx, a_e8m0);
                } else 0.0;
            }
            nvptx.barrierSyncAligned(.work_group, null);
        }

        inline fn accumChunk512(
            sums: *[max_m]f32,
            b_vec: @Vector(4, u32),
            s: u32,
            lb: u32,
            sb: f32,
            lane: u32,
            m: u32,
        ) void {
            var dots: [max_m]f32 = @splat(0);
            inline for (0..4) |v| {
                const bv = e4m3x4ToF32x4(b_vec[v]);
                inline for (0..max_m) |r| {
                    if (r < m) {
                        const av = e4m3x4ToF32x4(a_smem[r][s][lane][v]);
                        dots[r] = @mulAdd(f32, av[0], bv[0], dots[r]);
                        dots[r] = @mulAdd(f32, av[1], bv[1], dots[r]);
                        dots[r] = @mulAdd(f32, av[2], bv[2], dots[r]);
                        dots[r] = @mulAdd(f32, av[3], bv[3], dots[r]);
                    }
                }
            }
            inline for (0..max_m) |r| {
                if (r < m) {
                    const f = if (block_scales) sa_smem[r][lb] * sb else 1.0;
                    sums[r] = @mulAdd(f32, dots[r], f, sums[r]);
                }
            }
        }

        pub fn storeKernel(
            a: [*]addrspace(.global) const u8,
            b: [*]addrspace(.global) const u8,
            scale_a: u64,
            scale_b: u64,
            out: [*]addrspace(.global) Chunk,
            bias: u64,
            residual: u64,
            workspace: u64,
            counters: u64,
            a_stride: u32,
            b_stride: u32,
            scale_a_rows: u32,
            scale_a_blocks: u32,
            scale_b_rows: u32,
            scale_b_blocks: u32,
            e8m0: u32,
            out_stride: u32,
            residual_stride: u32,
            m: u32,
            n: u32,
            k: u32,
            activation: u32,
            panel: u32,
            along_m: u32,
            data_parallel_tiles: u32,
        ) callconv(kernel_convention) void {
            @setEvalBranchQuota(20_000);
            _ = workspace;
            _ = counters;
            _ = panel;
            _ = along_m;
            _ = data_parallel_tiles;

            const total_groups = n / 8;
            const cta_id = @workGroupId(0);
            if (cta_id >= total_groups) return;
            const grid_x = nvptx.nctaid(0);

            const tid = @workItemId(0);
            const warp_id = tid / 32;
            const lane = tid % 32;
            const lane_blk = lane / 8; // 0..3 within a 512-byte chunk (exact 128-elem block!)

            const a_e8m0 = (e8m0 & 1) != 0;
            const b_e8m0 = (e8m0 & 2) != 0;
            const a_atoms = (e8m0 & 16) != 0;
            const k_blocks = k / scale_group;
            const residual_ptr: [*]allowzero addrspace(.global) const Chunk = @ptrFromInt(residual);
            const act: epilogue.Activation = @fromBackingInt(@intCast(activation));
            const single_k_chunk = (k <= k_chunk);

            if (single_k_chunk) {
                loadAChunk(a, scale_a, a_stride, scale_a_rows, scale_a_blocks, a_e8m0, a_atoms, m, k, 0, tid);
            }

            var group: u32 = cta_id;
            while (group < total_groups) : (group += grid_x) {
                const n_base = group * 8;
                const b_row = n_base + warp_id;
                const b_tile_row: u64 = (b_row / scale_group) * @as(u64, scale_b_rows);
                var sums: [max_m]f32 = @splat(0);

                var k_base: u32 = 0;
                while (k_base < k) : (k_base += k_chunk) {
                    if (!single_k_chunk) {
                        loadAChunk(a, scale_a, a_stride, scale_a_rows, scale_a_blocks, a_e8m0, a_atoms, m, k, k_base, tid);
                    }
                    const b_row_ptr = b + @as(u64, b_row) * b_stride + k_base + lane * 16;
                    const rem_k = @min(k_chunk, k - k_base);
                    const full_pairs = rem_k / 1024;
                    var s: u32 = 0;
                    while (s < full_pairs * 2) : (s += 2) {
                        const b0 = loadGlobalCsV4(b_row_ptr + @as(u64, s) * 512);
                        const b1 = loadGlobalCsV4(b_row_ptr + @as(u64, s + 1) * 512);
                        const lb0 = s * 4 + lane_blk;
                        const lb1 = (s + 1) * 4 + lane_blk;
                        const blk0 = k_base / scale_group + lb0;
                        const blk1 = k_base / scale_group + lb1;
                        const sb0: f32 = if (block_scales)
                            loadScale(scale_b, b_tile_row + @as(u64, blk0) * scale_b_blocks, b_e8m0)
                        else
                            1.0;
                        const sb1: f32 = if (block_scales)
                            loadScale(scale_b, b_tile_row + @as(u64, blk1) * scale_b_blocks, b_e8m0)
                        else
                            1.0;
                        accumChunk512(&sums, b0, s, lb0, sb0, lane, m);
                        accumChunk512(&sums, b1, s + 1, lb1, sb1, lane, m);
                    }
                    while (s < chunks_per_k_chunk) : (s += 1) {
                        const k_off = k_base + s * 512 + lane * 16;
                        if (k_off < k) {
                            const bv = loadGlobalCsV4(b_row_ptr + @as(u64, s) * 512);
                            const lb = s * 4 + lane_blk;
                            const blk = k_base / scale_group + lb;
                            const sb: f32 = if (block_scales)
                                if (blk < k_blocks)
                                    loadScale(scale_b, b_tile_row + @as(u64, blk) * scale_b_blocks, b_e8m0)
                                else
                                    0.0
                            else
                                1.0;
                            accumChunk512(&sums, bv, s, lb, sb, lane, m);
                        }
                    }
                    if (!single_k_chunk) {
                        nvptx.barrierSyncAligned(.work_group, null);
                    }
                }

                const sb_row: f32 = if (!block_scales)
                    loadRowwiseScale(scale_b, b_row, scale_b_rows)
                else
                    1.0;
                inline for (0..max_m) |r| {
                    if (r < m) {
                        var acc = sums[r];
                        acc += warp_functions.shuffleXor(acc, 16);
                        acc += warp_functions.shuffleXor(acc, 8);
                        acc += warp_functions.shuffleXor(acc, 4);
                        acc += warp_functions.shuffleXor(acc, 2);
                        acc += warp_functions.shuffleXor(acc, 1);
                        if (lane == 0) {
                            if (!block_scales) {
                                const sa_row = loadRowwiseScale(scale_a, @as(u32, r), scale_a_rows);
                                acc *= sa_row * sb_row;
                            }
                            out_smem[r][warp_id] = acc;
                        }
                    }
                }
                nvptx.barrierSyncAligned(.work_group, null);
                if (tid < m) {
                    const r = tid;
                    var vals: [8]f32 = undefined;
                    inline for (0..8) |c| {
                        var v = out_smem[r][c];
                        if (bias != 0) {
                            const b_words: [*]addrspace(.global) const u16 = @ptrFromInt(bias);
                            v += bf16.toF32(b_words[n_base + c]);
                        }
                        vals[c] = v;
                    }
                    var chunk = bf16.packChunk(vals);
                    switch (act) {
                        inline else => |a_tag| chunk = activateChunk(a_tag, chunk),
                    }
                    if (residual != 0) {
                        chunk = epilogue.addChunk(
                            chunk,
                            residual_ptr[(@as(u64, r) * residual_stride + n_base) / 8],
                        );
                    }
                    storeChunk(out, (@as(u64, r) * out_stride + n_base) / 8, chunk);
                }
                nvptx.barrierSyncAligned(.work_group, null);
            }
        }
    };
}
