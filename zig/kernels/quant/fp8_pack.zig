//! The kernels write the FP8 packs of `zig_cu_kernels.packs` by the rules of the reference
//! quantizers in `tests/pack_references.py`. A work item loads 16 consecutive values of a row with
//! 16-byte loads and stores their 16 E4M3 codes with one 16-byte store.

const std = @import("std");
const nvptx = std.nvptx;
const math = nvptx.math;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const fp8 = hw_base.fp8;
const fp8_pack_math = hw_base.fp8_pack;
const pair = hw_base.pair;
const configurations = configs.ops.fp8_pack;

const Element = configurations.Element;
const ScaleFormat = configurations.ScaleFormat;
const Words = @Vector(4, u32);
const Codes8 = @Vector(2, u32);
const F32x4 = @Vector(4, f32);
const Values = [chunk_values]f32;
const chunk_values = configurations.chunk_values;
const threads = configurations.threads;
const column_threads = configurations.column_threads;
const warps = threads / 32;
const tile = configurations.tile;
const atom_rows = 128;
const mxfp8_block = 32;
const atom_blocks = 4;
const atom_bytes = 512;
const kernel_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = threads },
} };
const column_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = column_threads },
    .min_work_groups_per_sm = 3,
} };

inline fn maxMagnitudesBf16x2(a: u32, b: u32) u32 {
    nvptx.require("max.NaN.xorsign.abs.bf16x2", .{ .ptx = 72, .sm = .{ .base = 86 }, .threads = .thread });
    return asm ("max.NaN.xorsign.abs.bf16x2 %[d], %[a], %[b];"
        : [d] "=r" (-> u32),
        : [a] "r" (a),
          [b] "r" (b),
    );
}

inline fn loadWordsCs(ptr: [*]addrspace(.global) const Words, index: u64) Words {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    asm volatile ("ld.global.cs.v4.u32 {%[r0], %[r1], %[r2], %[r3]}, [%[p]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [p] "l" (ptr + index),
        : .{ .memory = true });
    return .{ r0, r1, r2, r3 };
}

inline fn barWarpSync() void {
    asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });
}

inline fn shuffleXorU32(x: u32, mask: u32) u32 {
    const clamp: nvptx.ShuffleClamp = .{ .clamp = 31, .segment_mask = 0 };
    return nvptx.shflSync(.bfly, u32, x, mask, clamp, .all);
}

inline fn shuffleXorF32(x: f32, mask: u32) f32 {
    const clamp: nvptx.ShuffleClamp = .{ .clamp = 31, .segment_mask = 0 };
    return nvptx.shflSync(.bfly, f32, x, mask, clamp, .all);
}

inline fn load(
    comptime element: Element,
    input: [*]addrspace(.global) const Words,
    first: u64,
) Values {
    var values: Values = undefined;
    switch (element) {
        .bf16 => inline for (0..2) |half| {
            const eight = bf16.unpackChunk(input[first / 8 + half]);
            inline for (0..8) |i| values[half * 8 + i] = eight[i];
        },
        .f32 => inline for (0..4) |quarter| {
            const words = input[first / 4 + quarter];
            inline for (0..4) |i| values[quarter * 4 + i] = @bitCast(words[i]);
        },
    }
    return values;
}

inline fn amaxOfTwoBf16Chunks(w0: Words, w1: Words) f32 {
    const m0 = maxMagnitudesBf16x2(maxMagnitudesBf16x2(w0[0], w0[1]), maxMagnitudesBf16x2(w0[2], w0[3]));
    const m1 = maxMagnitudesBf16x2(maxMagnitudesBf16x2(w1[0], w1[1]), maxMagnitudesBf16x2(w1[2], w1[3]));
    var m = maxMagnitudesBf16x2(m0, m1);
    m = maxMagnitudesBf16x2(m, (m >> 16) | (m << 16));
    return @bitCast(m & 0x7fff_0000);
}

/// Divides values whose magnitudes are bounded by `448 * scale` with exact rounding, avoiding
/// the per-element unbounded overflow check.
inline fn dividedCodesBounded(divisor: fp8.Divisor, values: Values) Words {
    var pairs: [chunk_values / 2]pair.Pair = undefined;
    inline for (&pairs, 0..) |*p, index| p.* = .{ values[2 * index], values[2 * index + 1] };
    const quotients = divisor.divideAll(chunk_values / 2, pairs);
    var flat: Values = undefined;
    inline for (quotients, 0..) |q, index| {
        flat[2 * index] = q[0];
        flat[2 * index + 1] = q[1];
    }
    return codesOf(flat);
}

const codesOf = fp8_pack_math.codesOf;
const scaledCodes = fp8_pack_math.scaledCodes;
const e8m0Of = fp8_pack_math.e8m0Of;
const Scaling = fp8_pack_math.Scaling;
const rowScale = fp8_pack_math.rowScale;

/// Each matrix of the input holds `rows` rows of `width` values, and `block` values of a row
/// share a scale. The scale atoms cover `scale_width` columns, and a block outside the input gets
/// the scale of zero values, or 0 with `fill_padding`.
pub fn BlockQuantizer(
    comptime element: Element,
    comptime block: u32,
    comptime format: ScaleFormat,
    comptime fill_padding: bool,
) type {
    return struct {
        const lanes = block / chunk_values;

        pub fn kernel(
            input: [*]addrspace(.global) const Words,
            codes: [*]addrspace(.global) Words,
            scales: [*]addrspace(.global) fp8.Scale(format),
            rows: u32,
            width: u32,
            code_rows: u32,
            code_width: u32,
            scale_width: u32,
        ) callconv(kernel_convention) void {
            const scale_rows = std.mem.alignForward(u32, rows, atom_rows);
            const chunks_per_row = scale_width / chunk_values;
            const matrix: u64 = @workGroupId(1);
            const i = @workGroupId(0) * threads + @workItemId(0);
            const row = i / chunks_per_row;
            const column = (i % chunks_per_row) * chunk_values;
            const inside = row < rows and column < width;
            var values: Values = @splat(0);
            var local_amax: f32 = 0;
            if (inside) {
                const first = (matrix * rows + row) * width + column;
                switch (element) {
                    .bf16 => {
                        const w0 = input[first / 8];
                        const w1 = input[first / 8 + 1];
                        local_amax = amaxOfTwoBf16Chunks(w0, w1);
                        const e0 = bf16.unpackChunk(w0);
                        const e1 = bf16.unpackChunk(w1);
                        inline for (0..8) |k| {
                            values[k] = e0[k];
                            values[8 + k] = e1[k];
                        }
                    },
                    .f32 => {
                        values = load(.f32, input, first);
                        local_amax = fp8.amaxOf(values);
                    },
                }
            }
            const amax = fp8.maxNanOverLanes(local_amax, lanes);
            const scaling: Scaling(format) = .init(amax);
            if (row < code_rows and column < code_width) {
                codes[((matrix * code_rows + row) * code_width + column) / chunk_values] =
                    scaledCodes(values, scaling.factor);
            }
            const blocks_per_row = scale_width / block;
            if (format == .e8m0) {
                const byte: u32 = if (fill_padding and !inside) 0 else scaling.scale;
                const s01 = byte | (shuffleXorU32(byte, lanes) << 8);
                const s0123 = s01 | (shuffleXorU32(s01, 2 * lanes) << 16);
                if (row >= scale_rows or i % (atom_blocks * lanes) != 0) return;
                const block_index = column / block;
                const atom = (row / atom_rows) * (blocks_per_row / atom_blocks) +
                    block_index / atom_blocks;
                const offset = atom * atom_bytes + (row % 32) * 16 +
                    (row % atom_rows) / 32 * atom_blocks + block_index % atom_blocks;
                const scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(scales));
                scales_u32[(matrix * scale_rows * blocks_per_row + offset) / 4] = s0123;
            } else {
                if (row >= scale_rows or i % lanes != 0) return;
                const block_index = column / block;
                const atom = (row / atom_rows) * (blocks_per_row / atom_blocks) +
                    block_index / atom_blocks;
                const offset = atom * atom_bytes + (row % 32) * 16 +
                    (row % atom_rows) / 32 * atom_blocks + block_index % atom_blocks;
                scales[matrix * scale_rows * blocks_per_row + offset] =
                    if (fill_padding and !inside) 0 else scaling.scale;
            }
        }
    };
}

/// Work group `(j, i)` quantizes tile `(i, j)` and writes its scale to
/// `scales[i * scale_width + j]`, or writes 0 there when column `128 * j` lies outside the matrix.
pub fn TileQuantizer(comptime element: Element, comptime format: ScaleFormat) type {
    return struct {
        const chunks_per_row = tile / chunk_values;
        const rows_per_pass = threads / chunks_per_row;
        const passes = tile / rows_per_pass;
        var partials: [warps]f32 addrspace(.shared) = undefined;

        pub fn kernel(
            input: [*]addrspace(.global) const Words,
            codes: [*]addrspace(.global) Words,
            scales: [*]addrspace(.global) fp8.Scale(format),
            width: u32,
            scale_width: u32,
        ) callconv(kernel_convention) void {
            const tid = @workItemId(0);
            const tile_column = @workGroupId(0);
            const tile_row = @workGroupId(1);
            const scale_index = @as(u64, tile_row) * scale_width + tile_column;
            if (tile_column * tile >= width) {
                if (tid == 0) scales[scale_index] = 0;
                return;
            }
            const first_row = tile_row * tile + tid / chunks_per_row;
            const column = tile_column * tile + (tid % chunks_per_row) * chunk_values;
            var values: [passes]Values = undefined;
            var amax: f32 = 0;
            inline for (&values, 0..) |*pass_values, pass| {
                const row = first_row + pass * rows_per_pass;
                pass_values.* = load(element, input, @as(u64, row) * width + column);
                amax = fp8.maxNan(amax, fp8.amaxOf(pass_values.*));
            }
            amax = fp8.maxNanOverLanes(amax, 32);
            if (tid % 32 == 0) partials[tid / 32] = amax;
            nvptx.barrierSyncAligned(.work_group, null);
            inline for (0..warps) |w| amax = fp8.maxNan(amax, partials[w]);
            const scaling: Scaling(format) = .init(amax);
            inline for (values, 0..) |pass_values, pass| {
                const row = first_row + pass * rows_per_pass;
                codes[(@as(u64, row) * width + column) / chunk_values] =
                    scaledCodes(pass_values, scaling.factor);
            }
            if (tid == 0) scales[scale_index] = scaling.scale;
        }
    };
}

/// A warp quantizes a row with the scale of `rowScale`.
pub fn RowQuantizer(comptime element: Element) type {
    return struct {
        pub fn kernel(
            input: [*]addrspace(.global) const Words,
            codes: [*]addrspace(.global) Words,
            scales: [*]addrspace(.global) f32,
            rows: u32,
            width: u32,
        ) callconv(kernel_convention) void {
            @setEvalBranchQuota(10_000);
            const row = @workGroupId(0) * warps + @workItemId(0) / 32;
            const lane = @workItemId(0) % 32;
            if (row >= rows) return;
            const chunks = width / chunk_values;
            const first = @as(u64, row) * width;
            var amax: f32 = 0;
            var chunk = lane;
            while (chunk < chunks) : (chunk += 32) {
                amax = fp8.maxNan(
                    amax,
                    fp8.amaxOf(load(element, input, first + chunk * chunk_values)),
                );
            }
            amax = fp8.maxNanOverLanes(amax, 32);
            const scale = rowScale(element, amax);
            const divisor: fp8.Divisor = .init(scale);
            chunk = lane;
            while (chunk < chunks) : (chunk += 32) {
                const values = load(element, input, first + chunk * chunk_values);
                codes[first / chunk_values + chunk] = dividedCodesBounded(divisor, values);
            }
            if (lane == 0) scales[row] = scale;
        }
    };
}

/// A work group of `thread_count` threads quantizes a row of at most `thread_count * max_chunks`
/// 16-element chunks. For `max_chunks == 1` and 512-aligned widths, each warp issues 512B-contiguous
/// `.cs` loads, repacks in 2–4 KiB SMEM via `bar.warp.sync`, and issues 512B-contiguous 16B stores.
pub fn HeldRowQuantizer(
    comptime element: Element,
    comptime thread_count: u32,
    comptime max_chunks: u32,
) type {
    return struct {
        const local_warps = thread_count / 32;
        const held_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
            .required_work_group_size = .{ .x = thread_count },
        } };
        var partials: [local_warps]f32 addrspace(.shared) = undefined;
        var smem_codes: [if (max_chunks == 1) local_warps else 0][32]Words align(16) addrspace(.shared) = undefined;

        pub fn kernel(
            input: [*]addrspace(.global) const Words,
            codes: [*]addrspace(.global) Words,
            scales: [*]addrspace(.global) f32,
            width: u32,
        ) callconv(held_convention) void {
            @setEvalBranchQuota(20_000);
            const tid = @workItemId(0);
            const row = @workGroupId(0);

            if (max_chunks == 1 and (width % 512) == 0) {
                const local_warp = tid / 32;
                const lane = tid % 32;
                const warps_needed = width / 512;
                const active = local_warp < warps_needed;
                var amax: f32 = 0;

                switch (element) {
                    .f32 => {
                        var held: [4]Words = undefined;
                        if (active) {
                            const row_v4 = @as(u64, row) * (width / 4) + local_warp * 128 + lane;
                            inline for (0..4) |q| held[q] = loadWordsCs(input, row_v4 + q * 32);
                            inline for (0..4) |q| {
                                const f0: f32 = @bitCast(held[q][0]);
                                const f1: f32 = @bitCast(held[q][1]);
                                const f2: f32 = @bitCast(held[q][2]);
                                const f3: f32 = @bitCast(held[q][3]);
                                amax = fp8.maxNan(amax, fp8.maxNan(
                                    fp8.maxNan(@abs(f0), @abs(f1)),
                                    fp8.maxNan(@abs(f2), @abs(f3)),
                                ));
                            }
                        }
                        amax = fp8.maxNanOverLanes(amax, 32);
                        if (lane == 0) partials[local_warp] = amax;
                        nvptx.barrierSyncAligned(.work_group, null);
                        inline for (0..local_warps) |w| amax = fp8.maxNan(amax, partials[w]);
                        const scale = rowScale(.f32, amax);
                        const inv_scale = math.rcpF32(.nearest_even, false, scale);
                        if (active) {
                            const smem_u32: *addrspace(.shared) [local_warps][128]u32 = @ptrCast(@alignCast(&smem_codes));
                            inline for (0..4) |q| {
                                const f0: f32 = @bitCast(held[q][0]);
                                const f1: f32 = @bitCast(held[q][1]);
                                const f2: f32 = @bitCast(held[q][2]);
                                const f3: f32 = @bitCast(held[q][3]);
                                smem_u32[local_warp][q * 32 + lane] = @backingInt(nvptx.E4m3x4.fromF32(
                                    mul(f0, inv_scale),
                                    mul(f1, inv_scale),
                                    mul(f2, inv_scale),
                                    mul(f3, inv_scale),
                                ));
                            }
                            barWarpSync();
                            codes[@as(u64, row) * (width / 16) + local_warp * 32 + lane] =
                                smem_codes[local_warp][lane];
                        }
                        if (tid == 0) scales[row] = scale;
                    },
                    .bf16 => {
                        var held: [2]Words = undefined;
                        if (active) {
                            const row_v4 = @as(u64, row) * (width / 8) + local_warp * 64 + lane;
                            held[0] = loadWordsCs(input, row_v4);
                            held[1] = loadWordsCs(input, row_v4 + 32);
                            amax = amaxOfTwoBf16Chunks(held[0], held[1]);
                        }
                        amax = fp8.maxNanOverLanes(amax, 32);
                        if (lane == 0) partials[local_warp] = amax;
                        nvptx.barrierSyncAligned(.work_group, null);
                        inline for (0..local_warps) |w| amax = fp8.maxNan(amax, partials[w]);
                        const scale = rowScale(.bf16, amax);
                        const inv_scale = math.rcpF32(.nearest_even, false, scale);
                        if (active) {
                            const smem_v2: *addrspace(.shared) [local_warps][64]Codes8 = @ptrCast(@alignCast(&smem_codes));
                            smem_v2[local_warp][lane] = pack8UniformF32(bf16.unpackChunk(held[0]), inv_scale);
                            smem_v2[local_warp][32 + lane] = pack8UniformF32(bf16.unpackChunk(held[1]), inv_scale);
                            barWarpSync();
                            codes[@as(u64, row) * (width / 16) + local_warp * 32 + lane] =
                                smem_codes[local_warp][lane];
                        }
                        if (tid == 0) scales[row] = scale;
                    },
                }
                return;
            }

            const chunks = width / chunk_values;
            const first = @as(u64, row) * width;
            var amax: f32 = 0;

            switch (element) {
                .bf16 => {
                    var held: [max_chunks][2]Words = undefined;
                    inline for (&held, 0..) |*slot, k| {
                        const chunk = tid + k * thread_count;
                        if (chunk < chunks) {
                            const base = (first + chunk * chunk_values) / 8;
                            slot[0] = input[base];
                            slot[1] = input[base + 1];
                            amax = fp8.maxNan(amax, amaxOfTwoBf16Chunks(slot[0], slot[1]));
                        }
                    }
                    amax = fp8.maxNanOverLanes(amax, 32);
                    if (tid % 32 == 0) partials[tid / 32] = amax;
                    nvptx.barrierSyncAligned(.work_group, null);
                    inline for (0..local_warps) |w| amax = fp8.maxNan(amax, partials[w]);
                    const scale = rowScale(.bf16, amax);
                    const inv_scale = math.rcpF32(.nearest_even, false, scale);
                    inline for (held, 0..) |slot, k| {
                        const chunk = tid + k * thread_count;
                        if (chunk < chunks) {
                            var values: Values = undefined;
                            const e0 = bf16.unpackChunk(slot[0]);
                            const e1 = bf16.unpackChunk(slot[1]);
                            inline for (0..8) |i| {
                                values[i] = e0[i];
                                values[8 + i] = e1[i];
                            }
                            codes[first / chunk_values + chunk] = scaledCodes(values, inv_scale);
                        }
                    }
                    if (tid == 0) scales[row] = scale;
                },
                .f32 => {
                    var held: [max_chunks][4]Words = undefined;
                    inline for (&held, 0..) |*slot, k| {
                        const chunk = tid + k * thread_count;
                        if (chunk < chunks) {
                            const base = (first + chunk * chunk_values) / 4;
                            inline for (0..4) |q| slot[q] = input[base + q];
                        }
                    }
                    inline for (held, 0..) |slot, k| {
                        const chunk = tid + k * thread_count;
                        if (chunk < chunks) {
                            inline for (0..4) |q| {
                                const f0: f32 = @bitCast(slot[q][0]);
                                const f1: f32 = @bitCast(slot[q][1]);
                                const f2: f32 = @bitCast(slot[q][2]);
                                const f3: f32 = @bitCast(slot[q][3]);
                                amax = fp8.maxNan(amax, fp8.maxNan(
                                    fp8.maxNan(@abs(f0), @abs(f1)),
                                    fp8.maxNan(@abs(f2), @abs(f3)),
                                ));
                            }
                        }
                    }
                    amax = fp8.maxNanOverLanes(amax, 32);
                    if (tid % 32 == 0) partials[tid / 32] = amax;
                    nvptx.barrierSyncAligned(.work_group, null);
                    inline for (0..local_warps) |w| amax = fp8.maxNan(amax, partials[w]);
                    const scale = rowScale(.f32, amax);
                    const inv_scale = math.rcpF32(.nearest_even, false, scale);
                    inline for (held, 0..) |slot, k| {
                        const chunk = tid + k * thread_count;
                        if (chunk < chunks) {
                            var out: Words = undefined;
                            inline for (0..4) |q| {
                                const f0: f32 = @bitCast(slot[q][0]);
                                const f1: f32 = @bitCast(slot[q][1]);
                                const f2: f32 = @bitCast(slot[q][2]);
                                const f3: f32 = @bitCast(slot[q][3]);
                                out[q] = @backingInt(nvptx.E4m3x4.fromF32(
                                    mul(f0, inv_scale),
                                    mul(f1, inv_scale),
                                    mul(f2, inv_scale),
                                    mul(f3, inv_scale),
                                ));
                            }
                            codes[first / chunk_values + chunk] = out;
                        }
                    }
                    if (tid == 0) scales[row] = scale;
                },
            }
        }
    };
}

fn PairWord(comptime element: Element) type {
    return switch (element) {
        .bf16 => u32,
        .f32 => @Vector(2, u32),
    };
}

inline fn mul(a: f32, b: f32) f32 {
    return math.mulF32(.nearest_even, .{}, a, b);
}

inline fn pack8UniformF32(vals: [8]f32, factor: f32) Codes8 {
    return .{
        @backingInt(nvptx.E4m3x4.fromF32(
            mul(vals[0], factor),
            mul(vals[1], factor),
            mul(vals[2], factor),
            mul(vals[3], factor),
        )),
        @backingInt(nvptx.E4m3x4.fromF32(
            mul(vals[4], factor),
            mul(vals[5], factor),
            mul(vals[6], factor),
            mul(vals[7], factor),
        )),
    };
}

inline fn pack8PerColF32(vals: [8]f32, f_lo: F32x4, f_hi: F32x4) Codes8 {
    return .{
        @backingInt(nvptx.E4m3x4.fromF32(
            mul(vals[0], f_lo[0]),
            mul(vals[1], f_lo[1]),
            mul(vals[2], f_lo[2]),
            mul(vals[3], f_lo[3]),
        )),
        @backingInt(nvptx.E4m3x4.fromF32(
            mul(vals[4], f_hi[0]),
            mul(vals[5], f_hi[1]),
            mul(vals[6], f_hi[2]),
            mul(vals[7], f_hi[3]),
        )),
    };
}

inline fn warpReduceCol2Bf16(chunk: Words) Words {
    var out: Words = undefined;
    inline for (0..4) |w| {
        const v = chunk[w];
        out[w] = maxMagnitudesBf16x2(v, shuffleXorU32(v, 16));
    }
    return out;
}

inline fn atomOffset(atom: u64, row: u32, block_index: u32) u64 {
    return atom * atom_bytes + (row % 32) * 16 + (row % atom_rows) / 32 * atom_blocks +
        block_index % atom_blocks;
}

/// CTA `(col_atom, row_block)` quantizes a 32x128 tile with 512 threads (8 cols/thread, 16
/// threads/row) into the columnwise MXFP8 pack and, with `rowwise`, also the rowwise MXFP8 pack.
/// Achieves 128-bit input loads, full 128-byte aligned cacheline stores, 4-byte packed rowwise
/// scale stores, and bitwise exactness at 100% occupancy.
pub fn ColumnQuantizer(comptime element: Element, comptime rowwise: bool) type {
    return struct {
        const Word = PairWord(element);
        var smem_bf16_amax: [if (element == .bf16) 16 else 0][64]u32 align(16) addrspace(.shared) = undefined;
        var smem_f32_amax: [if (element == .f32) 16 else 0][128]f32 align(16) addrspace(.shared) = undefined;
        var smem_col_factor: [128]f32 align(16) addrspace(.shared) = undefined;

        pub fn kernel(
            input: [*]addrspace(.global) const Word,
            row_codes: [*]addrspace(.global) u16,
            row_scales: [*]addrspace(.global) u8,
            column_codes: [*]addrspace(.global) u16,
            column_scales: [*]addrspace(.global) u8,
            rows: u32,
            width: u32,
            code_width: u32,
        ) callconv(column_convention) void {
            @setEvalBranchQuota(20_000);
            const col_base = @workGroupId(0) * atom_rows;
            const row_block = @workGroupId(1);
            const first_row = row_block * mxfp8_block;
            const tid = @workItemId(0);
            const warp = tid / 32;
            const lane = tid % 32;
            const r = tid / 16;
            const c8 = tid % 16;
            const row = first_row + r;
            const col = col_base + c8 * 8;
            const atoms_per_row = code_width / atom_rows;

            if (first_row >= rows) {
                if (rowwise and c8 == 0) {
                    const row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(row_scales));
                    const b0 = col_base / mxfp8_block;
                    const atom = @as(u64, row / atom_rows) * atoms_per_row + b0 / atom_blocks;
                    row_scales_u32[atomOffset(atom, row, b0) / 4] = 0x7f7f_7f7f;
                }
                if (tid < 64) {
                    const c = col_base + tid * 2;
                    const atom = @as(u64, row_block / atom_blocks) * atoms_per_row + c / atom_rows;
                    column_scales[atomOffset(atom, c, row_block)] = 127;
                    column_scales[atomOffset(atom, c + 1, row_block)] = 127;
                }
                return;
            }

            const input_v4: [*]addrspace(.global) const Words = @ptrCast(@alignCast(input));
            const row_codes_v2: [*]addrspace(.global) Codes8 = @ptrCast(@alignCast(row_codes));
            const col_codes_v2: [*]addrspace(.global) Codes8 = @ptrCast(@alignCast(column_codes));
            const factor_v4: *addrspace(.shared) [32]F32x4 = @ptrCast(@alignCast(&smem_col_factor));

            switch (element) {
                .bf16 => {
                    var chunk: Words = @splat(0);
                    if (row < rows and col < width) {
                        chunk = loadWordsCs(input_v4, (@as(u64, row) * width + col) / 8);
                    }
                    if (rowwise) {
                        const r_amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(chunk), 4);
                        const r_scaling: Scaling(.e8m0) = .init(r_amax);
                        if (row < rows) {
                            row_codes_v2[(@as(u64, row) * code_width + col) / 8] =
                                pack8UniformF32(bf16.unpackChunk(chunk), r_scaling.factor);
                        }
                        const s0: u32 = r_scaling.scale;
                        const s01 = s0 | (shuffleXorU32(s0, 4) << 8);
                        const s0123 = s01 | (shuffleXorU32(s01, 8) << 16);
                        if (c8 == 0) {
                            const row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(row_scales));
                            const b0 = col_base / mxfp8_block;
                            const atom = @as(u64, row / atom_rows) * atoms_per_row + b0 / atom_blocks;
                            row_scales_u32[atomOffset(atom, row, b0) / 4] = s0123;
                        }
                    }

                    const warp_amax = warpReduceCol2Bf16(chunk);
                    if (lane < 16) {
                        const amax_v4: *addrspace(.shared) [16][16]Words = @ptrCast(@alignCast(&smem_bf16_amax));
                        amax_v4[warp][lane] = warp_amax;
                    }
                    nvptx.barrierSyncAligned(.work_group, null);

                    if (tid < 64) {
                        var m = smem_bf16_amax[0][tid];
                        inline for (1..16) |g| {
                            m = maxMagnitudesBf16x2(m, smem_bf16_amax[g][tid]);
                        }
                        const a0: f32 = @bitCast((m << 16) & 0x7fff_0000);
                        const a1: f32 = @bitCast(m & 0x7fff_0000);
                        const s0: Scaling(.e8m0) = .init(a0);
                        const s1: Scaling(.e8m0) = .init(a1);
                        smem_col_factor[tid * 2] = s0.factor;
                        smem_col_factor[tid * 2 + 1] = s1.factor;
                        const c = col_base + tid * 2;
                        const atom = @as(u64, row_block / atom_blocks) * atoms_per_row + c / atom_rows;
                        column_scales[atomOffset(atom, c, row_block)] = s0.scale;
                        column_scales[atomOffset(atom, c + 1, row_block)] = s1.scale;
                    }
                    nvptx.barrierSyncAligned(.work_group, null);

                    if (row < rows) {
                        col_codes_v2[(@as(u64, row) * code_width + col) / 8] =
                            pack8PerColF32(bf16.unpackChunk(chunk), factor_v4[c8 * 2], factor_v4[c8 * 2 + 1]);
                    }
                },
                .f32 => {
                    var vals: [8]f32 = @splat(0);
                    if (row < rows and col < width) {
                        const base = (@as(u64, row) * width + col) / 4;
                        const w0 = loadWordsCs(input_v4, base);
                        const w1 = loadWordsCs(input_v4, base + 1);
                        inline for (0..4) |k| {
                            vals[k] = @bitCast(w0[k]);
                            vals[4 + k] = @bitCast(w1[k]);
                        }
                    }
                    if (rowwise) {
                        const r_amax = fp8.maxNanOverLanes(fp8.amaxOf(vals), 4);
                        const r_scaling: Scaling(.e8m0) = .init(r_amax);
                        if (row < rows) {
                            row_codes_v2[(@as(u64, row) * code_width + col) / 8] =
                                pack8UniformF32(vals, r_scaling.factor);
                        }
                        const s0: u32 = r_scaling.scale;
                        const s01 = s0 | (shuffleXorU32(s0, 4) << 8);
                        const s0123 = s01 | (shuffleXorU32(s01, 8) << 16);
                        if (c8 == 0) {
                            const row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(row_scales));
                            const b0 = col_base / mxfp8_block;
                            const atom = @as(u64, row / atom_rows) * atoms_per_row + b0 / atom_blocks;
                            row_scales_u32[atomOffset(atom, row, b0) / 4] = s0123;
                        }
                    }

                    var amax8: [8]f32 = undefined;
                    inline for (&amax8, vals) |*dst, v| {
                        const av = @abs(v);
                        dst.* = fp8.maxNan(av, shuffleXorF32(av, 16));
                    }
                    if (lane < 16) {
                        const amax_v4: *addrspace(.shared) [16][32]F32x4 = @ptrCast(@alignCast(&smem_f32_amax));
                        amax_v4[warp][lane * 2] = .{ amax8[0], amax8[1], amax8[2], amax8[3] };
                        amax_v4[warp][lane * 2 + 1] = .{ amax8[4], amax8[5], amax8[6], amax8[7] };
                    }
                    nvptx.barrierSyncAligned(.work_group, null);

                    if (tid < 128) {
                        var m = smem_f32_amax[0][tid];
                        inline for (1..16) |g| {
                            m = fp8.maxNan(m, smem_f32_amax[g][tid]);
                        }
                        const s: Scaling(.e8m0) = .init(m);
                        smem_col_factor[tid] = s.factor;
                        const c = col_base + tid;
                        const atom = @as(u64, row_block / atom_blocks) * atoms_per_row + c / atom_rows;
                        column_scales[atomOffset(atom, c, row_block)] = s.scale;
                    }
                    nvptx.barrierSyncAligned(.work_group, null);

                    if (row < rows) {
                        col_codes_v2[(@as(u64, row) * code_width + col) / 8] =
                            pack8PerColF32(vals, factor_v4[c8 * 2], factor_v4[c8 * 2 + 1]);
                    }
                },
            }
        }
    };
}
