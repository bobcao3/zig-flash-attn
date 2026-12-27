//! Swizzled-scale FP8 / MXFP8 quantizer kernels.
//! On Blackwell (`arch.has_vec256`), uses 256-bit streaming global loads (`LDG.E.NA.256`) for
//! 100% sector utilization; on Ada (`arch.sm < 90`) and FP32 inputs, uses warp-contiguous
//! multi-pass streaming loads + register/SMEM repacking for 100% sector utilization and aligned
//! 128-bit streaming code stores (`STG.E.EF.128`).

const std = @import("std");
const nvptx = std.nvptx;
const math = nvptx.math;
const configs = @import("configs");
const hw_base = @import("hw_base");
const arch = hw_base.arch;
const bf16 = hw_base.bf16;
const fp8 = hw_base.fp8;
const fp8_swizzled = hw_base.fp8.swizzled;
const pair = hw_base.pair;
const vec256 = hw_base.vec256;
const warp = hw_base.warp;
const configurations = configs.ops.quantize_fp8_swizzled;

const Element = configurations.Element;
const ScaleFormat = configurations.ScaleFormat;
const Words = @Vector(4, u32);
const Codes8 = fp8.Codes;
const F32x4 = @Vector(4, f32);
const Values = [chunk_values]f32;
const chunk_values = configurations.chunk_values;
const threads = configurations.threads;
const column_threads = configurations.column_threads;
const warps = threads / 32;
const tile = configurations.tile;
const atom_rows = fp8_swizzled.atom_rows;
const mxfp8_block = 32;
const atom_blocks = fp8_swizzled.atom_blocks;
const kernel_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = threads },
} };

/// Streaming load caching for 32-byte pairs: bypass L1 for single 256-bit loads on Blackwell,
/// and use L1 evict-first on earlier architectures so the second 128-bit load hits L1.
const pair_load_caching: nvptx.cache.LoadCaching = .{
    .l1_eviction_priority = if (arch.has_vec256) .no_allocate else .evict_first,
};

inline fn loadStreaming128(ptr: *addrspace(.global) const Words) Words {
    if (comptime arch.prefer_l2_evict_first) {
        const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);
        return nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, ptr, evict_first);
    }
    return nvptx.cache.load(.{ .l1_eviction_priority = .no_allocate }, ptr);
}

inline fn loadStreamingPair(
    comptime caching: nvptx.cache.LoadCaching,
    ptr: [*]addrspace(.global) const Words,
    aligned32: bool,
) vec256.Pair {
    if (comptime arch.prefer_l2_evict_first) {
        const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);
        return vec256.loadWithPolicy(caching, ptr, evict_first, aligned32);
    }
    return vec256.load(caching, ptr, aligned32);
}

inline fn loadF32Values16(
    input: [*]addrspace(.global) const Words,
    first: u64,
    aligned32: bool,
) Values {
    const p0 = loadStreamingPair(pair_load_caching, input + first / 4, aligned32);
    const p1 = loadStreamingPair(pair_load_caching, input + first / 4 + 2, aligned32);
    var values: Values = undefined;
    inline for (0..4) |i| {
        values[i] = @bitCast(p0[0][i]);
        values[4 + i] = @bitCast(p0[1][i]);
        values[8 + i] = @bitCast(p1[0][i]);
        values[12 + i] = @bitCast(p1[1][i]);
    }
    return values;
}

inline fn loadValues16(
    comptime element: Element,
    input: [*]addrspace(.global) const Words,
    first: u64,
    aligned32: bool,
) Values {
    return switch (element) {
        .bf16 => blk: {
            const p = loadStreamingPair(pair_load_caching, input + first / 8, aligned32);
            const e0 = bf16.unpackChunk(p[0]);
            const e1 = bf16.unpackChunk(p[1]);
            var values: Values = undefined;
            inline for (0..8) |i| {
                values[i] = e0[i];
                values[8 + i] = e1[i];
            }
            break :blk values;
        },
        .f32 => loadF32Values16(input, first, aligned32),
    };
}

inline fn repack4x4To16(lane: u32, c: [4]u32) Words {
    const src = (lane & 7) * 4;
    var out: Words = undefined;
    inline for (0..4) |e| {
        const lane_idx = src + @as(u32, e);
        const v0 = warp.shuffleIdx(c[0], lane_idx);
        const v1 = warp.shuffleIdx(c[1], lane_idx);
        const v2 = warp.shuffleIdx(c[2], lane_idx);
        const v3 = warp.shuffleIdx(c[3], lane_idx);
        const lo = if ((lane & 8) == 0) v0 else v1;
        const hi = if ((lane & 8) == 0) v2 else v3;
        out[e] = if (lane < 16) lo else hi;
    }
    return out;
}

/// Each matrix of the input holds `rows` rows of `width` values, and `block` values of a row
/// share a scale. The scale atoms cover `scale_width` columns, and a block outside the input gets
/// the scale of zero values. The grid covers whole scale atoms, including all padding.
pub fn BlockQuantizer(
    comptime element: Element,
    comptime block: u32,
    comptime format: ScaleFormat,
) type {
    return struct {
        // On HBM Blackwell (sm_100/103/110), 32 elements/thread emits 2x LDG.256 + 1x STG.256
        // and fits 4096x2048 into a single wave across 148 SMs; on 188-SM sm_120 (GDDR7),
        // 16 elements/thread avoids the 5.45-CTA/SM wave tail.
        const wide_bf16 = arch.has_f32x2 and element == .bf16;
        const thread_values: u32 = if (wide_bf16) 32 else chunk_values;
        const lanes = block / thread_values;
        const block_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
            .required_work_group_size = .{ .x = threads },
            .max_registers_per_work_item = if (arch.has_f32x2 and element == .bf16) 32 else null,
        } };

        inline fn storeTwoPassScales(
            scales: [*]addrspace(.global) fp8.Scale(format),
            matrix: u64,
            row: u32,
            scale_rows: u32,
            warp_col: u32,
            lane: u32,
            blocks_per_row: u32,
            atoms_per_row: u32,
            s0: fp8.Scale(format),
            s1: fp8.Scale(format),
        ) void {
            if (block == mxfp8_block) {
                const q0 = fp8_swizzled.packE8m0Quad(s0, 4);
                const q1 = fp8_swizzled.packE8m0Quad(s1, 4);
                if (row >= scale_rows or (lane & 15) != 0) return;
                const scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(scales));
                const base_block = warp_col / mxfp8_block + lane / 4;
                const off0 = fp8_swizzled.atomIndex(row, base_block, atoms_per_row);
                const off1 = fp8_swizzled.atomIndex(row, base_block + 8, atoms_per_row);
                const mat_off = matrix * scale_rows * blocks_per_row;
                nvptx.cache.store(.{ .operator = .cache_streaming }, &scales_u32[(mat_off + off0) / 4], q0);
                nvptx.cache.store(.{ .operator = .cache_streaming }, &scales_u32[(mat_off + off1) / 4], q1);
            } else {
                const s0_32: u32 = if (format == .e8m0) s0 else @bitCast(s0);
                const s1_32: u32 = if (format == .e8m0) s1 else @bitCast(s1);
                const b1_32 = warp.shuffleXor(s0_32, 16);
                const b3_32 = warp.shuffleXor(s1_32, 16);
                if (row >= scale_rows or lane != 0) return;
                const offset = fp8_swizzled.atomIndex(row, warp_col / block, atoms_per_row);
                const mat_off = matrix * scale_rows * blocks_per_row + offset;
                if (format == .e8m0) {
                    const scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(scales));
                    const word = s0_32 | (b1_32 << 8) | (s1_32 << 16) | (b3_32 << 24);
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &scales_u32[mat_off / 4], word);
                } else {
                    const quads: [*]addrspace(.global) @Vector(4, f32) = @ptrCast(@alignCast(scales));
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &quads[mat_off / 4], .{
                        s0, @bitCast(b1_32), s1, @bitCast(b3_32),
                    });
                }
            }
        }

        pub fn kernel(
            input: [*]addrspace(.global) const Words,
            codes: [*]addrspace(.global) Words,
            scales: [*]addrspace(.global) fp8.Scale(format),
            rows: u32,
            width: u32,
            code_rows: u32,
            code_width: u32,
            scale_width: u32,
        ) callconv(block_convention) void {
            const scale_rows = std.mem.alignForward(u32, rows, atom_rows);
            const chunks_per_row = scale_width / thread_values;
            const blocks_per_row = scale_width / block;
            const atoms_per_row = blocks_per_row / atom_blocks;
            const matrix: u64 = @workGroupId(1);
            const i = @workGroupId(0) * threads + @workItemId(0);
            const aligned32 = (@intFromPtr(input) & 31) == 0;
            const use_warp_contiguous = (arch.sm < 90 or element == .f32);
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);

            // Blackwell BF16 wide path: 32 elements/thread via 2x LDG.E.NA.ENL2.256 +
            // 1x STG.E.EF.256 (0 amax shuffles for MXFP8, halves CTA count into 1 wave).
            if (comptime wide_bf16) {
                const row = i / chunks_per_row;
                const column = (i % chunks_per_row) * 32;
                const inside0 = row < rows and column < width;
                const inside1 = row < rows and column + 16 < width;
                const first = (matrix * rows + row) * width + column;
                const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);
                const w0: vec256.Pair = if (inside0)
                    vec256.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, input + first / 8, evict_first, aligned32)
                else
                    .{ @splat(0), @splat(0) };
                const w1: vec256.Pair = if (inside1)
                    vec256.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, input + first / 8 + 2, evict_first, aligned32)
                else
                    .{ @splat(0), @splat(0) };
                const local_amax = fp8.maxNan(
                    fp8.amaxOfTwoBf16Chunks(w0[0], w0[1]),
                    fp8.amaxOfTwoBf16Chunks(w1[0], w1[1]),
                );
                const amax = if (lanes > 1) fp8.maxNanOverLanes(local_amax, lanes) else local_amax;
                const scaling: fp8_swizzled.Scaling(format) = .init(amax);
                if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                if (row < code_rows and column < code_width) {
                    const c0 = fp8_swizzled.quantizeBf16Chunk(format, w0[0], scaling);
                    const c1 = fp8_swizzled.quantizeBf16Chunk(format, w0[1], scaling);
                    const out0: Words = .{ c0[0], c0[1], c1[0], c1[1] };
                    const dst = ((matrix * code_rows + row) * code_width + column) / chunk_values;
                    if (column + 16 < code_width) {
                        const c2 = fp8_swizzled.quantizeBf16Chunk(format, w1[0], scaling);
                        const c3 = fp8_swizzled.quantizeBf16Chunk(format, w1[1], scaling);
                        const out1: Words = .{ c2[0], c2[1], c3[0], c3[1] };
                        const codes_aligned32 = ((@intFromPtr(codes) & 31) == 0) and ((code_width & 31) == 0);
                        vec256.store(.{ .operator = .cache_streaming }, codes + dst, .{ out0, out1 }, codes_aligned32);
                    } else {
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[dst], out0);
                    }
                }
                const out_scale: fp8.Scale(format) =
                    if (block == tile and !inside0) fp8_swizzled.paddingScale(format) else scaling.scale;
                const offset = fp8_swizzled.atomIndex(row, column / block, atoms_per_row);
                if (row < scale_rows) {
                    fp8_swizzled.storeScale(format, lanes, scales, i, matrix * scale_rows * blocks_per_row + offset, out_scale);
                }
                return;
            }

            // Warp-contiguous multi-pass path: 100% sector utilization on Ada BF16 (sm < 90)
            // and all FP32 architectures, repacked via warp shuffles into 16B STG.E.EF.128.
            // Hopper BF16 stays on the direct L1-coalesced path (REG<=32, zero shuffle ALU);
            // Blackwell BF16 uses single 256-bit LDG.E.NA.256 (100% util, REG<=32).
            if (use_warp_contiguous and (chunks_per_row % 32) == 0) {
                const lane = @workItemId(0) % 32;
                const warp_i = i & ~@as(u32, 31);
                const row = warp_i / chunks_per_row;
                const warp_col = (warp_i % chunks_per_row) * chunk_values;
                const row_base = (matrix * rows + row) * width;

                if (element == .bf16 or arch.has_vec256) {
                    const pass_lanes = block / 8;
                    var pass_codes: [2]Codes8 = undefined;
                    var pass_scales: [2]fp8.Scale(format) = undefined;
                    inline for (0..2) |pass| {
                        const col = warp_col + @as(u32, pass) * 256 + lane * 8;
                        const inside = row < rows and col < width;
                        switch (element) {
                            .bf16 => {
                                const w: Words = if (inside)
                                    loadStreaming128(&input[(row_base + col) / 8])
                                else
                                    @splat(0);
                                const amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(w), pass_lanes);
                                const scaling: fp8_swizzled.Scaling(format) = .init(amax);
                                pass_codes[pass] = fp8_swizzled.quantizeBf16Chunk(format, w, scaling);
                                pass_scales[pass] = if (block == tile and !inside) fp8_swizzled.paddingScale(format) else scaling.scale;
                            },
                            .f32 => {
                                var vals: [8]f32 = @splat(0);
                                if (inside) {
                                    const p = loadStreamingPair(.{ .l1_eviction_priority = .no_allocate }, input + (row_base + col) / 4, aligned32);
                                    inline for (0..4) |k| {
                                        vals[k] = @bitCast(p[0][k]);
                                        vals[4 + k] = @bitCast(p[1][k]);
                                    }
                                }
                                const amax = fp8.maxNanOverLanes(fp8.amaxOf(vals), pass_lanes);
                                const scaling: fp8_swizzled.Scaling(format) = .init(amax);
                                pass_codes[pass] = fp8_swizzled.scaledCodes8(vals, scaling.factor);
                                pass_scales[pass] = if (block == tile and !inside) fp8_swizzled.paddingScale(format) else scaling.scale;
                            },
                        }
                    }
                    const out_codes = fp8_swizzled.repack2x8To16(lane, pass_codes[0], pass_codes[1]);
                    if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                    if (row < code_rows and warp_col + lane * chunk_values < code_width) {
                        const dst = ((matrix * code_rows + row) * code_width + warp_col) / chunk_values + lane;
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[dst], out_codes);
                    }
                    storeTwoPassScales(
                        scales,
                        matrix,
                        row,
                        scale_rows,
                        warp_col,
                        lane,
                        blocks_per_row,
                        atoms_per_row,
                        pass_scales[0],
                        pass_scales[1],
                    );
                    return;
                } else {
                    const pass_lanes = block / 4;
                    var pass_codes: [4]u32 = undefined;
                    var pass_scales: [4]fp8.Scale(format) = undefined;
                    inline for (0..4) |pass| {
                        const col = warp_col + @as(u32, pass) * 128 + lane * 4;
                        const inside = row < rows and col < width;
                        var vals: [4]f32 = @splat(0);
                        if (inside) {
                            const w = loadStreaming128(&input[(row_base + col) / 4]);
                            inline for (0..4) |k| vals[k] = @bitCast(w[k]);
                        }
                        const amax = fp8.maxNanOverLanes(fp8.amaxOf(vals), pass_lanes);
                        const scaling: fp8_swizzled.Scaling(format) = .init(amax);
                        pass_codes[pass] = fp8_swizzled.scaledCodes4(vals, scaling.factor);
                        pass_scales[pass] = if (block == tile and !inside) fp8_swizzled.paddingScale(format) else scaling.scale;
                    }
                    const out_codes = repack4x4To16(lane, pass_codes);
                    if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                    if (row < code_rows and warp_col + lane * chunk_values < code_width) {
                        const dst = ((matrix * code_rows + row) * code_width + warp_col) / chunk_values + lane;
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[dst], out_codes);
                    }
                    const mat_off = matrix * scale_rows * blocks_per_row;
                    if (block == mxfp8_block) {
                        var quads: [4]u32 = undefined;
                        inline for (0..4) |pass| quads[pass] = fp8_swizzled.packE8m0Quad(pass_scales[pass], 8);
                        if (row >= scale_rows or lane != 0) return;
                        const scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(scales));
                        inline for (0..4) |pass| {
                            const off = fp8_swizzled.atomIndex(row, warp_col / mxfp8_block + @as(u32, pass) * 4, atoms_per_row);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &scales_u32[(mat_off + off) / 4], quads[pass]);
                        }
                    } else {
                        if (row >= scale_rows or lane != 0) return;
                        const offset = fp8_swizzled.atomIndex(row, warp_col / block, atoms_per_row);
                        if (format == .e8m0) {
                            const scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(scales));
                            const word = @as(u32, pass_scales[0]) | (@as(u32, pass_scales[1]) << 8) |
                                (@as(u32, pass_scales[2]) << 16) | (@as(u32, pass_scales[3]) << 24);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &scales_u32[(mat_off + offset) / 4], word);
                        } else {
                            const quads: [*]addrspace(.global) @Vector(4, f32) = @ptrCast(@alignCast(scales));
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &quads[(mat_off + offset) / 4], .{
                                pass_scales[0], pass_scales[1], pass_scales[2], pass_scales[3],
                            });
                        }
                    }
                    return;
                }
            }

            // Direct path: 1x LDG.E.NA.256 (100% util, REG<=32) for Blackwell BF16,
            // L1-coalesced evict_first for Hopper BF16, and small-width fallback.
            const row = i / chunks_per_row;
            const column = (i % chunks_per_row) * chunk_values;
            const inside = row < rows and column < width;
            var values: if (element == .f32) Values else void = if (element == .f32) @splat(0) else {};
            var words: if (element == .bf16) vec256.Pair else void = if (element == .bf16) .{ @splat(0), @splat(0) } else {};
            var local_amax: f32 = 0;
            if (inside) {
                const first = (matrix * rows + row) * width + column;
                switch (element) {
                    .bf16 => {
                        words = loadStreamingPair(pair_load_caching, input + first / 8, aligned32);
                        local_amax = fp8.amaxOfTwoBf16Chunks(words[0], words[1]);
                    },
                    .f32 => {
                        values = loadF32Values16(input, first, aligned32);
                        local_amax = fp8.amaxOf(values);
                    },
                }
            }
            const amax = fp8.maxNanOverLanes(local_amax, lanes);
            const scaling: fp8_swizzled.Scaling(format) = .init(amax);
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            if (row < code_rows and column < code_width) {
                const out_codes: Words = switch (element) {
                    .bf16 => blk: {
                        const a = fp8_swizzled.quantizeBf16Chunk(format, words[0], scaling);
                        const b = fp8_swizzled.quantizeBf16Chunk(format, words[1], scaling);
                        break :blk .{ a[0], a[1], b[0], b[1] };
                    },
                    .f32 => fp8_swizzled.scaledCodes(values, scaling.factor),
                };
                nvptx.cache.store(
                    .{ .operator = .cache_streaming },
                    &codes[((matrix * code_rows + row) * code_width + column) / chunk_values],
                    out_codes,
                );
            }
            const out_scale: fp8.Scale(format) =
                if (block == tile and !inside) fp8_swizzled.paddingScale(format) else scaling.scale;
            const offset = fp8_swizzled.atomIndex(row, column / block, atoms_per_row);
            if (row < scale_rows) {
                fp8_swizzled.storeScale(format, lanes, scales, i, matrix * scale_rows * blocks_per_row + offset, out_scale);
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

        inline fn tileScaling(tid: u32, local_amax: f32) fp8_swizzled.Scaling(format) {
            var amax = fp8.maxNanOverLanes(local_amax, 32);
            if (tid % 32 == 0) partials[tid / 32] = amax;
            nvptx.barrierSyncAligned(.work_group, null);
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            inline for (0..warps) |w| amax = fp8.maxNan(amax, partials[w]);
            return .init(amax);
        }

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
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
            if (tile_column * tile >= width) {
                if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                if (tid == 0) scales[scale_index] = 0;
                return;
            }
            const first_row = tile_row * tile + tid / chunks_per_row;
            const column = tile_column * tile + (tid % chunks_per_row) * chunk_values;
            const aligned32 = (@intFromPtr(input) & 31) == 0;
            var amax: f32 = 0;
            switch (element) {
                .bf16 => {
                    var held: [passes]vec256.Pair = undefined;
                    inline for (&held, 0..) |*slot, pass| {
                        const row = first_row + pass * rows_per_pass;
                        const base = (@as(u64, row) * width + column) / 8;
                        slot.* = loadStreamingPair(pair_load_caching, input + base, aligned32);
                        amax = fp8.maxNan(amax, fp8.amaxOfTwoBf16Chunks(slot[0], slot[1]));
                    }
                    const scaling = tileScaling(tid, amax);
                    inline for (held, 0..) |slot, pass| {
                        const row = first_row + pass * rows_per_pass;
                        const c0 = fp8_swizzled.quantizeBf16Chunk(format, slot[0], scaling);
                        const c1 = fp8_swizzled.quantizeBf16Chunk(format, slot[1], scaling);
                        nvptx.cache.store(
                            .{ .operator = .cache_streaming },
                            &codes[(@as(u64, row) * width + column) / chunk_values],
                            .{ c0[0], c0[1], c1[0], c1[1] },
                        );
                    }
                    if (tid == 0) scales[scale_index] = scaling.scale;
                },
                .f32 => {
                    var values: [passes]Values = undefined;
                    inline for (&values, 0..) |*pass_values, pass| {
                        const row = first_row + pass * rows_per_pass;
                        pass_values.* = loadF32Values16(input, @as(u64, row) * width + column, aligned32);
                        amax = fp8.maxNan(amax, fp8.amaxOf(pass_values.*));
                    }
                    const scaling = tileScaling(tid, amax);
                    inline for (values, 0..) |pass_values, pass| {
                        const row = first_row + pass * rows_per_pass;
                        nvptx.cache.store(
                            .{ .operator = .cache_streaming },
                            &codes[(@as(u64, row) * width + column) / chunk_values],
                            fp8_swizzled.scaledCodes(pass_values, scaling.factor),
                        );
                    }
                    if (tid == 0) scales[scale_index] = scaling.scale;
                },
            }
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
            const aligned32 = (@intFromPtr(input) & 31) == 0;
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
            var amax: f32 = 0;
            var chunk = lane;
            switch (element) {
                .bf16 => {
                    var max_words: Words = @splat(0);
                    while (chunk < chunks) : (chunk += 32) {
                        const base = (first + chunk * chunk_values) / 8;
                        const p = loadStreamingPair(pair_load_caching, input + base, aligned32);
                        inline for (0..4) |k| {
                            max_words[k] = fp8.maxMagnitudes(max_words[k], fp8.maxMagnitudes(p[0][k], p[1][k]));
                        }
                    }
                    amax = fp8.amaxOfBf16(max_words);
                },
                .f32 => {
                    while (chunk < chunks) : (chunk += 32) {
                        amax = fp8.maxNan(
                            amax,
                            fp8.amaxOf(loadF32Values16(input, first + chunk * chunk_values, aligned32)),
                        );
                    }
                },
            }
            amax = fp8.maxNanOverLanes(amax, 32);
            const scale = fp8_swizzled.rowScale(element, amax);
            const divisor: fp8.Divisor = .init(scale);
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            chunk = lane;
            while (chunk < chunks) : (chunk += 32) {
                const values = loadValues16(element, input, first + chunk * chunk_values, aligned32);
                nvptx.cache.store(
                    .{ .operator = .cache_streaming },
                    &codes[first / chunk_values + chunk],
                    fp8_swizzled.dividedCodesBounded(divisor, values),
                );
            }
            if (lane == 0) scales[row] = scale;
        }
    };
}

/// A work group of `thread_count` threads quantizes a row of at most `thread_count * max_chunks`
/// 16-element chunks. Uses 256-bit streaming loads on Blackwell BF16 (100% util, zero SMEM) and
/// 512B/1024B-contiguous warp loads + SMEM repack for 512-aligned widths on Ada/Hopper BF16 and
/// all FP32 architectures (across all `max_chunks`, including `rowwise_held`).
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
        var smem_codes: [if (!(element == .bf16 and arch.has_vec256)) local_warps else 0][32]Words align(16) addrspace(.shared) = undefined;

        pub fn kernel(
            input: [*]addrspace(.global) const Words,
            codes: [*]addrspace(.global) Words,
            scales: [*]addrspace(.global) f32,
            width: u32,
        ) callconv(held_convention) void {
            @setEvalBranchQuota(20_000);
            const tid = @workItemId(0);
            const row = @workGroupId(0);
            const aligned32 = (@intFromPtr(input) & 31) == 0;
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);

            if (comptime !(element == .bf16 and arch.has_vec256)) {
                if ((width % 512) == 0) {
                    const local_warp = tid / 32;
                    const lane = tid % 32;
                    const warps_needed = width / 512;
                    var amax: f32 = 0;

                    switch (element) {
                        .f32 => {
                            var held: [max_chunks][4]Words = undefined;
                            inline for (&held, 0..) |*slot, k| {
                                const warp_tile = @as(u32, k) * local_warps + local_warp;
                                if (warp_tile < warps_needed) {
                                    if (comptime arch.has_vec256) {
                                        const row_v4 = @as(u64, row) * (width / 4) + @as(u64, warp_tile) * 128 + lane * 2;
                                        const p0 = loadStreamingPair(.{ .l1_eviction_priority = .no_allocate }, input + row_v4, aligned32);
                                        const p1 = loadStreamingPair(.{ .l1_eviction_priority = .no_allocate }, input + row_v4 + 64, aligned32);
                                        slot[0] = p0[0];
                                        slot[1] = p0[1];
                                        slot[2] = p1[0];
                                        slot[3] = p1[1];
                                    } else {
                                        const row_v4 = @as(u64, row) * (width / 4) + @as(u64, warp_tile) * 128 + lane;
                                        inline for (0..4) |q| {
                                            slot[q] = loadStreaming128(&input[row_v4 + q * 32]);
                                        }
                                    }
                                    inline for (0..4) |q| {
                                        amax = fp8.maxNan(amax, fp8.amaxOf(@as([4]f32, @bitCast(slot[q]))));
                                    }
                                }
                            }
                            amax = fp8.maxNanOverLanes(amax, 32);
                            if (lane == 0) partials[local_warp] = amax;
                            nvptx.barrierSyncAligned(.work_group, null);
                            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                            inline for (0..local_warps) |w| amax = fp8.maxNan(amax, partials[w]);
                            const scale = fp8_swizzled.rowScale(.f32, amax);
                            const inv_scale = math.rcpF32(.nearest_even, false, scale);
                            inline for (held, 0..) |slot, k| {
                                const warp_tile = @as(u32, k) * local_warps + local_warp;
                                if (warp_tile < warps_needed) {
                                    if (comptime arch.has_vec256) {
                                        const smem_v2: *addrspace(.shared) [local_warps][64]Codes8 = @ptrCast(@alignCast(&smem_codes));
                                        var v0: [8]f32 = undefined;
                                        var v1: [8]f32 = undefined;
                                        inline for (0..4) |e| {
                                            v0[e] = @bitCast(slot[0][e]);
                                            v0[4 + e] = @bitCast(slot[1][e]);
                                            v1[e] = @bitCast(slot[2][e]);
                                            v1[4 + e] = @bitCast(slot[3][e]);
                                        }
                                        smem_v2[local_warp][lane] = fp8_swizzled.scaledCodes8(v0, inv_scale);
                                        smem_v2[local_warp][32 + lane] = fp8_swizzled.scaledCodes8(v1, inv_scale);
                                    } else {
                                        const smem_u32: *addrspace(.shared) [local_warps][128]u32 = @ptrCast(@alignCast(&smem_codes));
                                        inline for (0..4) |q| {
                                            smem_u32[local_warp][q * 32 + lane] = fp8_swizzled.scaledCodes4(.{
                                                @bitCast(slot[q][0]),
                                                @bitCast(slot[q][1]),
                                                @bitCast(slot[q][2]),
                                                @bitCast(slot[q][3]),
                                            }, inv_scale);
                                        }
                                    }
                                    nvptx.barWarpSync(.all);
                                    nvptx.cache.store(
                                        .{ .operator = .cache_streaming },
                                        &codes[@as(u64, row) * (width / 16) + @as(u64, warp_tile) * 32 + lane],
                                        smem_codes[local_warp][lane],
                                    );
                                    if (k + 1 < max_chunks) nvptx.barWarpSync(.all);
                                }
                            }
                            if (tid == 0) scales[row] = scale;
                        },
                        .bf16 => {
                            var held: [max_chunks][2]Words = undefined;
                            inline for (&held, 0..) |*slot, k| {
                                const warp_tile = @as(u32, k) * local_warps + local_warp;
                                if (warp_tile < warps_needed) {
                                    const row_v4 = @as(u64, row) * (width / 8) + @as(u64, warp_tile) * 64 + lane;
                                    slot[0] = loadStreaming128(&input[row_v4]);
                                    slot[1] = loadStreaming128(&input[row_v4 + 32]);
                                    amax = fp8.maxNan(amax, fp8.amaxOfTwoBf16Chunks(slot[0], slot[1]));
                                }
                            }
                            amax = fp8.maxNanOverLanes(amax, 32);
                            if (lane == 0) partials[local_warp] = amax;
                            nvptx.barrierSyncAligned(.work_group, null);
                            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                            inline for (0..local_warps) |w| amax = fp8.maxNan(amax, partials[w]);
                            const scale = fp8_swizzled.rowScale(.bf16, amax);
                            const inv_scale = math.rcpF32(.nearest_even, false, scale);
                            inline for (held, 0..) |slot, k| {
                                const warp_tile = @as(u32, k) * local_warps + local_warp;
                                if (warp_tile < warps_needed) {
                                    const smem_v2: *addrspace(.shared) [local_warps][64]Codes8 = @ptrCast(@alignCast(&smem_codes));
                                    smem_v2[local_warp][lane] = fp8_swizzled.scaledCodes8(bf16.unpackChunk(slot[0]), inv_scale);
                                    smem_v2[local_warp][32 + lane] = fp8_swizzled.scaledCodes8(bf16.unpackChunk(slot[1]), inv_scale);
                                    nvptx.barWarpSync(.all);
                                    nvptx.cache.store(
                                        .{ .operator = .cache_streaming },
                                        &codes[@as(u64, row) * (width / 16) + @as(u64, warp_tile) * 32 + lane],
                                        smem_codes[local_warp][lane],
                                    );
                                    if (k + 1 < max_chunks) nvptx.barWarpSync(.all);
                                }
                            }
                            if (tid == 0) scales[row] = scale;
                        },
                    }
                    return;
                }
            }

            const chunks = width / chunk_values;
            const first = @as(u64, row) * width;
            var amax: f32 = 0;

            switch (element) {
                .bf16 => {
                    var held: [max_chunks]vec256.Pair = undefined;
                    inline for (&held, 0..) |*slot, k| {
                        const chunk = tid + k * thread_count;
                        if (chunk < chunks) {
                            const base = (first + chunk * chunk_values) / 8;
                            slot.* = loadStreamingPair(pair_load_caching, input + base, aligned32);
                            amax = fp8.maxNan(amax, fp8.amaxOfTwoBf16Chunks(slot[0], slot[1]));
                        }
                    }
                    amax = fp8.maxNanOverLanes(amax, 32);
                    if (tid % 32 == 0) partials[tid / 32] = amax;
                    nvptx.barrierSyncAligned(.work_group, null);
                    if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                    inline for (0..local_warps) |w| amax = fp8.maxNan(amax, partials[w]);
                    const scale = fp8_swizzled.rowScale(.bf16, amax);
                    const inv_scale = math.rcpF32(.nearest_even, false, scale);
                    inline for (held, 0..) |slot, k| {
                        const chunk = tid + k * thread_count;
                        if (chunk < chunks) {
                            const c0 = fp8_swizzled.scaledCodes8(bf16.unpackChunk(slot[0]), inv_scale);
                            const c1 = fp8_swizzled.scaledCodes8(bf16.unpackChunk(slot[1]), inv_scale);
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &codes[first / chunk_values + chunk],
                                .{ c0[0], c0[1], c1[0], c1[1] },
                            );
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
                            const p0 = loadStreamingPair(pair_load_caching, input + base, aligned32);
                            const p1 = loadStreamingPair(pair_load_caching, input + base + 2, aligned32);
                            slot[0] = p0[0];
                            slot[1] = p0[1];
                            slot[2] = p1[0];
                            slot[3] = p1[1];
                        }
                    }
                    inline for (held, 0..) |slot, k| {
                        const chunk = tid + k * thread_count;
                        if (chunk < chunks) {
                            inline for (0..4) |q| {
                                amax = fp8.maxNan(amax, fp8.amaxOf(@as([4]f32, @bitCast(slot[q]))));
                            }
                        }
                    }
                    amax = fp8.maxNanOverLanes(amax, 32);
                    if (tid % 32 == 0) partials[tid / 32] = amax;
                    nvptx.barrierSyncAligned(.work_group, null);
                    if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                    inline for (0..local_warps) |w| amax = fp8.maxNan(amax, partials[w]);
                    const scale = fp8_swizzled.rowScale(.f32, amax);
                    const inv_scale = math.rcpF32(.nearest_even, false, scale);
                    inline for (held, 0..) |slot, k| {
                        const chunk = tid + k * thread_count;
                        if (chunk < chunks) {
                            var out: Words = undefined;
                            inline for (0..4) |q| {
                                out[q] = fp8_swizzled.scaledCodes4(.{
                                    @bitCast(slot[q][0]),
                                    @bitCast(slot[q][1]),
                                    @bitCast(slot[q][2]),
                                    @bitCast(slot[q][3]),
                                }, inv_scale);
                            }
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[first / chunk_values + chunk], out);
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

/// CTA `(col_atom, row_block)` quantizes a 32x128 tile with 256 threads (8 warps, 4 rows/warp,
/// 8 threads/row, 16 cols/thread) into the columnwise MXFP8 pack and, with `rowwise`, also the
/// rowwise MXFP8 pack. Emits 256-bit Blackwell input loads, 128-bit streaming code stores,
/// 4-row warp reduction (2 KiB BF16 SMEM), and 1-warp 1-way `LDS.64` column reduction.
pub fn ColumnQuantizer(comptime element: Element, comptime rowwise: bool) type {
    return struct {
        const Word = PairWord(element);
        const use_mixed_col = element == .bf16 and bf16.mixed_fma;
        // Ada (sm < 90): striped 8+8 (BF16) / 4+4+4+4 (F32) for 128B contiguous LDG.E.NA.ENL2.128.
        // Hopper (sm_90a): contiguous 16 cols/lane with L1::evict_first + STG.E.EF.128.
        // Blackwell (sm_100+): contiguous 16 cols/lane with LDG.E.NA.ENL2.256 + STG.E.EF.128.
        const striped = arch.sm < 90;
        const col_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
            .required_work_group_size = .{ .x = column_threads },
            .min_work_groups_per_sm = 4,
            .max_registers_per_work_item = if (arch.has_f32x2 and element == .bf16)
                32
            else if (arch.sm < 90 and element == .bf16)
                40
            else
                null,
        } };
        // [8 warps][2 halves][8 col16-slots] with `c16 ^ (half * 4)` swizzle -> 1-way on STS.128 and LDS.64.
        var smem_bf16_amax: [if (element == .bf16) 8 else 0][2][8]Words align(16) addrspace(.shared) = undefined;
        // [8 warps][4 quarters][8 col16-slots] with `c16 ^ (q * 2)` swizzle -> 1-way on STS.128 and LDS.128.
        var smem_f32_amax: [if (element == .f32) 8 else 0][4][8]F32x4 align(16) addrspace(.shared) = undefined;
        var smem_col_factor: [if (!use_mixed_col) 4 else 0][8]F32x4 align(16) addrspace(.shared) = undefined;
        var smem_col_factor_bf16: [if (use_mixed_col) 2 else 0][8]Words align(16) addrspace(.shared) = undefined;

        pub fn kernel(
            input: [*]addrspace(.global) const Word,
            row_codes: [*]addrspace(.global) u16,
            row_scales: [*]addrspace(.global) u8,
            column_codes: [*]addrspace(.global) u16,
            column_scales: [*]addrspace(.global) u8,
            rows: u32,
            width: u32,
            code_width: u32,
        ) callconv(col_convention) void {
            @setEvalBranchQuota(20_000);
            const col_base = @workGroupId(0) * atom_rows;
            const row_block = @workGroupId(1);
            const first_row = row_block * mxfp8_block;
            const tid = @workItemId(0);
            const warp_id = tid / 32;
            const lane = tid % 32;
            const r = tid / 8;
            const c16 = tid % 8;
            const row = first_row + r;
            const col = col_base + c16 * 16;
            const atoms_per_row = code_width / atom_rows;

            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);

            if (first_row >= rows) {
                if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                if (rowwise and c16 == 0) {
                    const row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(row_scales));
                    nvptx.cache.store(
                        .{ .operator = .cache_streaming },
                        &row_scales_u32[fp8_swizzled.atomIndex(row, col_base / mxfp8_block, atoms_per_row) / 4],
                        0x7f7f_7f7f,
                    );
                }
                if (tid < 32) {
                    const base_c = col_base + tid * 4;
                    const atom = @as(u64, row_block / atom_blocks) * atoms_per_row + base_c / atom_rows;
                    inline for (0..4) |k| {
                        column_scales[fp8_swizzled.atomOffset(atom, base_c + @as(u32, k), row_block)] = 127;
                    }
                }
                return;
            }

            const input_v4: [*]addrspace(.global) const Words = @ptrCast(@alignCast(input));
            const row_codes_v4: [*]addrspace(.global) Words = @ptrCast(@alignCast(row_codes));
            const col_codes_v4: [*]addrspace(.global) Words = @ptrCast(@alignCast(column_codes));
            const aligned32 = (@intFromPtr(input_v4) & 31) == 0;

            switch (element) {
                .bf16 => {
                    var p: vec256.Pair = .{ @splat(0), @splat(0) };
                    if (comptime !striped) {
                        if (row < rows and col < width) {
                            p = loadStreamingPair(pair_load_caching, input_v4 + (@as(u64, row) * width + col) / 8, aligned32);
                        }
                        if (rowwise) {
                            const r_amax = fp8.maxNanOverLanes(fp8.amaxOfTwoBf16Chunks(p[0], p[1]), 2);
                            const r_scaling: fp8_swizzled.Scaling(.e8m0) = .init(r_amax);
                            if (row < rows) {
                                const c0 = fp8_swizzled.quantizeBf16Chunk(.e8m0, p[0], r_scaling);
                                const c1 = fp8_swizzled.quantizeBf16Chunk(.e8m0, p[1], r_scaling);
                                nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &row_codes_v4[(@as(u64, row) * code_width + col) / 16],
                                    .{ c0[0], c0[1], c1[0], c1[1] },
                                );
                            }
                            const s0123 = fp8_swizzled.packE8m0Quad(r_scaling.scale, 2);
                            if (c16 == 0) {
                                const row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(row_scales));
                                nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &row_scales_u32[fp8_swizzled.atomIndex(row, col_base / mxfp8_block, atoms_per_row) / 4],
                                    s0123,
                                );
                            }
                        }
                    } else {
                        // Striped 8+8 cols/lane on sm_89: 128B contiguous LDG.E.NA.ENL2.128
                        // and 64B contiguous STG.E.EF.64 -> 100% L2 sector utilization.
                        const col0 = col_base + c16 * 8;
                        const col1 = col0 + 64;
                        if (row < rows and col0 < width) {
                            p[0] = loadStreaming128(&input_v4[(@as(u64, row) * width + col0) / 8]);
                        }
                        if (row < rows and col1 < width) {
                            p[1] = loadStreaming128(&input_v4[(@as(u64, row) * width + col1) / 8]);
                        }
                        if (rowwise) {
                            const r_sc0: fp8_swizzled.Scaling(.e8m0) = .init(fp8.maxNanOverLanes(fp8.amaxOfBf16(p[0]), 4));
                            const r_sc1: fp8_swizzled.Scaling(.e8m0) = .init(fp8.maxNanOverLanes(fp8.amaxOfBf16(p[1]), 4));
                            if (row < rows) {
                                const row_codes_v2: [*]addrspace(.global) Codes8 = @ptrCast(@alignCast(row_codes));
                                const idx0 = (@as(u64, row) * code_width + col0) / 8;
                                nvptx.cache.store(.{ .operator = .cache_streaming }, &row_codes_v2[idx0], fp8_swizzled.quantizeBf16Chunk(.e8m0, p[0], r_sc0));
                                nvptx.cache.store(.{ .operator = .cache_streaming }, &row_codes_v2[idx0 + 8], fp8_swizzled.quantizeBf16Chunk(.e8m0, p[1], r_sc1));
                            }
                            const s0: u32 = r_sc0.scale;
                            const s1 = warp.shuffleXor(s0, 4);
                            const s2: u32 = r_sc1.scale;
                            const s3 = warp.shuffleXor(s2, 4);
                            if (c16 == 0) {
                                const row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(row_scales));
                                nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &row_scales_u32[fp8_swizzled.atomIndex(row, col_base / mxfp8_block, atoms_per_row) / 4],
                                    s0 | (s1 << 8) | (s2 << 16) | (s3 << 24),
                                );
                            }
                        }
                    }

                    const wm0 = fp8.warpReduceCol4Bf16(p[0]);
                    const wm1 = fp8.warpReduceCol4Bf16(p[1]);
                    if (lane < 8) {
                        smem_bf16_amax[warp_id][0][lane] = wm0;
                        smem_bf16_amax[warp_id][1][lane ^ 4] = wm1;
                    }
                    nvptx.barrierSyncAligned(.work_group, null);

                    // 1 warp reduces all 128 columns via 8x 1-way LDS.64 (4 columns/thread).
                    if (tid < 32) {
                        const col_c16 = if (comptime !striped) tid / 4 else (tid % 16) / 2;
                        const half = if (comptime !striped) (tid / 2) & 1 else tid / 16;
                        const pair_in_half = tid & 1;
                        const slot = col_c16 ^ (half * 4);
                        const amax_v2: *addrspace(.shared) [8][2][8][2]@Vector(2, u32) = @ptrCast(&smem_bf16_amax);
                        var m = amax_v2[0][half][slot][pair_in_half];
                        inline for (1..8) |g| {
                            const v = amax_v2[g][half][slot][pair_in_half];
                            m[0] = fp8.maxMagnitudes(m[0], v[0]);
                            m[1] = fp8.maxMagnitudes(m[1], v[1]);
                        }
                        const s0: fp8_swizzled.Scaling(.e8m0) = .init(@bitCast((m[0] << 16) & 0x7fff_0000));
                        const s1: fp8_swizzled.Scaling(.e8m0) = .init(@bitCast(m[0] & 0x7fff_0000));
                        const s2: fp8_swizzled.Scaling(.e8m0) = .init(@bitCast((m[1] << 16) & 0x7fff_0000));
                        const s3: fp8_swizzled.Scaling(.e8m0) = .init(@bitCast(m[1] & 0x7fff_0000));
                        if (use_mixed_col) {
                            const dst: *addrspace(.shared) [2][8][2]@Vector(2, u32) = @ptrCast(&smem_col_factor_bf16);
                            dst[half][slot][pair_in_half] = .{
                                (@as(u32, fp8.e8m0Bf16Factor(s1.scale)) << 16) | fp8.e8m0Bf16Factor(s0.scale),
                                (@as(u32, fp8.e8m0Bf16Factor(s3.scale)) << 16) | fp8.e8m0Bf16Factor(s2.scale),
                            };
                        } else {
                            const q = half * 2 + pair_in_half;
                            const f_slot = if (comptime !striped) col_c16 ^ (q * 2) else col_c16 ^ ((q & 1) * 4);
                            smem_col_factor[q][f_slot] = .{ s0.factor, s1.factor, s2.factor, s3.factor };
                        }
                        const base_c = col_base + tid * 4;
                        const atom = @as(u64, row_block / atom_blocks) * atoms_per_row + base_c / atom_rows;
                        const sc4 = [4]u8{ s0.scale, s1.scale, s2.scale, s3.scale };
                        inline for (0..4) |k| {
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &column_scales[fp8_swizzled.atomOffset(atom, base_c + @as(u32, k), row_block)],
                                sc4[k],
                            );
                        }
                    }
                    nvptx.barrierSyncAligned(.work_group, null);
                    if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);

                    if (row < rows) {
                        if (comptime !striped) {
                            const out_codes: Words = if (use_mixed_col) blk: {
                                const c0 = fp8_swizzled.quantizeBf16ChunkPerLane(p[0], smem_col_factor_bf16[0][c16]);
                                const c1 = fp8_swizzled.quantizeBf16ChunkPerLane(p[1], smem_col_factor_bf16[1][c16 ^ 4]);
                                break :blk .{ c0[0], c0[1], c1[0], c1[1] };
                            } else blk: {
                                const c0 = fp8_swizzled.scaledCodesPerLane8(
                                    bf16.unpackChunk(p[0]),
                                    smem_col_factor[0][c16],
                                    smem_col_factor[1][c16 ^ 2],
                                );
                                const c1 = fp8_swizzled.scaledCodesPerLane8(
                                    bf16.unpackChunk(p[1]),
                                    smem_col_factor[2][c16 ^ 4],
                                    smem_col_factor[3][c16 ^ 6],
                                );
                                break :blk .{ c0[0], c0[1], c1[0], c1[1] };
                            };
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &col_codes_v4[(@as(u64, row) * code_width + col) / 16],
                                out_codes,
                            );
                        } else {
                            const col0 = col_base + c16 * 8;
                            const col_codes_v2: [*]addrspace(.global) Codes8 = @ptrCast(@alignCast(column_codes));
                            const c0 = fp8_swizzled.scaledCodesPerLane8(
                                bf16.unpackChunk(p[0]),
                                smem_col_factor[0][c16],
                                smem_col_factor[1][c16 ^ 4],
                            );
                            const c1 = fp8_swizzled.scaledCodesPerLane8(
                                bf16.unpackChunk(p[1]),
                                smem_col_factor[2][c16],
                                smem_col_factor[3][c16 ^ 4],
                            );
                            const idx0 = (@as(u64, row) * code_width + col0) / 8;
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &col_codes_v2[idx0], c0);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &col_codes_v2[idx0 + 8], c1);
                        }
                    }
                },
                .f32 => {
                    var vals: Values = @splat(0);
                    if (comptime !striped) {
                        if (row < rows and col < width) {
                            vals = loadF32Values16(input_v4, @as(u64, row) * width + col, aligned32);
                        }
                        if (rowwise) {
                            const r_amax = fp8.maxNanOverLanes(fp8.amaxOf(vals), 2);
                            const r_scaling: fp8_swizzled.Scaling(.e8m0) = .init(r_amax);
                            if (row < rows) {
                                nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &row_codes_v4[(@as(u64, row) * code_width + col) / 16],
                                    fp8_swizzled.scaledCodes(vals, r_scaling.factor),
                                );
                            }
                            const s0123 = fp8_swizzled.packE8m0Quad(r_scaling.scale, 2);
                            if (c16 == 0) {
                                const row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(row_scales));
                                nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &row_scales_u32[fp8_swizzled.atomIndex(row, col_base / mxfp8_block, atoms_per_row) / 4],
                                    s0123,
                                );
                            }
                        }
                    } else {
                        // Striped 4+4+4+4 cols/lane on sm_89: 128B contiguous LDG.E.NA.ENL2.128
                        // and 32B contiguous STG.E.EF.32 -> 100% L2 sector utilization.
                        var r_scales: [4]u8 = undefined;
                        const row_codes_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(row_codes));
                        inline for (0..4) |q| {
                            const col_q = col_base + @as(u32, q) * 32 + c16 * 4;
                            var v4: [4]f32 = @splat(0);
                            if (row < rows and col_q < width) {
                                const w = loadStreaming128(&input_v4[(@as(u64, row) * width + col_q) / 4]);
                                inline for (0..4) |e| v4[e] = @bitCast(w[e]);
                            }
                            inline for (0..4) |e| vals[q * 4 + e] = v4[e];
                            if (rowwise) {
                                const amax4 = fp8.maxNan(
                                    fp8.maxNan(@abs(v4[0]), @abs(v4[1])),
                                    fp8.maxNan(@abs(v4[2]), @abs(v4[3])),
                                );
                                const r_sc: fp8_swizzled.Scaling(.e8m0) = .init(fp8.maxNanOverLanes(amax4, 8));
                                r_scales[q] = r_sc.scale;
                                if (row < rows) {
                                    nvptx.cache.store(
                                        .{ .operator = .cache_streaming },
                                        &row_codes_u32[(@as(u64, row) * code_width + col_q) / 4],
                                        fp8_swizzled.scaledCodes4(v4, r_sc.factor),
                                    );
                                }
                            }
                        }
                        if (rowwise and c16 == 0) {
                            const row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(row_scales));
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &row_scales_u32[fp8_swizzled.atomIndex(row, col_base / mxfp8_block, atoms_per_row) / 4],
                                @as(u32, r_scales[0]) | (@as(u32, r_scales[1]) << 8) | (@as(u32, r_scales[2]) << 16) | (@as(u32, r_scales[3]) << 24),
                            );
                        }
                    }

                    var amax16: [16]f32 = undefined;
                    inline for (&amax16, vals) |*dst, v| {
                        var av = @abs(v);
                        av = fp8.maxNan(av, warp.shuffleXor(av, 16));
                        av = fp8.maxNan(av, warp.shuffleXor(av, 8));
                        dst.* = av;
                    }
                    if (lane < 8) {
                        inline for (0..4) |q| {
                            smem_f32_amax[warp_id][q][lane ^ (q * 2)] = .{
                                amax16[q * 4],
                                amax16[q * 4 + 1],
                                amax16[q * 4 + 2],
                                amax16[q * 4 + 3],
                            };
                        }
                    }
                    nvptx.barrierSyncAligned(.work_group, null);

                    // 1 warp reduces 128 f32 columns via 8x 1-way LDS.128 (4 columns/thread).
                    if (tid < 32) {
                        const col_c16 = if (comptime !striped) tid / 4 else tid & 7;
                        const q = if (comptime !striped) tid & 3 else tid / 8;
                        const slot = col_c16 ^ (q * 2);
                        var m = smem_f32_amax[0][q][slot];
                        inline for (1..8) |g| {
                            const v = smem_f32_amax[g][q][slot];
                            inline for (0..4) |e| m[e] = fp8.maxNan(m[e], v[e]);
                        }
                        var factors: F32x4 = undefined;
                        var sc4: [4]u8 = undefined;
                        inline for (0..4) |e| {
                            const s: fp8_swizzled.Scaling(.e8m0) = .init(m[e]);
                            factors[e] = s.factor;
                            sc4[e] = s.scale;
                        }
                        smem_col_factor[q][slot] = factors;
                        const base_c = col_base + tid * 4;
                        const atom = @as(u64, row_block / atom_blocks) * atoms_per_row + base_c / atom_rows;
                        inline for (0..4) |k| {
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &column_scales[fp8_swizzled.atomOffset(atom, base_c + @as(u32, k), row_block)],
                                sc4[k],
                            );
                        }
                    }
                    nvptx.barrierSyncAligned(.work_group, null);
                    if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);

                    if (row < rows) {
                        if (comptime !striped) {
                            const c0 = fp8_swizzled.scaledCodesPerLane8(
                                vals[0..8].*,
                                smem_col_factor[0][c16],
                                smem_col_factor[1][c16 ^ 2],
                            );
                            const c1 = fp8_swizzled.scaledCodesPerLane8(
                                vals[8..16].*,
                                smem_col_factor[2][c16 ^ 4],
                                smem_col_factor[3][c16 ^ 6],
                            );
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &col_codes_v4[(@as(u64, row) * code_width + col) / 16],
                                .{ c0[0], c0[1], c1[0], c1[1] },
                            );
                        } else {
                            const col_codes_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(column_codes));
                            inline for (0..4) |q| {
                                const col_q = col_base + @as(u32, q) * 32 + c16 * 4;
                                const f = smem_col_factor[q][c16 ^ (q * 2)];
                                const p0 = pair.mul(.{ vals[q * 4], vals[q * 4 + 1] }, .{ f[0], f[1] });
                                const p1 = pair.mul(.{ vals[q * 4 + 2], vals[q * 4 + 3] }, .{ f[2], f[3] });
                                nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &col_codes_u32[(@as(u64, row) * code_width + col_q) / 4],
                                    @backingInt(nvptx.E4m3x4.fromF32(p0[0], p0[1], p1[0], p1[1])),
                                );
                            }
                        }
                    }
                },
            }
        }
    };
}
