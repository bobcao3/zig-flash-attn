//! The kernels compute the GLU product `h` of a BF16 matrix `Z = [lo | hi]` and quantize `h` to
//! FP8 / MXFP8 (or write BF16 `h` for the two-kernel rowwise path). On Blackwell (`arch.has_vec256`),
//! each thread issues single 256-bit streaming loads (`LDG.E.NA.256`) and stores (`STG.E.EF.256`);
//! on Ada (`arch.sm < 90`), `BlockGlu` uses 2-pass warp-contiguous 128-bit streaming loads for
//! 100% sector utilization; on Hopper (`sm_90a`), plain global loads avoid 64-bit cache policy
//! register pressure at `REG<=32`.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const arch = hw_base.arch;
const bf16 = hw_base.bf16;
const fp8 = @import("hw_fp8");
const fp8_swizzled = fp8.swizzled;
const vec256 = hw_base.vec256;
const warp = hw_base.warp;
const glu_activations = @import("glu");
const configurations = configs.glu_quantize;

const Activation = configurations.Activation;
const ScaleFormat = configurations.ScaleFormat;
const Words = @Vector(4, u32);
const Codes8 = fp8.Codes;
const chunk_values = configurations.chunk_values;
const threads = configurations.threads;
const warps = threads / 32;
const row_chunks = configurations.row_chunks;
const atom_blocks = fp8_swizzled.atom_blocks;

const pair_load_caching: nvptx.cache.LoadCaching = .{
    .l1_eviction_priority = if (arch.has_vec256) .no_allocate else .evict_first,
};

inline fn loadStreamingPair(
    input: [*]addrspace(.global) const Words,
    first: u64,
    aligned32: bool,
) vec256.Pair {
    if (comptime arch.prefer_l2_evict_first) {
        const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);
        return vec256.loadWithPolicy(pair_load_caching, input + first / 8, evict_first, aligned32);
    }
    return .{ input[first / 8], input[first / 8 + 1] };
}

inline fn activate8(
    comptime activation: Activation,
    lo_words: Words,
    hi_words: Words,
    gate_first: bool,
    limit: f32,
) Words {
    var h: Words = undefined;
    inline for (0..4) |w| {
        const lo = bf16.unpack(lo_words[w]);
        const hi = bf16.unpack(hi_words[w]);
        const up = if (gate_first) hi else lo;
        const gate = if (gate_first) lo else hi;
        h[w] = switch (activation) {
            .swiglu => glu_activations.swiglu2(up, gate, limit),
            .geglu_tanh => glu_activations.gegluTanh2(up, gate),
        };
    }
    return h;
}

inline fn isAligned32(
    z: [*]addrspace(.global) const Words,
    z_row_stride: u32,
    z_hi_offset: u64,
) bool {
    return (@intFromPtr(z) & 31) == 0 and (z_row_stride & 15) == 0 and (z_hi_offset & 15) == 0;
}

const Glu = struct {
    z: [*]addrspace(.global) const Words,
    padded: u32,
    hidden: u32,
    z_row_stride: u32,
    z_hi_offset: u64,
    gate_first: bool,
    limit: f32,

    inline fn products(
        glu: Glu,
        comptime activation: Activation,
        row: u32,
        column: u32,
        aligned32: bool,
    ) vec256.Pair {
        const row_first = @as(u64, row) * glu.z_row_stride;
        const lo = loadStreamingPair(glu.z, row_first + column, aligned32);
        const hi = loadStreamingPair(glu.z, row_first + glu.z_hi_offset + column, aligned32);
        return .{
            activate8(activation, lo[0], hi[0], glu.gate_first, glu.limit),
            activate8(activation, lo[1], hi[1], glu.gate_first, glu.limit),
        };
    }
};

/// The output has `code_width` columns, of which those past `hidden` hold zeros, and `block`
/// values of a row share a scale. The scale atoms cover `scale_width` columns and a multiple of
/// 128 rows. Only composed GEMM+GLU uses literal zero padding for block128 scales.
pub fn BlockGlu(
    comptime activation: Activation,
    comptime block: u32,
    comptime format: ScaleFormat,
) type {
    return struct {
        const lanes = block / chunk_values;

        pub fn kernel(args_wire: anytype) void {
            const z = args_wire.z;
            const codes = args_wire.codes;
            const scales = args_wire.scales;
            const rows = args_wire.rows;
            const padded = args_wire.padded;
            const hidden = args_wire.hidden;
            const zero_pad = args_wire.zero_pad;
            const scale_width = args_wire.scale_width;
            const z_row_stride = args_wire.z_row_stride;
            const z_hi_offset = args_wire.z_hi_offset;
            const gate_first = args_wire.gate_first;
            const limit = args_wire.limit;

            @setEvalBranchQuota(20_000);
            const code_width = if (block == 32) scale_width else hidden;
            const chunks_per_row = scale_width / chunk_values;
            const atoms_per_row = scale_width / (block * atom_blocks);
            const i = @workGroupId(0) * threads + @workItemId(0);
            const aligned32 = isAligned32(z, z_row_stride, z_hi_offset);

            // On Ada/Ampere (sm < 90), 2-pass warp-contiguous 128-bit streaming loads give
            // 100% sector utilization instead of 50%-util 32B-strided pairs.
            if (comptime arch.sm < 90) {
                if ((chunks_per_row % 32) == 0) {
                    const lane = @workItemId(0) % 32;
                    const warp_i = i & ~@as(u32, 31);
                    const row = warp_i / chunks_per_row;
                    const warp_col = (warp_i % chunks_per_row) * chunk_values;
                    const row_first = @as(u64, row) * z_row_stride;
                    const pass_lanes = block / 8;
                    const is_gate_first = gate_first != 0;
                    var pass_codes: [2]Codes8 = undefined;
                    var pass_scales: [2]fp8.Scale(format) = undefined;

                    const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);
                    if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
                    inline for (0..2) |pass| {
                        const col = warp_col + @as(u32, pass) * 256 + lane * 8;
                        const inside = row < rows and col < hidden;
                        var h_chunk: Words = @splat(0);
                        if (inside) {
                            const lo_w = nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &z[(row_first + col) / 8], evict_first);
                            const hi_w = nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &z[(row_first + z_hi_offset + col) / 8], evict_first);
                            h_chunk = activate8(activation, lo_w, hi_w, is_gate_first, limit);
                        }
                        const amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(h_chunk), pass_lanes);
                        const scaling: fp8_swizzled.Scaling(format) = .init(amax);
                        pass_codes[pass] = fp8_swizzled.quantizeBf16Chunk(format, h_chunk, scaling);
                        const padding = block == 128 and zero_pad != 0 and !inside;
                        pass_scales[pass] = if (padding) 0 else scaling.scale;
                    }

                    const out_codes = fp8_swizzled.repack2x8To16(lane, pass_codes[0], pass_codes[1]);
                    if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                    if (row < rows and warp_col + lane * chunk_values < code_width) {
                        const index = (@as(u64, row) * code_width + warp_col) / chunk_values + lane;
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[index], out_codes);
                    }
                    if (block == 32) {
                        const q0 = fp8_swizzled.packE8m0Quad(pass_scales[0], 4);
                        const q1 = fp8_swizzled.packE8m0Quad(pass_scales[1], 4);
                        if ((lane & 15) != 0) return;
                        const scales_u32: [*]addrspace(.global) u32 = @ptrCast(scales);
                        const base_block = warp_col / 32 + lane / 4;
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &scales_u32[fp8_swizzled.atomIndex(row, base_block, atoms_per_row) / 4], q0);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &scales_u32[fp8_swizzled.atomIndex(row, base_block + 8, atoms_per_row) / 4], q1);
                    } else {
                        const s0_32: u32 = if (format == .e8m0) pass_scales[0] else @bitCast(pass_scales[0]);
                        const s1_32: u32 = if (format == .e8m0) pass_scales[1] else @bitCast(pass_scales[1]);
                        const b1_32 = warp.shuffleXor(s0_32, 16);
                        const b3_32 = warp.shuffleXor(s1_32, 16);
                        if (lane != 0) return;
                        const offset = fp8_swizzled.atomIndex(row, warp_col / block, atoms_per_row);
                        if (format == .e8m0) {
                            const scales_u32: [*]addrspace(.global) u32 = @ptrCast(scales);
                            const word = s0_32 | (b1_32 << 8) | (s1_32 << 16) | (b3_32 << 24);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &scales_u32[offset / 4], word);
                        } else {
                            const quads: [*]addrspace(.global) @Vector(4, f32) = @ptrCast(scales);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &quads[offset / 4], .{
                                pass_scales[0], @bitCast(b1_32), pass_scales[1], @bitCast(b3_32),
                            });
                        }
                    }
                    return;
                }
            }

            const row = i / chunks_per_row;
            const column = (i % chunks_per_row) * chunk_values;
            const inside = row < rows and column < hidden;
            var h_pair: vec256.Pair = .{ @splat(0), @splat(0) };
            const glu: Glu = .{
                .z = z,
                .padded = padded,
                .hidden = hidden,
                .z_row_stride = z_row_stride,
                .z_hi_offset = z_hi_offset,
                .gate_first = gate_first != 0,
                .limit = limit,
            };
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
            if (inside) h_pair = glu.products(activation, row, column, aligned32);
            const amax = fp8.maxNanOverLanes(fp8.amaxOfTwoBf16Chunks(h_pair[0], h_pair[1]), lanes);
            const scaling: fp8_swizzled.Scaling(format) = .init(amax);
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            if (row < rows and column < code_width) {
                const index = (@as(u64, row) * code_width + column) / chunk_values;
                const c0 = fp8_swizzled.quantizeBf16Chunk(format, h_pair[0], scaling);
                const c1 = fp8_swizzled.quantizeBf16Chunk(format, h_pair[1], scaling);
                nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[index], .{ c0[0], c0[1], c1[0], c1[1] });
            }
            const offset = fp8_swizzled.atomIndex(row, column / block, atoms_per_row);
            const padding = block == 128 and zero_pad != 0 and !inside;
            fp8_swizzled.storeScale(format, lanes, scales, i, offset, if (padding) 0 else scaling.scale);
        }
    };
}

pub fn RowGlu(comptime activation: Activation) type {
    return struct {
        pub fn kernel(args_wire: anytype) void {
            const z = args_wire.z;
            const h = args_wire.out;
            const rows = args_wire.rows;
            const padded = args_wire.padded;
            const hidden = args_wire.hidden;
            const z_row_stride = args_wire.z_row_stride;
            const z_hi_offset = args_wire.z_hi_offset;
            const gate_first = args_wire.gate_first;
            const limit = args_wire.limit;

            const chunks_per_row = hidden / chunk_values;
            const i = @workGroupId(0) * threads + @workItemId(0);
            const row = i / chunks_per_row;
            if (row >= rows) return;
            const column = (i % chunks_per_row) * chunk_values;
            const z_aligned32 = isAligned32(z, z_row_stride, z_hi_offset);
            const h_aligned32 = (@intFromPtr(h) & 31) == 0;
            const glu: Glu = .{
                .z = z,
                .padded = padded,
                .hidden = hidden,
                .z_row_stride = z_row_stride,
                .z_hi_offset = z_hi_offset,
                .gate_first = gate_first != 0,
                .limit = limit,
            };
            const first = (@as(u64, row) * hidden + column) / 8;
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
            const h_pair = glu.products(activation, row, column, z_aligned32);
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            vec256.store(
                .{ .operator = .cache_streaming },
                h + first,
                h_pair,
                h_aligned32,
            );
        }
    };
}

/// Work group `r` of `thread_count` threads keeps row `r` of `h` in registers (up to
/// `max_chunks * thread_count * 16` columns) and quantizes it using `rowScale` + `rcp.rn`
/// matching `HeldRowQuantizer`.
pub fn RowGluQuant(
    comptime activation: Activation,
    comptime thread_count: u32,
    comptime max_chunks: u32,
) type {
    return struct {
        const local_warps = thread_count / 32;

        var partials: [local_warps]f32 addrspace(.shared) = undefined;

        pub fn kernel(args_wire: anytype) void {
            const z = args_wire.z;
            const codes = args_wire.codes;
            const scales = args_wire.scales;
            const padded = args_wire.padded;
            const hidden = args_wire.hidden;
            const z_row_stride = args_wire.z_row_stride;
            const z_hi_offset = args_wire.z_hi_offset;
            const gate_first = args_wire.gate_first;
            const limit = args_wire.limit;

            @setEvalBranchQuota(10_000);
            const row = @workGroupId(0);
            const tid = @workItemId(0);
            const chunks = hidden / chunk_values;
            const aligned32 = isAligned32(z, z_row_stride, z_hi_offset);
            const glu: Glu = .{
                .z = z,
                .padded = padded,
                .hidden = hidden,
                .z_row_stride = z_row_stride,
                .z_hi_offset = z_hi_offset,
                .gate_first = gate_first != 0,
                .limit = limit,
            };
            var h: [max_chunks][2]Words = undefined;
            var max_words: Words = @splat(0);
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
            inline for (&h, 0..) |*packed_h, j| {
                const chunk = tid + @as(u32, j * thread_count);
                if (chunk < chunks) {
                    packed_h.* = glu.products(activation, row, chunk * chunk_values, aligned32);
                    inline for (0..4) |k| {
                        max_words[k] = fp8.maxMagnitudes(max_words[k], fp8.maxMagnitudes(packed_h[0][k], packed_h[1][k]));
                    }
                }
            }
            var amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(max_words), 32);
            if (tid % 32 == 0) partials[tid / 32] = amax;
            nvptx.barrierSyncAligned(.work_group, null);
            inline for (0..local_warps) |w| amax = fp8.maxNan(amax, partials[w]);
            const scale = fp8_swizzled.rowScale(.bf16, amax);
            const inv_scale = nvptx.math.rcpF32(.nearest_even, false, scale);
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            inline for (h, 0..) |packed_h, j| {
                const chunk = tid + @as(u32, j * thread_count);
                if (chunk < chunks) {
                    const c0 = fp8_swizzled.scaledCodes8(bf16.unpackChunk(packed_h[0]), inv_scale);
                    const c1 = fp8_swizzled.scaledCodes8(bf16.unpackChunk(packed_h[1]), inv_scale);
                    nvptx.cache.store(
                        .{ .operator = .cache_streaming },
                        &codes[@as(u64, row) * chunks + chunk],
                        .{ c0[0], c0[1], c1[0], c1[1] },
                    );
                }
            }
            if (tid == 0) scales[row] = scale;
        }
    };
}
