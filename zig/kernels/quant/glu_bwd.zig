//! The kernels compute the backward of the GLU product `h` of a BF16 matrix `Z = [first | second]`
//! from the BF16 gradient `dh`, by the rules of `tests/fp8_mm_references.py::glu_backward`. They
//! write the rowwise and the columnwise MXFP8 packs of `dZ` and the columnwise MXFP8 pack of the
//! recomputed `h`, the operands of the data and weight gradient products.

const std = @import("std");
const nvptx = std.nvptx;
const math = nvptx.math;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const fp8 = hw_base.fp8;
const fp8_pack = hw_base.fp8_pack;
const configurations = configs.ops.glu_bwd;

const Activation = configurations.Activation;
const Scaling = fp8_pack.Scaling(.e8m0);
const threads = configurations.threads;
const operands_threads = configurations.operands_threads;
const block_rows = 32;
const block_lanes = 16;
const atom_rows = 128;
const atom_blocks = 4;
const atom_bytes = 512;
const flush: math.Modifiers = .{ .ftz = true };
const negative_log2e: f32 = @bitCast(@as(u32, 0xbfb8_aa3b));
const gelu_linear: f32 = @bitCast(@as(u32, 0x4013_5761));
const gelu_cubic: f32 = @bitCast(@as(u32, 0x3dd2_d3e8));
const gelu_slope_constant: f32 = @bitCast(@as(u32, 0x3ecc_422a));
const gelu_slope_quadratic: f32 = @bitCast(@as(u32, 0x3d5b_33b6));
const kernel_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = threads },
} };
const operands_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = operands_threads },
    .min_work_groups_per_sm = 2,
} };

const Chunk = @Vector(4, u32);
const Codes8 = @Vector(2, u32);
const F32x4 = @Vector(4, f32);

const Gradients = struct {
    up: f32,
    gate: f32,
    h: f32,
};

inline fn mul(a: f32, b: f32) f32 {
    return math.mulF32(.nearest_even, .{}, a, b);
}

inline fn fma(a: f32, b: f32, c: f32) f32 {
    return math.fmaF32(.nearest_even, .{}, a, b, c);
}

inline fn maxMagnitudesBf16x2(a: u32, b: u32) u32 {
    nvptx.require("max.NaN.xorsign.abs.bf16x2", .{ .ptx = 72, .sm = .{ .base = 86 }, .threads = .thread });
    return asm ("max.NaN.xorsign.abs.bf16x2 %[d], %[a], %[b];"
        : [d] "=r" (-> u32),
        : [a] "r" (a),
          [b] "r" (b),
    );
}

inline fn shuffleXorU32(x: u32, mask: u32) u32 {
    const clamp: nvptx.ShuffleClamp = .{ .clamp = 31, .segment_mask = 0 };
    return nvptx.shflSync(.bfly, u32, x, mask, clamp, .all);
}

inline fn loadChunkStreaming(ptr: [*]addrspace(.global) const Chunk, index: u64, policy: nvptx.cache.CachePolicy) Chunk {
    return nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &ptr[index], policy);
}

inline fn swigluBackward(dh: f32, up_raw: f32, gate_raw: f32, limit: f32) Gradients {
    const gate = @min(gate_raw, limit);
    const up = @max(@min(up_raw, limit), -limit);
    const exponent = math.mulF32(.nearest_even, flush, gate, negative_log2e);
    const power = math.ex2ApproxF32(true, exponent);
    const sigmoid = math.rcpApproxF32(true, math.addF32(.nearest_even, flush, power, 1));
    const silu = math.mulF32(.nearest_even, flush, gate, sigmoid);
    const complement = math.subF32(.nearest_even, flush, 1, sigmoid);
    const slope = math.fmaF32(.nearest_even, flush, silu, complement, sigmoid);
    const up_gradient = math.mulF32(.nearest_even, flush, dh, silu);
    const scaled = math.mulF32(.nearest_even, flush, dh, up);
    const gate_gradient = math.mulF32(.nearest_even, flush, scaled, slope);
    const up_mask: f32 = if (up == up_raw) 1 else 0;
    const gate_mask: f32 = if (gate == gate_raw) 1 else 0;
    return .{
        .up = mul(bf16.round(up_gradient), up_mask),
        .gate = mul(bf16.round(gate_gradient), gate_mask),
        .h = bf16.round(math.mulF32(.nearest_even, flush, up, silu)),
    };
}

/// The tanh GELU follows `triton_ops/geglu_tanh.py`: `tanh(|t|)` is
/// `1 - 2 / (2^(2·log2(e)·|t|) + 1)` with `t = sqrt(2/π)·(gate + 0.044715·gate³)`, and
/// `d gelu / d gate = 0.5·(1 + tanh) + gate·(1 - tanh²)·0.5·dt/dgate`.
inline fn gegluBackward(dh: f32, up: f32, gate: f32) Gradients {
    const square = mul(gate, gate);
    const power = math.ex2ApproxF32(true, mul(@abs(gate), fma(gelu_cubic, square, gelu_linear)));
    const reciprocal = math.rcpApproxF32(true, math.addF32(.nearest_even, .{}, power, 1));
    const magnitude = fma(reciprocal, -2, 1);
    const sign: f32 = if (gate < 0) -0.5 else 0.5;
    const half = fma(sign, magnitude, 0.5);
    const half_slope = fma(gelu_slope_quadratic, square, gelu_slope_constant);
    const complement = fma(-magnitude, magnitude, 1);
    const derivative = fma(mul(gate, complement), half_slope, half);
    const gelu = bf16.round(mul(gate, half));
    return .{
        .up = bf16.round(mul(dh, gelu)),
        .gate = bf16.round(mul(derivative, bf16.round(mul(dh, up)))),
        .h = bf16.round(mul(up, gelu)),
    };
}

inline fn atomOffset(atom: u64, row: u32, block_index: u32) u64 {
    return atom * atom_bytes + (row % 32) * 16 + (row % atom_rows) / 32 * atom_blocks +
        block_index % atom_blocks;
}

inline fn pairCodes(values: [2]f32, factors: [2]f32) u16 {
    const first = mul(values[0], factors[0]);
    return @backingInt(nvptx.E4m3x2.fromF32(first, mul(values[1], factors[1])));
}

inline fn pack8UniformChunk(words: Chunk, factor: f32) Codes8 {
    const vals = bf16.unpackChunk(words);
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

inline fn pack8PerCol(words: Chunk, f_lo: F32x4, f_hi: F32x4) Codes8 {
    const vals = bf16.unpackChunk(words);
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

inline fn writeRow(
    codes: [*]addrspace(.global) u16,
    scales: [*]addrspace(.global) u8,
    values: [2]f32,
    rows: u32,
    row: u32,
    width: u32,
    column: u32,
) void {
    const amax = fp8.maxNanOverLanes(fp8.amaxOf(values), block_lanes);
    const scaling: Scaling = .init(amax);
    if (row < rows) {
        codes[(@as(u64, row) * width + column) / 2] =
            pairCodes(values, .{ scaling.factor, scaling.factor });
    }
    if (column % (2 * block_lanes) == 0) {
        const block_index = column / (2 * block_lanes);
        const atom = @as(u64, row / atom_rows) * (width / atom_rows) + block_index / atom_blocks;
        scales[atomOffset(atom, row, block_index)] = scaling.scale;
    }
}

const RowPair = struct {
    first: [2]f32 = .{ 0, 0 },
    second: [2]f32 = .{ 0, 0 },
    h: [2]f32 = .{ 0, 0 },
};

/// Row `r` of `z` holds the `hidden` columns of `first` and then the `hidden` columns of `second`.
const Glu = struct {
    dh: [*]addrspace(.global) const u32,
    z: [*]addrspace(.global) const u32,
    hidden: u32,
    gate_first: bool,
    limit: f32,

    inline fn pair(glu: Glu, comptime activation: Activation, row: u32, column: u32) RowPair {
        const z_row = @as(u64, row) * 2 * glu.hidden + column;
        const gradient = bf16.unpack(glu.dh[(@as(u64, row) * glu.hidden + column) / 2]);
        const lo = bf16.unpack(glu.z[z_row / 2]);
        const hi = bf16.unpack(glu.z[(z_row + glu.hidden) / 2]);
        var result: RowPair = .{};
        inline for (0..2) |j| {
            const up = if (glu.gate_first) hi[j] else lo[j];
            const gate = if (glu.gate_first) lo[j] else hi[j];
            const g = switch (activation) {
                .swiglu => swigluBackward(gradient[j], up, gate, glu.limit),
                .geglu_tanh => gegluBackward(gradient[j], up, gate),
            };
            result.first[j] = if (glu.gate_first) g.gate else g.up;
            result.second[j] = if (glu.gate_first) g.up else g.gate;
            result.h[j] = g.h;
        }
        return result;
    }
};

pub fn GluBackward(comptime activation: Activation) type {
    return struct {
        // 3 arrays (h, first, second) x 16 warps x 128 col-pairs (24 KiB) + factors (3 KiB) = 27 KiB.
        var smem_col_amax: [3][16][128]u32 align(16) addrspace(.shared) = undefined;
        var smem_col_factor: [3][256]f32 align(16) addrspace(.shared) = undefined;

        inline fn compute8(
            dh_chunk: Chunk,
            lo_chunk: Chunk,
            hi_chunk: Chunk,
            is_gate_first: bool,
            limit: f32,
        ) struct { h: Chunk, first: Chunk, second: Chunk } {
            var h_c: Chunk = undefined;
            var f_c: Chunk = undefined;
            var s_c: Chunk = undefined;
            inline for (0..4) |w| {
                const dh_p = bf16.unpack(dh_chunk[w]);
                const lo_p = bf16.unpack(lo_chunk[w]);
                const hi_p = bf16.unpack(hi_chunk[w]);
                var f_p: [2]f32 = undefined;
                var s_p: [2]f32 = undefined;
                var h_p: [2]f32 = undefined;
                inline for (0..2) |j| {
                    const up = if (is_gate_first) hi_p[j] else lo_p[j];
                    const gate = if (is_gate_first) lo_p[j] else hi_p[j];
                    const g = switch (activation) {
                        .swiglu => swigluBackward(dh_p[j], up, gate, limit),
                        .geglu_tanh => gegluBackward(dh_p[j], up, gate),
                    };
                    f_p[j] = if (is_gate_first) g.gate else g.up;
                    s_p[j] = if (is_gate_first) g.up else g.gate;
                    h_p[j] = g.h;
                }
                h_c[w] = bf16.pack(h_p[0], h_p[1]);
                f_c[w] = bf16.pack(f_p[0], f_p[1]);
                s_c[w] = bf16.pack(s_p[0], s_p[1]);
            }
            return .{ .h = h_c, .first = f_c, .second = s_c };
        }

        inline fn writeRow256(
            dz_row_v2: [*]addrspace(.global) Codes8,
            dz_row_scales: [*]addrspace(.global) u8,
            first_chunk: Chunk,
            second_chunk: Chunk,
            row: u32,
            rows: u32,
            col: u32,
            lane: u32,
            hidden: u32,
            width: u32,
            inside_col: bool,
            dz_aligned: bool,
        ) void {
            const first_amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(first_chunk), 4);
            const second_amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(second_chunk), 4);
            const f_sc: Scaling = .init(first_amax);
            const s_sc: Scaling = .init(second_amax);

            if (row < rows and inside_col) {
                const dz_idx = (@as(u64, row) * width + col) / 8;
                dz_row_v2[dz_idx] = pack8UniformChunk(first_chunk, f_sc.factor);
                dz_row_v2[dz_idx + hidden / 8] = pack8UniformChunk(second_chunk, s_sc.factor);
            }

            const fs0: u32 = f_sc.scale;
            const fs01 = fs0 | (shuffleXorU32(fs0, 4) << 8);
            const fs0123 = fs01 | (shuffleXorU32(fs01, 8) << 16);
            const ss0: u32 = s_sc.scale;
            const ss01 = ss0 | (shuffleXorU32(ss0, 4) << 8);
            const ss0123 = ss01 | (shuffleXorU32(ss01, 8) << 16);
            if (dz_aligned) {
                if ((lane % 16) == 0 and inside_col) {
                    const atoms_per_row = width / atom_rows;
                    const dz_row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(dz_row_scales));
                    const b0 = col / 32;
                    const atom0 = @as(u64, row / atom_rows) * atoms_per_row + b0 / atom_blocks;
                    dz_row_scales_u32[atomOffset(atom0, row, b0) / 4] = fs0123;
                    const b2 = (hidden + col) / 32;
                    const atom2 = @as(u64, row / atom_rows) * atoms_per_row + b2 / atom_blocks;
                    dz_row_scales_u32[atomOffset(atom2, row, b2) / 4] = ss0123;
                }
            } else if ((lane % 8) == 0 and inside_col) {
                const atoms_per_row = width / atom_rows;
                const dz_row_scales_u16: [*]addrspace(.global) u16 = @ptrCast(@alignCast(dz_row_scales));
                const b0 = col / 32;
                const atom0 = @as(u64, row / atom_rows) * atoms_per_row + b0 / atom_blocks;
                dz_row_scales_u16[atomOffset(atom0, row, b0) / 2] = @intCast(fs01);
                const b2 = (hidden + col) / 32;
                const atom2 = @as(u64, row / atom_rows) * atoms_per_row + b2 / atom_blocks;
                dz_row_scales_u16[atomOffset(atom2, row, b2) / 2] = @intCast(ss01);
            }
        }

        /// CTA `(col_tile256, row_block)` handles a 32x256 tile with 512 threads (32 threads/row ->
        /// 1 single contiguous row per warp, 512B contiguous LDG.128 & 256B contiguous STG.64,
        /// zero intra-warp row splitting, 2 rows/thread merged in registers before SMEM).
        pub fn operands(
            dh: [*]addrspace(.global) const u32,
            z: [*]addrspace(.global) const u32,
            dz_row_codes: [*]addrspace(.global) u16,
            dz_row_scales: [*]addrspace(.global) u8,
            dz_column_codes: [*]addrspace(.global) u16,
            dz_column_scales: [*]addrspace(.global) u8,
            h_codes: [*]addrspace(.global) u16,
            h_scales: [*]addrspace(.global) u8,
            rows: u32,
            hidden: u32,
            padded: u32,
            gate_first: u32,
            limit: f32,
        ) callconv(operands_convention) void {
            @setEvalBranchQuota(20_000);
            const col_base = @workGroupId(0) * (2 * atom_rows);
            const row_block = @workGroupId(1);
            const first_row = row_block * block_rows;
            const tid = @workItemId(0);
            const warp = tid / 32;
            const lane = tid % 32;
            const row0 = first_row + warp;
            const row1 = first_row + warp + 16;
            const col = col_base + lane * 8;
            const width = 2 * hidden;
            const inside_col = col < hidden;
            const inside_padded = col < padded;
            const dz_aligned = (hidden % atom_rows) == 0;

            if (first_row >= rows) {
                if (dz_aligned) {
                    if ((lane % 16) == 0 and inside_col) {
                        const atoms_per_row = width / atom_rows;
                        const dz_row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(dz_row_scales));
                        const b0 = col / 32;
                        const atom0 = @as(u64, row0 / atom_rows) * atoms_per_row + b0 / atom_blocks;
                        dz_row_scales_u32[atomOffset(atom0, row0, b0) / 4] = 0x7f7f_7f7f;
                        dz_row_scales_u32[atomOffset(atom0, row1, b0) / 4] = 0x7f7f_7f7f;
                        const b2 = (hidden + col) / 32;
                        const atom2 = @as(u64, row0 / atom_rows) * atoms_per_row + b2 / atom_blocks;
                        dz_row_scales_u32[atomOffset(atom2, row0, b2) / 4] = 0x7f7f_7f7f;
                        dz_row_scales_u32[atomOffset(atom2, row1, b2) / 4] = 0x7f7f_7f7f;
                    }
                } else if ((lane % 8) == 0 and inside_col) {
                    const atoms_per_row = width / atom_rows;
                    const dz_row_scales_u16: [*]addrspace(.global) u16 = @ptrCast(@alignCast(dz_row_scales));
                    const b0 = col / 32;
                    const atom0 = @as(u64, row0 / atom_rows) * atoms_per_row + b0 / atom_blocks;
                    dz_row_scales_u16[atomOffset(atom0, row0, b0) / 2] = 0x7f7f;
                    dz_row_scales_u16[atomOffset(atom0, row1, b0) / 2] = 0x7f7f;
                    const b2 = (hidden + col) / 32;
                    const atom2 = @as(u64, row0 / atom_rows) * atoms_per_row + b2 / atom_blocks;
                    dz_row_scales_u16[atomOffset(atom2, row0, b2) / 2] = 0x7f7f;
                    dz_row_scales_u16[atomOffset(atom2, row1, b2) / 2] = 0x7f7f;
                }
                if (tid < 128) {
                    const c = col_base + tid * 2;
                    if (c < padded) {
                        const h_atom = @as(u64, row_block / atom_blocks) * (padded / atom_rows) + c / atom_rows;
                        h_scales[atomOffset(h_atom, c, row_block)] = 127;
                        h_scales[atomOffset(h_atom, c + 1, row_block)] = 127;
                    }
                    if (c < hidden) {
                        const dz_atoms = width / atom_rows;
                        const dz_atom0 = @as(u64, row_block / atom_blocks) * dz_atoms + c / atom_rows;
                        dz_column_scales[atomOffset(dz_atom0, c, row_block)] = 127;
                        dz_column_scales[atomOffset(dz_atom0, c + 1, row_block)] = 127;
                        const c2 = hidden + c;
                        const dz_atom1 = @as(u64, row_block / atom_blocks) * dz_atoms + c2 / atom_rows;
                        dz_column_scales[atomOffset(dz_atom1, c2, row_block)] = 127;
                        dz_column_scales[atomOffset(dz_atom1, c2 + 1, row_block)] = 127;
                    }
                }
                return;
            }

            const dh_v4: [*]addrspace(.global) const Chunk = @ptrCast(@alignCast(dh));
            const z_v4: [*]addrspace(.global) const Chunk = @ptrCast(@alignCast(z));
            const h_codes_v2: [*]addrspace(.global) Codes8 = @ptrCast(@alignCast(h_codes));
            const dz_row_v2: [*]addrspace(.global) Codes8 = @ptrCast(@alignCast(dz_row_codes));
            const dz_col_v2: [*]addrspace(.global) Codes8 = @ptrCast(@alignCast(dz_column_codes));
            const amax_v4: *addrspace(.shared) [3][16][32]Chunk = @ptrCast(@alignCast(&smem_col_amax));
            const factor_v4: *addrspace(.shared) [3][64]F32x4 = @ptrCast(@alignCast(&smem_col_factor));
            const is_gate_first = gate_first != 0;
            const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);

            var h0: Chunk = @splat(0);
            var f0: Chunk = @splat(0);
            var s0: Chunk = @splat(0);
            var h1: Chunk = @splat(0);
            var f1: Chunk = @splat(0);
            var s1: Chunk = @splat(0);

            if (row0 < rows and inside_col) {
                const dh_c = loadChunkStreaming(dh_v4, (@as(u64, row0) * hidden + col) / 8, evict_first);
                const z_base = (@as(u64, row0) * width + col) / 8;
                const lo_c = loadChunkStreaming(z_v4, z_base, evict_first);
                const hi_c = loadChunkStreaming(z_v4, z_base + hidden / 8, evict_first);
                const res0 = compute8(dh_c, lo_c, hi_c, is_gate_first, limit);
                h0 = res0.h;
                f0 = res0.first;
                s0 = res0.second;
            }
            if (row1 < rows and inside_col) {
                const dh_c = loadChunkStreaming(dh_v4, (@as(u64, row1) * hidden + col) / 8, evict_first);
                const z_base = (@as(u64, row1) * width + col) / 8;
                const lo_c = loadChunkStreaming(z_v4, z_base, evict_first);
                const hi_c = loadChunkStreaming(z_v4, z_base + hidden / 8, evict_first);
                const res1 = compute8(dh_c, lo_c, hi_c, is_gate_first, limit);
                h1 = res1.h;
                f1 = res1.first;
                s1 = res1.second;
            }

            // Merge row0 & row1 in registers -> store directly to SMEM (zero shuffles!).
            var mh: Chunk = undefined;
            var mf: Chunk = undefined;
            var ms: Chunk = undefined;
            inline for (0..4) |w| {
                mh[w] = maxMagnitudesBf16x2(h0[w], h1[w]);
                mf[w] = maxMagnitudesBf16x2(f0[w], f1[w]);
                ms[w] = maxMagnitudesBf16x2(s0[w], s1[w]);
            }
            amax_v4[0][warp][lane] = mh;
            amax_v4[1][warp][lane] = mf;
            amax_v4[2][warp][lane] = ms;

            nvptx.barrierSyncAligned(.work_group, null);

            // 12 of 16 warps (384 threads) reduce all 3 x 128 col-pairs while all 16 warps emit dz_row.
            if (tid < 384) {
                const arr = tid / 128;
                const col_pair = tid % 128;
                var m = smem_col_amax[arr][0][col_pair];
                inline for (1..16) |g| {
                    m = maxMagnitudesBf16x2(m, smem_col_amax[arr][g][col_pair]);
                }
                const a0: f32 = @bitCast((m << 16) & 0x7fff_0000);
                const a1: f32 = @bitCast(m & 0x7fff_0000);
                const sc0: Scaling = .init(a0);
                const sc1: Scaling = .init(a1);
                smem_col_factor[arr][col_pair * 2] = sc0.factor;
                smem_col_factor[arr][col_pair * 2 + 1] = sc1.factor;

                const c = col_base + col_pair * 2;
                if (arr == 0) {
                    if (c < padded) {
                        const atom = @as(u64, row_block / atom_blocks) * (padded / atom_rows) + c / atom_rows;
                        h_scales[atomOffset(atom, c, row_block)] = sc0.scale;
                        h_scales[atomOffset(atom, c + 1, row_block)] = sc1.scale;
                    }
                } else if (c < hidden) {
                    const dz_c = if (arr == 1) c else hidden + c;
                    const atom = @as(u64, row_block / atom_blocks) * (width / atom_rows) + dz_c / atom_rows;
                    dz_column_scales[atomOffset(atom, dz_c, row_block)] = sc0.scale;
                    dz_column_scales[atomOffset(atom, dz_c + 1, row_block)] = sc1.scale;
                }
            }

            writeRow256(dz_row_v2, dz_row_scales, f0, s0, row0, rows, col, lane, hidden, width, inside_col, dz_aligned);
            writeRow256(dz_row_v2, dz_row_scales, f1, s1, row1, rows, col, lane, hidden, width, inside_col, dz_aligned);

            nvptx.barrierSyncAligned(.work_group, null);

            // Reuse columnwise factors across both row0 and row1; 256B contiguous STG.64 stores.
            const fbase = lane * 2;
            const fh_lo = factor_v4[0][fbase];
            const fh_hi = factor_v4[0][fbase + 1];
            const ff_lo = factor_v4[1][fbase];
            const ff_hi = factor_v4[1][fbase + 1];
            const fs_lo = factor_v4[2][fbase];
            const fs_hi = factor_v4[2][fbase + 1];
            if (row0 < rows and inside_padded) {
                h_codes_v2[(@as(u64, row0) * padded + col) / 8] = pack8PerCol(h0, fh_lo, fh_hi);
                if (inside_col) {
                    const dz_idx = (@as(u64, row0) * width + col) / 8;
                    dz_col_v2[dz_idx] = pack8PerCol(f0, ff_lo, ff_hi);
                    dz_col_v2[dz_idx + hidden / 8] = pack8PerCol(s0, fs_lo, fs_hi);
                }
            }
            if (row1 < rows and inside_padded) {
                h_codes_v2[(@as(u64, row1) * padded + col) / 8] = pack8PerCol(h1, fh_lo, fh_hi);
                if (inside_col) {
                    const dz_idx = (@as(u64, row1) * width + col) / 8;
                    dz_col_v2[dz_idx] = pack8PerCol(f1, ff_lo, ff_hi);
                    dz_col_v2[dz_idx + hidden / 8] = pack8PerCol(s1, fs_lo, fs_hi);
                }
            }
        }

        /// Writes the BF16 `dZ`, and the BF16 `h` and the rowwise MXFP8 pack of `dZ` where their
        /// addresses are not zero. A work item handles one column pair of 32 rows.
        pub fn bf16Outputs(
            dh: [*]addrspace(.global) const u32,
            z: [*]addrspace(.global) const u32,
            dz: [*]addrspace(.global) u32,
            dz_row_codes: ?[*]addrspace(.global) u16,
            dz_row_scales: ?[*]addrspace(.global) u8,
            h: ?[*]addrspace(.global) u32,
            rows: u32,
            hidden: u32,
            gate_first: u32,
            limit: f32,
        ) callconv(kernel_convention) void {
            @setEvalBranchQuota(20_000);
            const pairs_per_row = hidden / 2;
            const i = @workGroupId(0) * threads + @workItemId(0);
            const row_block = i / pairs_per_row;
            const column = (i % pairs_per_row) * 2;
            const first_row = row_block * block_rows;
            if (first_row >= std.mem.alignForward(u32, rows, atom_rows)) return;
            const width = 2 * hidden;
            const glu: Glu = .{
                .dh = dh,
                .z = z,
                .hidden = hidden,
                .gate_first = gate_first != 0,
                .limit = limit,
            };
            inline for (0..block_rows) |r| {
                const row = first_row + @as(u32, r);
                const p: RowPair = if (row < rows) glu.pair(activation, row, column) else .{};
                if (row < rows) {
                    const index = (@as(u64, row) * width + column) / 2;
                    dz[index] = bf16.pack(p.first[0], p.first[1]);
                    dz[index + hidden / 2] = bf16.pack(p.second[0], p.second[1]);
                    if (h) |h_words| {
                        h_words[(@as(u64, row) * hidden + column) / 2] = bf16.pack(p.h[0], p.h[1]);
                    }
                }
                if (dz_row_codes) |codes| {
                    writeRow(codes, dz_row_scales.?, p.first, rows, row, width, column);
                    writeRow(codes, dz_row_scales.?, p.second, rows, row, width, hidden + column);
                }
            }
        }
    };
}
