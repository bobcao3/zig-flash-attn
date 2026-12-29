//! The kernels compute the backward of the GLU product `h` of a BF16 matrix `Z = [first | second]`
//! from the BF16 gradient `dh`. They write the rowwise and columnwise MXFP8 representations of
//! `dZ` and the columnwise MXFP8 representation of the recomputed `h`, the operands of the data
//! and weight gradient products.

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
const glu_activations = @import("glu.zig");
const configurations = configs.activations.glu_bwd;

const Activation = configurations.Activation;
const Scaling = fp8_swizzled.Scaling(.e8m0);
const threads = configurations.threads;
const operands_threads = configurations.operands_threads;
const block_rows = 32;
const atom_rows = fp8_swizzled.atom_rows;
const atom_blocks = fp8_swizzled.atom_blocks;
const negative_log2e = glu_activations.negative_log2e;
const gelu_linear = glu_activations.gelu_linear;
const gelu_cubic = glu_activations.gelu_cubic;
const gelu_slope_constant: f32 = @bitCast(@as(u32, 0x3ecc_422a));
const gelu_slope_quadratic: f32 = @bitCast(@as(u32, 0x3d5b_33b6));

const Chunk = @Vector(4, u32);
const Codes8 = fp8.Codes;
const F32x4 = @Vector(4, f32);

const Gradients2 = struct {
    up: u32,
    gate: u32,
    h: u32,
};

inline fn swigluBackward2(dh: pair.Pair, up_raw: pair.Pair, gate_raw: pair.Pair, limit: f32) Gradients2 {
    const gate: pair.Pair = .{ fp8.minNan(gate_raw[0], limit), fp8.minNan(gate_raw[1], limit) };
    const up: pair.Pair = .{
        fp8.maxNan(fp8.minNan(up_raw[0], limit), -limit),
        fp8.maxNan(fp8.minNan(up_raw[1], limit), -limit),
    };
    const exponent = pair.mulFtz(gate, @splat(negative_log2e));
    const power: pair.Pair = .{ math.ex2ApproxF32(true, exponent[0]), math.ex2ApproxF32(true, exponent[1]) };
    const denom = pair.addFtz(power, @splat(1.0));
    const sigmoid: pair.Pair = .{ math.rcpApproxF32(true, denom[0]), math.rcpApproxF32(true, denom[1]) };
    const silu = pair.mulFtz(gate, sigmoid);
    const complement = pair.subFtz(@splat(1.0), sigmoid);
    const slope = pair.fmaFtz(.nearest_even, silu, complement, sigmoid);
    const up_gradient = pair.mulFtz(dh, silu);
    const scaled = pair.mulFtz(dh, up);
    const gate_gradient = pair.mulFtz(scaled, slope);
    const up_mask: pair.Pair = .{
        if (up[0] == up_raw[0]) 1 else 0,
        if (up[1] == up_raw[1]) 1 else 0,
    };
    const gate_mask: pair.Pair = .{
        if (gate[0] == gate_raw[0]) 1 else 0,
        if (gate[1] == gate_raw[1]) 1 else 0,
    };
    const up_out = pair.mul(bf16.unpack(bf16.pack(up_gradient[0], up_gradient[1])), up_mask);
    const gate_out = pair.mul(bf16.unpack(bf16.pack(gate_gradient[0], gate_gradient[1])), gate_mask);
    const h_out = pair.mulFtz(up, silu);
    return .{
        .up = bf16.pack(up_out[0], up_out[1]),
        .gate = bf16.pack(gate_out[0], gate_out[1]),
        .h = bf16.pack(h_out[0], h_out[1]),
    };
}

/// The tanh GELU follows `triton_ops/geglu_tanh.py`: `tanh(|t|)` is
/// `1 - 2 / (2^(2·log2(e)·|t|) + 1)` with `t = sqrt(2/π)·(gate + 0.044715·gate³)`, and
/// `d gelu / d gate = 0.5·(1 + tanh) + gate·(1 - tanh²)·0.5·dt/dgate`.
inline fn gegluBackward2(dh: pair.Pair, up: pair.Pair, gate: pair.Pair) Gradients2 {
    const square = pair.mul(gate, gate);
    const inner = pair.fma(.nearest_even, @splat(gelu_cubic), square, @splat(gelu_linear));
    const exponent = pair.mul(.{ @abs(gate[0]), @abs(gate[1]) }, inner);
    const power: pair.Pair = .{ math.ex2ApproxF32(true, exponent[0]), math.ex2ApproxF32(true, exponent[1]) };
    const denom = pair.add(power, @splat(1.0));
    const reciprocal: pair.Pair = .{ math.rcpApproxF32(true, denom[0]), math.rcpApproxF32(true, denom[1]) };
    const magnitude = pair.fma(.nearest_even, reciprocal, @splat(-2.0), @splat(1.0));
    const sign: pair.Pair = .{
        if (gate[0] < 0) -0.5 else 0.5,
        if (gate[1] < 0) -0.5 else 0.5,
    };
    const half = pair.fma(.nearest_even, sign, magnitude, @splat(0.5));
    const half_slope = pair.fma(.nearest_even, @splat(gelu_slope_quadratic), square, @splat(gelu_slope_constant));
    const complement = pair.fma(.nearest_even, .{ -magnitude[0], -magnitude[1] }, magnitude, @splat(1.0));
    const derivative = pair.fma(.nearest_even, pair.mul(gate, complement), half_slope, half);
    const gh = pair.mul(gate, half);
    const gelu = bf16.unpack(bf16.pack(gh[0], gh[1]));
    const up_g = pair.mul(dh, gelu);
    const dh_up = pair.mul(dh, up);
    const gate_g = pair.mul(derivative, bf16.unpack(bf16.pack(dh_up[0], dh_up[1])));
    const h_out = pair.mul(up, gelu);
    return .{
        .up = bf16.pack(up_g[0], up_g[1]),
        .gate = bf16.pack(gate_g[0], gate_g[1]),
        .h = bf16.pack(h_out[0], h_out[1]),
    };
}

pub fn GluBackward(comptime activation: Activation) type {
    return struct {
        // 3 arrays (h, first, second) x 8 warps x 2 halves x 8 col16-slots = 6 KiB (down 4x from 24 KiB),
        // + factors (768 B BF16 on SM100+, 1.5 KiB F32 else), all 1-way bank-conflict-free via XOR swizzle.
        var smem_col_amax: [3][8][2][8]Chunk align(16) addrspace(.shared) = undefined;
        var smem_col_factor: [if (!bf16.mixed_fma) 3 else 0][4][8]F32x4 align(16) addrspace(.shared) = undefined;
        var smem_col_factor_bf16: [if (bf16.mixed_fma) 3 else 0][2][8]Chunk align(16) addrspace(.shared) = undefined;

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
                const up = if (is_gate_first) hi_p else lo_p;
                const gate = if (is_gate_first) lo_p else hi_p;
                const g = switch (activation) {
                    .swiglu => swigluBackward2(dh_p, up, gate, limit),
                    .geglu_tanh => gegluBackward2(dh_p, up, gate),
                };
                h_c[w] = g.h;
                f_c[w] = if (is_gate_first) g.gate else g.up;
                s_c[w] = if (is_gate_first) g.up else g.gate;
            }
            return .{ .h = h_c, .first = f_c, .second = s_c };
        }

        inline fn writeRow8(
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
            dz_aligned: bool,
        ) void {
            const first_amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(first_chunk), 4);
            const second_amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(second_chunk), 4);
            const f_sc: Scaling = .init(first_amax);
            const s_sc: Scaling = .init(second_amax);

            if (row < rows) {
                const dz_idx = (@as(u64, row) * width + col) / 8;
                nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_v2[dz_idx], fp8_swizzled.quantizeBf16Chunk(.e8m0, first_chunk, f_sc));
                nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_v2[dz_idx + hidden / 8], fp8_swizzled.quantizeBf16Chunk(.e8m0, second_chunk, s_sc));
            }

            const fs0123 = fp8_swizzled.packE8m0Quad(f_sc.scale, 4);
            const ss0123 = fp8_swizzled.packE8m0Quad(s_sc.scale, 4);
            if (dz_aligned) {
                if ((lane % 16) == 0) {
                    const atoms_per_row = width / atom_rows;
                    const dz_row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(dz_row_scales));
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u32[fp8_swizzled.atomIndex(row, col / 32, atoms_per_row) / 4], fs0123);
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u32[fp8_swizzled.atomIndex(row, (hidden + col) / 32, atoms_per_row) / 4], ss0123);
                }
            } else if ((lane % 8) == 0) {
                const atoms_per_row = width / atom_rows;
                const dz_row_scales_u16: [*]addrspace(.global) u16 = @ptrCast(@alignCast(dz_row_scales));
                nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u16[fp8_swizzled.atomIndex(row, col / 32, atoms_per_row) / 2], @as(u16, @truncate(fs0123)));
                nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u16[fp8_swizzled.atomIndex(row, (hidden + col) / 32, atoms_per_row) / 2], @as(u16, @truncate(ss0123)));
            }
        }

        /// CTA `(col_atom, row_block)` handles a 32x128 tile with 256 threads (8 warps, 4 rows/warp,
        /// 8 threads/row, 16 cols/thread). Emits 3x 256-bit Blackwell input loads, 5x 128-bit
        /// streaming code stores, 4-row warp reduction (6.75 KiB SMEM vs 27 KiB), and 3-warp 1-way
        /// `LDS.64` column reduction across all 3 operand packs.
        pub fn operands(args_wire: anytype) void {
            const dh = args_wire.dh;
            const z = args_wire.z;
            const dz_row_codes = args_wire.dz_rw;
            const dz_row_scales = args_wire.s_dz_rw;
            const dz_column_codes = args_wire.dz_cw;
            const dz_column_scales = args_wire.s_dz_cw;
            const h_codes = args_wire.h_cw;
            const h_scales = args_wire.s_h_cw;
            const rows = args_wire.rows;
            const hidden = args_wire.hidden;
            const padded = args_wire.padded;
            const gate_first = args_wire.gate_first;
            const limit = args_wire.limit;

            @setEvalBranchQuota(20_000);
            const col_base = @workGroupId(0) * atom_rows;
            const row_block = @workGroupId(1);
            const first_row = row_block * block_rows;
            const tid = @workItemId(0);
            const warp_id = tid / 32;
            const lane = tid % 32;
            const r = tid / 8;
            const c16 = tid % 8;
            const row = first_row + r;
            const width = 2 * hidden;
            const dz_aligned = (hidden % atom_rows) == 0;

            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
            if (first_row >= rows) {
                if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                if (dz_aligned) {
                    if (c16 == 0 and col_base < hidden) {
                        const atoms_per_row = width / atom_rows;
                        const dz_row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(dz_row_scales));
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u32[fp8_swizzled.atomIndex(row, col_base / 32, atoms_per_row) / 4], 0x7f7f_7f7f);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u32[fp8_swizzled.atomIndex(row, (hidden + col_base) / 32, atoms_per_row) / 4], 0x7f7f_7f7f);
                    }
                } else if ((c16 & 3) == 0) {
                    const half_col = col_base + (c16 / 4) * 64;
                    if (half_col < hidden) {
                        const atoms_per_row = width / atom_rows;
                        const dz_row_scales_u16: [*]addrspace(.global) u16 = @ptrCast(@alignCast(dz_row_scales));
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u16[fp8_swizzled.atomIndex(row, half_col / 32, atoms_per_row) / 2], @as(u16, 0x7f7f));
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u16[fp8_swizzled.atomIndex(row, (hidden + half_col) / 32, atoms_per_row) / 2], @as(u16, 0x7f7f));
                    }
                }
                if (tid < 32) {
                    const base_c = col_base + tid * 4;
                    if (base_c < padded) {
                        const h_atom = @as(u64, row_block / atom_blocks) * (padded / atom_rows) + base_c / atom_rows;
                        inline for (0..4) |k| {
                            h_scales[fp8_swizzled.atomOffset(h_atom, base_c + @as(u32, k), row_block)] = 127;
                        }
                    }
                    if (base_c < hidden) {
                        const dz_atoms = width / atom_rows;
                        const dz_atom0 = @as(u64, row_block / atom_blocks) * dz_atoms + base_c / atom_rows;
                        const c2 = hidden + base_c;
                        const dz_atom1 = @as(u64, row_block / atom_blocks) * dz_atoms + c2 / atom_rows;
                        inline for (0..4) |k| {
                            const kk: u32 = @intCast(k);
                            dz_column_scales[fp8_swizzled.atomOffset(dz_atom0, base_c + kk, row_block)] = 127;
                            dz_column_scales[fp8_swizzled.atomOffset(dz_atom1, c2 + kk, row_block)] = 127;
                        }
                    }
                }
                return;
            }

            const dh_v4: [*]addrspace(.global) const Chunk = @ptrCast(@alignCast(dh));
            const z_v4: [*]addrspace(.global) const Chunk = @ptrCast(@alignCast(z));
            const is_gate_first = gate_first != 0;
            // Ada (sm < 90): striped 8+8 cols/lane for 128B contiguous LDG.E.NA.ENL2.128.
            // Hopper (sm_90a): contiguous 16 cols/lane with L1::evict_first + STG.E.EF.128 (0 spills).
            // Blackwell (sm_100+): contiguous 16 cols/lane with 256-bit LDG.E.NA.ENL2.256 + STG.E.EF.128.
            const striped = arch.sm < 90;

            var h_pair: vec256.Pair = .{ @splat(0), @splat(0) };
            var f_pair: vec256.Pair = .{ @splat(0), @splat(0) };
            var s_pair: vec256.Pair = .{ @splat(0), @splat(0) };

            if (comptime !striped) {
                const col = col_base + c16 * 16;
                const inside_col = col < hidden;
                if (row < rows and inside_col) {
                    const dh_base = (@as(u64, row) * hidden + col) / 8;
                    const z_base = (@as(u64, row) * width + col) / 8;
                    const dh_p, const lo_p, const hi_p = if (comptime arch.has_vec256) blk: {
                        const dh_aligned32 = (@intFromPtr(dh_v4) & 31) == 0;
                        const z_aligned32 = (@intFromPtr(z_v4) & 31) == 0;
                        const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);
                        break :blk .{
                            vec256.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, dh_v4 + dh_base, evict_first, dh_aligned32),
                            vec256.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, z_v4 + z_base, evict_first, z_aligned32),
                            vec256.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, z_v4 + z_base + hidden / 8, evict_first, z_aligned32),
                        };
                    } else .{
                        vec256.load(.{ .l1_eviction_priority = .evict_first }, dh_v4 + dh_base, false),
                        vec256.load(.{ .l1_eviction_priority = .evict_first }, z_v4 + z_base, false),
                        vec256.load(.{ .l1_eviction_priority = .evict_first }, z_v4 + z_base + hidden / 8, false),
                    };
                    const res0 = compute8(dh_p[0], lo_p[0], hi_p[0], is_gate_first, limit);
                    h_pair[0] = res0.h;
                    f_pair[0] = res0.first;
                    s_pair[0] = res0.second;
                    const res1 = compute8(dh_p[1], lo_p[1], hi_p[1], is_gate_first, limit);
                    h_pair[1] = res1.h;
                    f_pair[1] = res1.first;
                    s_pair[1] = res1.second;
                }
            } else {
                const col0 = col_base + c16 * 8;
                const col1 = col0 + 64;
                const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);
                if (row < rows and col0 < hidden) {
                    const dh_base0 = (@as(u64, row) * hidden + col0) / 8;
                    const z_base0 = (@as(u64, row) * width + col0) / 8;
                    const dh0 = nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &dh_v4[dh_base0], evict_first);
                    const lo0 = nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &z_v4[z_base0], evict_first);
                    const hi0 = nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &z_v4[z_base0 + hidden / 8], evict_first);
                    const res0 = compute8(dh0, lo0, hi0, is_gate_first, limit);
                    h_pair[0] = res0.h;
                    f_pair[0] = res0.first;
                    s_pair[0] = res0.second;
                }
                if (row < rows and col1 < hidden) {
                    const dh_base1 = (@as(u64, row) * hidden + col1) / 8;
                    const z_base1 = (@as(u64, row) * width + col1) / 8;
                    const dh1 = nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &dh_v4[dh_base1], evict_first);
                    const lo1 = nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &z_v4[z_base1], evict_first);
                    const hi1 = nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &z_v4[z_base1 + hidden / 8], evict_first);
                    const res1 = compute8(dh1, lo1, hi1, is_gate_first, limit);
                    h_pair[1] = res1.h;
                    f_pair[1] = res1.first;
                    s_pair[1] = res1.second;
                }
            }

            // Reduce 4 rows per warp in registers -> 1-way STS.128 into 6 KiB SMEM.
            const mh0 = fp8.warpReduceCol4Bf16(h_pair[0]);
            const mh1 = fp8.warpReduceCol4Bf16(h_pair[1]);
            const mf0 = fp8.warpReduceCol4Bf16(f_pair[0]);
            const mf1 = fp8.warpReduceCol4Bf16(f_pair[1]);
            const ms0 = fp8.warpReduceCol4Bf16(s_pair[0]);
            const ms1 = fp8.warpReduceCol4Bf16(s_pair[1]);
            if (lane < 8) {
                smem_col_amax[0][warp_id][0][lane] = mh0;
                smem_col_amax[0][warp_id][1][lane ^ 4] = mh1;
                smem_col_amax[1][warp_id][0][lane] = mf0;
                smem_col_amax[1][warp_id][1][lane ^ 4] = mf1;
                smem_col_amax[2][warp_id][0][lane] = ms0;
                smem_col_amax[2][warp_id][1][lane ^ 4] = ms1;
            }
            nvptx.barrierSyncAligned(.work_group, null);

            // 3 warps (1 per array) reduce all 3 x 128 columns via 8x 1-way LDS.64 (4 cols/thread).
            if (tid < 96) {
                const arr = tid / 32;
                const t = tid % 32;
                const col_c16 = if (comptime !striped) t / 4 else (t % 16) / 2;
                const half = if (comptime !striped) (t / 2) & 1 else t / 16;
                const pair_in_half = t & 1;
                const slot = col_c16 ^ (half * 4);
                const amax_v2: *addrspace(.shared) [3][8][2][8][2]@Vector(2, u32) = @ptrCast(&smem_col_amax);
                var m = amax_v2[arr][0][half][slot][pair_in_half];
                inline for (1..8) |g| {
                    const v = amax_v2[arr][g][half][slot][pair_in_half];
                    m[0] = fp8.maxMagnitudes(m[0], v[0]);
                    m[1] = fp8.maxMagnitudes(m[1], v[1]);
                }
                const sc0: Scaling = .init(@bitCast((m[0] << 16) & 0x7fff_0000));
                const sc1: Scaling = .init(@bitCast(m[0] & 0x7fff_0000));
                const sc2: Scaling = .init(@bitCast((m[1] << 16) & 0x7fff_0000));
                const sc3: Scaling = .init(@bitCast(m[1] & 0x7fff_0000));
                if (bf16.mixed_fma) {
                    const dst: *addrspace(.shared) [3][2][8][2]@Vector(2, u32) = @ptrCast(&smem_col_factor_bf16);
                    dst[arr][half][slot][pair_in_half] = .{
                        (@as(u32, fp8.e8m0Bf16Factor(sc1.scale)) << 16) | fp8.e8m0Bf16Factor(sc0.scale),
                        (@as(u32, fp8.e8m0Bf16Factor(sc3.scale)) << 16) | fp8.e8m0Bf16Factor(sc2.scale),
                    };
                } else {
                    const q = half * 2 + pair_in_half;
                    const f_slot = if (comptime !striped) col_c16 ^ (q * 2) else col_c16 ^ ((q & 1) * 4);
                    smem_col_factor[arr][q][f_slot] = .{ sc0.factor, sc1.factor, sc2.factor, sc3.factor };
                }

                const base_c = col_base + t * 4;
                const sc4 = [4]u8{ sc0.scale, sc1.scale, sc2.scale, sc3.scale };
                if (arr == 0) {
                    if (base_c < padded) {
                        const atom = @as(u64, row_block / atom_blocks) * (padded / atom_rows) + base_c / atom_rows;
                        inline for (0..4) |k| {
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &h_scales[fp8_swizzled.atomOffset(atom, base_c + @as(u32, k), row_block)],
                                sc4[k],
                            );
                        }
                    }
                } else if (base_c < hidden) {
                    const dz_c = if (arr == 1) base_c else hidden + base_c;
                    const atom = @as(u64, row_block / atom_blocks) * (width / atom_rows) + dz_c / atom_rows;
                    inline for (0..4) |k| {
                        nvptx.cache.store(
                            .{ .operator = .cache_streaming },
                            &dz_column_scales[fp8_swizzled.atomOffset(atom, dz_c + @as(u32, k), row_block)],
                            sc4[k],
                        );
                    }
                }
            }

            // Emit rowwise dz_row while warps 0..2 finish column scales.
            if (comptime !striped) {
                const col = col_base + c16 * 16;
                const inside_col = col < hidden;
                const dz_row_v4: [*]addrspace(.global) Chunk = @ptrCast(@alignCast(dz_row_codes));
                const first_amax = fp8.maxNanOverLanes(fp8.amaxOfTwoBf16Chunks(f_pair[0], f_pair[1]), 2);
                const second_amax = fp8.maxNanOverLanes(fp8.amaxOfTwoBf16Chunks(s_pair[0], s_pair[1]), 2);
                const f_sc: Scaling = .init(first_amax);
                const s_sc: Scaling = .init(second_amax);
                if (row < rows and inside_col) {
                    const dz_idx = (@as(u64, row) * width + col) / 16;
                    const fc0 = fp8_swizzled.quantizeBf16Chunk(.e8m0, f_pair[0], f_sc);
                    const fc1 = fp8_swizzled.quantizeBf16Chunk(.e8m0, f_pair[1], f_sc);
                    const sc0 = fp8_swizzled.quantizeBf16Chunk(.e8m0, s_pair[0], s_sc);
                    const sc1 = fp8_swizzled.quantizeBf16Chunk(.e8m0, s_pair[1], s_sc);
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_v4[dz_idx], .{ fc0[0], fc0[1], fc1[0], fc1[1] });
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_v4[dz_idx + hidden / 16], .{ sc0[0], sc0[1], sc1[0], sc1[1] });
                }
                const fs0123 = fp8_swizzled.packE8m0Quad(f_sc.scale, 2);
                const ss0123 = fp8_swizzled.packE8m0Quad(s_sc.scale, 2);
                if (dz_aligned) {
                    if (c16 == 0 and inside_col) {
                        const atoms_per_row = width / atom_rows;
                        const dz_row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(dz_row_scales));
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u32[fp8_swizzled.atomIndex(row, col / 32, atoms_per_row) / 4], fs0123);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u32[fp8_swizzled.atomIndex(row, (hidden + col) / 32, atoms_per_row) / 4], ss0123);
                    }
                } else if ((c16 & 3) == 0 and inside_col) {
                    const atoms_per_row = width / atom_rows;
                    const dz_row_scales_u16: [*]addrspace(.global) u16 = @ptrCast(@alignCast(dz_row_scales));
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u16[fp8_swizzled.atomIndex(row, col / 32, atoms_per_row) / 2], @as(u16, @truncate(fs0123)));
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u16[fp8_swizzled.atomIndex(row, (hidden + col) / 32, atoms_per_row) / 2], @as(u16, @truncate(ss0123)));
                }
            } else {
                const col0 = col_base + c16 * 8;
                const col1 = col0 + 64;
                const dz_row_v2: [*]addrspace(.global) Codes8 = @ptrCast(@alignCast(dz_row_codes));
                const f_sc0: Scaling = .init(fp8.maxNanOverLanes(fp8.amaxOfBf16(f_pair[0]), 4));
                const f_sc1: Scaling = .init(fp8.maxNanOverLanes(fp8.amaxOfBf16(f_pair[1]), 4));
                const s_sc0: Scaling = .init(fp8.maxNanOverLanes(fp8.amaxOfBf16(s_pair[0]), 4));
                const s_sc1: Scaling = .init(fp8.maxNanOverLanes(fp8.amaxOfBf16(s_pair[1]), 4));
                if (row < rows and col0 < hidden) {
                    const idx0 = (@as(u64, row) * width + col0) / 8;
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_v2[idx0], fp8_swizzled.quantizeBf16Chunk(.e8m0, f_pair[0], f_sc0));
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_v2[idx0 + hidden / 8], fp8_swizzled.quantizeBf16Chunk(.e8m0, s_pair[0], s_sc0));
                }
                if (row < rows and col1 < hidden) {
                    const idx1 = (@as(u64, row) * width + col1) / 8;
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_v2[idx1], fp8_swizzled.quantizeBf16Chunk(.e8m0, f_pair[1], f_sc1));
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_v2[idx1 + hidden / 8], fp8_swizzled.quantizeBf16Chunk(.e8m0, s_pair[1], s_sc1));
                }
                const fs0: u32 = f_sc0.scale;
                const fs1 = warp.shuffleXor(fs0, 4);
                const fs2: u32 = f_sc1.scale;
                const fs3 = warp.shuffleXor(fs2, 4);
                const ss0: u32 = s_sc0.scale;
                const ss1 = warp.shuffleXor(ss0, 4);
                const ss2: u32 = s_sc1.scale;
                const ss3 = warp.shuffleXor(ss2, 4);
                if (c16 == 0) {
                    const atoms_per_row = width / atom_rows;
                    if (dz_aligned) {
                        if (col_base < hidden) {
                            const dz_row_scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(dz_row_scales));
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u32[fp8_swizzled.atomIndex(row, col_base / 32, atoms_per_row) / 4], fs0 | (fs1 << 8) | (fs2 << 16) | (fs3 << 24));
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u32[fp8_swizzled.atomIndex(row, (hidden + col_base) / 32, atoms_per_row) / 4], ss0 | (ss1 << 8) | (ss2 << 16) | (ss3 << 24));
                        }
                    } else {
                        const dz_row_scales_u16: [*]addrspace(.global) u16 = @ptrCast(@alignCast(dz_row_scales));
                        if (col_base < hidden) {
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u16[fp8_swizzled.atomIndex(row, col_base / 32, atoms_per_row) / 2], @as(u16, @truncate(fs0 | (fs1 << 8))));
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u16[fp8_swizzled.atomIndex(row, (hidden + col_base) / 32, atoms_per_row) / 2], @as(u16, @truncate(ss0 | (ss1 << 8))));
                        }
                        if (col_base + 64 < hidden) {
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u16[fp8_swizzled.atomIndex(row, (col_base + 64) / 32, atoms_per_row) / 2], @as(u16, @truncate(fs2 | (fs3 << 8))));
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_row_scales_u16[fp8_swizzled.atomIndex(row, (hidden + col_base + 64) / 32, atoms_per_row) / 2], @as(u16, @truncate(ss2 | (ss3 << 8))));
                        }
                    }
                }
            }

            nvptx.barrierSyncAligned(.work_group, null);
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);

            // Emit columnwise h_col and dz_col via 1-way LDS.128 + 100%-util streaming stores.
            if (row < rows) {
                if (comptime !striped) {
                    const col = col_base + c16 * 16;
                    const inside_col = col < hidden;
                    const h_codes_v4: [*]addrspace(.global) Chunk = @ptrCast(@alignCast(h_codes));
                    const dz_col_v4: [*]addrspace(.global) Chunk = @ptrCast(@alignCast(dz_column_codes));
                    if (bf16.mixed_fma) {
                        const hc0 = fp8_swizzled.quantizeBf16ChunkPerLane(h_pair[0], smem_col_factor_bf16[0][0][c16]);
                        const hc1 = fp8_swizzled.quantizeBf16ChunkPerLane(h_pair[1], smem_col_factor_bf16[0][1][c16 ^ 4]);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &h_codes_v4[(@as(u64, row) * padded + col) / 16], .{ hc0[0], hc0[1], hc1[0], hc1[1] });
                        if (inside_col) {
                            const dz_idx = (@as(u64, row) * width + col) / 16;
                            const fc0 = fp8_swizzled.quantizeBf16ChunkPerLane(f_pair[0], smem_col_factor_bf16[1][0][c16]);
                            const fc1 = fp8_swizzled.quantizeBf16ChunkPerLane(f_pair[1], smem_col_factor_bf16[1][1][c16 ^ 4]);
                            const sc0 = fp8_swizzled.quantizeBf16ChunkPerLane(s_pair[0], smem_col_factor_bf16[2][0][c16]);
                            const sc1 = fp8_swizzled.quantizeBf16ChunkPerLane(s_pair[1], smem_col_factor_bf16[2][1][c16 ^ 4]);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_col_v4[dz_idx], .{ fc0[0], fc0[1], fc1[0], fc1[1] });
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_col_v4[dz_idx + hidden / 16], .{ sc0[0], sc0[1], sc1[0], sc1[1] });
                        }
                    } else {
                        const hc0 = fp8_swizzled.scaledCodesPerLane8(bf16.unpackChunk(h_pair[0]), smem_col_factor[0][0][c16], smem_col_factor[0][1][c16 ^ 2]);
                        const hc1 = fp8_swizzled.scaledCodesPerLane8(bf16.unpackChunk(h_pair[1]), smem_col_factor[0][2][c16 ^ 4], smem_col_factor[0][3][c16 ^ 6]);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &h_codes_v4[(@as(u64, row) * padded + col) / 16], .{ hc0[0], hc0[1], hc1[0], hc1[1] });
                        if (inside_col) {
                            const dz_idx = (@as(u64, row) * width + col) / 16;
                            const fc0 = fp8_swizzled.scaledCodesPerLane8(bf16.unpackChunk(f_pair[0]), smem_col_factor[1][0][c16], smem_col_factor[1][1][c16 ^ 2]);
                            const fc1 = fp8_swizzled.scaledCodesPerLane8(bf16.unpackChunk(f_pair[1]), smem_col_factor[1][2][c16 ^ 4], smem_col_factor[1][3][c16 ^ 6]);
                            const sc0 = fp8_swizzled.scaledCodesPerLane8(bf16.unpackChunk(s_pair[0]), smem_col_factor[2][0][c16], smem_col_factor[2][1][c16 ^ 2]);
                            const sc1 = fp8_swizzled.scaledCodesPerLane8(bf16.unpackChunk(s_pair[1]), smem_col_factor[2][2][c16 ^ 4], smem_col_factor[2][3][c16 ^ 6]);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_col_v4[dz_idx], .{ fc0[0], fc0[1], fc1[0], fc1[1] });
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_col_v4[dz_idx + hidden / 16], .{ sc0[0], sc0[1], sc1[0], sc1[1] });
                        }
                    }
                } else {
                    const col0 = col_base + c16 * 8;
                    const col1 = col0 + 64;
                    const h_codes_v2: [*]addrspace(.global) Codes8 = @ptrCast(@alignCast(h_codes));
                    const dz_col_v2: [*]addrspace(.global) Codes8 = @ptrCast(@alignCast(dz_column_codes));
                    const hc0 = fp8_swizzled.scaledCodesPerLane8(bf16.unpackChunk(h_pair[0]), smem_col_factor[0][0][c16], smem_col_factor[0][1][c16 ^ 4]);
                    const hc1 = fp8_swizzled.scaledCodesPerLane8(bf16.unpackChunk(h_pair[1]), smem_col_factor[0][2][c16], smem_col_factor[0][3][c16 ^ 4]);
                    const h_idx0 = (@as(u64, row) * padded + col0) / 8;
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &h_codes_v2[h_idx0], hc0);
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &h_codes_v2[h_idx0 + 8], hc1);
                    if (col0 < hidden) {
                        const idx0 = (@as(u64, row) * width + col0) / 8;
                        const fc0 = fp8_swizzled.scaledCodesPerLane8(bf16.unpackChunk(f_pair[0]), smem_col_factor[1][0][c16], smem_col_factor[1][1][c16 ^ 4]);
                        const sc0 = fp8_swizzled.scaledCodesPerLane8(bf16.unpackChunk(s_pair[0]), smem_col_factor[2][0][c16], smem_col_factor[2][1][c16 ^ 4]);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_col_v2[idx0], fc0);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_col_v2[idx0 + hidden / 8], sc0);
                    }
                    if (col1 < hidden) {
                        const idx1 = (@as(u64, row) * width + col1) / 8;
                        const fc1 = fp8_swizzled.scaledCodesPerLane8(bf16.unpackChunk(f_pair[1]), smem_col_factor[1][2][c16], smem_col_factor[1][3][c16 ^ 4]);
                        const sc1 = fp8_swizzled.scaledCodesPerLane8(bf16.unpackChunk(s_pair[1]), smem_col_factor[2][2][c16], smem_col_factor[2][3][c16 ^ 4]);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_col_v2[idx1], fc1);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_col_v2[idx1 + hidden / 8], sc1);
                    }
                }
            }
        }

        /// Writes the BF16 `dZ`, and the BF16 `h` and the rowwise MXFP8 pack of `dZ` where their
        /// addresses are not zero. A work item handles one 8-column BF16 chunk of one row
        /// (128-bit streaming loads, 128-bit stores, 4 lanes per 32-column MXFP8 scale block).
        pub fn bf16Outputs(args_wire: anytype) void {
            const dh = args_wire.dh;
            const z = args_wire.z;
            const dz = args_wire.dz;
            const dz_row_codes: ?[*]addrspace(.global) u16 = if (@intFromPtr(args_wire.dz_q) == 0) null else @ptrFromInt(@intFromPtr(args_wire.dz_q));
            const dz_row_scales: ?[*]addrspace(.global) u8 = if (@intFromPtr(args_wire.s_dz) == 0) null else @ptrFromInt(@intFromPtr(args_wire.s_dz));
            const h: ?[*]addrspace(.global) u32 = if (@intFromPtr(args_wire.h) == 0) null else @ptrFromInt(@intFromPtr(args_wire.h));
            const rows = args_wire.rows;
            const hidden = args_wire.hidden;
            const gate_first = args_wire.gate_first;
            const limit = args_wire.limit;

            const chunks_per_row = hidden / 8;
            const i = @workGroupId(0) * threads + @workItemId(0);
            const row = i / chunks_per_row;
            const scale_rows = std.mem.alignForward(u32, rows, atom_rows);
            if (row >= scale_rows) return;
            const col = (i % chunks_per_row) * 8;
            const width = 2 * hidden;
            const lane = @workItemId(0) % 32;
            const dz_aligned = (hidden % atom_rows) == 0;

            var f_c: Chunk = @splat(0);
            var s_c: Chunk = @splat(0);
            var h_c: Chunk = undefined;
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
            if (row < rows) {
                const dh_v4: [*]addrspace(.global) const Chunk = @ptrCast(@alignCast(dh));
                const z_v4: [*]addrspace(.global) const Chunk = @ptrCast(@alignCast(z));
                const z_base = (@as(u64, row) * width + col) / 8;
                const dh_c, const lo_c, const hi_c = if (comptime arch.prefer_l2_evict_first) blk: {
                    const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);
                    break :blk .{
                        nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &dh_v4[(@as(u64, row) * hidden + col) / 8], evict_first),
                        nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &z_v4[z_base], evict_first),
                        nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &z_v4[z_base + chunks_per_row], evict_first),
                    };
                } else .{
                    nvptx.cache.load(.{ .l1_eviction_priority = .no_allocate }, &dh_v4[(@as(u64, row) * hidden + col) / 8]),
                    nvptx.cache.load(.{ .l1_eviction_priority = .no_allocate }, &z_v4[z_base]),
                    nvptx.cache.load(.{ .l1_eviction_priority = .no_allocate }, &z_v4[z_base + chunks_per_row]),
                };
                const res = compute8(dh_c, lo_c, hi_c, gate_first != 0, limit);
                f_c = res.first;
                s_c = res.second;
                if (h != null) h_c = res.h;
            }
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            if (row < rows) {
                const dz_v4: [*]addrspace(.global) Chunk = @ptrCast(@alignCast(dz));
                const z_base = (@as(u64, row) * width + col) / 8;
                nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_v4[z_base], f_c);
                nvptx.cache.store(.{ .operator = .cache_streaming }, &dz_v4[z_base + chunks_per_row], s_c);
                if (h) |h_words| {
                    const h_v4: [*]addrspace(.global) Chunk = @ptrCast(@alignCast(h_words));
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &h_v4[(@as(u64, row) * hidden + col) / 8], h_c);
                }
            }
            if (dz_row_codes) |codes| {
                const dz_row_v2: [*]addrspace(.global) Codes8 = @ptrCast(@alignCast(codes));
                writeRow8(dz_row_v2, dz_row_scales.?, f_c, s_c, row, rows, col, lane, hidden, width, dz_aligned);
            }
        }
    };
}
