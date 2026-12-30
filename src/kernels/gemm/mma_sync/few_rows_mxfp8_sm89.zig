//! Zero-workspace register-direct MXFP8 decode kernel for `m <= 16` (`16` B columns per CTA).
//! Uses coalesced 128-bit (`Chunk`) global loads covering 64 contiguous bytes per instruction
//! (`2` scale blocks of 32 bytes) followed by `shfl.xor(2)` so all 4 threads of a group hold
//! matching K-elements within each 32-element MXFP8 scale block.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const fp8 = @import("hw_fp8");
const fp8_swizzled = fp8.swizzled;
const epilogue = @import("pointwise");
const warp_functions = hw_base.warp;
const configurations = configs.gemm_fp8_sm89;

const Chunk = bf16.Chunk;
const mxfp8_atom_k = configurations.mxfp8_atom_k;

const mma_options: nvptx.matrix.MmaOptions = .{
    .shape = .m16n8k32,
    .element = .e4m3,
    .accumulator = .f32,
};

pub fn FewRowsMxfp8(comptime activation: epilogue.Activation) type {
    return struct {
        const warps = configurations.mxfp8_few_rows_warps;
        const threads = configurations.mxfp8_few_rows_threads;
        const max_m = configurations.mxfp8_few_rows_max_m;
        const b_rows = configurations.mxfp8_few_rows_b_rows;
        const partial_stride = configurations.mxfp8_few_rows_partial_stride;
        const a_tiles = max_m / 8;
        const Pair = @Vector(2, u32);
        const Sums = @Vector(4, f32);
        const Partials = [warps][max_m][partial_stride]f32;

        extern var shared_storage: [0]u8 align(128) addrspace(.shared);

        inline fn unpackTwoBlocks(v: Chunk, t: u32) [2]Pair {
            const hi = t >= 2;
            const send0: u32 = if (hi) v[0] else v[2];
            const send1: u32 = if (hi) v[1] else v[3];
            const got0 = warp_functions.shuffleXor(send0, 2);
            const got1 = warp_functions.shuffleXor(send1, 2);
            return if (hi)
                .{ .{ got0, got1 }, .{ v[2], v[3] } }
            else
                .{ .{ v[0], v[1] }, .{ got0, got1 } };
        }

        inline fn loadChunk(ptr: [*]addrspace(.global) const u8, offset: u32, in_k: bool, valid: bool) Chunk {
            if (!in_k or !valid) return @splat(0);
            const p: *addrspace(.global) const Chunk = @ptrCast(@alignCast(ptr + offset));
            return p.*;
        }

        inline fn loadScaleWord(ptr: u64, k_atom: u32, valid: bool) u32 {
            if (!valid) return 0;
            const p: *addrspace(.global) const u32 = @ptrFromInt(ptr + @as(u64, k_atom) * 512);
            return p.*;
        }

        inline fn scaleRowAddr(base: u64, row: u32, row_atoms: u32) u64 {
            return base + fp8_swizzled.atomIndex(row, 0, row_atoms);
        }

        const Loaded = struct {
            low: [2]Chunk,
            high: [2]Chunk,
            a: [a_tiles][2]Chunk,
            sb_low: u32,
            sb_high: u32,
            sa: [a_tiles]u32,
        };

        const Sources = struct {
            low: [*]addrspace(.global) const u8,
            high: [*]addrspace(.global) const u8,
            a: [a_tiles][*]addrspace(.global) const u8,
            sb_low: u64,
            sb_high: u64,
            sa: [a_tiles]u64,
            low_valid: bool,
            high_valid: bool,
            a_valid: [a_tiles]bool,
            k: u32,
            t: u32,

            inline fn load(s: Sources, k_atom: u32) Loaded {
                var out: Loaded = undefined;
                const base_col = k_atom * 128 + s.t * 16;
                // Issue both 64B halves of each 128B B cache line back-to-back before A and scales.
                inline for (0..2) |h| {
                    const col = base_col + @as(u32, h) * 64;
                    out.low[h] = loadChunk(s.low, col, col < s.k, s.low_valid);
                }
                inline for (0..2) |h| {
                    const col = base_col + @as(u32, h) * 64;
                    out.high[h] = loadChunk(s.high, col, col < s.k, s.high_valid);
                }
                inline for (0..2) |h| {
                    const col = base_col + @as(u32, h) * 64;
                    const in_k = col < s.k;
                    inline for (0..a_tiles) |j| {
                        out.a[j][h] = loadChunk(s.a[j], col, in_k, s.a_valid[j]);
                    }
                }
                out.sb_low = loadScaleWord(s.sb_low, k_atom, s.low_valid);
                out.sb_high = loadScaleWord(s.sb_high, k_atom, s.high_valid);
                inline for (0..a_tiles) |j| {
                    out.sa[j] = loadScaleWord(s.sa[j], k_atom, s.a_valid[j]);
                }
                return out;
            }
        };

        inline fn multiply(loaded: Loaded, totals: *[a_tiles]Sums, t: u32) void {
            const lane0 = t * 8;
            const lane1 = t * 8 + 4;
            var sa0_words: [a_tiles]u32 = undefined;
            var sa1_words: [a_tiles]u32 = undefined;
            inline for (0..a_tiles) |j| {
                sa0_words[j] = warp_functions.shuffleIdx(loaded.sa[j], lane0);
                sa1_words[j] = warp_functions.shuffleIdx(loaded.sa[j], lane1);
            }
            inline for (0..2) |h| {
                const low_blocks = unpackTwoBlocks(loaded.low[h], t);
                const high_blocks = unpackTwoBlocks(loaded.high[h], t);
                var a_blocks: [a_tiles][2]Pair = undefined;
                inline for (0..a_tiles) |j| a_blocks[j] = unpackTwoBlocks(loaded.a[j][h], t);
                inline for (0..2) |s| {
                    const c = h * 2 + s;
                    const shift: u5 = @intCast(c * 8);
                    const sb_low = fp8.e8m0ToF32Fast(@truncate(loaded.sb_low >> shift));
                    const sb_high = fp8.e8m0ToF32Fast(@truncate(loaded.sb_high >> shift));
                    const b_frag: @Vector(4, u32) = .{
                        low_blocks[s][0],
                        high_blocks[s][0],
                        low_blocks[s][1],
                        high_blocks[s][1],
                    };
                    inline for (0..a_tiles) |j| {
                        const a_frag: @Vector(2, u32) = .{ a_blocks[j][s][0], a_blocks[j][s][1] };
                        const p = nvptx.mmaSync(mma_options, b_frag, a_frag, @as(Sums, @splat(0)));
                        const sa0 = fp8.e8m0ToF32Fast(@truncate(sa0_words[j] >> shift));
                        const sa1 = fp8.e8m0ToF32Fast(@truncate(sa1_words[j] >> shift));
                        totals[j] = @mulAdd(Sums, p, .{
                            sb_low * sa0,
                            sb_low * sa1,
                            sb_high * sa0,
                            sb_high * sa1,
                        }, totals[j]);
                    }
                }
            }
        }

        inline fn addResidualVals(vals: *[8]f32, residual: u64, residual_stride: u32, residual_f32: bool, row: u32, col: u32) void {
            if (residual_f32) {
                const base = @as(u64, row) * residual_stride + col;
                if ((residual & 15) == 0 and (residual_stride & 3) == 0) {
                    const res_quads: [*]addrspace(.global) const @Vector(4, f32) = @ptrFromInt(residual);
                    const r0 = nvptx.cache.load(.{ .operator = .cache_streaming }, &res_quads[base / 4]);
                    const r1 = nvptx.cache.load(.{ .operator = .cache_streaming }, &res_quads[base / 4 + 1]);
                    inline for (0..4) |e| {
                        vals[e] += r0[e];
                        vals[4 + e] += r1[e];
                    }
                } else {
                    const res_pairs: [*]addrspace(.global) const @Vector(2, f32) = @ptrFromInt(residual);
                    inline for (0..4) |p| {
                        const rp = nvptx.cache.load(.{ .operator = .cache_streaming }, &res_pairs[base / 2 + p]);
                        vals[2 * p] += rp[0];
                        vals[2 * p + 1] += rp[1];
                    }
                }
            } else {
                const res_chunks: [*]addrspace(.global) const Chunk = @ptrFromInt(residual);
                const r = bf16.unpackChunk(
                    nvptx.cache.load(.{ .operator = .cache_streaming }, &res_chunks[(@as(u64, row) * residual_stride + col) / 8]),
                );
                inline for (0..8) |e| vals[e] += r[e];
            }
        }

        pub fn storeKernel(args_wire: anytype) void {
            const a = args_wire.a;
            const b = args_wire.b;
            const scale_a = @intFromPtr(args_wire.scale_a);
            const scale_b = @intFromPtr(args_wire.scale_b);
            const out = args_wire.out;
            const bias = @intFromPtr(args_wire.bias);
            const residual = @intFromPtr(args_wire.residual);
            const a_stride = args_wire.a_stride;
            const b_stride = args_wire.b_stride;
            const residual_f32 = args_wire.residual_f32 != 0;
            const out_stride = args_wire.out_stride;
            const residual_stride = args_wire.res_stride;
            const m = args_wire.m;
            const n = args_wire.n;
            const k = args_wire.k;

            @setEvalBranchQuota(20_000);
            const tid = @workItemId(0);
            const lane = tid % 32;
            const warp = tid / 32;
            const group_id = lane / 4;
            const t = lane % 4;
            const first_col = @workGroupId(0) * b_rows;
            const low_row = first_col + group_id;
            const high_row = low_row + 8;
            const row_atoms = (k + mxfp8_atom_k - 1) / mxfp8_atom_k;

            var sources: Sources = .{
                .low = b + @as(u64, @min(low_row, n - 1)) * b_stride,
                .high = b + @as(u64, @min(high_row, n - 1)) * b_stride,
                .a = undefined,
                .sb_low = scaleRowAddr(scale_b, @min(low_row, n - 1), row_atoms),
                .sb_high = scaleRowAddr(scale_b, @min(high_row, n - 1), row_atoms),
                .sa = undefined,
                .low_valid = low_row < n,
                .high_valid = high_row < n,
                .a_valid = undefined,
                .k = k,
                .t = t,
            };
            inline for (0..a_tiles) |j| {
                const a_row = @as(u32, j) * 8 + group_id;
                sources.a_valid[j] = a_row < m;
                const safe_a = @min(a_row, m - 1);
                sources.a[j] = a + @as(u64, safe_a) * a_stride;
                sources.sa[j] = scaleRowAddr(scale_a, safe_a, row_atoms);
            }

            if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);
            var totals: [a_tiles]Sums = @splat(@splat(0));
            var k_turn = warp;
            var current = if (k_turn < row_atoms) sources.load(k_turn) else undefined;
            while (k_turn < row_atoms) : (k_turn += warps) {
                const next = if (k_turn + warps < row_atoms) sources.load(k_turn + warps) else undefined;
                multiply(current, &totals, t);
                current = next;
            }

            const partials: *addrspace(.shared) Partials = @ptrCast(&shared_storage);
            inline for (0..a_tiles) |j| {
                const a_row = @as(u32, j) * 8 + t * 2;
                partials[warp][a_row][group_id] = totals[j][0];
                partials[warp][a_row + 1][group_id] = totals[j][1];
                partials[warp][a_row][group_id + 8] = totals[j][2];
                partials[warp][a_row + 1][group_id + 8] = totals[j][3];
            }
            nvptx.barrierSyncAligned(.work_group, null);
            if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);

            if (tid < max_m * 2) {
                const row = tid / 2;
                const chunk_idx = tid % 2;
                const col = first_col + chunk_idx * 8;
                if (row < m and col < n) {
                    var vals: [8]f32 = @splat(0);
                    inline for (0..warps) |w| {
                        inline for (0..8) |e| {
                            vals[e] += partials[w][row][chunk_idx * 8 + e];
                        }
                    }
                    if (activation == .none) {
                        if (residual != 0) addResidualVals(&vals, residual, residual_stride, residual_f32, row, col);
                        if (bias != 0) {
                            const bias_chunks: [*]addrspace(.global) const Chunk = @ptrFromInt(bias);
                            const bv = bf16.unpackChunk(
                                nvptx.cache.loadNonCoherent(.cache_all_levels, &bias_chunks[col / 8]),
                            );
                            inline for (0..8) |e| vals[e] += bv[e];
                        }
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &out[(@as(u64, row) * out_stride + col) / 8], bf16.packChunk(vals));
                    } else {
                        if (bias != 0) {
                            const bias_chunks: [*]addrspace(.global) const Chunk = @ptrFromInt(bias);
                            const bv = bf16.unpackChunk(
                                nvptx.cache.loadNonCoherent(.cache_all_levels, &bias_chunks[col / 8]),
                            );
                            inline for (0..8) |e| vals[e] += bv[e];
                        }
                        var chunk = epilogue.activateChunk(activation, bf16.packChunk(vals));
                        if (residual != 0) {
                            if (residual_f32) {
                                var act_vals = bf16.unpackChunk(chunk);
                                addResidualVals(&act_vals, residual, residual_stride, residual_f32, row, col);
                                chunk = bf16.packChunk(act_vals);
                            } else {
                                const res_chunks: [*]addrspace(.global) const Chunk = @ptrFromInt(residual);
                                chunk = epilogue.addChunk(
                                    chunk,
                                    nvptx.cache.load(.{ .operator = .cache_streaming }, &res_chunks[(@as(u64, row) * residual_stride + col) / 8]),
                                );
                            }
                        }
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &out[(@as(u64, row) * out_stride + col) / 8], chunk);
                    }
                }
            }
        }
    };
}
