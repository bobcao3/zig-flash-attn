//! Backward preparation and deterministic split-M reduction kernels for `conv2d_varlen_bwd`:
//! - `weightPack3x3`: `[C_out, C_in, 3, 3]` -> `[C_in, C_out, 3, 3]` with spatial flip `(ky, kx) -> (2 - ky, 2 - kx)`.
//! - `weightPack1x1`: `[C_out, C_in]` -> `[C_in, C_out]` bank-conflict-free shared-memory transpose.
//! - `gradWeightReduce`: deterministic FP32 `[splits, numel]` -> BF16 `[numel]` reduction (zero atomics).

const std = @import("std");
const nvptx = std.nvptx;
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const cfg = @import("configs").conv.conv2d_varlen_bwd;

const threads = cfg.prep_threads;

/// Packs `[C_out, C_in, 3, 3]` BF16 weights into `[C_in, C_out, 3, 3]` with spatial flip
/// `tap -> 8 - tap` via a 16x16 shared-memory tile (`16 * 17 * 9` u16s, zero bank conflicts)
/// so both global loads and global stores are coalesced.
var tile_3x3: [16][17][9]u16 addrspace(.shared) = undefined;

pub fn weightPack3x3(args_wire: anytype) void {
    const weight = args_wire.weight;
    const packed_out = args_wire.packed_out;
    const c_out = args_wire.c_out;
    const c_in = args_wire.c_in;

    const tid: u32 = @workItemId(0);
    const c_base: u32 = @workGroupId(0) * 16;
    const n_base: u32 = @workGroupId(1) * 16;
    if (c_base >= c_in or n_base >= c_out) return;

    const full_tile = (c_base + 16 <= c_in) and (n_base + 16 <= c_out) and ((c_in & 1) == 0) and ((c_out & 1) == 0);
    const c_in_9: u64 = @as(u64, c_in) * 9;
    const c_out_9: u64 = @as(u64, c_out) * 9;

    // Acquire handoff before any global load (PTX ISA 9.7.15.14).
    if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);

    if (full_tile) {
        const w32: [*]addrspace(.global) const u32 = @ptrCast(weight);
        const in_row_u32: u64 = c_in_9 / 2;
        const c_base_u32: u64 = @as(u64, c_base) * 9 / 2;
        // 16 rows * 72 u32 pairs = 1152 u32 loads across 256 threads (5 passes).
        inline for (0..5) |pass| {
            const pair_idx = tid + @as(u32, pass) * threads;
            if (pair_idx < 1152) {
                const ln = pair_idx / 72;
                const rem = (pair_idx % 72) * 2;
                const lc0 = rem / 9;
                const tap0 = rem % 9;
                const lc1 = if (tap0 == 8) lc0 + 1 else lc0;
                const tap1 = if (tap0 == 8) 0 else tap0 + 1;
                const word = nvptx.cache.load(
                    .{ .operator = .cache_streaming },
                    &w32[@as(u64, n_base + ln) * in_row_u32 + c_base_u32 + (pair_idx % 72)],
                );
                tile_3x3[lc0][ln][8 - tap0] = @truncate(word);
                tile_3x3[lc1][ln][8 - tap1] = @truncate(word >> 16);
            }
        }
    } else {
        inline for (0..9) |pass| {
            const idx = tid + @as(u32, pass) * threads;
            const ln = idx / 144;
            const rem = idx % 144;
            const lc = rem / 9;
            const tap = rem % 9;
            const n = n_base + ln;
            const c = c_base + lc;
            if (n < c_out and c < c_in) {
                tile_3x3[lc][ln][8 - tap] = weight[@as(u64, n) * c_in_9 + @as(u64, c) * 9 + tap];
            }
        }
    }

    nvptx.barrierSyncAligned(.work_group, null);
    // Uniform release handoff across all live warps before final stores (PTX ISA 9.7.15.14).
    if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);

    if (full_tile) {
        const out32: [*]addrspace(.global) u32 = @ptrCast(packed_out);
        const out_row_u32: u64 = c_out_9 / 2;
        const n_base_u32: u64 = @as(u64, n_base) * 9 / 2;
        inline for (0..5) |pass| {
            const pair_idx = tid + @as(u32, pass) * threads;
            if (pair_idx < 1152) {
                const lc = pair_idx / 72;
                const rem = (pair_idx % 72) * 2;
                const ln0 = rem / 9;
                const tap0 = rem % 9;
                const ln1 = if (tap0 == 8) ln0 + 1 else ln0;
                const tap1 = if (tap0 == 8) 0 else tap0 + 1;
                const lo: u32 = tile_3x3[lc][ln0][tap0];
                const hi: u32 = tile_3x3[lc][ln1][tap1];
                nvptx.cache.store(
                    .{ .operator = .cache_streaming },
                    &out32[@as(u64, c_base + lc) * out_row_u32 + n_base_u32 + (pair_idx % 72)],
                    lo | (hi << 16),
                );
            }
        }
    } else {
        inline for (0..9) |pass| {
            const idx = tid + @as(u32, pass) * threads;
            const lc = idx / 144;
            const rem = idx % 144;
            const ln = rem / 9;
            const tap = rem % 9;
            const c = c_base + lc;
            const n = n_base + ln;
            if (c < c_in and n < c_out) {
                packed_out[@as(u64, c) * c_out_9 + @as(u64, n) * 9 + tap] = tile_3x3[lc][ln][tap];
            }
        }
    }
}

/// Transposes `[C_out, C_in]` BF16 weights into `[C_in, C_out]` using a 32x32 padded shared tile.
var tile_1x1: [32][33]u16 addrspace(.shared) = undefined;

pub fn weightPack1x1(args_wire: anytype) void {
    const weight = args_wire.weight;
    const packed_out = args_wire.packed_out;
    const c_out = args_wire.c_out;
    const c_in = args_wire.c_in;

    const tid: u32 = @workItemId(0);
    const tx: u32 = tid & 31;
    const ty: u32 = tid >> 5;
    const c_base: u32 = @workGroupId(0) * 32;
    const n_base: u32 = @workGroupId(1) * 32;
    if (c_base >= c_in or n_base >= c_out) return;

    if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);

    const c_load = c_base + tx;
    inline for (0..4) |pass| {
        const ly = ty + @as(u32, pass) * 8;
        const n = n_base + ly;
        if (n < c_out and c_load < c_in) {
            tile_1x1[ly][tx] = nvptx.cache.load(
                .{ .operator = .cache_streaming },
                &weight[@as(u64, n) * c_in + c_load],
            );
        }
    }

    nvptx.barrierSyncAligned(.work_group, null);
    if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);

    const n_store = n_base + tx;
    inline for (0..4) |pass| {
        const ly = ty + @as(u32, pass) * 8;
        const c = c_base + ly;
        if (c < c_in and n_store < c_out) {
            nvptx.cache.store(
                .{ .operator = .cache_streaming },
                &packed_out[@as(u64, c) * c_out + n_store],
                tile_1x1[tx][ly],
            );
        }
    }
}

/// Reduces FP32 `[splits, numel]` partials into BF16 `grad_weight[numel]` in strict split order
/// `0 .. splits - 1` so results are bitwise reproducible with zero floating-point atomics.
pub fn gradWeightReduce(args_wire: anytype) void {
    const partials = args_wire.partials;
    const grad_weight = args_wire.grad_weight;
    const splits = args_wire.splits;
    const numel = args_wire.numel;

    const tid: u32 = @workItemId(0);
    const block_base: u32 = @workGroupId(0) * threads * 4;
    if (block_base >= numel) return;

    const base: u32 = block_base + tid * 4;
    const vec4_ok = ((numel & 3) == 0) and (base + 4 <= numel);

    if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);

    if (vec4_ok) {
        const p4: [*]addrspace(.global) const @Vector(4, f32) = @ptrCast(partials);
        const out2: [*]addrspace(.global) @Vector(2, u32) = @ptrCast(grad_weight);
        const stride4: u64 = numel / 4;
        const idx4: u64 = base / 4;
        var acc: @Vector(4, f32) = @splat(0);
        var s: u32 = 0;
        while (s < splits) : (s += 1) {
            acc += nvptx.cache.load(.{ .operator = .cache_streaming }, &p4[@as(u64, s) * stride4 + idx4]);
        }
        if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
        const packed_words: @Vector(2, u32) = .{
            bf16.pack(acc[0], acc[1]),
            bf16.pack(acc[2], acc[3]),
        };
        nvptx.cache.store(.{ .operator = .cache_streaming }, &out2[idx4], packed_words);
    } else {
        var vals: [4]f32 = @splat(0);
        if (base < numel) {
            var s: u32 = 0;
            while (s < splits) : (s += 1) {
                const row_off: u64 = @as(u64, s) * numel + base;
                inline for (0..4) |j| {
                    if (base + @as(u32, j) < numel) {
                        vals[j] += partials[row_off + j];
                    }
                }
            }
        }
        if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
        if (base < numel) {
            inline for (0..4) |j| {
                if (base + @as(u32, j) < numel) {
                    grad_weight[base + @as(u32, j)] = nvptx.bf16FromF32(vals[j]);
                }
            }
        }
    }
}
