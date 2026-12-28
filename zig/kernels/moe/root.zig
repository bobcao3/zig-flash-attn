const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const arch = hw_base.arch;
const bf16 = hw_base.bf16;
const pair = hw_base.pair;
const moe_cfg = configs.ops.moe;

const Chunk = bf16.Chunk;
const Pair = pair.Pair;

pub fn dispatchTokensBf16(
    x: [*]addrspace(.global) const Chunk,
    padded_order: [*]addrspace(.global) const i32,
    padded_offsets: [*]addrspace(.global) const i32,
    out: [*]addrspace(.global) Chunk,
    x_stride: u32,
    out_stride: u32,
    num_experts: u32,
    capacity: u32,
    cols: u32,
    top_k: u32,
) callconv(.{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = moe_cfg.dispatch_bf16_threads },
} }) void {
    const row = @workGroupId(0);
    if (row >= capacity) return;
    const tid = @workItemId(0);
    const chunks = cols / 8;
    const x_chunk_stride: u64 = x_stride / 8;
    const out_chunk_stride: u64 = out_stride / 8;

    if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
    const used_i = padded_offsets[num_experts];
    if (used_i <= 0 or row >= @as(u32, @intCast(used_i))) return;

    const slot = padded_order[row];
    const out_row = out + @as(u64, row) * out_chunk_stride;
    if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);

    if (slot < 0) {
        const zero: Chunk = @splat(0);
        var c = tid;
        while (c < chunks) : (c += moe_cfg.dispatch_bf16_threads) {
            nvptx.cache.store(.{ .operator = .cache_streaming }, &out_row[c], zero);
        }
        return;
    }

    const token: u32 = @as(u32, @intCast(slot)) / top_k;
    const x_row = x + @as(u64, token) * x_chunk_stride;
    var c = tid;
    while (c < chunks) : (c += moe_cfg.dispatch_bf16_threads) {
        const v = nvptx.cache.load(.{ .operator = .cache_all_levels }, &x_row[c]);
        nvptx.cache.store(.{ .operator = .cache_streaming }, &out_row[c], v);
    }
}

pub fn combineTokensBf16(
    y: [*]addrspace(.global) const Chunk,
    gather_index: [*]addrspace(.global) const i32,
    padded_to_src: [*]addrspace(.global) const i32,
    combine_sorted: [*]addrspace(.global) const f32,
    out: [*]addrspace(.global) Chunk,
    y_stride: u32,
    out_stride: u32,
    tokens: u32,
    cols: u32,
    top_k: u32,
) callconv(.{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = moe_cfg.combine_bf16_threads },
} }) void {
    const token = @workGroupId(0);
    if (token >= tokens) return;
    const tid = @workItemId(0);
    const chunks = cols / 8;
    const col_chunk = @workGroupId(1) * moe_cfg.combine_bf16_threads + tid;
    const active = col_chunk < chunks;
    const y_chunk_stride: u64 = y_stride / 8;
    const out_chunk_stride: u64 = out_stride / 8;
    const slot_base: u64 = @as(u64, token) * top_k;

    if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);

    var acc: [4]Pair = @splat(@splat(0));
    var j: u32 = 0;
    while (j < top_k) : (j += 1) {
        const dest = gather_index[slot_base + j];
        if (dest < 0) continue;
        const row: u32 = @intCast(dest);
        const src: u32 = @intCast(padded_to_src[row]);
        const w: f32 = combine_sorted[src];
        if (active) {
            const w_pair: Pair = @splat(w);
            const row_ptr = y + @as(u64, row) * y_chunk_stride;
            const chunk = nvptx.cache.load(.{ .operator = .cache_all_levels }, &row_ptr[col_chunk]);
            inline for (0..4) |word| {
                acc[word] = pair.fma(.nearest_even, bf16.unpack(chunk[word]), w_pair, acc[word]);
            }
        }
    }

    if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
    if (active) {
        var packed_chunk: Chunk = undefined;
        inline for (0..4) |word| {
            packed_chunk[word] = bf16.pack(acc[word][0], acc[word][1]);
        }
        const out_row = out + @as(u64, token) * out_chunk_stride;
        nvptx.cache.store(.{ .operator = .cache_streaming }, &out_row[col_chunk], packed_chunk);
    }
}

pub fn dispatchTokensMxfp8(
    x: [*]addrspace(.global) const Chunk,
    x_scale: [*]addrspace(.global) const u32,
    padded_order: [*]addrspace(.global) const i32,
    padded_offsets: [*]addrspace(.global) const i32,
    out: [*]addrspace(.global) Chunk,
    out_scale: [*]addrspace(.global) Chunk,
    x_stride: u32,
    out_stride: u32,
    num_experts: u32,
    capacity: u32,
    cols: u32,
    top_k: u32,
) callconv(.{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = moe_cfg.dispatch_mxfp8_threads },
} }) void {
    const cta = @workGroupId(0);
    const tid = @workItemId(0);
    const atoms_per_row = cols / 128;

    if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
    const used_i = padded_offsets[num_experts];
    if (used_i <= 0) return;
    const used: u32 = @intCast(used_i);

    if (cta < capacity) {
        if (cta >= used) return;
        const chunks = cols / 16;
        const x_chunk_stride: u64 = x_stride / 16;
        const out_chunk_stride: u64 = out_stride / 16;
        const slot = padded_order[cta];
        const out_row = out + @as(u64, cta) * out_chunk_stride;
        if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);

        if (slot < 0) {
            const zero: Chunk = @splat(0);
            var c = tid;
            while (c < chunks) : (c += moe_cfg.dispatch_mxfp8_threads) {
                nvptx.cache.store(.{ .operator = .cache_streaming }, &out_row[c], zero);
            }
            return;
        }

        const token: u32 = @as(u32, @intCast(slot)) / top_k;
        const x_row = x + @as(u64, token) * x_chunk_stride;
        var c = tid;
        while (c < chunks) : (c += moe_cfg.dispatch_mxfp8_threads) {
            const v = nvptx.cache.load(.{ .operator = .cache_all_levels }, &x_row[c]);
            nvptx.cache.store(.{ .operator = .cache_streaming }, &out_row[c], v);
        }
        return;
    }

    const atom_row = cta - capacity;
    const used_atoms = used / 128;
    if (atom_row >= used_atoms) return;

    const S = struct {
        var slots_smem: [128]i32 addrspace(.shared) = undefined;
    };
    if (tid < 128) {
        S.slots_smem[tid] = padded_order[@as(u64, atom_row) * 128 + tid];
    }
    nvptx.barrierSyncAligned(.work_group, null);
    if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);

    const r_in = tid & 31;
    const warp_id = tid >> 5;
    const warps = moe_cfg.dispatch_mxfp8_threads / 32;

    var tok_base: [4]u64 = undefined;
    var tok_valid: [4]bool = undefined;
    inline for (0..4) |g| {
        const s = S.slots_smem[r_in + @as(u32, g) * 32];
        if (s < 0) {
            tok_valid[g] = false;
            tok_base[g] = 0;
        } else {
            tok_valid[g] = true;
            const tok: u32 = @as(u32, @intCast(s)) / top_k;
            tok_base[g] = @as(u64, tok / 128) * atoms_per_row * 128 +
                @as(u64, tok % 32) * 4 +
                @as(u64, (tok & 127) >> 5);
        }
    }

    const dst_atom_row_base: u64 = @as(u64, atom_row) * atoms_per_row;
    var atom_col = warp_id;
    while (atom_col < atoms_per_row) : (atom_col += warps) {
        const col_word_off: u64 = @as(u64, atom_col) * 128;
        var out_word: Chunk = undefined;
        inline for (0..4) |g| {
            out_word[g] = if (tok_valid[g])
                nvptx.cache.load(.{ .operator = .cache_all_levels }, &x_scale[tok_base[g] + col_word_off])
            else
                0x7f7f_7f7f;
        }
        const dst_chunk_idx = (dst_atom_row_base + atom_col) * 32 + r_in;
        nvptx.cache.store(.{ .operator = .cache_streaming }, &out_scale[dst_chunk_idx], out_word);
    }
}

pub const Select = @import("select_experts.zig").Select;
pub const Sort = @import("sort_routing.zig").Sort;
