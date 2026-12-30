//! Variable-size packed 2D convolution (`conv2d_varlen`) forward kernels for `sm_80+`.
//!
//! Single-launch, zero-workspace, zero-split-K implicit GEMM over packed batches of
//! variable-size images with ONNX DepthToSpace DCR sub-pixel-major `(i, j, c)` addressing:
//! - In-CTA geometry prologue: O(1) math when `uniform_h > 0 and uniform_w > 0`, or chunked
//!   L2 block prefix scan over `image_sizes[0..num_images]` when heterogeneous/replayable.
//! - For `kernel == 3`: direct coalesced streaming of `[C_out, C_in, 3, 3]` in `[TILE_N, 16, 9]`
//!   blocks (`18` 128-bit chunks/row) with bank-conflict-free chunk XOR swizzle (`^ ((n >> 2) & 1)`),
//!   double-buffered B spread across `tap = 0..5`, and multi-staged `cp.async` A pipeline.
//! - For `kernel == 1`: standard `128x128x32` 4-stage `cp.async` + `ldmatrix` pipeline.
//! - SMEM-staged epilogue supporting optional `pre_act` capture, `silu` activation matching
//!   `activations.pointwise` / PyTorch BF16 rounding, and coalesced fine-row `depth_to_space` stores.
//! - Programmatic Dependent Launch (`griddepcontrol`) on `sm_90+`, zero PDL instructions on `sm_80`/`sm_89`.

const std = @import("std");
const nvptx = std.nvptx;
const cp_async = nvptx.cp_async;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const cuda_math = hw_base.cuda_math;
const pointwise = @import("activations").pointwise;

const configurations = configs.conv2d_varlen;
const ConvLayout = configurations.ConvLayout;
const ConvActivation = configurations.ConvActivation;
const Tiling = configurations.Tiling;
const Chunk = bf16.Chunk;
const Sums = @Vector(4, f32);

const GlobalU8 = [*]addrspace(.global) const u8;
const GlobalU16 = [*]addrspace(.global) const u16;
const GlobalU32 = [*]addrspace(.global) const u32;

extern var shared_storage: [0]u8 align(128) addrspace(.shared);

const mma_options: nvptx.matrix.MmaOptions = .{
    .shape = .m16n8k16,
    .accumulator = .f32,
    .element = .bf16,
};

const TileMeta = struct {
    pixel_start: u32,
    h: u32,
    w: u32,
    row0: u32,
    a0: u32,
    out0: u32,
    valid: u32,
};

inline fn layoutRows(comptime layout: ConvLayout, rows: u32, r: u32) u32 {
    return switch (comptime layout) {
        .rows => rows,
        .space_to_depth => rows / (r * r),
        .depth_to_space => rows * (r * r),
    };
}

inline fn warpScanInclusiveU32(val: u32, lane: u32) u32 {
    const up_clamp = comptime nvptx.ShuffleClamp.fromWidth(.up, 32);
    var v = val;
    inline for (.{ 1, 2, 4, 8, 16 }) |delta| {
        const prev = nvptx.shflSync(.up, u32, v, delta, up_clamp, .all);
        if (lane >= delta) v += prev;
    }
    return v;
}

inline fn toPointwiseAct(comptime activation: ConvActivation) pointwise.Activation {
    return switch (comptime activation) {
        .none => .none,
        .silu => .silu,
    };
}

/// Resolves `(pixel_start, h, w, row0, a0, out0)` for `tile_m_idx`.
/// Uses O(1) integer math when `uniform_h > 0 and uniform_w > 0`; otherwise runs a
/// `threads`-wide chunked L2 block prefix scan over `image_sizes[0..num_images]`.
inline fn resolveTileMeta(
    comptime threads: u32,
    comptime a_layout: ConvLayout,
    comptime out_layout: ConvLayout,
    image_sizes: GlobalU32,
    num_images: u32,
    tile_m_idx: u32,
    a_r: u32,
    out_r: u32,
    uniform_h: u32,
    uniform_w: u32,
    tid: u32,
) TileMeta {
    if (uniform_h > 0 and uniform_w > 0) {
        const img_pixels = uniform_h * uniform_w;
        const tiles_per_img = (img_pixels + 127) / 128;
        if (tile_m_idx >= num_images * tiles_per_img) {
            return .{ .pixel_start = 0, .h = 0, .w = 0, .row0 = 0, .a0 = 0, .out0 = 0, .valid = 0 };
        }
        const img = tile_m_idx / tiles_per_img;
        const local_tile = tile_m_idx - img * tiles_per_img;
        const img_a = layoutRows(a_layout, img_pixels, a_r);
        const img_out = layoutRows(out_layout, img_pixels, out_r);
        return .{
            .pixel_start = local_tile * 128,
            .h = uniform_h,
            .w = uniform_w,
            .row0 = img * img_pixels,
            .a0 = img * img_a,
            .out0 = img * img_out,
            .valid = 1,
        };
    }

    const num_warps = threads / 32;
    const ScanShared = struct {
        warp_totals: [num_warps][4]u32,
        meta: TileMeta,
    };
    const scan_smem: *addrspace(.shared) ScanShared = @ptrCast(@alignCast(&shared_storage));
    const lane = tid & 31;
    const warp = tid >> 5;

    var base_t: u32 = 0;
    var base_r: u32 = 0;
    var base_a: u32 = 0;
    var base_o: u32 = 0;

    var chunk_start: u32 = 0;
    while (chunk_start < num_images) : (chunk_start += threads) {
        const img = chunk_start + tid;
        var h: u32 = 0;
        var w: u32 = 0;
        var r_pix: u32 = 0;
        var t_cnt: u32 = 0;
        var a_cnt: u32 = 0;
        var o_cnt: u32 = 0;
        if (img < num_images) {
            h = image_sizes[@as(u64, img) * 2];
            w = image_sizes[@as(u64, img) * 2 + 1];
            r_pix = h * w;
            t_cnt = (r_pix + 127) / 128;
            a_cnt = layoutRows(a_layout, r_pix, a_r);
            o_cnt = layoutRows(out_layout, r_pix, out_r);
        }

        const inc_t = warpScanInclusiveU32(t_cnt, lane);
        const inc_r = warpScanInclusiveU32(r_pix, lane);
        const inc_a = warpScanInclusiveU32(a_cnt, lane);
        const inc_o = warpScanInclusiveU32(o_cnt, lane);

        if (lane == 31) {
            scan_smem.warp_totals[warp][0] = inc_t;
            scan_smem.warp_totals[warp][1] = inc_r;
            scan_smem.warp_totals[warp][2] = inc_a;
            scan_smem.warp_totals[warp][3] = inc_o;
        }
        nvptx.barrierSyncAligned(.work_group, null);

        var prev_t = base_t;
        var prev_r = base_r;
        var prev_a = base_a;
        var prev_o = base_o;
        var total_t = base_t;
        var total_r = base_r;
        var total_a = base_a;
        var total_o = base_o;
        inline for (0..num_warps) |wi| {
            const wt = scan_smem.warp_totals[wi][0];
            const wr = scan_smem.warp_totals[wi][1];
            const wa = scan_smem.warp_totals[wi][2];
            const wo = scan_smem.warp_totals[wi][3];
            if (wi < warp) {
                prev_t += wt;
                prev_r += wr;
                prev_a += wa;
                prev_o += wo;
            }
            total_t += wt;
            total_r += wr;
            total_a += wa;
            total_o += wo;
        }

        if (tile_m_idx < total_t) {
            const exc_t = prev_t + inc_t - t_cnt;
            const end_t = prev_t + inc_t;
            if (img < num_images and tile_m_idx >= exc_t and tile_m_idx < end_t) {
                scan_smem.meta = .{
                    .pixel_start = (tile_m_idx - exc_t) * 128,
                    .h = h,
                    .w = w,
                    .row0 = prev_r + inc_r - r_pix,
                    .a0 = prev_a + inc_a - a_cnt,
                    .out0 = prev_o + inc_o - o_cnt,
                    .valid = 1,
                };
            }
            nvptx.barrierSyncAligned(.work_group, null);
            const result = scan_smem.meta;
            nvptx.barrierSyncAligned(.work_group, null);
            return result;
        }

        base_t = total_t;
        base_r = total_r;
        base_a = total_a;
        base_o = total_o;
        nvptx.barrierSyncAligned(.work_group, null);
    }

    return .{ .pixel_start = 0, .h = 0, .w = 0, .row0 = 0, .a0 = 0, .out0 = 0, .valid = 0 };
}

/// Shared SMEM-staged epilogue for both `k = 3` and `k = 1` kernels.
/// Converts FP32 MMA accumulators to BF16 in `Staged`, writes optional `pre_act`, applies
/// optional `silu` on the rounded BF16 value, and stores in `out_layout` order.
inline fn storeEpilogue(
    comptime out_layout: ConvLayout,
    comptime activation: ConvActivation,
    comptime tiling: Tiling,
    accumulators: *const [tiling.warp_m / 16][tiling.warp_n / 8]Sums,
    out_u16: [*]addrspace(.global) u16,
    pre_u16: [*]allowzero addrspace(.global) u16,
    meta: TileMeta,
    n_start: u32,
    c_out: u32,
    out_r: u32,
    warp_row: u32,
    warp_n: u32,
    lane: u32,
    tid: u32,
) void {
    const threads = comptime tiling.threads();
    const warps_m = comptime tiling.tile_m / tiling.warp_m;
    const Staged = [tiling.tile_m][tiling.tile_n + configurations.staged_padding]u16;
    const staged: *addrspace(.shared) Staged = @ptrCast(@alignCast(&shared_storage));

    nvptx.barrierSyncAligned(.work_group, null);

    // Stage FP32 accumulators as BF16 pairs into shared memory (PTX ISA 9.7.16.5.8).
    inline for (0..tiling.warp_m / 16) |i| {
        const frag_row = (@as(u32, i) * warps_m + warp_row) * 16;
        inline for (0..tiling.warp_n / 8) |j| {
            const frag = accumulators[i][j];
            const col = warp_n + @as(u32, j) * 8 + (lane & 3) * 2;
            inline for (0..2) |row_half| {
                const row = frag_row + (lane >> 2) + @as(u32, row_half) * 8;
                const pair_ptr: *addrspace(.shared) u32 = @ptrCast(@alignCast(&staged[row][col]));
                pair_ptr.* = bf16.pack(frag[row_half * 2], frag[row_half * 2 + 1]);
            }
        }
    }

    nvptx.barrierSyncAligned(.work_group, null);
    if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);

    const img_pixels = meta.h * meta.w;
    const act = comptime toPointwiseAct(activation);

    const has_pre_act = @intFromPtr(pre_u16) != 0;
    const out_aligned16 = ((@intFromPtr(out_u16) | @intFromPtr(pre_u16)) & 15) == 0;

    switch (comptime out_layout) {
        .rows => {
            if (out_aligned16 and (c_out & 7) == 0) {
                const out_chunk: [*]addrspace(.global) Chunk = @ptrCast(@alignCast(out_u16));
                const pre_chunk: [*]allowzero addrspace(.global) Chunk = @ptrCast(@alignCast(pre_u16));
                const chunk_cols = comptime tiling.tile_n / 8;
                const total_chunks = comptime tiling.tile_m * chunk_cols;
                const passes = comptime total_chunks / threads;
                const batch = comptime if (activation == .none) passes else if (passes % 2 == 0) 2 else 1;
                var first: u32 = 0;
                while (first < passes) : (first += batch) {
                    inline for (0..batch) |off| {
                        const idx = tid + (first + @as(u32, off)) * threads;
                        const local_m = idx / chunk_cols;
                        const local_n = (idx % chunk_cols) * 8;
                        const pixel = meta.pixel_start + local_m;
                        const col = n_start + local_n;
                        if (pixel < img_pixels and col < c_out) {
                            const pre_val = @as(*addrspace(.shared) const Chunk, @ptrCast(@alignCast(&staged[local_m][local_n]))).*;
                            const global_row: u64 = @as(u64, meta.out0) + pixel;
                            const chunk_idx = (global_row * c_out + col) >> 3;
                            if (has_pre_act) {
                                nvptx.cache.store(.{ .operator = .cache_streaming }, &pre_chunk[chunk_idx], pre_val);
                            }
                            const out_val = pointwise.activateChunk(act, pre_val);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &out_chunk[chunk_idx], out_val);
                        }
                    }
                }
            } else {
                const total_elems = comptime tiling.tile_m * tiling.tile_n;
                var idx = tid;
                while (idx < total_elems) : (idx += threads) {
                    const local_m = idx / tiling.tile_n;
                    const local_n = idx % tiling.tile_n;
                    const pixel = meta.pixel_start + local_m;
                    const col = n_start + local_n;
                    if (pixel < img_pixels and col < c_out) {
                        const pre_raw = staged[local_m][local_n];
                        const elem_idx = (@as(u64, meta.out0) + pixel) * c_out + col;
                        if (has_pre_act) pre_u16[elem_idx] = pre_raw;
                        const out_raw = if (comptime activation == .silu)
                            nvptx.bf16FromF32(cuda_math.silu(bf16.toF32(pre_raw)))
                        else
                            pre_raw;
                        out_u16[elem_idx] = out_raw;
                    }
                }
            }
        },
        .space_to_depth => {
            const r = out_r;
            const r2 = r * r;
            const w_coarse = meta.w / r;
            if (out_aligned16 and (c_out & 7) == 0) {
                const out_chunk: [*]addrspace(.global) Chunk = @ptrCast(@alignCast(out_u16));
                const pre_chunk: [*]allowzero addrspace(.global) Chunk = @ptrCast(@alignCast(pre_u16));
                const chunk_cols = comptime tiling.tile_n / 8;
                const total_chunks = comptime tiling.tile_m * chunk_cols;
                const passes = comptime total_chunks / threads;
                inline for (0..passes) |pass| {
                    const idx = tid + @as(u32, pass) * threads;
                    const local_m = idx / chunk_cols;
                    const local_n = (idx % chunk_cols) * 8;
                    const pixel = meta.pixel_start + local_m;
                    const col = n_start + local_n;
                    if (pixel < img_pixels and col < c_out) {
                        const y = pixel / meta.w;
                        const x = pixel - y * meta.w;
                        const cy = y / r;
                        const cx = x / r;
                        const sub = (y - cy * r) * r + (x - cx * r);
                        const view_row: u64 = @as(u64, meta.out0 + cy * w_coarse + cx) * r2 + sub;
                        const chunk_idx = (view_row * c_out + col) >> 3;
                        const pre_val = @as(*addrspace(.shared) const Chunk, @ptrCast(@alignCast(&staged[local_m][local_n]))).*;
                        if (has_pre_act) {
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &pre_chunk[chunk_idx], pre_val);
                        }
                        const out_val = pointwise.activateChunk(act, pre_val);
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &out_chunk[chunk_idx], out_val);
                    }
                }
            } else {
                const total_elems = comptime tiling.tile_m * tiling.tile_n;
                var idx = tid;
                while (idx < total_elems) : (idx += threads) {
                    const local_m = idx / tiling.tile_n;
                    const local_n = idx % tiling.tile_n;
                    const pixel = meta.pixel_start + local_m;
                    const col = n_start + local_n;
                    if (pixel < img_pixels and col < c_out) {
                        const y = pixel / meta.w;
                        const x = pixel - y * meta.w;
                        const cy = y / r;
                        const cx = x / r;
                        const sub = (y - cy * r) * r + (x - cx * r);
                        const view_row: u64 = @as(u64, meta.out0 + cy * w_coarse + cx) * r2 + sub;
                        const elem_idx = view_row * c_out + col;
                        const pre_raw = staged[local_m][local_n];
                        if (has_pre_act) pre_u16[elem_idx] = pre_raw;
                        const out_raw = if (comptime activation == .silu)
                            nvptx.bf16FromF32(cuda_math.silu(bf16.toF32(pre_raw)))
                        else
                            pre_raw;
                        out_u16[elem_idx] = out_raw;
                    }
                }
            }
        },
        .depth_to_space => {
            const r = out_r;
            const r2 = r * r;
            const c_fine = c_out / r2;
            const run = r * c_fine; // contiguous BF16 elements per coarse pixel along fine row `y * r + i`
            const w_fine = meta.w * r;

            // When `run % 8 == 0`, `c_out % 8 == 0`, and base pointers are 16-byte aligned
            // (e.g. `r = 8, c_fine = 3 => run = 24`), every 8-BF16 chunk stays within one fine
            // row `y * r + i` and is 16-byte aligned, letting warps write contiguous 128-bit
            // segments across consecutive coarse `x`.
            if (out_aligned16 and (run & 7) == 0 and (c_out & 7) == 0) {
                const out_chunk: [*]addrspace(.global) Chunk = @ptrCast(@alignCast(out_u16));
                const pre_chunk: [*]allowzero addrspace(.global) Chunk = @ptrCast(@alignCast(pre_u16));
                const chunk_cols = comptime tiling.tile_n / 8;
                const run_chunks = run >> 3;
                if ((chunk_cols % run_chunks) == 0 and (n_start % run) == 0) {
                    // Tile-aligned fine rows (e.g. `128x96x16` with `r = 8, c_fine = 3 => run = 24`):
                    // iterate `sub_i` outer and linearize `(local_m, ch)` inner so every warp writes
                    // 512 contiguous bytes along a single fine row with full 128B DRAM bursts.
                    const rows_per_n_tile = chunk_cols / run_chunks;
                    const base_sub_i = n_start / run;
                    const row_chunks_total = tiling.tile_m * run_chunks;
                    const lm0 = tid / run_chunks;
                    const ch0 = tid - lm0 * run_chunks;
                    const step_m = threads / run_chunks;
                    const step_c = threads - step_m * run_chunks;

                    const y0 = meta.pixel_start / meta.w;
                    const x0 = meta.pixel_start - y0 * meta.w;
                    const single_row_full = (x0 + tiling.tile_m <= meta.w) and (meta.pixel_start + tiling.tile_m <= img_pixels);

                    var si: u32 = 0;
                    while (si < rows_per_n_tile) : (si += 1) {
                        const local_n_base = si * run;
                        if (n_start + local_n_base >= c_out) break;
                        const sub_i = base_sub_i + si;
                        var lin = tid;
                        var lm = lm0;
                        var ch = ch0;
                        if (single_row_full) {
                            const base_chunk: u64 = ((@as(u64, meta.out0) +
                                @as(u64, y0 * r + sub_i) * w_fine + @as(u64, x0 * r)) * c_fine) >> 3;
                            while (lin < row_chunks_total) {
                                const pre_val = @as(*addrspace(.shared) const Chunk, @ptrCast(@alignCast(&staged[lm][local_n_base + ch * 8]))).*;
                                const chunk_idx = base_chunk + lin;
                                if (has_pre_act) {
                                    nvptx.cache.store(.{ .operator = .cache_streaming }, &pre_chunk[chunk_idx], pre_val);
                                }
                                const out_val = pointwise.activateChunk(act, pre_val);
                                nvptx.cache.store(.{ .operator = .cache_streaming }, &out_chunk[chunk_idx], out_val);
                                lin += threads;
                                lm += step_m;
                                ch += step_c;
                                if (ch >= run_chunks) {
                                    ch -= run_chunks;
                                    lm += 1;
                                }
                            }
                        } else {
                            while (lin < row_chunks_total) {
                                const pixel = meta.pixel_start + lm;
                                if (pixel < img_pixels) {
                                    const y = pixel / meta.w;
                                    const x = pixel - y * meta.w;
                                    const fine_base: u64 = @as(u64, meta.out0) +
                                        @as(u64, y * r + sub_i) * w_fine + @as(u64, x * r);
                                    const chunk_idx = (fine_base * c_fine + ch * 8) >> 3;
                                    const pre_val = @as(*addrspace(.shared) const Chunk, @ptrCast(@alignCast(&staged[lm][local_n_base + ch * 8]))).*;
                                    if (has_pre_act) {
                                        nvptx.cache.store(.{ .operator = .cache_streaming }, &pre_chunk[chunk_idx], pre_val);
                                    }
                                    const out_val = pointwise.activateChunk(act, pre_val);
                                    nvptx.cache.store(.{ .operator = .cache_streaming }, &out_chunk[chunk_idx], out_val);
                                }
                                lin += threads;
                                lm += step_m;
                                ch += step_c;
                                if (ch >= run_chunks) {
                                    ch -= run_chunks;
                                    lm += 1;
                                }
                            }
                        }
                    }
                } else {
                    const total_chunks = comptime tiling.tile_m * chunk_cols;
                    const passes = comptime total_chunks / threads;
                    inline for (0..passes) |pass| {
                        const idx = tid + @as(u32, pass) * threads;
                        const local_m = idx / chunk_cols;
                        const local_n = (idx % chunk_cols) * 8;
                        const pixel = meta.pixel_start + local_m;
                        const col = n_start + local_n;
                        if (pixel < img_pixels and col < c_out) {
                            const y = pixel / meta.w;
                            const x = pixel - y * meta.w;
                            const sub_i = col / run;
                            const in_row = col - sub_i * run;
                            const fine_base: u64 = @as(u64, meta.out0) +
                                @as(u64, y * r + sub_i) * w_fine + @as(u64, x * r);
                            const chunk_idx = (fine_base * c_fine + in_row) >> 3;
                            const pre_val = @as(*addrspace(.shared) const Chunk, @ptrCast(@alignCast(&staged[local_m][local_n]))).*;
                            if (has_pre_act) {
                                nvptx.cache.store(.{ .operator = .cache_streaming }, &pre_chunk[chunk_idx], pre_val);
                            }
                            const out_val = pointwise.activateChunk(act, pre_val);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &out_chunk[chunk_idx], out_val);
                        }
                    }
                }
            } else {
                const total_elems = comptime tiling.tile_m * tiling.tile_n;
                var idx = tid;
                while (idx < total_elems) : (idx += threads) {
                    const local_m = idx / tiling.tile_n;
                    const local_n = idx % tiling.tile_n;
                    const pixel = meta.pixel_start + local_m;
                    const col = n_start + local_n;
                    if (pixel < img_pixels and col < c_out) {
                        const y = pixel / meta.w;
                        const x = pixel - y * meta.w;
                        const sub_i = col / run;
                        const in_row = col - sub_i * run;
                        const fine_base: u64 = @as(u64, meta.out0) +
                            @as(u64, y * r + sub_i) * w_fine + @as(u64, x * r);
                        const elem_idx = fine_base * c_fine + in_row;
                        const pre_raw = staged[local_m][local_n];
                        if (has_pre_act) pre_u16[elem_idx] = pre_raw;
                        const out_raw = if (comptime activation == .silu)
                            nvptx.bf16FromF32(cuda_math.silu(bf16.toF32(pre_raw)))
                        else
                            pre_raw;
                        out_u16[elem_idx] = out_raw;
                    }
                }
            }
        },
    }
}

/// Emits `cp.async.cg.shared.global.L2::128B` (PTX ISA 9.7.10.28.3.1) for a 16-byte chunk.
inline fn cpAsyncCg128B(
    dst: *addrspace(.shared) Chunk,
    src: *addrspace(.global) const Chunk,
) void {
    asm volatile ("cp.async.cg.shared.global.L2::128B [%[dst]], [%[src]], 16;"
        :
        : [dst] "r" (dst),
          [src] "l" (src),
        : .{ .memory = true });
}

/// Specializes `conv2d_varlen` for `kernel == 3`, `(a_layout, out_layout, activation, tiling)`.
pub fn Conv3x3(
    comptime a_layout: ConvLayout,
    comptime out_layout: ConvLayout,
    comptime activation: ConvActivation,
    comptime tiling: Tiling,
) type {
    comptime {
        std.debug.assert(tiling.kernel == 3);
        std.debug.assert(tiling.tile_m == 128);
        std.debug.assert(tiling.tile_k == 16);
        std.debug.assert(tiling.b_stages == 2);
        std.debug.assert(tiling.a_stages == 3 or tiling.a_stages == 4 or tiling.a_stages == 6);
        std.debug.assert(tiling.warp_m % 16 == 0 and tiling.warp_n % 8 == 0);
    }

    const threads = tiling.threads();
    const warps_m = tiling.tile_m / tiling.warp_m;
    const warps_n = tiling.tile_n / tiling.warp_n;
    const mma_m = tiling.warp_m / 16;
    const mma_n = tiling.warp_n / 8;
    const a_row_chunks = 2; // tile_k / 8 = 16 / 8 = 2
    const b_row_chunks = 18; // tile_k * 9 / 8 = 144 / 8 = 18
    const b_total_chunks = tiling.tile_n * b_row_chunks;
    const b_passes = (b_total_chunks + threads - 1) / threads; // 7 for 128x96, 9 for 128x128 & 128x64, 18 for 128x256
    const a_passes = (tiling.tile_m * a_row_chunks) / threads; // 1 for 256 threads, 2 for 128 threads
    const batched_2tap = (tiling.a_stages == 6);
    const prefetch = if (batched_2tap) 4 else tiling.a_stages - 1;
    const b_passes_per_tap = if (batched_2tap) 4 else if (b_passes == 18) 3 else 2;
    const last_b_tap = (b_passes + b_passes_per_tap - 1) / b_passes_per_tap - 1;

    comptime {
        std.debug.assert(b_passes * threads >= b_total_chunks);
        std.debug.assert(a_passes * threads == tiling.tile_m * a_row_chunks);
        if (batched_2tap) {
            // Front-load B passes into steps 0..2 (`g = 0..1`) and 10..12 (`g = 5..6`) so most
            // or all B loads commit in `g = 0`/`g = 5` and finish well before step 8 / step 17.
            std.debug.assert(b_passes <= 3 * b_passes_per_tap);
        } else {
            // Guarantees `tiles.b[b_nxt]` is completed and barrier-synced by tap 7's `waitGroup(prefetch - 1)`,
            // so tap 8 can overlap `b_nxt` LDS.U16 loads behind its final-row HMMAs before tap 8's barrier.
            std.debug.assert(last_b_tap <= 7 - (prefetch - 1));
        }
    }

    const Tiles = struct {
        a: [tiling.a_stages][tiling.tile_m * a_row_chunks]Chunk,
        b: [tiling.b_stages][b_total_chunks]Chunk,
    };
    const Accumulators = [mma_m][mma_n]Sums;
    const BFragments = [mma_n]@Vector(2, u32);

    comptime {
        std.debug.assert(@sizeOf(Tiles) <= tiling.sharedBytes());
        std.debug.assert(tiling.tile_m * (tiling.tile_n + configurations.staged_padding) * 2 <= tiling.sharedBytes());
    }

    return struct {
        const tiles: *addrspace(.shared) Tiles = @ptrCast(@alignCast(&shared_storage));

        inline fn swizzleA(row: u32, chunk: u32) u32 {
            return row * a_row_chunks + (chunk ^ ((row >> 2) & 1));
        }

        inline fn swizzleB(row: u32, chunk: u32) u32 {
            return row * b_row_chunks + (chunk ^ ((row >> 2) & 1));
        }

        /// Loads one A fragment from a pre-offset stage pointer via bank-conflict-free `ldmatrix.x4`
        /// (PTX ISA 9.7.16.5.15), folding `i * warps_m * 16 * a_row_chunks` into the immediate offset.
        inline fn loadAFragBase(a_base: [*]addrspace(.shared) const Chunk, comptime i: u32) @Vector(4, u32) {
            return nvptx.ldmatrix(.x4, false, &a_base[@as(u32, i) * warps_m * 16 * a_row_chunks]);
        }

        inline fn loadAFrag(a_stage: u32, comptime i: u32, a_slot: u32) @Vector(4, u32) {
            const slot = a_slot + @as(u32, i) * warps_m * 16 * a_row_chunks;
            return nvptx.ldmatrix(.x4, false, &tiles.a[a_stage][slot]);
        }

        const BStagePtrs = struct {
            p0: [*]addrspace(.shared) const u16,
            p1: [*]addrspace(.shared) const u16,
            p2: [*]addrspace(.shared) const u16,
            p3: [*]addrspace(.shared) const u16,
        };

        /// Computes the 4 shared-memory base pointers for `tap` in `tiles.b[b_stage]` once per tap
        /// so `j = 0..mma_n-1` folds `j * 2304` directly into `LDS.U16` immediate offsets.
        inline fn bTapPtrs(
            comptime b_stage: u32,
            comptime tap: u32,
            b_row0_bytes: u32,
            base_t: u32,
            flip16: u32,
        ) BStagePtrs {
            const stage_bytes: [*]addrspace(.shared) const u8 = @ptrCast(&tiles.b[b_stage][0]);
            const off0 = (base_t + (0 * 9 + tap) * 2) ^ flip16;
            const off1 = (base_t + (1 * 9 + tap) * 2) ^ flip16;
            const off2 = (base_t + (8 * 9 + tap) * 2) ^ flip16;
            const off3 = (base_t + (9 * 9 + tap) * 2) ^ flip16;
            return .{
                .p0 = @ptrCast(@alignCast(stage_bytes + (b_row0_bytes + off0))),
                .p1 = @ptrCast(@alignCast(stage_bytes + (b_row0_bytes + off1))),
                .p2 = @ptrCast(@alignCast(stage_bytes + (b_row0_bytes + off2))),
                .p3 = @ptrCast(@alignCast(stage_bytes + (b_row0_bytes + off3))),
            };
        }

        inline fn loadBFragFromPtrs(ptrs: BStagePtrs, comptime j: u32) @Vector(2, u32) {
            const stride_u16 = @as(u32, j) * (8 * 144);
            const h0: u32 = ptrs.p0[stride_u16];
            const h1: u32 = ptrs.p1[stride_u16];
            const h2: u32 = ptrs.p2[stride_u16];
            const h3: u32 = ptrs.p3[stride_u16];
            return .{ h0 | (h1 << 16), h2 | (h3 << 16) };
        }

        /// Loads all `mma_n` B fragments for `tap` from `tiles.b[b_stage]` with zero bank conflicts.
        /// Each row of `tiles.b` holds 144 BF16 (`16` channels x `9` taps) with chunk XOR swizzle
        /// `((row >> 2) & 1)`, which translates directly to `byte_off ^ (flip << 4)`.
        inline fn loadBFrags(
            comptime b_stage: u32,
            comptime tap: u32,
            b_row0_bytes: u32,
            base_t: u32,
            flip16: u32,
        ) BFragments {
            const ptrs = bTapPtrs(b_stage, tap, b_row0_bytes, base_t, flip16);
            var frags: BFragments = undefined;
            inline for (0..mma_n) |j| {
                frags[j] = loadBFragFromPtrs(ptrs, j);
            }
            return frags;
        }

        /// Precomputes the 9 tap row indices and 9-bit validity bitmask for one conv pixel.
        const TapCoords = struct {
            a_rows: [9]u32,
            skip_center: u32,
            valid_mask: u32,
            w: u32,

            inline fn switchToSkip(self: *TapCoords) void {
                inline for (0..9) |tap| {
                    const dy: i32 = @as(i32, @intCast(tap / 3)) - 1;
                    const dx: i32 = @as(i32, @intCast(tap % 3)) - 1;
                    const ok = ((self.valid_mask >> tap) & 1) != 0;
                    self.a_rows[tap] = if (ok)
                        @intCast(@as(i32, @intCast(self.skip_center)) + dy * @as(i32, @intCast(self.w)) + dx)
                    else
                        0;
                }
            }
        };

        inline fn initTapCoords(
            meta: TileMeta,
            local_m: u32,
            a_r: u32,
        ) TapCoords {
            const img_pixels = meta.h * meta.w;
            const pixel = meta.pixel_start + local_m;
            const in_img = pixel < img_pixels;
            const safe_pix = if (in_img) pixel else 0;
            const y = safe_pix / meta.w;
            const x = safe_pix - y * meta.w;
            const r2 = a_r * a_r;
            const w_coarse = if (comptime a_layout == .space_to_depth) meta.w / a_r else 1;
            const w_fine = if (comptime a_layout == .depth_to_space) meta.w * a_r else 1;

            var coords: TapCoords = .{
                .a_rows = undefined,
                .skip_center = meta.row0 + safe_pix,
                .valid_mask = 0,
                .w = meta.w,
            };

            inline for (0..9) |tap| {
                const dy: i32 = @as(i32, @intCast(tap / 3)) - 1;
                const dx: i32 = @as(i32, @intCast(tap % 3)) - 1;
                const iy_s = @as(i32, @intCast(y)) + dy;
                const ix_s = @as(i32, @intCast(x)) + dx;
                const ok = in_img and
                    iy_s >= 0 and iy_s < @as(i32, @intCast(meta.h)) and
                    ix_s >= 0 and ix_s < @as(i32, @intCast(meta.w));
                if (ok) coords.valid_mask |= (@as(u32, 1) << tap);
                const iy: u32 = if (ok) @intCast(iy_s) else 0;
                const ix: u32 = if (ok) @intCast(ix_s) else 0;
                coords.a_rows[tap] = switch (comptime a_layout) {
                    .rows => meta.a0 + iy * meta.w + ix,
                    .space_to_depth => blk: {
                        const cy = iy / a_r;
                        const cx = ix / a_r;
                        const sub = (iy - cy * a_r) * a_r + (ix - cx * a_r);
                        break :blk (meta.a0 + cy * w_coarse + cx) * r2 + sub;
                    },
                    .depth_to_space => meta.a0 + (iy * a_r) * w_fine + (ix * a_r),
                };
            }
            return coords;
        }

        /// Issues `a_passes` 16-byte L1-cached `cp.async.ca` loads of A/skip for `(c_block, tap)`
        /// into `tiles.a[a_stage]`. Caching A in L1 captures the 9x spatial halo reuse across taps
        /// while B streams via `cp.async.cg.L2::128B` without evicting A from L1.
        /// For `a_passes == 2` (`128` threads), adjacent lanes `(tid >> 1, tid & 1)` read the two
        /// 16-byte halves of the same row in one coalesced 32-byte sector transaction.
        inline fn copyATap(
            a_stage: u32,
            comptime tap: u32,
            c_block: u32,
            src_bytes: GlobalU8,
            src_byte_stride: u32,
            col_byte_sub: u32,
            skip_bytes: GlobalU8,
            c_a_seen: u32,
            c_b: u32,
            a_r: u32,
            c_a_fine: u32,
            w_fine: u32,
            coords: *const [a_passes]TapCoords,
            a_smem_slots: [a_passes]u32,
            t_chunk: u32,
        ) void {
            if (comptime a_layout != .depth_to_space) {
                // `col_base` is CTA-uniform (`u8` pointer), so each pass lowers to a single
                // `IMAD.WIDE.U32` + predicated `LDGSTS.E.128` (PTX ISA 9.7.10.28.3.1 guarantees
                // zero global reads when `src_size == 0`, and `coords[p].a_rows[tap]` stays in-bounds).
                const col_bytes = c_block * 32 + t_chunk * 16 - col_byte_sub;
                const col_base = src_bytes + col_bytes;
                inline for (0..a_passes) |p| {
                    const tap_valid = ((coords[p].valid_mask >> tap) & 1) != 0;
                    const dst = &tiles.a[a_stage][a_smem_slots[p]];
                    const src: *addrspace(.global) const Chunk =
                        @ptrCast(@alignCast(col_base + @as(u64, coords[p].a_rows[tap]) * src_byte_stride));
                    cp_async.copyZeroFill(.cache_all_levels, dst, src, if (tap_valid) 16 else 0);
                }
            } else {
                const col = c_block * 16 + t_chunk * 8;
                const dy: i32 = @as(i32, @intCast(tap / 3)) - 1;
                const dx: i32 = @as(i32, @intCast(tap % 3)) - 1;
                inline for (0..a_passes) |p| {
                    const tap_valid = ((coords[p].valid_mask >> tap) & 1) != 0;
                    const dst = &tiles.a[a_stage][a_smem_slots[p]];
                    if (col < c_a_seen) {
                        const sub = col / c_a_fine;
                        const cf = col - sub * c_a_fine;
                        const sub_i = sub / a_r;
                        const sub_j = sub - sub_i * a_r;
                        const fine_row = coords[p].a_rows[tap] + sub_i * w_fine + sub_j;
                        const off = if (tap_valid) (@as(u64, fine_row) * c_a_fine + cf) * 2 else 0;
                        const src: *addrspace(.global) const Chunk = @ptrCast(@alignCast(src_bytes + off));
                        cp_async.copyZeroFill(.cache_all_levels, dst, src, if (tap_valid) 16 else 0);
                    } else {
                        const skip_row: u32 = if (tap_valid)
                            @intCast(@as(i32, @intCast(coords[p].skip_center)) + dy * @as(i32, @intCast(coords[p].w)) + dx)
                        else
                            0;
                        const off = if (tap_valid) (@as(u64, skip_row) * c_b + (col - c_a_seen)) * 2 else 0;
                        const src: *addrspace(.global) const Chunk = @ptrCast(@alignCast(skip_bytes + off));
                        cp_async.copyZeroFill(.cache_all_levels, dst, src, if (tap_valid) 16 else 0);
                    }
                }
            }
        }

        /// Issues a slice `[start_pass .. end_pass)` of `cp.async.cg.L2::128B` loads of B for
        /// `c_block` into `tiles.b[b_stage]`, using byte-addressed pointers so each load lowers
        /// to one `IMAD.WIDE.U32` with zero B address tables live across the mainloop.
        inline fn copyBSlice(
            comptime b_stage: u32,
            comptime start_pass: u32,
            comptime end_pass: u32,
            c_block: u32,
            weight_bytes: GlobalU8,
            w_nbase_bytes: GlobalU8,
            weight_row_bytes: u32,
            n_start: u32,
            c_out: u32,
            full_b_tile: bool,
            tid: u32,
        ) void {
            const w_cb_base = w_nbase_bytes + @as(u64, c_block) * 288;
            if (full_b_tile) {
                inline for (start_pass..end_pass) |p| {
                    const flat = @as(u32, p) * threads + tid;
                    if (comptime (p + 1) * threads <= b_total_chunks) {
                        const local_n = flat / b_row_chunks;
                        const ch = flat - local_n * b_row_chunks;
                        const dst = &tiles.b[b_stage][swizzleB(local_n, ch)];
                        const src: *addrspace(.global) const Chunk = @ptrCast(@alignCast(
                            w_cb_base + (@as(u64, local_n) * weight_row_bytes + @as(u64, ch) * 16),
                        ));
                        cpAsyncCg128B(dst, src);
                    } else if (flat < b_total_chunks) {
                        const local_n = flat / b_row_chunks;
                        const ch = flat - local_n * b_row_chunks;
                        const dst = &tiles.b[b_stage][swizzleB(local_n, ch)];
                        const src: *addrspace(.global) const Chunk = @ptrCast(@alignCast(
                            w_cb_base + (@as(u64, local_n) * weight_row_bytes + @as(u64, ch) * 16),
                        ));
                        cpAsyncCg128B(dst, src);
                    }
                }
            } else {
                inline for (start_pass..end_pass) |p| {
                    const flat = @as(u32, p) * threads + tid;
                    if (comptime (p + 1) * threads <= b_total_chunks) {
                        const local_n = flat / b_row_chunks;
                        const ch = flat - local_n * b_row_chunks;
                        const ok = n_start + local_n < c_out;
                        const dst = &tiles.b[b_stage][swizzleB(local_n, ch)];
                        const src: *addrspace(.global) const Chunk = @ptrCast(@alignCast(
                            if (ok) w_cb_base + (@as(u64, local_n) * weight_row_bytes + @as(u64, ch) * 16) else weight_bytes,
                        ));
                        cp_async.copyZeroFill(.cache_global_level, dst, src, if (ok) 16 else 0);
                    } else if (flat < b_total_chunks) {
                        const local_n = flat / b_row_chunks;
                        const ch = flat - local_n * b_row_chunks;
                        const ok = n_start + local_n < c_out;
                        const dst = &tiles.b[b_stage][swizzleB(local_n, ch)];
                        const src: *addrspace(.global) const Chunk = @ptrCast(@alignCast(
                            if (ok) w_cb_base + (@as(u64, local_n) * weight_row_bytes + @as(u64, ch) * 16) else weight_bytes,
                        ));
                        cp_async.copyZeroFill(.cache_global_level, dst, src, if (ok) 16 else 0);
                    }
                }
            }
        }

        /// Scalar synchronous SMEM fallback for unaligned channel counts (`c_in % 8 != 0`,
        /// `c_a_seen % 8 != 0`, `c_b % 8 != 0`, or `a_layout == .depth_to_space and c_a_fine % 8 != 0`).
        inline fn runScalarFallback(
            accumulators: *Accumulators,
            a_ptr: GlobalU16,
            weight_ptr: GlobalU16,
            skip_ptr: GlobalU16,
            meta: TileMeta,
            n_start: u32,
            c_a_seen: u32,
            c_b: u32,
            c_out: u32,
            a_r: u32,
            a_slot: u32,
            b_row0_bytes: u32,
            base_t: u32,
            flip16: u32,
            tid: u32,
        ) void {
            const c_in = c_a_seen + c_b;
            const num_c_blocks = (c_in + 15) / 16;
            const img_pixels = meta.h * meta.w;
            const r2 = a_r * a_r;
            const c_a_fine = if (comptime a_layout == .depth_to_space) c_a_seen / r2 else 1;
            const w_coarse = if (comptime a_layout == .space_to_depth) meta.w / a_r else 1;
            const w_fine = if (comptime a_layout == .depth_to_space) meta.w * a_r else 1;

            const a_u16_base: [*]addrspace(.shared) u16 = @ptrCast(&tiles.a[0][0]);
            const b_u16_base: [*]addrspace(.shared) u16 = @ptrCast(&tiles.b[0][0]);

            var c_block: u32 = 0;
            while (c_block < num_c_blocks) : (c_block += 1) {
                const c0 = c_block * 16;

                // Load B for this c_block into tiles.b[0] with identical chunk XOR swizzle.
                var b_idx = tid;
                const total_b_u16 = comptime tiling.tile_n * 144;
                while (b_idx < total_b_u16) : (b_idx += threads) {
                    const local_n = b_idx / 144;
                    const elem = b_idx - local_n * 144;
                    const dc = elem / 9;
                    const tap_i = elem - dc * 9;
                    const n_row = n_start + local_n;
                    const col = c0 + dc;
                    const val: u16 = if (n_row < c_out and col < c_in)
                        weight_ptr[(@as(u64, n_row) * c_in + col) * 9 + tap_i]
                    else
                        0;
                    const ch = elem / 8;
                    const sub = elem & 7;
                    const swz_ch = ch ^ ((local_n >> 2) & 1);
                    b_u16_base[(local_n * b_row_chunks + swz_ch) * 8 + sub] = val;
                }

                inline for (0..9) |tap| {
                    const dy: i32 = @as(i32, @intCast(tap / 3)) - 1;
                    const dx: i32 = @as(i32, @intCast(tap % 3)) - 1;
                    var a_idx = tid;
                    const total_a_u16 = comptime tiling.tile_m * 16;
                    while (a_idx < total_a_u16) : (a_idx += threads) {
                        const local_m = a_idx / 16;
                        const dc = a_idx & 15;
                        const pixel = meta.pixel_start + local_m;
                        const col = c0 + dc;
                        var val: u16 = 0;
                        if (pixel < img_pixels and col < c_in) {
                            const y = pixel / meta.w;
                            const x = pixel - y * meta.w;
                            const iy_s = @as(i32, @intCast(y)) + dy;
                            const ix_s = @as(i32, @intCast(x)) + dx;
                            if (iy_s >= 0 and iy_s < @as(i32, @intCast(meta.h)) and
                                ix_s >= 0 and ix_s < @as(i32, @intCast(meta.w)))
                            {
                                const iy: u32 = @intCast(iy_s);
                                const ix: u32 = @intCast(ix_s);
                                if (col < c_a_seen) {
                                    val = switch (comptime a_layout) {
                                        .rows => a_ptr[@as(u64, meta.a0 + iy * meta.w + ix) * c_a_seen + col],
                                        .space_to_depth => blk: {
                                            const cy = iy / a_r;
                                            const cx = ix / a_r;
                                            const sub = (iy - cy * a_r) * a_r + (ix - cx * a_r);
                                            const vr: u64 = @as(u64, meta.a0 + cy * w_coarse + cx) * r2 + sub;
                                            break :blk a_ptr[vr * c_a_seen + col];
                                        },
                                        .depth_to_space => blk: {
                                            const sub = col / c_a_fine;
                                            const cf = col - sub * c_a_fine;
                                            const sub_i = sub / a_r;
                                            const sub_j = sub - sub_i * a_r;
                                            const fr: u64 = @as(u64, meta.a0) + @as(u64, iy * a_r + sub_i) * w_fine + (ix * a_r + sub_j);
                                            break :blk a_ptr[fr * c_a_fine + cf];
                                        },
                                    };
                                } else {
                                    val = skip_ptr[@as(u64, meta.row0 + iy * meta.w + ix) * c_b + (col - c_a_seen)];
                                }
                            }
                        }
                        const ch = dc >> 3;
                        const sub = dc & 7;
                        const swz_ch = ch ^ ((local_m >> 2) & 1);
                        a_u16_base[(local_m * a_row_chunks + swz_ch) * 8 + sub] = val;
                    }

                    nvptx.barrierSyncAligned(.work_group, null);

                    const b_frags = loadBFrags(0, tap, b_row0_bytes, base_t, flip16);
                    inline for (0..mma_m) |i| {
                        const a_frag = loadAFrag(0, i, a_slot);
                        inline for (0..mma_n) |j| {
                            accumulators[i][j] = nvptx.mmaSync(mma_options, a_frag, b_frags[j], accumulators[i][j]);
                        }
                    }

                    nvptx.barrierSyncAligned(.work_group, null);
                }
            }
        }

        pub fn kernel(args_wire: anytype) void {
            const a_ptr: GlobalU16 = args_wire.a;
            const weight_ptr: GlobalU16 = args_wire.weight;
            const skip_ptr: GlobalU16 = if (@intFromPtr(args_wire.skip) != 0) @ptrFromInt(@intFromPtr(args_wire.skip)) else a_ptr;
            const out_ptr = args_wire.out;
            const pre_act_ptr = args_wire.pre_act;
            const image_sizes: GlobalU32 = args_wire.image_sizes;
            const num_images = args_wire.num_images;
            const total_tiles = args_wire.total_tiles;
            const c_a_seen = args_wire.c_a_seen;
            const c_b = args_wire.c_b;
            const c_out = args_wire.c_out;
            const a_r = args_wire.a_r;
            const out_r = args_wire.out_r;
            const uniform_h = args_wire.uniform_h;
            const uniform_w = args_wire.uniform_w;
            const panel = args_wire.panel;
            const by_columns = args_wire.by_columns;

            @setEvalBranchQuota(200_000);
            const tid = @workItemId(0);
            const tiles_n = (c_out + tiling.tile_n - 1) / tiling.tile_n;
            const pos = configs.tile_order.serpentineTile(@workGroupId(0), total_tiles, tiles_n, panel, by_columns != 0);
            const tile_m_idx = pos.m;
            const n_start = pos.n * tiling.tile_n;

            if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);

            const meta = resolveTileMeta(
                threads,
                a_layout,
                out_layout,
                image_sizes,
                num_images,
                tile_m_idx,
                a_r,
                out_r,
                uniform_h,
                uniform_w,
                tid,
            );
            if (meta.valid == 0) {
                if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                return;
            }

            const lane = tid & 31;
            const warp = tid >> 5;
            const warp_row = warp / warps_n;
            const warp_n = (warp % warps_n) * tiling.warp_n;
            const a_frag_row = warp_row * 16 + (lane & 15);
            const a_frag_chunk = lane >> 4;
            const a_slot = swizzleA(a_frag_row, a_frag_chunk);
            const b_row0_bytes = (warp_n + (lane >> 2)) * (b_row_chunks * 16);
            const base_t = (lane & 3) * 36;
            const flip16 = ((lane >> 4) & 1) << 4;

            var accumulators: Accumulators = @splat(@splat(@splat(0)));

            const c_in = c_a_seen + c_b;
            const c_a_fine = if (comptime a_layout == .depth_to_space) c_a_seen / (a_r * a_r) else 1;

            const ptrs_aligned16 = (((@intFromPtr(a_ptr) | @intFromPtr(weight_ptr) | @intFromPtr(skip_ptr)) & 15) == 0);
            const can_cp_async = ptrs_aligned16 and ((c_a_seen & 15) == 0) and ((c_b & 15) == 0) and
                (if (comptime a_layout == .depth_to_space) ((c_a_fine & 7) == 0) else true);

            if (c_in > 0) {
                if (!can_cp_async) {
                    runScalarFallback(
                        &accumulators,
                        a_ptr,
                        weight_ptr,
                        skip_ptr,
                        meta,
                        n_start,
                        c_a_seen,
                        c_b,
                        c_out,
                        a_r,
                        a_slot,
                        b_row0_bytes,
                        base_t,
                        flip16,
                        tid,
                    );
                } else {
                    const num_c_blocks = c_in / 16;
                    const a_c_blocks = c_a_seen / 16;
                    const w_fine = if (comptime a_layout == .depth_to_space) meta.w * a_r else 1;

                    // Map adjacent lanes `(tid >> 1, tid & 1)` to the two 16-byte halves of the
                    // same row so both 256-thread and 128-thread CTAs coalesce 32-byte sectors.
                    const t_chunk = tid & 1;
                    var a_smem_slots: [a_passes]u32 = undefined;
                    var coords: [a_passes]TapCoords = undefined;
                    inline for (0..a_passes) |p| {
                        const local_m = (tid >> 1) + @as(u32, p) * (threads >> 1);
                        a_smem_slots[p] = swizzleA(local_m, t_chunk);
                        coords[p] = initTapCoords(meta, local_m, a_r);
                    }

                    const weight_bytes: GlobalU8 = @ptrCast(weight_ptr);
                    const weight_row_bytes: u32 = c_in * 18;
                    const w_nbase_bytes: GlobalU8 = weight_bytes + @as(u64, n_start) * weight_row_bytes;
                    const full_b_tile = (n_start + tiling.tile_n <= c_out);

                    const skip_bytes: GlobalU8 = @ptrCast(skip_ptr);
                    var cur_src_bytes: GlobalU8 = @ptrCast(a_ptr);
                    var cur_src_byte_stride: u32 = c_a_seen * 2;
                    var cur_col_byte_sub: u32 = 0;

                    if (comptime batched_2tap) {
                        // 2-tap batched 6-stage pipeline (`128x128x16` at 96 KiB, `128x96x16` at 78 KiB):
                        // 3 double-buffered pairs of A taps (comptime stage indices `0..5`), cutting
                        // `BAR.SYNC` and `DEPBAR` in half (24..32 HMMAs per barrier) with zero barrier
                        // between `sub = 0` and `sub = 1` of each 2-tap group.
                        copyBSlice(0, 0, b_passes, 0, weight_bytes, w_nbase_bytes, weight_row_bytes, n_start, c_out, full_b_tile, tid);
                        copyATap(0, 0, 0, cur_src_bytes, cur_src_byte_stride, cur_col_byte_sub, skip_bytes, c_a_seen, c_b, a_r, c_a_fine, w_fine, &coords, a_smem_slots, t_chunk);
                        copyATap(1, 1, 0, cur_src_bytes, cur_src_byte_stride, cur_col_byte_sub, skip_bytes, c_a_seen, c_b, a_r, c_a_fine, w_fine, &coords, a_smem_slots, t_chunk);
                        cp_async.commitGroup();

                        copyATap(2, 2, 0, cur_src_bytes, cur_src_byte_stride, cur_col_byte_sub, skip_bytes, c_a_seen, c_b, a_r, c_a_fine, w_fine, &coords, a_smem_slots, t_chunk);
                        copyATap(3, 3, 0, cur_src_bytes, cur_src_byte_stride, cur_col_byte_sub, skip_bytes, c_a_seen, c_b, a_r, c_a_fine, w_fine, &coords, a_smem_slots, t_chunk);
                        cp_async.commitGroup();

                        cp_async.waitGroup(1);
                        nvptx.barrierSyncAligned(.work_group, null);

                        var b_frags: BFragments = loadBFrags(0, 0, b_row0_bytes, base_t, flip16);
                        var a_pair: [2]@Vector(4, u32) = undefined;
                        a_pair[0] = loadAFrag(0, 0, a_slot);

                        var c_block: u32 = 0;
                        c_loop_2tap: while (c_block < num_c_blocks) : (c_block += 2) {
                            const has_second_cb = (c_block + 1 < num_c_blocks);
                            const has_third_cb = (c_block + 2 < num_c_blocks);

                            inline for (0..9) |g| {
                                inline for (0..2) |sub| {
                                    const step = g * 2 + sub;
                                    const a_cur: u32 = (g % 3) * 2 + sub;
                                    const next_step = (step + 1) % 18;
                                    const next_b_stage: u32 = if (next_step < 9) 0 else 1;
                                    const next_tap: u32 = next_step % 9;
                                    const a_next: u32 = (((g + (if (sub == 1) 1 else 0)) % 3) * 2) + (1 - sub);
                                    const a_refill: u32 = ((g + 2) % 3) * 2 + sub;
                                    const issue_step = step + 4;
                                    const issue_cb_delta: u32 = issue_step / 9;
                                    const issue_tap: u32 = issue_step % 9;
                                    const issue_valid = if (comptime issue_cb_delta == 0)
                                        true
                                    else if (comptime issue_cb_delta == 1)
                                        has_second_cb
                                    else
                                        has_third_cb;

                                    const a_cur_base: [*]addrspace(.shared) const Chunk = @ptrCast(&tiles.a[a_cur][a_slot]);

                                    inline for (0..mma_m - 1) |i| {
                                        a_pair[(i + 1) & 1] = loadAFragBase(a_cur_base, i + 1);
                                        inline for (0..mma_n) |j| {
                                            const col_j = if (i % 2 == 1) mma_n - 1 - j else j;
                                            accumulators[i][col_j] = nvptx.mmaSync(mma_options, a_pair[i & 1], b_frags[col_j], accumulators[i][col_j]);
                                        }
                                        if (i == mma_m / 2 - 1) {
                                            if (comptime a_layout != .depth_to_space and issue_tap == 0) {
                                                if (issue_valid and c_block + issue_cb_delta == a_c_blocks) {
                                                    cur_src_bytes = skip_bytes;
                                                    cur_src_byte_stride = c_b * 2;
                                                    cur_col_byte_sub = c_a_seen * 2;
                                                    inline for (0..a_passes) |p| coords[p].switchToSkip();
                                                }
                                            }
                                            if (issue_valid) {
                                                copyATap(a_refill, issue_tap, c_block + issue_cb_delta, cur_src_bytes, cur_src_byte_stride, cur_col_byte_sub, skip_bytes, c_a_seen, c_b, a_r, c_a_fine, w_fine, &coords, a_smem_slots, t_chunk);
                                            }
                                            // Front-load B(c_block + 1) across steps 0..2 (into b[1], synced by g=2)
                                            // and B(c_block + 2) across steps 10..12 (into b[0] after g=4 barrier, synced by g=7).
                                            if (comptime step < 3) {
                                                const b_lo = step * b_passes_per_tap;
                                                if (comptime b_lo < b_passes) {
                                                    const b_hi = @min(b_lo + b_passes_per_tap, b_passes);
                                                    if (has_second_cb) {
                                                        copyBSlice(1, b_lo, b_hi, c_block + 1, weight_bytes, w_nbase_bytes, weight_row_bytes, n_start, c_out, full_b_tile, tid);
                                                    }
                                                }
                                            } else if (comptime step >= 10 and step < 13) {
                                                const b_lo = (step - 10) * b_passes_per_tap;
                                                if (comptime b_lo < b_passes) {
                                                    const b_hi = @min(b_lo + b_passes_per_tap, b_passes);
                                                    if (has_third_cb) {
                                                        copyBSlice(0, b_lo, b_hi, c_block + 2, weight_bytes, w_nbase_bytes, weight_row_bytes, n_start, c_out, full_b_tile, tid);
                                                    }
                                                }
                                            }
                                            if (comptime sub == 1) cp_async.commitGroup();
                                        }
                                    }

                                    const next_b_ptrs = bTapPtrs(next_b_stage, next_tap, b_row0_bytes, base_t, flip16);
                                    const last_i = mma_m - 1;
                                    inline for (0..mma_n) |j| {
                                        accumulators[last_i][j] = nvptx.mmaSync(mma_options, a_pair[last_i & 1], b_frags[j], accumulators[last_i][j]);
                                        b_frags[j] = loadBFragFromPtrs(next_b_ptrs, j);
                                    }

                                    if (comptime step == 8) {
                                        if (!has_second_cb) break :c_loop_2tap;
                                    }
                                    if (comptime sub == 1) {
                                        cp_async.waitGroup(1);
                                        nvptx.barrierSyncAligned(.work_group, null);
                                    }
                                    a_pair[0] = loadAFrag(a_next, 0, a_slot);
                                }
                            }
                        }
                    } else {
                        // Prologue: prefetch B(c_block=0) + A(0, 0) in group 0, then A(0, 1..prefetch-1).
                        copyBSlice(0, 0, b_passes, 0, weight_bytes, w_nbase_bytes, weight_row_bytes, n_start, c_out, full_b_tile, tid);
                        copyATap(0, 0, 0, cur_src_bytes, cur_src_byte_stride, cur_col_byte_sub, skip_bytes, c_a_seen, c_b, a_r, c_a_fine, w_fine, &coords, a_smem_slots, t_chunk);
                        cp_async.commitGroup();

                        inline for (1..prefetch) |st| {
                            copyATap(st, st, 0, cur_src_bytes, cur_src_byte_stride, cur_col_byte_sub, skip_bytes, c_a_seen, c_b, a_r, c_a_fine, w_fine, &coords, a_smem_slots, t_chunk);
                            cp_async.commitGroup();
                        }

                        cp_async.waitGroup(prefetch - 1);
                        nvptx.barrierSyncAligned(.work_group, null);

                        var b_frags: BFragments = loadBFrags(0, 0, b_row0_bytes, base_t, flip16);
                        var a_pair: [2]@Vector(4, u32) = undefined;
                        a_pair[0] = loadAFrag(0, 0, a_slot);

                        var c_block: u32 = 0;
                        var a_stage_base: u32 = 0; // (c_block * 9) % a_stages

                        // Mainloop: unroll 2 c_blocks so `b_cur` and `b_nxt` are comptime (0/1).
                        c_loop: while (true) {
                            inline for (0..2) |b_cur| {
                                if (c_block >= num_c_blocks) break :c_loop;
                                const b_nxt: u32 = 1 - b_cur;
                                const has_next_cb = (c_block + 1 < num_c_blocks);

                                inline for (0..9) |tap| {
                                    const a_cur = if (comptime tiling.a_stages == 3)
                                        @as(u32, tap % 3)
                                    else
                                        (a_stage_base + @as(u32, tap)) & 3;
                                    const a_next = if (comptime tiling.a_stages == 3)
                                        @as(u32, (tap + 1) % 3)
                                    else
                                        (a_cur + 1) & 3;
                                    const a_refill = if (comptime tiling.a_stages == 3)
                                        @as(u32, (tap + prefetch) % 3)
                                    else
                                        (a_cur + prefetch) & 3;

                                    const next_tap = (tap + 1) % 9;
                                    const next_b_stage = if (tap == 8) b_nxt else b_cur;
                                    const a_cur_base: [*]addrspace(.shared) const Chunk = @ptrCast(&tiles.a[a_cur][a_slot]);

                                    // Rows 0 .. mma_m - 2: overlap next row's `LDSM.x4` and mid-way
                                    // `cp.async` issue behind current row's HMMAs.
                                    inline for (0..mma_m - 1) |i| {
                                        a_pair[(i + 1) & 1] = loadAFragBase(a_cur_base, i + 1);
                                        inline for (0..mma_n) |j| {
                                            const col_j = if (i % 2 == 1) mma_n - 1 - j else j;
                                            accumulators[i][col_j] = nvptx.mmaSync(mma_options, a_pair[i & 1], b_frags[col_j], accumulators[i][col_j]);
                                        }
                                        if (i == mma_m / 2 - 1) {
                                            if (comptime a_layout != .depth_to_space and tap == 9 - prefetch) {
                                                if (has_next_cb and c_block + 1 == a_c_blocks) {
                                                    cur_src_bytes = skip_bytes;
                                                    cur_src_byte_stride = c_b * 2;
                                                    cur_col_byte_sub = c_a_seen * 2;
                                                    inline for (0..a_passes) |p| coords[p].switchToSkip();
                                                }
                                            }
                                            if (comptime tap + prefetch < 9) {
                                                copyATap(a_refill, tap + prefetch, c_block, cur_src_bytes, cur_src_byte_stride, cur_col_byte_sub, skip_bytes, c_a_seen, c_b, a_r, c_a_fine, w_fine, &coords, a_smem_slots, t_chunk);
                                            } else if (has_next_cb) {
                                                copyATap(a_refill, tap + prefetch - 9, c_block + 1, cur_src_bytes, cur_src_byte_stride, cur_col_byte_sub, skip_bytes, c_a_seen, c_b, a_r, c_a_fine, w_fine, &coords, a_smem_slots, t_chunk);
                                            }
                                            const b_lo = tap * b_passes_per_tap;
                                            if (comptime b_lo < b_passes) {
                                                const b_hi = @min(b_lo + b_passes_per_tap, b_passes);
                                                if (has_next_cb) {
                                                    copyBSlice(b_nxt, b_lo, b_hi, c_block + 1, weight_bytes, w_nbase_bytes, weight_row_bytes, n_start, c_out, full_b_tile, tid);
                                                }
                                            }
                                            cp_async.commitGroup();
                                        }
                                    }

                                    const next_b_ptrs = bTapPtrs(next_b_stage, next_tap, b_row0_bytes, base_t, flip16);
                                    const last_i = mma_m - 1;
                                    inline for (0..mma_n) |j| {
                                        accumulators[last_i][j] = nvptx.mmaSync(mma_options, a_pair[last_i & 1], b_frags[j], accumulators[last_i][j]);
                                        b_frags[j] = loadBFragFromPtrs(next_b_ptrs, j);
                                    }

                                    cp_async.waitGroup(prefetch - 1);
                                    nvptx.barrierSyncAligned(.work_group, null);
                                    a_pair[0] = loadAFrag(a_next, 0, a_slot);
                                }

                                c_block += 1;
                                if (comptime tiling.a_stages == 4) {
                                    a_stage_base = (a_stage_base + 1) & 3; // 9 % 4 == 1
                                }
                            }
                        }
                    }
                    cp_async.waitAll();
                }
            }

            storeEpilogue(
                out_layout,
                activation,
                tiling,
                &accumulators,
                out_ptr,
                pre_act_ptr,
                meta,
                n_start,
                c_out,
                out_r,
                warp_row,
                warp_n,
                lane,
                tid,
            );
        }
    };
}

/// Specializes `conv2d_varlen` for `kernel == 1`, `(a_layout, out_layout, activation, tiling)`.
/// Uses `128x128x32` 4-stage `cp.async` + `ldmatrix.x4` pipeline with optional `skip`,
/// arbitrary `(a_layout, out_layout)`, optional `pre_act`, and optional `silu`.
pub fn Conv1x1(
    comptime a_layout: ConvLayout,
    comptime out_layout: ConvLayout,
    comptime activation: ConvActivation,
    comptime tiling: Tiling,
) type {
    comptime {
        std.debug.assert(tiling.kernel == 1);
        std.debug.assert(tiling.tile_m == 128);
        std.debug.assert(tiling.tile_n == 128);
        std.debug.assert(tiling.tile_k == 32);
        std.debug.assert(tiling.a_stages == 4 and tiling.b_stages == 4);
    }

    const threads = tiling.threads(); // 256
    const warps_m = tiling.tile_m / tiling.warp_m;
    const warps_n = tiling.tile_n / tiling.warp_n;
    const mma_m = tiling.warp_m / 16;
    const mma_n = tiling.warp_n / 8;
    const row_chunks = tiling.tile_k / 8; // 4
    const copy_rows = threads / row_chunks; // 64
    const a_passes = tiling.tile_m / copy_rows; // 2
    const b_passes = tiling.tile_n / copy_rows; // 2
    const stages = tiling.a_stages; // 4
    const k_steps = tiling.tile_k / 16; // 2

    const Tiles = struct {
        a: [stages][tiling.tile_m * row_chunks]Chunk,
        b: [stages][tiling.tile_n * row_chunks]Chunk,
    };
    const Accumulators = [mma_m][mma_n]Sums;
    const BFragments = [mma_n]@Vector(2, u32);

    comptime {
        std.debug.assert(@sizeOf(Tiles) <= tiling.sharedBytes());
        std.debug.assert(tiling.tile_m * (tiling.tile_n + configurations.staged_padding) * 2 <= tiling.sharedBytes());
    }

    return struct {
        const tiles: *addrspace(.shared) Tiles = @ptrCast(@alignCast(&shared_storage));

        inline fn swizzle(row: u32, col_chunk: u32, phase: u32) u32 {
            return row * row_chunks + (col_chunk ^ ((phase * row_chunks) / 8));
        }

        inline fn loadA(comptime stage: u32, comptime k_step: u32, comptime i: u32, a_slot: u32) @Vector(4, u32) {
            const slot = (a_slot ^ (k_step * 2)) + @as(u32, i) * warps_m * 16 * row_chunks;
            return nvptx.ldmatrix(.x4, false, &tiles.a[stage][slot]);
        }

        inline fn loadBPair(comptime stage: u32, comptime k_step: u32, comptime pair_idx: u32, b_slot: u32) @Vector(4, u32) {
            const slot = (b_slot ^ (k_step * 2)) + @as(u32, pair_idx) * 16 * row_chunks;
            return nvptx.ldmatrix(.x4, false, &tiles.b[stage][slot]);
        }

        inline fn loadB(comptime stage: u32, comptime k_step: u32, b_slot: u32) BFragments {
            var frags: BFragments = undefined;
            inline for (0..tiling.warp_n / 16) |p| {
                const pair = loadBPair(stage, k_step, p, b_slot);
                frags[p * 2] = .{ pair[0], pair[1] };
                frags[p * 2 + 1] = .{ pair[2], pair[3] };
            }
            return frags;
        }

        inline fn copyTile(
            comptime stage: u32,
            k_base: u32,
            chunk: u32,
            copy_slot: u32,
            a_ptr: GlobalU16,
            skip_ptr: GlobalU16,
            weight_ptr: GlobalU16,
            c_a_seen: u32,
            c_b: u32,
            c_in: u32,
            a_r: u32,
            c_a_fine: u32,
            w_fine: u32,
            a_rows: *const [a_passes]u32,
            skip_rows: *const [a_passes]u32,
            a_valid_mask: u32,
            b_rows: *const [b_passes]GlobalU16,
            b_valid_mask: u32,
        ) void {
            const col = k_base + chunk * 8;
            const in_k = col < c_in;

            inline for (0..a_passes) |pass| {
                const slot = copy_slot + @as(u32, pass) * copy_rows * row_chunks;
                const dst = &tiles.a[stage][slot];
                const row_ok = ((a_valid_mask >> pass) & 1) != 0;
                if (col < c_a_seen) {
                    const src: *addrspace(.global) const Chunk = if (comptime a_layout == .depth_to_space) blk: {
                        const sub = col / c_a_fine;
                        const cf = col - sub * c_a_fine;
                        const sub_i = sub / a_r;
                        const sub_j = sub - sub_i * a_r;
                        const fr = a_rows[pass] + sub_i * w_fine + sub_j;
                        const off = if (row_ok) @as(u64, fr) * c_a_fine + cf else 0;
                        break :blk @ptrCast(@alignCast(a_ptr + off));
                    } else blk: {
                        const off = if (row_ok) @as(u64, a_rows[pass]) * c_a_seen + col else 0;
                        break :blk @ptrCast(@alignCast(a_ptr + off));
                    };
                    cp_async.copyZeroFill(.cache_global_level, dst, src, if (row_ok) 16 else 0);
                } else if (in_k) {
                    const b_col = col - c_a_seen;
                    const off = if (row_ok) @as(u64, skip_rows[pass]) * c_b + b_col else 0;
                    const src: *addrspace(.global) const Chunk = @ptrCast(@alignCast(skip_ptr + off));
                    cp_async.copyZeroFill(.cache_global_level, dst, src, if (row_ok) 16 else 0);
                } else {
                    const dummy: *addrspace(.global) const Chunk = @ptrCast(@alignCast(a_ptr));
                    cp_async.copyZeroFill(.cache_global_level, dst, dummy, 0);
                }
            }

            inline for (0..b_passes) |pass| {
                const slot = copy_slot + @as(u32, pass) * copy_rows * row_chunks;
                const dst = &tiles.b[stage][slot];
                const ok = (((b_valid_mask >> pass) & 1) != 0) and in_k;
                const src: *addrspace(.global) const Chunk =
                    @ptrCast(@alignCast(if (ok) b_rows[pass] + col else weight_ptr));
                cp_async.copyZeroFill(.cache_global_level, dst, src, if (ok) 16 else 0);
            }
        }

        inline fn runScalarFallback(
            accumulators: *Accumulators,
            a_ptr: GlobalU16,
            weight_ptr: GlobalU16,
            skip_ptr: GlobalU16,
            meta: TileMeta,
            n_start: u32,
            c_a_seen: u32,
            c_b: u32,
            c_out: u32,
            a_r: u32,
            a_slot: u32,
            b_slot: u32,
            tid: u32,
        ) void {
            const c_in = c_a_seen + c_b;
            const k_tiles = (c_in + tiling.tile_k - 1) / tiling.tile_k;
            const img_pixels = meta.h * meta.w;
            const r2 = a_r * a_r;
            const c_a_fine = if (comptime a_layout == .depth_to_space) c_a_seen / r2 else 1;
            const w_coarse = if (comptime a_layout == .space_to_depth) meta.w / a_r else 1;
            const w_fine = if (comptime a_layout == .depth_to_space) meta.w * a_r else 1;

            const a_u16_base: [*]addrspace(.shared) u16 = @ptrCast(&tiles.a[0][0]);
            const b_u16_base: [*]addrspace(.shared) u16 = @ptrCast(&tiles.b[0][0]);

            var kt: u32 = 0;
            while (kt < k_tiles) : (kt += 1) {
                const k0 = kt * tiling.tile_k;
                var idx = tid;
                const total_u16 = comptime tiling.tile_m * tiling.tile_k;
                while (idx < total_u16) : (idx += threads) {
                    const row = idx / tiling.tile_k;
                    const dc = idx % tiling.tile_k;
                    const col = k0 + dc;
                    const ch = dc >> 3;
                    const sub = dc & 7;
                    const swz_slot = swizzle(row, ch, row & 7);

                    // A element
                    const pixel = meta.pixel_start + row;
                    var a_val: u16 = 0;
                    if (pixel < img_pixels and col < c_in) {
                        if (col < c_a_seen) {
                            a_val = switch (comptime a_layout) {
                                .rows => a_ptr[@as(u64, meta.a0 + pixel) * c_a_seen + col],
                                .space_to_depth => blk: {
                                    const y = pixel / meta.w;
                                    const x = pixel - y * meta.w;
                                    const cy = y / a_r;
                                    const cx = x / a_r;
                                    const sp = (y - cy * a_r) * a_r + (x - cx * a_r);
                                    const vr: u64 = @as(u64, meta.a0 + cy * w_coarse + cx) * r2 + sp;
                                    break :blk a_ptr[vr * c_a_seen + col];
                                },
                                .depth_to_space => blk: {
                                    const y = pixel / meta.w;
                                    const x = pixel - y * meta.w;
                                    const sp = col / c_a_fine;
                                    const cf = col - sp * c_a_fine;
                                    const sub_i = sp / a_r;
                                    const sub_j = sp - sub_i * a_r;
                                    const fr: u64 = @as(u64, meta.a0) + @as(u64, y * a_r + sub_i) * w_fine + (x * a_r + sub_j);
                                    break :blk a_ptr[fr * c_a_fine + cf];
                                },
                            };
                        } else {
                            a_val = skip_ptr[@as(u64, meta.row0 + pixel) * c_b + (col - c_a_seen)];
                        }
                    }
                    a_u16_base[swz_slot * 8 + sub] = a_val;

                    // B element
                    const n_row = n_start + row;
                    const b_val: u16 = if (n_row < c_out and col < c_in)
                        weight_ptr[@as(u64, n_row) * c_in + col]
                    else
                        0;
                    b_u16_base[swz_slot * 8 + sub] = b_val;
                }

                nvptx.barrierSyncAligned(.work_group, null);

                inline for (0..k_steps) |ks| {
                    const b_frags = loadB(0, ks, b_slot);
                    inline for (0..mma_m) |i| {
                        const a_frag = loadA(0, ks, i, a_slot);
                        inline for (0..mma_n) |j| {
                            accumulators[i][j] = nvptx.mmaSync(mma_options, a_frag, b_frags[j], accumulators[i][j]);
                        }
                    }
                }

                nvptx.barrierSyncAligned(.work_group, null);
            }
        }

        pub fn kernel(args_wire: anytype) void {
            const a_ptr: GlobalU16 = args_wire.a;
            const weight_ptr: GlobalU16 = args_wire.weight;
            const skip_ptr: GlobalU16 = if (@intFromPtr(args_wire.skip) != 0) @ptrFromInt(@intFromPtr(args_wire.skip)) else a_ptr;
            const out_ptr = args_wire.out;
            const pre_act_ptr = args_wire.pre_act;
            const image_sizes: GlobalU32 = args_wire.image_sizes;
            const num_images = args_wire.num_images;
            const total_tiles = args_wire.total_tiles;
            const c_a_seen = args_wire.c_a_seen;
            const c_b = args_wire.c_b;
            const c_out = args_wire.c_out;
            const a_r = args_wire.a_r;
            const out_r = args_wire.out_r;
            const uniform_h = args_wire.uniform_h;
            const uniform_w = args_wire.uniform_w;
            const panel = args_wire.panel;
            const by_columns = args_wire.by_columns;

            @setEvalBranchQuota(200_000);
            const tid = @workItemId(0);
            const tiles_n = (c_out + tiling.tile_n - 1) / tiling.tile_n;
            const pos = configs.tile_order.serpentineTile(@workGroupId(0), total_tiles, tiles_n, panel, by_columns != 0);
            const tile_m_idx = pos.m;
            const n_start = pos.n * tiling.tile_n;

            if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);

            const meta = resolveTileMeta(
                threads,
                a_layout,
                out_layout,
                image_sizes,
                num_images,
                tile_m_idx,
                a_r,
                out_r,
                uniform_h,
                uniform_w,
                tid,
            );
            if (meta.valid == 0) {
                if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                return;
            }

            const lane = tid & 31;
            const warp = tid >> 5;
            const warp_row = warp / warps_n;
            const warp_n = (warp % warps_n) * tiling.warp_n;
            const a_slot = swizzle(warp_row * 16 + (lane & 15), lane >> 4, lane & 7);
            const b_slot = swizzle(warp_n + (lane & 7) + (lane >> 4) * 8, (lane >> 3) & 1, lane & 7);

            var accumulators: Accumulators = @splat(@splat(@splat(0)));

            const c_in = c_a_seen + c_b;
            const c_a_fine = if (comptime a_layout == .depth_to_space) c_a_seen / (a_r * a_r) else 1;

            const ptrs_aligned16 = (((@intFromPtr(a_ptr) | @intFromPtr(weight_ptr) | @intFromPtr(skip_ptr)) & 15) == 0);
            const can_cp_async = ptrs_aligned16 and ((c_a_seen & 7) == 0) and ((c_b & 7) == 0) and ((c_in & 7) == 0) and
                (if (comptime a_layout == .depth_to_space) ((c_a_fine & 7) == 0) else true);

            if (c_in > 0) {
                if (!can_cp_async) {
                    runScalarFallback(
                        &accumulators,
                        a_ptr,
                        weight_ptr,
                        skip_ptr,
                        meta,
                        n_start,
                        c_a_seen,
                        c_b,
                        c_out,
                        a_r,
                        a_slot,
                        b_slot,
                        tid,
                    );
                } else {
                    const k_tiles = (c_in + tiling.tile_k - 1) / tiling.tile_k;
                    const img_pixels = meta.h * meta.w;
                    const r2 = a_r * a_r;
                    const w_coarse = if (comptime a_layout == .space_to_depth) meta.w / a_r else 1;
                    const w_fine = if (comptime a_layout == .depth_to_space) meta.w * a_r else 1;

                    const chunk = tid % row_chunks;
                    const copy_row = tid / row_chunks;
                    const copy_slot = swizzle(copy_row, chunk, copy_row & 7);

                    var a_rows: [a_passes]u32 = undefined;
                    var skip_rows: [a_passes]u32 = undefined;
                    var a_valid_mask: u32 = 0;
                    inline for (0..a_passes) |pass| {
                        const local_m = copy_row + @as(u32, pass) * copy_rows;
                        const pixel = meta.pixel_start + local_m;
                        const ok = pixel < img_pixels;
                        if (ok) a_valid_mask |= (@as(u32, 1) << pass);
                        const safe_pix = if (ok) pixel else 0;
                        skip_rows[pass] = meta.row0 + safe_pix;
                        a_rows[pass] = switch (comptime a_layout) {
                            .rows => meta.a0 + safe_pix,
                            .space_to_depth => blk: {
                                const y = safe_pix / meta.w;
                                const x = safe_pix - y * meta.w;
                                const cy = y / a_r;
                                const cx = x / a_r;
                                const sub = (y - cy * a_r) * a_r + (x - cx * a_r);
                                break :blk (meta.a0 + cy * w_coarse + cx) * r2 + sub;
                            },
                            .depth_to_space => blk: {
                                const y = safe_pix / meta.w;
                                const x = safe_pix - y * meta.w;
                                break :blk meta.a0 + (y * a_r) * w_fine + (x * a_r);
                            },
                        };
                    }

                    var b_rows: [b_passes]GlobalU16 = undefined;
                    var b_valid_mask: u32 = 0;
                    inline for (0..b_passes) |pass| {
                        const n_row = n_start + copy_row + @as(u32, pass) * copy_rows;
                        if (n_row < c_out) b_valid_mask |= (@as(u32, 1) << pass);
                        b_rows[pass] = weight_ptr + @as(u64, @min(n_row, c_out - 1)) * c_in;
                    }

                    inline for (0..stages - 1) |st| {
                        if (st < k_tiles) {
                            copyTile(st, @as(u32, st) * tiling.tile_k, chunk, copy_slot, a_ptr, skip_ptr, weight_ptr, c_a_seen, c_b, c_in, a_r, c_a_fine, w_fine, &a_rows, &skip_rows, a_valid_mask, &b_rows, b_valid_mask);
                        }
                        cp_async.commitGroup();
                    }
                    cp_async.waitGroup(stages - 2);
                    nvptx.barrierSyncAligned(.work_group, null);

                    var b_frags: BFragments = loadB(0, 0, b_slot);
                    var a_frags: [mma_m]@Vector(4, u32) = undefined;
                    inline for (0..mma_m) |i| a_frags[i] = loadA(0, 0, i, a_slot);

                    var kt: u32 = 0;
                    k_loop: while (true) {
                        inline for (0..stages) |stage| {
                            if (kt >= k_tiles) break :k_loop;
                            inline for (0..k_steps) |ks| {
                                const next_ks = (ks + 1) % k_steps;
                                const next_stage = if (next_ks == 0) (stage + 1) % stages else stage;
                                if (ks == k_steps - 1) {
                                    cp_async.waitGroup(stages - 2);
                                    nvptx.barrierSyncAligned(.work_group, null);
                                }
                                inline for (0..mma_m) |i| {
                                    if (i < mma_m - 1) {
                                        inline for (0..mma_n) |j| {
                                            const cj = if (i % 2 == 1) mma_n - 1 - j else j;
                                            accumulators[i][cj] = nvptx.mmaSync(mma_options, a_frags[i], b_frags[cj], accumulators[i][cj]);
                                        }
                                    } else {
                                        inline for (0..tiling.warp_n / 16) |pair_idx| {
                                            const j0 = pair_idx * 2;
                                            const j1 = j0 + 1;
                                            accumulators[i][j0] = nvptx.mmaSync(mma_options, a_frags[i], b_frags[j0], accumulators[i][j0]);
                                            accumulators[i][j1] = nvptx.mmaSync(mma_options, a_frags[i], b_frags[j1], accumulators[i][j1]);
                                            const loaded = loadBPair(next_stage, next_ks, pair_idx, b_slot);
                                            b_frags[j0] = .{ loaded[0], loaded[1] };
                                            b_frags[j1] = .{ loaded[2], loaded[3] };
                                        }
                                    }
                                    a_frags[i] = loadA(next_stage, next_ks, i, a_slot);
                                    if (ks == 0 and i == mma_m / 2 - 1) {
                                        const refill = (stage + stages - 1) % stages;
                                        if (kt + stages - 1 < k_tiles) {
                                            copyTile(refill, (kt + stages - 1) * tiling.tile_k, chunk, copy_slot, a_ptr, skip_ptr, weight_ptr, c_a_seen, c_b, c_in, a_r, c_a_fine, w_fine, &a_rows, &skip_rows, a_valid_mask, &b_rows, b_valid_mask);
                                        }
                                        cp_async.commitGroup();
                                    }
                                }
                            }
                            kt += 1;
                        }
                    }
                    cp_async.waitAll();
                }
            }

            storeEpilogue(
                out_layout,
                activation,
                tiling,
                &accumulators,
                out_ptr,
                pre_act_ptr,
                meta,
                n_start,
                c_out,
                out_r,
                warp_row,
                warp_n,
                lane,
                tid,
            );
        }
    };
}
