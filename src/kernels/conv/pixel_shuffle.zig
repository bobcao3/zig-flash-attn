//! Variable-size packed 2D pixel shuffle and pixel unshuffle in ONNX DCR sub-pixel-major order `(i, j, c)`.
//!
//! For each image `b` with coarse grid `(h, w)`, coarse base row `c0`, and fine base row `f0 = c0 * r * r`,
//! coarse `(c0 + y * w + x, (i * r + j) * c_fine + c)` maps bijectively to
//! fine `(f0 + (y * r + i) * (w * r) + (x * r + j), c)`.
//!
//! Along `t = j * c_fine + c` (`0 <= t < r * c_fine`), both coarse and fine layouts are contiguous
//! strips of length `run = r * c_fine` aligned to `run` elements. When `run % 8 == 0` and both tensor
//! pointers are 16-byte aligned, the `vec8` kernels transfer 128-bit `Chunk`s with coalesced writes
//! and zero workspace.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const arch = hw_base.arch;
const bf16 = hw_base.bf16;
const configurations = configs.pixel_shuffle_varlen;

const Chunk = bf16.Chunk;
const Direction = configurations.Direction;
const GridMode = configurations.GridMode;
const VectorMode = configurations.VectorMode;

/// Lightweight unsigned 32-bit divider: uses 1-cycle shift/mask for power-of-two divisors and
/// inline `div.u32` otherwise.
pub const FastDiv = struct {
    d: u32,
    shift: u5,
    is_pow2: bool,

    pub inline fn init(d: u32) FastDiv {
        const is_pow2 = d > 0 and (d & (d - 1)) == 0;
        const shift: u5 = if (is_pow2) @intCast(@ctz(d)) else 0;
        return .{ .d = d, .shift = shift, .is_pow2 = is_pow2 };
    }

    pub inline fn div(self: FastDiv, n: u32) u32 {
        if (self.is_pow2) return n >> self.shift;
        return n / self.d;
    }

    pub inline fn divmod(self: FastDiv, n: u32) struct { q: u32, r: u32 } {
        if (self.is_pow2) {
            return .{ .q = n >> self.shift, .r = n & (self.d - 1) };
        }
        const q = n / self.d;
        return .{ .q = q, .r = n - q * self.d };
    }
};

pub fn PixelShuffle(
    comptime dir: Direction,
    comptime grid_mode: GridMode,
    comptime vec_mode: VectorMode,
) type {
    return struct {
        const Elem = if (vec_mode == .vec8) Chunk else u16;
        const elems_per_item: u32 = if (vec_mode == .vec8) 8 else 1;
        const threads: u32 = configurations.threadsFor(grid_mode);
        const items_per_thread: u32 = configurations.itemsPerThreadFor(grid_mode);
        const items_per_cta: u64 = @as(u64, threads) * @as(u64, items_per_thread);

        comptime {
            if (grid_mode == .varlen) std.debug.assert(threads == configurations.scan_chunk_images);
        }

        // Static shared memory used exclusively by `varlen` CTAs for the 256-image block prefix scan.
        var smem_c0: [if (grid_mode == .varlen) configurations.scan_chunk_images + 1 else 1]u32 addrspace(.shared) = undefined;
        var smem_w: [if (grid_mode == .varlen) configurations.scan_chunk_images else 1]u32 addrspace(.shared) = undefined;
        var smem_warp_totals: [if (grid_mode == .varlen) threads / 32 else 1]u32 addrspace(.shared) = undefined;

        inline fn sourceStripUniform(strip: u32, r: u32, w: u32, div_r: FastDiv, div_w: FastDiv) u32 {
            if (comptime dir == .to_fine) {
                const dm_w = div_w.divmod(strip);
                const dm_r = div_r.divmod(dm_w.q);
                return (dm_r.q * w + dm_w.r) * r + dm_r.r;
            } else {
                const dm_r = div_r.divmod(strip);
                const dm_w = div_w.divmod(dm_r.q);
                return (dm_w.q * r + dm_r.r) * w + dm_w.r;
            }
        }

        inline fn sourceStripVarlen(strip: u32, c0: u32, w: u32, r: u32, div_r: FastDiv, div_w: FastDiv) u32 {
            if (comptime dir == .to_fine) {
                const local_strip = strip - c0 * r;
                const dm_w = div_w.divmod(local_strip);
                const dm_r = div_r.divmod(dm_w.q);
                return (c0 + dm_r.q * w + dm_w.r) * r + dm_r.r;
            } else {
                const dm_r = div_r.divmod(strip);
                const local_coarse = dm_r.q - c0;
                const dm_w = div_w.divmod(local_coarse);
                return c0 * r + (dm_w.q * r + dm_r.r) * w + dm_w.r;
            }
        }

        inline fn sourceStripVarlenDirect(strip: u32, c0: u32, w: u32, r: u32, div_r: FastDiv) u32 {
            if (comptime dir == .to_fine) {
                const local_strip = strip - c0 * r;
                const fine_y = local_strip / w;
                const x = local_strip - fine_y * w;
                const dm_r = div_r.divmod(fine_y);
                return (c0 + dm_r.q * w + x) * r + dm_r.r;
            } else {
                const dm_r = div_r.divmod(strip);
                const local_coarse = dm_r.q - c0;
                const y = local_coarse / w;
                const x = local_coarse - y * w;
                return c0 * r + (y * r + dm_r.r) * w + x;
            }
        }

        inline fn splitItem(
            item_idx: u64,
            run_items: u32,
            div_run: FastDiv,
            use_u32_div: bool,
        ) struct { strip: u32, t_item: u32 } {
            if (use_u32_div) {
                const dm = div_run.divmod(@truncate(item_idx));
                return .{ .strip = dm.q, .t_item = dm.r };
            } else {
                const run64: u64 = run_items;
                const q = item_idx / run64;
                return .{ .strip = @intCast(q), .t_item = @intCast(item_idx - q * run64) };
            }
        }

        /// Binary search `smem_c0[0..256]` for the unique `idx` with `smem_c0[idx] <= key < smem_c0[idx + 1]`.
        inline fn findInChunk(key: u32) u32 {
            var lo: u32 = 0;
            var hi: u32 = configurations.scan_chunk_images;
            inline for (0..8) |_| {
                const mid = (lo + hi) >> 1;
                if (smem_c0[mid] <= key) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }

        pub fn kernel(args_wire: anytype) void {
            const a = args_wire.a;
            const out = args_wire.out;
            const image_sizes = args_wire.image_sizes;
            const num_images = args_wire.num_images;
            const r = args_wire.r;
            const c_fine = args_wire.c_fine;
            const uniform_width = args_wire.uniform_width;
            const total_elems = args_wire.total_elems;

            const total_items: u64 = total_elems / elems_per_item;
            const cta_first: u64 = @as(u64, @workGroupId(0)) * items_per_cta;
            if (cta_first >= total_items) return;

            const tid: u32 = @workItemId(0);
            const run_items: u32 = @intCast((@as(u64, r) * @as(u64, c_fine)) / elems_per_item);
            const div_run = FastDiv.init(run_items);
            const div_r = FastDiv.init(r);
            const use_u32_div = total_items <= std.math.maxInt(u32);

            if (comptime grid_mode == .uniform) {
                const div_w = FastDiv.init(uniform_width);
                const first: u64 = cta_first + tid;

                // PTX ISA 9.7.13.4: PDL acquire/release handoff before global memory accesses on sm_90+.
                if (comptime arch.has_pdl) {
                    nvptx.griddepcontrol(.wait);
                    nvptx.griddepcontrol(.launch_dependents);
                }

                var vals: [items_per_thread]Elem = undefined;
                inline for (0..items_per_thread) |k| {
                    const dst_idx = first + @as(u64, k) * threads;
                    if (dst_idx < total_items) {
                        const sp = splitItem(dst_idx, run_items, div_run, use_u32_div);
                        const src_strip = sourceStripUniform(sp.strip, r, uniform_width, div_r, div_w);
                        const src_idx = @as(u64, src_strip) * @as(u64, run_items) + @as(u64, sp.t_item);
                        vals[k] = a[src_idx];
                    }
                }
                inline for (0..items_per_thread) |k| {
                    const dst_idx = first + @as(u64, k) * threads;
                    if (dst_idx < total_items) {
                        out[dst_idx] = vals[k];
                    }
                }
                return;
            }

            // Varlen mode (`uniform_width == 0`): 256-thread chunked L2 block prefix scan over `image_sizes`.
            const coarse_row_items: u64 = @as(u64, r) * @as(u64, run_items);
            const cta_last: u64 = @min(cta_first + items_per_cta, total_items) - 1;
            const cta_lo: u32 = @intCast(cta_first / coarse_row_items);
            const cta_hi: u32 = @intCast(cta_last / coarse_row_items);
            const first: u64 = cta_first + tid;
            const lane: u32 = tid & 31;
            const warp_id: u32 = tid >> 5;
            const up_clamp = comptime nvptx.ShuffleClamp.fromWidth(.up, 32);

            // PTX ISA 9.7.13.4: PDL acquire/release handoff before reading `image_sizes` or `a` on sm_90+.
            if (comptime arch.has_pdl) {
                nvptx.griddepcontrol(.wait);
                nvptx.griddepcontrol(.launch_dependents);
            }

            var running_c0: u32 = 0;
            var chunk_base: u32 = 0;
            while (chunk_base < num_images) {
                const img = chunk_base + tid;
                var w_img: u32 = 0;
                var area: u32 = 0;
                if (img < num_images) {
                    const h_img = nvptx.cache.loadNonCoherent(.cache_all_levels, &image_sizes[img * 2]);
                    w_img = nvptx.cache.loadNonCoherent(.cache_all_levels, &image_sizes[img * 2 + 1]);
                    area = h_img * w_img;
                }

                // Warp-level inclusive scan of `area`.
                var scan = area;
                inline for (.{ 1, 2, 4, 8, 16 }) |delta| {
                    const prev = nvptx.shflSync(.up, u32, scan, delta, up_clamp, .all);
                    if (lane >= delta) scan += prev;
                }
                if (lane == 31) smem_warp_totals[warp_id] = scan;
                nvptx.barrierSyncAligned(.work_group, null);

                if (warp_id == 0) {
                    var wt: u32 = if (lane < threads / 32) smem_warp_totals[lane] else 0;
                    inline for (.{ 1, 2, 4 }) |delta| {
                        const prev = nvptx.shflSync(.up, u32, wt, delta, up_clamp, .all);
                        if (lane >= delta) wt += prev;
                    }
                    if (lane < threads / 32) smem_warp_totals[lane] = wt;
                }
                nvptx.barrierSyncAligned(.work_group, null);

                const warp_excl: u32 = if (warp_id == 0) 0 else smem_warp_totals[warp_id - 1];
                const img_end = running_c0 + warp_excl + scan;
                const img_start = img_end - area;
                smem_c0[tid] = img_start;
                smem_w[tid] = w_img;
                if (tid == threads - 1) smem_c0[configurations.scan_chunk_images] = img_end;
                nvptx.barrierSyncAligned(.work_group, null);

                const chunk_end = smem_c0[configurations.scan_chunk_images];
                if (chunk_end <= cta_lo) {
                    running_c0 = chunk_end;
                    chunk_base += configurations.scan_chunk_images;
                    continue;
                }

                if (running_c0 <= cta_lo and chunk_end > cta_hi) {
                    // Entire CTA falls inside this 256-image chunk.
                    const lo_idx = findInChunk(cta_lo);
                    if (smem_c0[lo_idx + 1] > cta_hi) {
                        // Common fast path: entire CTA belongs to a single image.
                        const c0 = smem_c0[lo_idx];
                        const w = smem_w[lo_idx];
                        const div_w = FastDiv.init(w);
                        var vals: [items_per_thread]Elem = undefined;
                        inline for (0..items_per_thread) |k| {
                            const dst_idx = first + @as(u64, k) * threads;
                            if (dst_idx < total_items) {
                                const sp = splitItem(dst_idx, run_items, div_run, use_u32_div);
                                const src_strip = sourceStripVarlen(sp.strip, c0, w, r, div_r, div_w);
                                const src_idx = @as(u64, src_strip) * @as(u64, run_items) + @as(u64, sp.t_item);
                                vals[k] = a[src_idx];
                            }
                        }
                        inline for (0..items_per_thread) |k| {
                            const dst_idx = first + @as(u64, k) * threads;
                            if (dst_idx < total_items) {
                                out[dst_idx] = vals[k];
                            }
                        }
                    } else {
                        // CTA straddles multiple images inside this chunk.
                        inline for (0..items_per_thread) |k| {
                            const dst_idx = first + @as(u64, k) * threads;
                            if (dst_idx < total_items) {
                                const sp = splitItem(dst_idx, run_items, div_run, use_u32_div);
                                const target_coarse = div_r.div(sp.strip);
                                const img_idx = findInChunk(target_coarse);
                                const c0 = smem_c0[img_idx];
                                const w = smem_w[img_idx];
                                const src_strip = sourceStripVarlenDirect(sp.strip, c0, w, r, div_r);
                                const src_idx = @as(u64, src_strip) * @as(u64, run_items) + @as(u64, sp.t_item);
                                out[dst_idx] = a[src_idx];
                            }
                        }
                    }
                    break;
                } else {
                    // Rare multi-chunk straddle (`num_images > 256` and CTA crosses a 256-image boundary).
                    inline for (0..items_per_thread) |k| {
                        const dst_idx = first + @as(u64, k) * threads;
                        if (dst_idx < total_items) {
                            const sp = splitItem(dst_idx, run_items, div_run, use_u32_div);
                            const target_coarse = div_r.div(sp.strip);
                            if (target_coarse >= running_c0 and target_coarse < chunk_end) {
                                const img_idx = findInChunk(target_coarse);
                                const c0 = smem_c0[img_idx];
                                const w = smem_w[img_idx];
                                const src_strip = sourceStripVarlenDirect(sp.strip, c0, w, r, div_r);
                                const src_idx = @as(u64, src_strip) * @as(u64, run_items) + @as(u64, sp.t_item);
                                out[dst_idx] = a[src_idx];
                            }
                        }
                    }
                    if (chunk_end > cta_hi) break;
                    nvptx.barrierSyncAligned(.work_group, null);
                    running_c0 = chunk_end;
                    chunk_base += configurations.scan_chunk_images;
                }
            }
        }
    };
}
