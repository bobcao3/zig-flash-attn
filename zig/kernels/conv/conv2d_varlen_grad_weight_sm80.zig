//! Deterministic split-M SM80 MMA weight-gradient kernel for variable-size packed 2D convolutions.
//!
//! Computes `dW[n, c, ky, kx] = sum_{b, y, x} grad_out[b, y, x, n] * X[b, y + dy, x + dx, c]`
//! where `X` concatenates `a` (via `a_layout`, `a_r`) and optional `skip` (via `rows`), and
//! `grad_out` uses `out_layout`, `out_r`.
//!
//! Each CTA owns one `(n_tile, c_tile, tap, split_id)` block, scans `image_sizes` in-CTA when
//! non-uniform, pipelines `[TILE_M=32, TILE_N]` and `[TILE_M=32, TILE_C]` tiles through SMEM
//! via `cp.async`, transposes operands on the fly with `ldmatrix.m8n8.x4.trans` (PTX ISA
//! 9.7.16.5.15), and accumulates in FP32 with `mma.sync.aligned.m16n8k16` (PTX ISA 9.7.16.5.8).
//! When `splits == 1`, writes BF16 directly into `grad_weight`; when `splits > 1`, writes FP32
//! partials into `[splits, C_out * C_in * k * k]` for deterministic reduction with zero atomics.

const std = @import("std");
const builtin = @import("builtin");
const nvptx = std.nvptx;
const cp_async = nvptx.cp_async;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const cfg = configs.conv.conv2d_varlen_bwd;

const ConvLayout = configs.conv.ConvLayout;
const Tiling = cfg.Tiling;
const Chunk = bf16.Chunk;
const Global = [*]addrspace(.global) const u16;
const Sums = @Vector(4, f32);

extern var shared_storage: [0]u8 align(128) addrspace(.shared);

const mma_options: nvptx.matrix.MmaOptions = .{
    .shape = .m16n8k16,
    .accumulator = .f32,
    .element = .bf16,
};

/// Branchless unsigned 32-bit reciprocal divider for any divisor `d >= 1` (`d <= 2^31`)
/// and any dividend `n in [0, 2^32 - 1]` (Hacker's Delight Section 10-8).
pub const FastDiv = struct {
    magic: u32,
    sh1: u5,
    sh2: u5,

    pub inline fn init(d: u32) FastDiv {
        if (d <= 1) return .{ .magic = 0, .sh1 = 0, .sh2 = 0 };
        const l: u32 = 32 - @as(u32, @clz(d - 1));
        const m64: u64 = ((@as(u64, 1) << @intCast(32 + l)) + @as(u64, d) - 1) / @as(u64, d);
        return .{
            .magic = @truncate(m64),
            .sh1 = 1,
            .sh2 = @intCast(l - 1),
        };
    }

    pub inline fn div(self: FastDiv, n: u32) u32 {
        const t: u32 = if (comptime builtin.cpu.arch.isNvptx())
            asm ("mul.hi.u32 %[d], %[a], %[b];"
                : [d] "=r" (-> u32),
                : [a] "r" (n),
                  [b] "r" (self.magic),
            )
        else
            @intCast((@as(u64, n) * @as(u64, self.magic)) >> 32);
        return (t + ((n - t) >> self.sh1)) >> self.sh2;
    }
};

inline fn warpPrefixSum(value: u32, lane: u32) u32 {
    var v = value;
    inline for (.{ 1, 2, 4, 8, 16 }) |delta| {
        const prev = nvptx.shflSync(.up, u32, v, delta, comptime nvptx.ShuffleClamp.fromWidth(.up, 32), .all);
        if (lane >= delta) v += prev;
    }
    return v;
}

/// Emits `cp.async.cg.shared.global.L2::128B` with zero-fill when `!valid` (PTX ISA 9.7.10.28.3.1).
inline fn cpAsyncChunk(
    dst: *addrspace(.shared) Chunk,
    src_base: Global,
    elem_offset: u64,
    valid: bool,
) void {
    const src: *addrspace(.global) const Chunk = @ptrCast(@alignCast(src_base + if (valid) elem_offset else 0));
    cp_async.copyZeroFill(.cache_global_level, dst, src, if (valid) 16 else 0);
}

pub fn GradWeight(
    comptime k: u32,
    comptime a_layout: ConvLayout,
    comptime out_layout: ConvLayout,
    comptime tiling: Tiling,
) type {
    const threads = tiling.threads();
    const g_row_chunks = tiling.tile_n / 8;
    const s_row_chunks = tiling.tile_c / 8;
    const g_copy_rows = threads / g_row_chunks;
    const s_copy_rows = threads / s_row_chunks;
    const g_passes = tiling.tile_m / g_copy_rows;
    const warps_c = tiling.tile_c / tiling.warp_c;
    const max_live = tiling.warp_n / 16;
    const b_cols = tiling.warp_c / 8;
    const b_pairs = tiling.warp_c / 16;
    const k_steps = tiling.tile_m / 16;
    const kk = k * k;
    const need_yx = (k != 1) or (a_layout != .rows) or (out_layout != .rows);
    const has_a_s2d = a_layout == .space_to_depth;
    const has_out_s2d = out_layout == .space_to_depth;
    const has_a_d2s = a_layout == .depth_to_space;
    const has_out_d2s = out_layout == .depth_to_space;

    comptime {
        std.debug.assert(tiling.tile_m == 32);
        std.debug.assert(tiling.tile_n == tiling.tile_c);
        std.debug.assert(tiling.tile_m % g_copy_rows == 0);
        std.debug.assert(tiling.tile_m % s_copy_rows == 0);
        std.debug.assert(g_row_chunks == 8 or g_row_chunks == 16);
        std.debug.assert(s_row_chunks == 8 or s_row_chunks == 16);
        std.debug.assert(tiling.warp_n % 16 == 0 and tiling.warp_c % 16 == 0);
        std.debug.assert(tiling.stages >= 3);
    }

    const ScanScratch = struct {
        warp_tiles: [threads / 32]u32,
        warp_rows: [threads / 32]u32,
        found: u32,
        img: u32,
        h: u32,
        w: u32,
        tile_base: u32,
        row_base: u32,
    };

    const Tiles = struct {
        g: [tiling.stages][tiling.tile_m * g_row_chunks]Chunk,
        s: [tiling.stages][tiling.tile_m * s_row_chunks]Chunk,
    };

    const StagedBf16 = [tiling.tile_n][tiling.tile_c + cfg.staged_padding]u16;
    const StagedF32 = [tiling.tile_n][tiling.tile_c / 2]@Vector(2, f32);
    const Accumulators = [max_live][b_cols]Sums;

    comptime {
        std.debug.assert(@sizeOf(ScanScratch) <= tiling.sharedBytes());
        std.debug.assert(@sizeOf(Tiles) <= tiling.sharedBytes());
        std.debug.assert(@sizeOf(StagedBf16) <= tiling.sharedBytes());
        std.debug.assert(@sizeOf(StagedF32) <= tiling.sharedBytes());
    }

    const StepGeom = struct {
        p0: u32,
        h: u32,
        w: u32,
        pixels: u32,
        row0: u32,
        w_div: if (need_yx) FastDiv else void,
        w_coarse_a: if (has_a_s2d) u32 else void,
        w_coarse_out: if (has_out_s2d) u32 else void,
    };

    return struct {
        const tiles: *addrspace(.shared) Tiles = @ptrCast(&shared_storage);

        inline fn swizzle(comptime row_chunks: u32, row_m: u32, col_chunk: u32) u32 {
            return row_m * row_chunks + (col_chunk ^ (row_m & 7));
        }

        const Stepper = struct {
            step: u32,
            step_end: u32,
            cur_img: u32,
            cur_h: u32,
            cur_w: u32,
            cur_pixels: u32,
            cur_tile_base: u32,
            cur_tile_end: u32,
            cur_row0: u32,
            w_div: if (need_yx) FastDiv else void,
            w_coarse_a: if (has_a_s2d) u32 else void,
            w_coarse_out: if (has_out_s2d) u32 else void,
            num_images: u32,
            uniform: bool,
            tiles_per_uniform: u32,
            image_sizes: [*]addrspace(.global) const u32,
            a_r: if (has_a_s2d) u32 else void,
            out_r: if (has_out_s2d) u32 else void,

            inline fn setDimDerived(self: *Stepper, w: u32) void {
                if (comptime need_yx) self.w_div = FastDiv.init(w);
                if (comptime has_a_s2d) self.w_coarse_a = w / self.a_r;
                if (comptime has_out_s2d) self.w_coarse_out = w / self.out_r;
            }

            inline fn loadImageGeom(self: *Stepper, img: u32, tile_base: u32, row0: u32) void {
                self.cur_img = img;
                self.cur_tile_base = tile_base;
                self.cur_row0 = row0;
                if (img >= self.num_images) {
                    self.cur_h = 0;
                    self.cur_w = 0;
                    self.cur_pixels = 0;
                    self.cur_tile_end = tile_base;
                    return;
                }
                const h = self.image_sizes[@as(u64, img) * 2];
                const w = self.image_sizes[@as(u64, img) * 2 + 1];
                const px = h * w;
                self.cur_h = h;
                self.cur_w = w;
                self.cur_pixels = px;
                self.cur_tile_end = tile_base + (px + 127) / 128;
                self.setDimDerived(w);
            }

            inline fn init(
                step_start: u32,
                step_end: u32,
                image_sizes: [*]addrspace(.global) const u32,
                num_images: u32,
                uniform_h: u32,
                uniform_w: u32,
                a_r: u32,
                out_r: u32,
                tid: u32,
                lane: u32,
                warp: u32,
            ) Stepper {
                var st: Stepper = undefined;
                st.step = step_start;
                st.step_end = step_end;
                st.num_images = num_images;
                st.image_sizes = image_sizes;
                if (comptime has_a_s2d) st.a_r = a_r;
                if (comptime has_out_s2d) st.out_r = out_r;

                if (uniform_h > 0 and uniform_w > 0) {
                    st.uniform = true;
                    const px = uniform_h * uniform_w;
                    const tpi = (px + 127) / 128;
                    st.tiles_per_uniform = tpi;
                    const tile0 = step_start / 4;
                    const img = if (tpi > 0) tile0 / tpi else num_images;
                    st.cur_img = img;
                    st.cur_h = uniform_h;
                    st.cur_w = uniform_w;
                    st.cur_pixels = px;
                    st.cur_tile_base = img * tpi;
                    st.cur_tile_end = (img + 1) * tpi;
                    st.cur_row0 = img * px;
                    st.setDimDerived(uniform_w);
                } else {
                    st.uniform = false;
                    st.tiles_per_uniform = 0;
                    if (step_start >= step_end) {
                        st.cur_img = num_images;
                        st.cur_h = 0;
                        st.cur_w = 0;
                        st.cur_pixels = 0;
                        st.cur_tile_base = 0;
                        st.cur_tile_end = 0;
                        st.cur_row0 = 0;
                        st.setDimDerived(1);
                    } else if (step_start < 4) {
                        st.loadImageGeom(0, 0, 0);
                    } else {
                        const tile_target = step_start / 4;
                        const scratch: *addrspace(.shared) ScanScratch = @ptrCast(&shared_storage);
                        if (tid == 0) scratch.found = 0;
                        nvptx.barrierSyncAligned(.work_group, null);

                        var base_tiles: u32 = 0;
                        var base_rows: u32 = 0;
                        var chunk_base: u32 = 0;
                        while (chunk_base < num_images) : (chunk_base += threads) {
                            const img_idx = chunk_base + tid;
                            var h_i: u32 = 0;
                            var w_i: u32 = 0;
                            var r_i: u32 = 0;
                            var t_i: u32 = 0;
                            if (img_idx < num_images) {
                                h_i = image_sizes[@as(u64, img_idx) * 2];
                                w_i = image_sizes[@as(u64, img_idx) * 2 + 1];
                                r_i = h_i * w_i;
                                t_i = (r_i + 127) / 128;
                            }
                            const wt = warpPrefixSum(t_i, lane);
                            const wr = warpPrefixSum(r_i, lane);
                            if (lane == 31) {
                                scratch.warp_tiles[warp] = wt;
                                scratch.warp_rows[warp] = wr;
                            }
                            nvptx.barrierSyncAligned(.work_group, null);

                            const nw = threads / 32;
                            const wt_in = if (lane < nw) scratch.warp_tiles[lane] else 0;
                            const wr_in = if (lane < nw) scratch.warp_rows[lane] else 0;
                            const wt_scan = warpPrefixSum(wt_in, lane);
                            const wr_scan = warpPrefixSum(wr_in, lane);
                            const chunk_tiles = hw_base.warp.shuffleIdx(wt_scan, nw - 1);
                            const chunk_rows = hw_base.warp.shuffleIdx(wr_scan, nw - 1);
                            const warp_t_off = hw_base.warp.shuffleIdx(wt_scan - wt_in, warp);
                            const warp_r_off = hw_base.warp.shuffleIdx(wr_scan - wr_in, warp);

                            const excl_t = base_tiles + warp_t_off + (wt - t_i);
                            const incl_t = excl_t + t_i;
                            if (img_idx < num_images and excl_t <= tile_target and tile_target < incl_t) {
                                scratch.found = 1;
                                scratch.img = img_idx;
                                scratch.h = h_i;
                                scratch.w = w_i;
                                scratch.tile_base = excl_t;
                                scratch.row_base = base_rows + warp_r_off + (wr - r_i);
                            }
                            nvptx.barrierSyncAligned(.work_group, null);
                            if (scratch.found != 0) break;
                            base_tiles += chunk_tiles;
                            base_rows += chunk_rows;
                        }

                        if (scratch.found != 0) {
                            const h = scratch.h;
                            const w = scratch.w;
                            const px = h * w;
                            st.cur_img = scratch.img;
                            st.cur_h = h;
                            st.cur_w = w;
                            st.cur_pixels = px;
                            st.cur_tile_base = scratch.tile_base;
                            st.cur_tile_end = scratch.tile_base + (px + 127) / 128;
                            st.cur_row0 = scratch.row_base;
                            st.setDimDerived(w);
                        } else {
                            st.cur_img = num_images;
                            st.cur_h = 0;
                            st.cur_w = 0;
                            st.cur_pixels = 0;
                            st.cur_tile_base = 0;
                            st.cur_tile_end = 0;
                            st.cur_row0 = 0;
                            st.setDimDerived(1);
                        }
                        nvptx.barrierSyncAligned(.work_group, null);
                    }
                }
                return st;
            }

            inline fn next(self: *Stepper) ?StepGeom {
                while (self.step < self.step_end and self.cur_img < self.num_images) {
                    const s = self.step;
                    const tile128 = s >> 2;
                    if (tile128 >= self.cur_tile_end) {
                        if (self.uniform) {
                            const next_img = self.cur_img + 1;
                            if (next_img >= self.num_images) {
                                self.cur_img = self.num_images;
                                return null;
                            }
                            self.cur_img = next_img;
                            self.cur_tile_base = next_img * self.tiles_per_uniform;
                            self.cur_tile_end = (next_img + 1) * self.tiles_per_uniform;
                            self.cur_row0 = next_img * self.cur_pixels;
                        } else {
                            self.loadImageGeom(
                                self.cur_img + 1,
                                self.cur_tile_end,
                                self.cur_row0 + self.cur_pixels,
                            );
                        }
                        continue;
                    }
                    self.step = s + 1;
                    const p0 = (tile128 - self.cur_tile_base) * 128 + (s & 3) * 32;
                    if (p0 >= self.cur_pixels) continue;
                    return .{
                        .p0 = p0,
                        .h = self.cur_h,
                        .w = self.cur_w,
                        .pixels = self.cur_pixels,
                        .row0 = self.cur_row0,
                        .w_div = self.w_div,
                        .w_coarse_a = self.w_coarse_a,
                        .w_coarse_out = self.w_coarse_out,
                    };
                }
                return null;
            }
        };

        const CopyCtx = struct {
            grad_out: Global,
            a: Global,
            skip_ptr: Global,
            c_a_seen: u32,
            c_b: u32,
            c_out: u32,
            a_r: if (has_a_s2d or has_a_d2s) u32 else void,
            a_r2: if (has_a_s2d) u32 else void,
            a_r_div: if (has_a_s2d) FastDiv else void,
            out_r: if (has_out_s2d or has_out_d2s) u32 else void,
            out_r2: if (has_out_s2d) u32 else void,
            out_r_div: if (has_out_s2d) FastDiv else void,
            strip_a: if (has_a_d2s) u32 else void,
            i_sub_a: if (has_a_d2s) u32 else void,
            off_in_strip_a: if (has_a_d2s) u32 else void,
            c_fine_a: if (has_a_d2s) u32 else void,
            strip_out: if (has_out_d2s) u32 else void,
            i_sub_out: if (has_out_d2s) u32 else void,
            off_in_strip_out: if (has_out_d2s) u32 else void,
            c_fine_out: if (has_out_d2s) u32 else void,
            m_row0: u32,
            g_col: u32,
            g_col_ok: bool,
            s_col: u32,
            s_in_a: bool,
            s_in_b: bool,
            skip_col: u32,
            slot_g0: u32,
            slot_s0: u32,
            dy: if (k == 3) i32 else void,
            dx: if (k == 3) i32 else void,

            inline fn fillStageAsync(ctx: *const CopyCtx, comptime stage: u32, geom: StepGeom) void {
                inline for (0..g_passes) |pass| {
                    const m_local = ctx.m_row0 + @as(u32, pass) * g_copy_rows;
                    const pixel = geom.p0 + m_local;
                    const p_valid = pixel < geom.pixels;
                    const slot_g = ctx.slot_g0 + @as(u32, pass) * g_copy_rows * g_row_chunks;
                    const slot_s = ctx.slot_s0 + @as(u32, pass) * s_copy_rows * s_row_chunks;

                    var y: u32 = 0;
                    var x: u32 = 0;
                    if (comptime need_yx) {
                        if (p_valid) {
                            y = geom.w_div.div(pixel);
                            x = pixel - y * geom.w;
                        }
                    }

                    // 1. Async copy G (`grad_out`) chunk.
                    const g_valid = p_valid and ctx.g_col_ok;
                    const g_off: u64 = if (g_valid) switch (comptime out_layout) {
                        .rows => (@as(u64, geom.row0) + pixel) * ctx.c_out + ctx.g_col,
                        .space_to_depth => blk: {
                            const cy = ctx.out_r_div.div(y);
                            const ry = y - cy * ctx.out_r;
                            const cx = ctx.out_r_div.div(x);
                            const rx = x - cx * ctx.out_r;
                            // Every image's H and W are multiples of `out_r`, so `row0 = out0 * out_r^2`.
                            const local_coarse = @as(u64, cy) * geom.w_coarse_out + cx;
                            const sub = ry * ctx.out_r + rx;
                            break :blk (@as(u64, geom.row0) + local_coarse * ctx.out_r2 + sub) * ctx.c_out + ctx.g_col;
                        },
                        .depth_to_space => (@as(u64, geom.row0) * ctx.out_r + @as(u64, y * ctx.out_r + ctx.i_sub_out) * geom.w + x) * ctx.strip_out + ctx.off_in_strip_out,
                    } else 0;
                    cpAsyncChunk(&tiles.g[stage][slot_g], ctx.grad_out, g_off, g_valid);

                    // 2. Async copy S (`a` or `skip`) chunk at shifted pixel `(y + dy, x + dx)`.
                    var in_bounds = p_valid;
                    var uy: u32 = y;
                    var ux: u32 = x;
                    if (comptime k == 3) {
                        const iy = @as(i32, @intCast(y)) + ctx.dy;
                        const ix = @as(i32, @intCast(x)) + ctx.dx;
                        in_bounds = p_valid and iy >= 0 and iy < @as(i32, @intCast(geom.h)) and ix >= 0 and ix < @as(i32, @intCast(geom.w));
                        uy = if (in_bounds) @intCast(iy) else 0;
                        ux = if (in_bounds) @intCast(ix) else 0;
                    }

                    if (ctx.s_in_a) {
                        const s_off: u64 = if (in_bounds) switch (comptime a_layout) {
                            .rows => (@as(u64, geom.row0) + if (comptime k == 1) @as(u64, pixel) else @as(u64, uy) * geom.w + ux) * ctx.c_a_seen + ctx.s_col,
                            .space_to_depth => blk: {
                                const cy = ctx.a_r_div.div(uy);
                                const ry = uy - cy * ctx.a_r;
                                const cx = ctx.a_r_div.div(ux);
                                const rx = ux - cx * ctx.a_r;
                                const local_coarse = @as(u64, cy) * geom.w_coarse_a + cx;
                                const sub = ry * ctx.a_r + rx;
                                break :blk (@as(u64, geom.row0) + local_coarse * ctx.a_r2 + sub) * ctx.c_a_seen + ctx.s_col;
                            },
                            .depth_to_space => (@as(u64, geom.row0) * ctx.a_r + @as(u64, uy * ctx.a_r + ctx.i_sub_a) * geom.w + ux) * ctx.strip_a + ctx.off_in_strip_a,
                        } else 0;
                        cpAsyncChunk(&tiles.s[stage][slot_s], ctx.a, s_off, in_bounds);
                    } else if (ctx.s_in_b) {
                        const s_off: u64 = if (in_bounds)
                            (@as(u64, geom.row0) + if (comptime k == 1) @as(u64, pixel) else @as(u64, uy) * geom.w + ux) * ctx.c_b + ctx.skip_col
                        else
                            0;
                        cpAsyncChunk(&tiles.s[stage][slot_s], ctx.skip_ptr, s_off, in_bounds);
                    } else {
                        cpAsyncChunk(&tiles.s[stage][slot_s], ctx.a, 0, false);
                    }
                }
            }

            inline fn loadD2sScalarChunk(
                ptr: Global,
                row0: u32,
                y: u32,
                x: u32,
                w: u32,
                col_base: u32,
                c_limit: u32,
                r: u32,
                c_fine: u32,
            ) Chunk {
                const base_row: u64 = @as(u64, row0) * @as(u64, r * r);
                var elems: [8]u16 = @splat(0);
                inline for (0..8) |e| {
                    const c = col_base + @as(u32, e);
                    if (c < c_limit) {
                        const sub = c / c_fine;
                        const cf = c % c_fine;
                        const i_s = sub / r;
                        const j_s = sub % r;
                        const fine_row = base_row + @as(u64, y * r + i_s) * (@as(u64, w) * r) + @as(u64, x * r + j_s);
                        elems[e] = ptr[fine_row * c_fine + cf];
                    }
                }
                return @bitCast(elems);
            }

            /// Synchronous 1-stage fill used only when a `depth_to_space` strip width `R * c_fine`
            /// is not divisible by 8 BF16 elements (rare tiny `c_fine` with small `R`).
            inline fn fillStage0Scalar(ctx: *const CopyCtx, geom: StepGeom) void {
                inline for (0..g_passes) |pass| {
                    const m_local = ctx.m_row0 + @as(u32, pass) * g_copy_rows;
                    const pixel = geom.p0 + m_local;
                    const p_valid = pixel < geom.pixels;
                    const slot_g = ctx.slot_g0 + @as(u32, pass) * g_copy_rows * g_row_chunks;
                    const slot_s = ctx.slot_s0 + @as(u32, pass) * s_copy_rows * s_row_chunks;

                    var y: u32 = 0;
                    var x: u32 = 0;
                    if (comptime need_yx) {
                        if (p_valid) {
                            y = geom.w_div.div(pixel);
                            x = pixel - y * geom.w;
                        }
                    }

                    if (p_valid and ctx.g_col_ok) {
                        tiles.g[0][slot_g] = switch (comptime out_layout) {
                            .rows => @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(ctx.grad_out + (@as(u64, geom.row0) + pixel) * ctx.c_out + ctx.g_col))).*,
                            .space_to_depth => blk: {
                                const cy = ctx.out_r_div.div(y);
                                const ry = y - cy * ctx.out_r;
                                const cx = ctx.out_r_div.div(x);
                                const rx = x - cx * ctx.out_r;
                                const local_coarse = @as(u64, cy) * geom.w_coarse_out + cx;
                                const sub = ry * ctx.out_r + rx;
                                break :blk @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(ctx.grad_out + (@as(u64, geom.row0) + local_coarse * ctx.out_r2 + sub) * ctx.c_out + ctx.g_col))).*;
                            },
                            .depth_to_space => loadD2sScalarChunk(ctx.grad_out, geom.row0, y, x, geom.w, ctx.g_col, ctx.c_out, ctx.out_r, ctx.c_fine_out),
                        };
                    } else {
                        tiles.g[0][slot_g] = @splat(0);
                    }

                    var in_bounds = p_valid;
                    var uy: u32 = y;
                    var ux: u32 = x;
                    if (comptime k == 3) {
                        const iy = @as(i32, @intCast(y)) + ctx.dy;
                        const ix = @as(i32, @intCast(x)) + ctx.dx;
                        in_bounds = p_valid and iy >= 0 and iy < @as(i32, @intCast(geom.h)) and ix >= 0 and ix < @as(i32, @intCast(geom.w));
                        uy = if (in_bounds) @intCast(iy) else 0;
                        ux = if (in_bounds) @intCast(ix) else 0;
                    }

                    if (in_bounds and ctx.s_in_a) {
                        tiles.s[0][slot_s] = switch (comptime a_layout) {
                            .rows => @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(ctx.a + (@as(u64, geom.row0) + @as(u64, uy) * geom.w + ux) * ctx.c_a_seen + ctx.s_col))).*,
                            .space_to_depth => blk: {
                                const cy = ctx.a_r_div.div(uy);
                                const ry = uy - cy * ctx.a_r;
                                const cx = ctx.a_r_div.div(ux);
                                const rx = ux - cx * ctx.a_r;
                                const local_coarse = @as(u64, cy) * geom.w_coarse_a + cx;
                                const sub = ry * ctx.a_r + rx;
                                break :blk @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(ctx.a + (@as(u64, geom.row0) + local_coarse * ctx.a_r2 + sub) * ctx.c_a_seen + ctx.s_col))).*;
                            },
                            .depth_to_space => loadD2sScalarChunk(ctx.a, geom.row0, uy, ux, geom.w, ctx.s_col, ctx.c_a_seen, ctx.a_r, ctx.c_fine_a),
                        };
                    } else if (in_bounds and ctx.s_in_b) {
                        tiles.s[0][slot_s] = @as(*addrspace(.global) const Chunk, @ptrCast(@alignCast(ctx.skip_ptr + (@as(u64, geom.row0) + @as(u64, uy) * geom.w + ux) * ctx.c_b + ctx.skip_col))).*;
                    } else {
                        tiles.s[0][slot_s] = @splat(0);
                    }
                }
            }
        };

        const WarpTile = struct {
            a_row_m: u32,
            a_col_base: u32,
            a_phase: u32,
            b_row_m: u32,
            b_col_base: u32,
            b_phase: u32,
        };

        // PTX ISA 9.7.16.5.15 (`ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16`).
        inline fn loadA(
            comptime stage: u32,
            comptime k_step: u32,
            comptime i: u32,
            wt: WarpTile,
        ) @Vector(4, u32) {
            const row_m = wt.a_row_m + k_step * 16;
            const col = (wt.a_col_base + i * 2) ^ wt.a_phase;
            const slot = row_m * g_row_chunks + col;
            return nvptx.ldmatrix(.x4, true, &tiles.g[stage][slot]);
        }

        inline fn loadBPair(
            comptime stage: u32,
            comptime k_step: u32,
            comptime pair_idx: u32,
            wt: WarpTile,
        ) @Vector(4, u32) {
            const row_m = wt.b_row_m + k_step * 16;
            const col = (wt.b_col_base + pair_idx * 2) ^ wt.b_phase;
            const slot = row_m * s_row_chunks + col;
            return nvptx.ldmatrix(.x4, true, &tiles.s[stage][slot]);
        }

        const BFragments = [b_cols]@Vector(2, u32);

        inline fn loadB(
            comptime stage: u32,
            comptime k_step: u32,
            wt: WarpTile,
        ) BFragments {
            var frags: BFragments = undefined;
            inline for (0..b_pairs) |j| {
                const pair = loadBPair(stage, k_step, j, wt);
                frags[j * 2] = .{ pair[0], pair[1] };
                frags[j * 2 + 1] = .{ pair[2], pair[3] };
            }
            return frags;
        }

        inline fn multiplyRow(
            comptime reverse: bool,
            row: *[b_cols]Sums,
            a_frag: @Vector(4, u32),
            b_frags: BFragments,
        ) void {
            inline for (0..b_cols) |idx| {
                const j = if (reverse) b_cols - 1 - idx else idx;
                row[j] = nvptx.mmaSync(mma_options, a_frag, b_frags[j], row[j]);
            }
        }

        inline fn storeOutputs(
            partials_or_out: [*]align(16) addrspace(.global) u8,
            c_out: u32,
            c_in: u32,
            splits: u32,
            accumulators: *const Accumulators,
        ) void {
            const tid: u32 = @workItemId(0);
            const lane: u32 = tid & 31;
            const warp: u32 = tid >> 5;
            const warp_n0: u32 = (warp / warps_c) * tiling.warp_n;
            const warp_c0: u32 = (warp % warps_c) * tiling.warp_c;
            const tiles_n: u32 = (c_out + tiling.tile_n - 1) / tiling.tile_n;
            const tiles_c: u32 = (c_in + tiling.tile_c - 1) / tiling.tile_c;
            const pos = configs.raster.serpentineTile(@workGroupId(0), tiles_n, tiles_c, 4, false);
            const n_base: u32 = pos.m * tiling.tile_n;
            const c_base: u32 = pos.n * tiling.tile_c;
            const tap: u32 = if (comptime k == 1) 0 else @workGroupId(1);
            const split_id: u32 = @workGroupId(2);
            const group_id = lane >> 2;
            const tid_in_group = lane & 3;
            nvptx.barrierSyncAligned(.work_group, null);

            if (splits == 1) {
                const staged: *addrspace(.shared) StagedBf16 = @ptrCast(&shared_storage);
                inline for (0..max_live) |i| {
                    inline for (0..b_cols) |j| {
                        const frag = accumulators[i][j];
                        const col = warp_c0 + @as(u32, j) * 8 + tid_in_group * 2;
                        const row0 = warp_n0 + @as(u32, i) * 16 + group_id;
                        const row1 = row0 + 8;
                        const p0: *addrspace(.shared) u32 = @ptrCast(@alignCast(&staged[row0][col]));
                        const p1: *addrspace(.shared) u32 = @ptrCast(@alignCast(&staged[row1][col]));
                        p0.* = bf16.pack(frag[0], frag[1]);
                        p1.* = bf16.pack(frag[2], frag[3]);
                    }
                }
                nvptx.barrierSyncAligned(.work_group, null);
                if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);

                const out_bf16: [*]align(16) addrspace(.global) u16 = @ptrCast(partials_or_out);
                if (comptime k == 1) {
                    const out_chunks: [*]addrspace(.global) Chunk = @ptrCast(out_bf16);
                    const row_chunks_out = tiling.tile_c / 8;
                    const total_chunks = tiling.tile_n * row_chunks_out;
                    const passes = total_chunks / threads;
                    inline for (0..passes) |pass| {
                        const idx = tid + @as(u32, pass) * threads;
                        const ln = idx / row_chunks_out;
                        const lc = (idx % row_chunks_out) * 8;
                        const n = n_base + ln;
                        const c = c_base + lc;
                        if (n < c_out and c < c_in) {
                            const chunk_ptr: *addrspace(.shared) const Chunk = @ptrCast(@alignCast(&staged[ln][lc]));
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &out_chunks[(@as(u64, n) * c_in + c) / 8],
                                chunk_ptr.*,
                            );
                        }
                    }
                } else {
                    const total_elems = tiling.tile_n * tiling.tile_c;
                    const passes = total_elems / threads;
                    inline for (0..passes) |pass| {
                        const idx = tid + @as(u32, pass) * threads;
                        const ln = idx / tiling.tile_c;
                        const lc = idx % tiling.tile_c;
                        const n = n_base + ln;
                        const c = c_base + lc;
                        if (n < c_out and c < c_in) {
                            const out_idx = (@as(u64, n) * c_in + c) * kk + tap;
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &out_bf16[out_idx], staged[ln][lc]);
                        }
                    }
                }
            } else {
                const staged: *addrspace(.shared) StagedF32 = @ptrCast(&shared_storage);
                inline for (0..max_live) |i| {
                    inline for (0..b_cols) |j| {
                        const frag = accumulators[i][j];
                        const col_pair = (warp_c0 + @as(u32, j) * 8) / 2 + tid_in_group;
                        const row0 = warp_n0 + @as(u32, i) * 16 + group_id;
                        const row1 = row0 + 8;
                        const sw0 = col_pair ^ ((row0 & 3) * 4);
                        const sw1 = col_pair ^ ((row1 & 3) * 4);
                        staged[row0][sw0] = .{ frag[0], frag[1] };
                        staged[row1][sw1] = .{ frag[2], frag[3] };
                    }
                }
                nvptx.barrierSyncAligned(.work_group, null);
                if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);

                const numel: u64 = @as(u64, c_out) * c_in * kk;
                const split_base: u64 = @as(u64, split_id) * numel;
                const out_f32: [*]align(16) addrspace(.global) f32 = @ptrCast(partials_or_out);
                const pairs_per_row = tiling.tile_c / 2;
                const total_pairs = tiling.tile_n * pairs_per_row;
                const passes = total_pairs / threads;
                if (comptime k == 1) {
                    const out_v2: [*]addrspace(.global) @Vector(2, f32) = @ptrCast(out_f32);
                    inline for (0..passes) |pass| {
                        const idx = tid + @as(u32, pass) * threads;
                        const ln = idx / pairs_per_row;
                        const lp = idx % pairs_per_row;
                        const n = n_base + ln;
                        const c = c_base + lp * 2;
                        if (n < c_out and c < c_in) {
                            const sw = lp ^ ((ln & 3) * 4);
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &out_v2[(split_base + @as(u64, n) * c_in + c) / 2],
                                staged[ln][sw],
                            );
                        }
                    }
                } else {
                    inline for (0..passes) |pass| {
                        const idx = tid + @as(u32, pass) * threads;
                        const ln = idx / pairs_per_row;
                        const lp = idx % pairs_per_row;
                        const n = n_base + ln;
                        const c0 = c_base + lp * 2;
                        if (n < c_out and c0 < c_in) {
                            const sw = lp ^ ((ln & 3) * 4);
                            const v = staged[ln][sw];
                            const idx0 = split_base + (@as(u64, n) * c_in + c0) * kk + tap;
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &out_f32[idx0], v[0]);
                            if (c0 + 1 < c_in) {
                                nvptx.cache.store(.{ .operator = .cache_streaming }, &out_f32[idx0 + kk], v[1]);
                            }
                        }
                    }
                }
            }
        }

        pub fn run(args_wire: anytype) void {
            const grad_out: Global = args_wire.grad_out;
            const a: Global = args_wire.a;
            const skip = args_wire.skip;
            const partials_or_out = args_wire.partials_or_out;
            const image_sizes = args_wire.image_sizes;
            const num_images = args_wire.num_images;
            const total_tiles = args_wire.total_tiles;
            const c_a_seen = args_wire.c_a_seen;
            const c_b = args_wire.c_b;
            const c_out = args_wire.c_out;
            const a_r = args_wire.a_r;
            const out_r = args_wire.out_r;
            const uniform_h = args_wire.uniform_h;
            const uniform_w = args_wire.uniform_w;
            const splits = args_wire.splits;

            @setEvalBranchQuota(100_000);
            const c_in: u32 = c_a_seen + c_b;

            // Acquire handoff before reading `image_sizes`, `grad_out`, `a`, or `skip` (PTX ISA 9.7.15.14).
            if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);

            var accumulators: Accumulators = @splat(@splat(@splat(0)));

            // Keep prologue and MMA pipeline in a lexical scope so only `accumulators` stay live into epilogue.
            {
                const tid: u32 = @workItemId(0);
                const lane: u32 = tid & 31;
                const warp: u32 = tid >> 5;
                const warp_n0: u32 = (warp / warps_c) * tiling.warp_n;
                const warp_c0: u32 = (warp % warps_c) * tiling.warp_c;

                const tiles_n: u32 = (c_out + tiling.tile_n - 1) / tiling.tile_n;
                const tiles_c: u32 = (c_in + tiling.tile_c - 1) / tiling.tile_c;
                const pos = configs.raster.serpentineTile(@workGroupId(0), tiles_n, tiles_c, 4, false);
                const n_base: u32 = pos.m * tiling.tile_n;
                const c_base: u32 = pos.n * tiling.tile_c;
                const split_id: u32 = @workGroupId(2);

                const total_steps: u32 = total_tiles * 4;
                const steps_per_split: u32 = (total_steps + splits - 1) / splits;
                const step_start: u32 = @min(split_id * steps_per_split, total_steps);
                const step_end: u32 = @min(step_start + steps_per_split, total_steps);

                var stepper = Stepper.init(
                    step_start,
                    step_end,
                    image_sizes,
                    num_images,
                    uniform_h,
                    uniform_w,
                    a_r,
                    out_r,
                    tid,
                    lane,
                    warp,
                );

                const chunk_g = tid % g_row_chunks;
                const m_row0 = tid / g_row_chunks;
                const g_col = n_base + chunk_g * 8;
                const s_col = c_base + chunk_g * 8;
                const has_skip = @intFromPtr(skip) != 0;
                const s_in_a = s_col < c_a_seen;
                const s_in_b = (!s_in_a) and (s_col < c_in) and has_skip;
                const skip_ptr: Global = if (has_skip) @ptrFromInt(@intFromPtr(skip)) else a;

                const strip_a: u32 = if (comptime has_a_d2s) c_a_seen / a_r else 8;
                const strip_out: u32 = if (comptime has_out_d2s) c_out / out_r else 8;
                const tap: u32 = if (comptime k == 1) 0 else @workGroupId(1);

                const copy_ctx: CopyCtx = .{
                    .grad_out = grad_out,
                    .a = a,
                    .skip_ptr = skip_ptr,
                    .c_a_seen = c_a_seen,
                    .c_b = c_b,
                    .c_out = c_out,
                    .a_r = if (comptime has_a_s2d or has_a_d2s) a_r else {},
                    .a_r2 = if (comptime has_a_s2d) a_r * a_r else {},
                    .a_r_div = if (comptime has_a_s2d) FastDiv.init(a_r) else {},
                    .out_r = if (comptime has_out_s2d or has_out_d2s) out_r else {},
                    .out_r2 = if (comptime has_out_s2d) out_r * out_r else {},
                    .out_r_div = if (comptime has_out_s2d) FastDiv.init(out_r) else {},
                    .strip_a = if (comptime has_a_d2s) strip_a else {},
                    .i_sub_a = if (comptime has_a_d2s) (if (s_in_a) s_col / strip_a else 0) else {},
                    .off_in_strip_a = if (comptime has_a_d2s) (if (s_in_a) s_col % strip_a else 0) else {},
                    .c_fine_a = if (comptime has_a_d2s) c_a_seen / (a_r * a_r) else {},
                    .strip_out = if (comptime has_out_d2s) strip_out else {},
                    .i_sub_out = if (comptime has_out_d2s) (if (g_col < c_out) g_col / strip_out else 0) else {},
                    .off_in_strip_out = if (comptime has_out_d2s) (if (g_col < c_out) g_col % strip_out else 0) else {},
                    .c_fine_out = if (comptime has_out_d2s) c_out / (out_r * out_r) else {},
                    .m_row0 = m_row0,
                    .g_col = g_col,
                    .g_col_ok = g_col < c_out,
                    .s_col = s_col,
                    .s_in_a = s_in_a,
                    .s_in_b = s_in_b,
                    .skip_col = if (s_in_b) s_col - c_a_seen else 0,
                    .slot_g0 = swizzle(g_row_chunks, m_row0, chunk_g),
                    .slot_s0 = swizzle(s_row_chunks, m_row0, chunk_g),
                    .dy = if (comptime k == 3) @as(i32, @intCast(tap / 3)) - 1 else {},
                    .dx = if (comptime k == 3) @as(i32, @intCast(tap % 3)) - 1 else {},
                };

                const wt: WarpTile = .{
                    .a_row_m = (lane >> 4) * 8 + (lane & 7),
                    .a_col_base = (warp_n0 / 8) + ((lane >> 3) & 1),
                    .a_phase = lane & 7,
                    .b_row_m = ((lane >> 3) & 1) * 8 + (lane & 7),
                    .b_col_base = (warp_c0 / 8) + (lane >> 4),
                    .b_phase = lane & 7,
                };

                const use_scalar_fallback = if (comptime has_a_d2s or has_out_d2s)
                    ((if (comptime has_a_d2s) (strip_a & 7) != 0 else false) or
                        (if (comptime has_out_d2s) (strip_out & 7) != 0 else false))
                else
                    false;

                if (comptime has_a_d2s or has_out_d2s) {
                    if (use_scalar_fallback) {
                        while (stepper.next()) |geom| {
                            copy_ctx.fillStage0Scalar(geom);
                            nvptx.barrierSyncAligned(.work_group, null);
                            inline for (0..k_steps) |k_step| {
                                const b_frags = loadB(0, k_step, wt);
                                inline for (0..max_live) |i| {
                                    const a_frag = loadA(0, k_step, i, wt);
                                    multiplyRow(i % 2 == 1, &accumulators[i], a_frag, b_frags);
                                }
                            }
                            nvptx.barrierSyncAligned(.work_group, null);
                        }
                    } else {
                        runAsyncPipeline(&stepper, &copy_ctx, wt, &accumulators);
                    }
                } else {
                    runAsyncPipeline(&stepper, &copy_ctx, wt, &accumulators);
                }
            }

            storeOutputs(partials_or_out, c_out, c_in, splits, &accumulators);
        }

        inline fn runAsyncPipeline(
            stepper: *Stepper,
            copy_ctx: *const CopyCtx,
            wt: WarpTile,
            accumulators: *Accumulators,
        ) void {
            var pending_stages: u32 = 0;
            inline for (0..tiling.stages - 1) |stage| {
                if (stepper.next()) |geom| {
                    copy_ctx.fillStageAsync(stage, geom);
                    pending_stages += 1;
                }
                cp_async.commitGroup();
            }

            if (pending_stages > 0) {
                cp_async.waitGroup(tiling.stages - 2);
                nvptx.barrierSyncAligned(.work_group, null);

                var b_frags: BFragments = loadB(0, 0, wt);
                var a_frags: [max_live]@Vector(4, u32) = undefined;
                inline for (0..max_live) |i| a_frags[i] = loadA(0, 0, i, wt);

                var consumed: u32 = 0;
                steps: while (true) {
                    inline for (0..tiling.stages) |stage| {
                        if (consumed == pending_stages) break :steps;
                        inline for (0..k_steps) |k_step| {
                            const next_step = (k_step + 1) % k_steps;
                            const next_stage = if (next_step == 0) (stage + 1) % tiling.stages else stage;
                            if (k_step == k_steps - 1) {
                                cp_async.waitGroup(tiling.stages - 2);
                                nvptx.barrierSyncAligned(.work_group, null);
                            }
                            inline for (0..max_live) |i| {
                                if (i < max_live - 1) {
                                    multiplyRow(i % 2 == 1, &accumulators[i], a_frags[i], b_frags);
                                } else {
                                    inline for (0..b_pairs) |pair_idx| {
                                        const j0 = pair_idx * 2;
                                        const j1 = j0 + 1;
                                        accumulators[i][j0] = nvptx.mmaSync(mma_options, a_frags[i], b_frags[j0], accumulators[i][j0]);
                                        accumulators[i][j1] = nvptx.mmaSync(mma_options, a_frags[i], b_frags[j1], accumulators[i][j1]);
                                        const loaded = loadBPair(next_stage, next_step, pair_idx, wt);
                                        b_frags[j0] = .{ loaded[0], loaded[1] };
                                        b_frags[j1] = .{ loaded[2], loaded[3] };
                                    }
                                }
                                a_frags[i] = loadA(next_stage, next_step, i, wt);
                                if (k_step == 0 and i == max_live / 2 - 1) {
                                    const refill_stage = (stage + tiling.stages - 1) % tiling.stages;
                                    if (stepper.next()) |geom| {
                                        copy_ctx.fillStageAsync(refill_stage, geom);
                                        pending_stages += 1;
                                    }
                                    cp_async.commitGroup();
                                }
                            }
                        }
                        consumed += 1;
                    }
                }
            }
            cp_async.waitAll();
        }
    };
}
