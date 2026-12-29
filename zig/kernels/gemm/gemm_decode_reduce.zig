//! Work group `(w, g)` adds the FP32 partials of the weight tile `w` for the token rows `4·g` to
//! `4·g + 3` in the order of the CTAs that wrote them, and then runs the epilogue on the sums.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const gemm_common = @import("gemm_common");
const pair = hw_base.pair;
const bf16 = hw_base.bf16;
const decode_schedule = gemm_common.decode_schedule;
const configurations = configs.gemm.gemm_decode_reduce;

const Recipe = configurations.Recipe;
const Epilogue = configurations.Epilogue;
const Schedule = decode_schedule.Schedule;
const threads = configurations.threads;
const tile_columns = configurations.tile_columns;
const rows_per_work_group = configurations.rows_per_work_group;
const columns_per_thread = configurations.columns_per_thread;
const threads_per_row = tile_columns / columns_per_thread;
const block_depth = 128;
const partials_per_batch = 6;

const Quad = @Vector(columns_per_thread, f32);

pub fn Reduce(comptime recipe: Recipe, comptime epilogue: Epilogue) type {
    return struct {
        /// Assumes the partials layout `[ctas, 2, token_tile, 128]` and `n % 8 == 0`, and a grid
        /// of `(padded_n / 128, ceil(m / 4))` work groups.
        pub fn kernel(args_wire: anytype) void {
            const partials = args_wire.partials;
            const y = args_wire.y;
            const bias = args_wire.bias;
            const residual = args_wire.residual;
            const scale_a = args_wire.scale_a;
            const scale_w = args_wire.scale_w;
            const m = args_wire.m;
            const n = args_wire.n;
            const padded_n = args_wire.padded_n;
            const k = args_wire.k;
            const ctas = args_wire.ctas;
            const token_tile = args_wire.token_tile;

            const tile = @workGroupId(0);
            const blocks = k / block_depth;
            const schedule: Schedule = .{
                .units = padded_n / tile_columns * blocks,
                .ctas = ctas,
            };
            const first = schedule.owner(tile * blocks);
            const last = schedule.owner((tile + 1) * blocks - 1);
            if (first == last) return;

            const quad = @workItemId(0) % threads_per_row;
            const column: u64 = tile * tile_columns + quad * columns_per_thread;
            const row: u64 = @workGroupId(1) * rows_per_work_group + @workItemId(0) / threads_per_row;
            if (column >= n or row >= m) return;
            const first_slot = 2 * first + @intFromBool(schedule.start(first) < tile * blocks);
            if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.wait);
            const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);
            var sum = nvptx.cache.loadWithPolicy(
                .{ .l1_eviction_priority = .no_allocate },
                &partials[decode_schedule.partialQuadIndex(first_slot, token_tile, row, quad, threads_per_row)],
                evict_first,
            );
            var c = first + 1;
            while (c <= last) : (c += partials_per_batch) {
                var loaded: [partials_per_batch]Quad = undefined;
                inline for (&loaded, 0..) |*partial, i| {
                    if (c + i <= last) {
                        partial.* = nvptx.cache.loadWithPolicy(
                            .{ .l1_eviction_priority = .no_allocate },
                            &partials[decode_schedule.partialQuadIndex(2 * (c + i), token_tile, row, quad, threads_per_row)],
                            evict_first,
                        );
                    }
                }
                inline for (loaded, 0..) |partial, i| {
                    if (c + i <= last) sum = addRounded(sum, partial);
                }
            }
            if (recipe == .fp8_rowwise) {
                const scale_w_quads: [*]addrspace(.global) const Quad = @ptrCast(@alignCast(scale_w));
                const scale_a_nz: [*]addrspace(.global) const f32 = @ptrCast(scale_a);
                const column_scales = nvptx.cache.loadNonCoherent(.cache_all_levels, &scale_w_quads[column / columns_per_thread]);
                const row_scale = nvptx.cache.loadNonCoherent(.cache_all_levels, &scale_a_nz[row]);
                sum = mulRounded(mulRounded(sum, @splat(row_scale)), column_scales);
            }
            if (epilogue == .residual) {
                const residual_nz: [*]addrspace(.global) const @Vector(2, u32) = @ptrCast(residual);
                const res = nvptx.cache.loadWithPolicy(
                    .{ .l1_eviction_priority = .no_allocate },
                    &residual_nz[(row * n + column) / columns_per_thread],
                    evict_first,
                );
                sum = addRounded(sum, unpack(res));
            }
            // The residual entry also accepts a bias. Match the whole-tile
            // rounding order and keep the no-bias path free of global reads.
            if (epilogue.addsBias(@intFromPtr(bias))) {
                const bias_nz: [*]addrspace(.global) const @Vector(2, u32) = @ptrCast(bias);
                const bias_pair = nvptx.cache.loadNonCoherent(.cache_all_levels, &bias_nz[column / columns_per_thread]);
                sum = addRounded(sum, unpack(bias_pair));
            }
            if (comptime hw_base.arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            nvptx.cache.store(.{ .operator = .cache_streaming }, &y[(row * n + column) / columns_per_thread], .{
                bf16.pack(sum[0], sum[1]),
                bf16.pack(sum[2], sum[3]),
            });
        }

        inline fn unpack(pairs: @Vector(2, u32)) Quad {
            const low = bf16.unpack(pairs[0]);
            const high = bf16.unpack(pairs[1]);
            return .{ low[0], low[1], high[0], high[1] };
        }

        inline fn addRounded(a: Quad, b: Quad) Quad {
            const x = pair.add(.{ a[0], a[1] }, .{ b[0], b[1] });
            const y2 = pair.add(.{ a[2], a[3] }, .{ b[2], b[3] });
            return .{ x[0], x[1], y2[0], y2[1] };
        }

        inline fn mulRounded(a: Quad, b: Quad) Quad {
            const x = pair.mul(.{ a[0], a[1] }, .{ b[0], b[1] });
            const y2 = pair.mul(.{ a[2], a[3] }, .{ b[2], b[3] });
            return .{ x[0], x[1], y2[0], y2[1] };
        }
    };
}
