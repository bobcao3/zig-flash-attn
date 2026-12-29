const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const arch = hw_base.arch;
const bf16 = hw_base.bf16;
const fp8 = hw_base.fp8;
const vec256 = hw_base.vec256;
const warp = hw_base.warp;
const configurations = configs.norm.rms_norm;
const pair = hw_base.pair;

const Pair = pair.Pair;
const Chunk = bf16.Chunk;
const Options = configurations.Options;
const Size = configurations.Size;
const Element = configurations.Element;
const values_per_chunk = configurations.values_per_chunk;
const HalfChunk = @Vector(2, u32);

const Input = [*]addrspace(.global) const Chunk;
const Output = [*]addrspace(.global) Chunk;
const OptionalInput = [*]allowzero addrspace(.global) const Chunk;

fn bytesOf(comptime element: Element) u32 {
    return switch (element) {
        .bf16 => 2,
        .f32 => 4,
    };
}

pub fn RmsNorm(comptime options: Options, comptime size: Size) type {
    return Mapped(options, size, .broadcast);
}
pub fn Mapped(comptime options: Options, comptime size: Size, comptime row_map: enum { broadcast, varlen }) type {
    if (row_map == .varlen and options.residual != .none) @compileError("varlen has no residual");
    return struct {
        /// Each slot of a work item holds 16 bytes of `x`, so that the work items of a row load and
        /// store consecutive chunks of `x`.
        const values_per_slot = @sizeOf(Chunk) / bytesOf(options.x);
        const slots = size.chunks_per_thread * values_per_chunk / values_per_slot;
        const chunks_per_scale_group = configurations.scale_group / values_per_slot;
        const pairs_per_slot = values_per_slot / 2;
        /// The values of a slot as FP32 pairs.
        const SlotPairs = [pairs_per_slot]Pair;
        const quantized = configurations.isFp8(options.output);
        const scale_format: fp8.ScaleFormat =
            if (options.output == .fp8_blockwise_e8m0 or options.output == .fp8_rowwise_e8m0 or options.output == .mxfp8) .e8m0 else .f32;
        const ScalePtr = switch (options.output) {
            .bf16, .f32 => [*]allowzero addrspace(.global) u8,
            .fp8_tensorwise => [*]addrspace(.global) const f32,
            .fp8_rowwise, .fp8_blockwise => [*]addrspace(.global) f32,
            .fp8_rowwise_e8m0, .fp8_blockwise_e8m0, .mxfp8 => [*]addrspace(.global) u8,
        };
        const weight_element: Element = if (options.weight == .f32) .f32 else .bf16;
        const residual_element: Element = if (options.residual == .f32) .f32 else .bf16;
        /// A work item with at most two chunks loads its values of `w` and `r` together with its
        /// values of `x`, so that the loads overlap. With four or more chunks, FP8 outputs without
        /// a residual preload BF16 weights (overlapping `w` with `x`), while FP32 weights above 4
        /// chunks load from read-only cache after the reduction to prevent register spills.
        const preloaded = size.chunks_per_thread <= 2 or
            (quantized and options.residual == .none and (options.weight != .f32 or size.chunks_per_thread <= 4));
        /// A work item of four or more chunks spends enough instructions per row that removing the
        /// bounds checks of whole rows pays.
        const whole_path = size.chunks_per_thread >= 4;
        // Creating a cache policy per load avoids keeping a 64-bit policy handle
        // live across register-tight f32/residual normalization loops.
        const share_policy = false;

        fn Packed(comptime element: Element) type {
            return switch (values_per_slot * bytesOf(element)) {
                8 => HalfChunk,
                16 => Chunk,
                32 => [2]Chunk,
                else => unreachable,
            };
        }

        fn Row(comptime element: Element) type {
            return [slots]Packed(element);
        }

        comptime {
            if (quantized and options.x != .bf16) {
                @compileError("the FP8 outputs take a BF16 x");
            }
            if (!quantized and ((options.x == .bf16 and options.output != .bf16) or
                (options.x == .f32 and options.output != .f32)))
            {
                @compileError("non-quantized output matches x dtype");
            }
            if (options.x == .f32 and (options.weight == .bf16 or options.residual == .bf16)) {
                @compileError("f32 input takes only f32 or absent weight and residual");
            }
        }

        var partials: [configurations.max_threads / 32]f32 addrspace(.shared) = undefined;

        /// The optional weight and residual rows combined with `x` after its reduction.
        const Factors = struct {
            w: OptionalInput,
            r: OptionalInput,
            weights: Row(weight_element) = undefined,
            residuals: Row(residual_element) = undefined,

            inline fn preload(factors: *Factors, position: anytype) void {
                if (!preloaded) return;
                if (options.weight != .none) {
                    factors.weights = loadRow(weight_element, false, position, factors.w);
                }
                if (options.residual != .none) {
                    factors.residuals = loadRow(residual_element, true, position, factors.r);
                }
            }

            inline fn weightBits(
                factors: Factors,
                position: anytype,
                comptime slot: u32,
            ) Packed(weight_element) {
                if (options.weight == .none) return std.mem.zeroes(Packed(weight_element));
                return bitsOf(weight_element, false, factors.weights, factors.w, position, slot);
            }

            inline fn residualBits(
                factors: Factors,
                position: anytype,
                comptime slot: u32,
            ) Packed(residual_element) {
                if (options.residual == .none) return std.mem.zeroes(Packed(residual_element));
                return bitsOf(residual_element, true, factors.residuals, factors.r, position, slot);
            }

            inline fn bitsOf(
                comptime element: Element,
                comptime streaming: bool,
                row: Row(element),
                base: OptionalInput,
                position: anytype,
                comptime slot: u32,
            ) Packed(element) {
                if (preloaded) return row[slot];
                return load(element, streaming, base, position.chunk(slot), position.policy);
            }
        };

        /// The place of a work item in its row. In a whole position every slot of the work item
        /// holds a chunk of the row, so `holds` needs no comparison.
        fn PositionOf(comptime whole: bool) type {
            return struct {
                row: u32,
                lane: u32,
                policy: nvptx.cache.CachePolicy,
                threads_per_row: u32,
                /// The number of chunks of the row of `x`, or 0 past the last row.
                chunks: u32,

                /// Returns the index of the chunk of the row of `x` that `slot` holds.
                inline fn chunk(position: @This(), comptime slot: u32) u32 {
                    return position.lane + slot * position.threads_per_row;
                }

                inline fn holds(position: @This(), comptime slot: u32) bool {
                    return whole or position.chunk(slot) < position.chunks;
                }

                inline fn asWhole(position: @This()) PositionOf(true) {
                    return .{
                        .row = position.row,
                        .lane = position.lane,
                        .policy = position.policy,
                        .threads_per_row = position.threads_per_row,
                        .chunks = position.chunks,
                    };
                }
            };
        }

        const Position = PositionOf(false);

        /// The pointers and strides of the inputs that `processRow` loads.
        const Inputs = struct {
            x: Input,
            x_stride: u32,
            w: OptionalInput,
            w_stride: u32,
            cu_seqlens: [*]allowzero addrspace(.global) const u32 = @ptrFromInt(0),
            w_group_rows: u32,
            r: OptionalInput,
            r_stride: u32,
            r_group_rows: u32,
        };

        /// The output pointers, strides and scalars of a launch.
        const Operands = struct {
            y: Output,
            y_stride: u32,
            y_scales: ScalePtr,
            y_scale_stride: u32,
            rows: u32,
            width: u32,
            a: f32,
            epsilon: f32,
        };

        fn positionOf(row: u32, rows: u32, width: u32) Position {
            return .{
                .row = row,
                .lane = @workItemId(0),
                .policy = if (share_policy) nvptx.cache.createpolicy(.evict_first, null, 1.0) else undefined,
                .threads_per_row = @workGroupSize(0),
                .chunks = if (row < rows) width / values_per_slot else 0,
            };
        }

        /// Computes `y = rms_norm(x) * (a + w) [+ r]` per row.
        /// Assumes that `width` is a multiple of 8 and at most `size.maxWidth()`. Assumes that each
        /// row starts at a multiple of 16 bytes, or of 8 bytes for an FP8 `y` (PTX ISA 6.4.1).
        /// Assumes that `@workGroupSize(0)`, the number of work items of a row, is a power of two
        /// up to 32 or a multiple of 32. Assumes that `@workGroupSize(0)` is a multiple of 16 for a
        /// blockwise FP8 output. The strides count elements. A pointer that the options do not use
        /// may be 0.
        pub fn kernel(args_wire: anytype) void {
            const x = args_wire.x;
            const x_stride = args_wire.x_stride;
            const w = args_wire.w;
            const w_stride = args_wire.w_stride;
            const w_group_rows = args_wire.w_group_rows;
            const r = args_wire.r;
            const r_stride = args_wire.r_stride;
            const r_group_rows = args_wire.r_group_rows;
            const y = args_wire.y;
            const y_stride = args_wire.y_stride;
            const y_scales = args_wire.y_scales;
            const y_scale_stride = args_wire.y_scale_stride;
            const rows = args_wire.rows;
            const width = args_wire.width;
            const a = args_wire.a;
            const epsilon = args_wire.eps;

            execute(x, x_stride, w, w_stride, w_group_rows, r, r_stride, r_group_rows, y, y_stride, y_scales, y_scale_stride, rows, width, a, epsilon, @ptrFromInt(0));
        }
        pub fn varlenKernel(args_wire: anytype) void {
            const x = args_wire.x;
            const x_stride = args_wire.x_stride;
            const w = args_wire.w;
            const w_stride = args_wire.w_stride;
            const cu_seqlens = args_wire.cu_seqlens;
            const batch = args_wire.batch;
            const y = args_wire.y;
            const y_stride = args_wire.y_stride;
            const y_scales = args_wire.y_scales;
            const y_scale_stride = args_wire.y_scale_stride;
            const rows = args_wire.rows;
            const width = args_wire.width;
            const a = args_wire.a;
            const epsilon = args_wire.eps;

            execute(x, x_stride, w, w_stride, batch, @ptrFromInt(0), 0, 0, y, y_stride, y_scales, y_scale_stride, rows, width, a, epsilon, cu_seqlens);
        }
        inline fn execute(x: Input, x_stride: u32, w: OptionalInput, w_stride: u32, w_group_rows: u32, r: OptionalInput, r_stride: u32, r_group_rows: u32, y: Output, y_stride: u32, y_scales: ScalePtr, y_scale_stride: u32, rows: u32, width: u32, a: f32, epsilon: f32, cu_seqlens: [*]allowzero addrspace(.global) const u32) void {
            @setEvalBranchQuota(60_000);
            const row = @workGroupId(0) * @workGroupSize(1) + @workItemId(1);
            const position = positionOf(row, rows, width);
            const inputs: Inputs = .{
                .x = x,
                .x_stride = x_stride,
                .w = w,
                .w_stride = w_stride,
                .cu_seqlens = cu_seqlens,
                .w_group_rows = w_group_rows,
                .r = r,
                .r_stride = r_stride,
                .r_group_rows = r_group_rows,
            };
            const operands: Operands = .{
                .y = y,
                .y_stride = y_stride,
                .y_scales = y_scales,
                .y_scale_stride = y_scale_stride,
                .rows = rows,
                .width = width,
                .a = a,
                .epsilon = epsilon,
            };
            // Every work item of a work group takes the same branch, so that the barriers of the
            // row reduction stay aligned (PTX ISA 9.7.13.1).
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
            const whole_rows = (@workGroupId(0) + 1) * @workGroupSize(1) <= rows;
            if (whole_path and whole_rows and position.threads_per_row * slots * values_per_slot == width) {
                processRow(position.asWhole(), inputs, operands);
            } else {
                processRow(position, inputs, operands);
            }
        }

        inline fn processRow(position: anytype, inputs: Inputs, operands: Operands) void {
            const row = position.row;
            const loaded_x = loadRow(options.x, true, position, rowOf(options.x, inputs.x, row, inputs.x_stride));
            var seq: u32 = 0;
            if (comptime row_map == .varlen) {
                var end = inputs.w_group_rows;
                while (seq + 1 < end) {
                    const mid = seq + (end - seq) / 2;
                    const boundary = nvptx.cache.loadNonCoherent(.cache_all_levels, &inputs.cu_seqlens[mid]);
                    if (boundary <= row) seq = mid else end = mid;
                }
            }
            var factors: Factors = .{
                .w = if (comptime row_map == .varlen) rowOf(weight_element, inputs.w, seq, inputs.w_stride) else if (comptime options.weight != .none)
                    broadcastRow(weight_element, inputs.w, row, inputs.w_stride, inputs.w_group_rows)
                else
                    inputs.w,
                .r = if (options.residual != .none)
                    broadcastRow(residual_element, inputs.r, row, inputs.r_stride, inputs.r_group_rows)
                else
                    inputs.r,
            };
            factors.preload(position);
            finish(operands, position, factors, loaded_x);
        }

        /// Normalizes `x`, applies `(a + w)` and optional `+ r`, and stores the results of a row.
        inline fn finish(
            operands: Operands,
            position: anytype,
            factors: Factors,
            loaded_x: Row(options.x),
        ) void {
            const row = position.row;
            const rows = operands.rows;
            const width = operands.width;
            const a = operands.a;
            const epsilon = operands.epsilon;
            const y = operands.y;
            const y_stride = operands.y_stride;
            const y_scales = operands.y_scales;
            const y_scale_stride = operands.y_scale_stride;
            const need_post_barrier = comptime (options.output == .fp8_rowwise or options.output == .fp8_rowwise_e8m0);
            const inv_rms = reciprocalRoot(options.x, need_post_barrier, position, loaded_x, width, epsilon);
            if (comptime need_post_barrier) {
                const row_scale = y_scales + @as(u64, row) * y_scale_stride;
                const codes = fp8Row(y, row, y_stride);
                return quantizeRow(position, loaded_x, inv_rms, a, factors, codes, row_scale, row < rows);
            }
            const codes = fp8Row(y, row, y_stride);
            if (comptime options.output == .mxfp8) {
                const atoms = width / 128;
                var buffered: [slots]u8 = undefined;
                if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                inline for (loaded_x, 0..) |bits, slot| {
                    const live = position.holds(slot);
                    const values: Chunk = if (live) outputBf16(bits, inv_rms, a, factors, position, slot) else @splat(0);
                    const max = fp8.maxNanOverLanes(fp8.amaxOfBf16(values), 4);
                    const scaling: fp8.swizzled.Scaling(.e8m0) = .init(max);
                    buffered[slot] = scaling.scale;
                    if (live) nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[position.chunk(slot)], fp8.swizzled.quantizeBf16Chunk(.e8m0, values, scaling));
                }
                if (position.lane % 4 == 0) {
                    inline for (buffered, 0..) |byte, slot| {
                        if (position.holds(slot)) {
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &y_scales[fp8.swizzled.atomIndex(row, position.chunk(slot) / 4, atoms)],
                                byte,
                            );
                        }
                    }
                }
                const tail = (128 - rows % 128) % 128;
                var i = @as(u64, row) * position.threads_per_row + position.lane;
                const step = @as(u64, nvptx.nctaid(0)) * @workGroupSize(1) * position.threads_per_row;
                while (i < tail * atoms) : (i += step) {
                    const idx: u32 = @intCast(i);
                    fp8.swizzled.storeE8m0PadQuad(y_scales, rows + idx / atoms, idx % atoms, atoms);
                }
                return;
            }
            if ((options.output == .fp8_blockwise or options.output == .fp8_blockwise_e8m0) and slots >= 2) {
                return quantizeGroups(position, loaded_x, inv_rms, a, factors, codes, y_scales, y_scale_stride);
            }
            if (options.output == .fp8_tensorwise) {
                const scale = nvptx.cache.loadNonCoherent(.cache_all_levels, &y_scales[0]);
                return quantizeTensorwise(position, loaded_x, inv_rms, a, factors, codes, scale);
            }
            if (comptime (options.output == .bf16 or options.output == .f32)) {
                if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            }
            inline for (loaded_x, 0..) |x_bits, slot| {
                const chunk = position.chunk(slot);
                const holds = position.holds(slot);
                switch (options.output) {
                    .bf16 => if (holds) {
                        const y_row = rowOf(.bf16, y, row, y_stride);
                        store(.bf16, y_row, chunk, outputBf16(x_bits, inv_rms, a, factors, position, slot));
                    },
                    .f32 => if (holds) {
                        const y_row = rowOf(.f32, y, row, y_stride);
                        store(.f32, y_row, chunk, pack(.f32, outputF32(x_bits, inv_rms, a, factors, position, slot)));
                    },
                    .fp8_tensorwise, .fp8_rowwise, .fp8_rowwise_e8m0, .mxfp8 => unreachable,
                    .fp8_blockwise, .fp8_blockwise_e8m0 => {
                        comptime std.debug.assert(slots == 1);
                        var words: Packed(.bf16) = @splat(0);
                        if (holds) words = outputBf16(x_bits, inv_rms, a, factors, position, slot);
                        const amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(words), chunks_per_scale_group);
                        const group_scale = if (scale_format == .e8m0)
                            fp8.e8m0OfBf16Amax(amax)
                        else
                            fp8.scaleOf(scale_format, amax);
                        if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                        if (holds) {
                            const quantizer = fp8.Quantizer(scale_format).init(group_scale);
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[chunk], quantizer.codes(words));
                            if (chunk % chunks_per_scale_group == 0) {
                                const scale_group_index: u64 = chunk / chunks_per_scale_group;
                                nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &y_scales[scale_group_index * y_scale_stride + row],
                                    group_scale,
                                );
                            }
                        }
                    },
                }
            }
        }

        /// The slots of a work item lie in `slots` scale groups, each shared by the 16 work items
        /// `16 * k` to `16 * k + 15` of the row. The work items of a group form blocks of
        /// `scale_block` work items. Work item `j` of a block computes the scale of slot
        /// `j % slots`, every work item takes the scales from the first `slots` work items of its
        /// block, and work item `16 * k + s` stores the scale of slot `s`. The amaxes of two slots
        /// travel as the BF16 halves of one word, which hold them exactly because the values are
        /// BF16.
        inline fn quantizeGroups(
            position: anytype,
            loaded_x: Row(options.x),
            inv_rms: f32,
            a: f32,
            factors: Factors,
            codes: [*]addrspace(.global) fp8.Codes,
            y_scales: ScalePtr,
            y_scale_stride: u32,
        ) void {
            comptime std.debug.assert(slots % 2 == 0 and slots <= chunks_per_scale_group);
            const Quantizer = fp8.Quantizer(scale_format);
            var words: [slots]Packed(.bf16) = undefined;
            inline for (&words, loaded_x, 0..) |*word, x_bits, slot| {
                word.* = @splat(0);
                if (position.holds(slot)) word.* = outputBf16(x_bits, inv_rms, a, factors, position, slot);
            }
            var amaxes: [slots / 2]u32 = undefined;
            inline for (&amaxes, 0..) |*amax, index| {
                const low: u32 = @bitCast(fp8.amaxOfBf16(words[2 * index]));
                const high: u32 = @bitCast(fp8.amaxOfBf16(words[2 * index + 1]));
                const pair_amax = (low >> 16) | (high & 0xffff_0000);
                amax.* = fp8.maxMagnitudesOverLanes(pair_amax, chunks_per_scale_group);
            }
            const scale_block =
                if (chunks_per_scale_group % slots == 0) slots else chunks_per_scale_group;
            const own_slot = (position.lane % scale_block) % slots;
            var own_amax: u32 = 0;
            inline for (0..slots) |slot| {
                const word = amaxes[slot / 2];
                if (own_slot == slot) {
                    own_amax = if (slot % 2 == 0) word << 16 else word & 0xffff_0000;
                }
            }
            const own_amax_f32: f32 = @bitCast(own_amax & 0x7fff_ffff);
            const own_scale = if (scale_format == .e8m0)
                fp8.e8m0OfBf16Amax(own_amax_f32)
            else blk: {
                const q = own_amax_f32 * (1.0 / @as(f32, fp8.e4m3_max));
                break :blk if (q == 0) @as(f32, 1.0) else q;
            };
            const group_lane = position.lane % chunks_per_scale_group;
            const first_chunk = position.lane - group_lane + group_lane * position.threads_per_row;
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            if (group_lane < slots and first_chunk < position.chunks) {
                const scale_group_index: u64 = first_chunk / chunks_per_scale_group;
                nvptx.cache.store(
                    .{ .operator = .cache_streaming },
                    &y_scales[scale_group_index * y_scale_stride + position.row],
                    own_scale,
                );
            }
            const warp_lane = (@workItemId(1) * @workGroupSize(0) + @workItemId(0)) % 32;
            const group_first = warp_lane - warp_lane % scale_block;
            if (scale_format == .f32) {
                if (nvptx.voteSync(.all, !(own_scale < 0x1p-64), .all)) {
                    const own_inv = nvptx.math.rcpApproxF32(true, own_scale);
                    var inv_scales: [slots]f32 = undefined;
                    inline for (&inv_scales, 0..) |*inv, slot| {
                        inv.* = warp.shuffleIdx(own_inv, group_first + @as(u32, slot));
                    }
                    inline for (inv_scales, words, 0..) |inv, word, slot| {
                        if (position.holds(slot)) {
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[position.chunk(slot)], quantizeMulCodes(false, word, inv, 1.0));
                        }
                    }
                } else {
                    const prescale: f32 = if (own_scale < 0x1p-64) 0x1p100 else 1.0;
                    const own_inv = nvptx.math.rcpApproxF32(false, own_scale * prescale);
                    var inv_scales: [slots]f32 = undefined;
                    var prescales: [slots]f32 = undefined;
                    inline for (&inv_scales, &prescales, 0..) |*inv, *ps, slot| {
                        const source = group_first + @as(u32, slot);
                        inv.* = warp.shuffleIdx(own_inv, source);
                        ps.* = warp.shuffleIdx(prescale, source);
                    }
                    inline for (inv_scales, prescales, words, 0..) |inv, ps, word, slot| {
                        if (position.holds(slot)) {
                            nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[position.chunk(slot)], quantizeMulCodes(true, word, inv, ps));
                        }
                    }
                }
            } else {
                const own_shared = Quantizer.sharedPart(own_scale);
                var quantizers: [slots]Quantizer = undefined;
                inline for (&quantizers, 0..) |*quantizer, slot| {
                    const source = group_first + @as(u32, slot);
                    const shared = warp.shuffleIdx(own_shared, source);
                    quantizer.* = .fromShared(0, shared);
                }
                storeCodes(Quantizer, position, codes, quantizers, words);
            }
        }

        /// Every work item of a row needs the scale of the whole row. Each work item therefore
        /// keeps its results in registers until `overRow` returns the row maximum.
        inline fn quantizeRow(
            position: anytype,
            loaded_x: Row(options.x),
            inv_rms: f32,
            a: f32,
            factors: Factors,
            codes: [*]addrspace(.global) fp8.Codes,
            row_scale: ScalePtr,
            in_rows: bool,
        ) void {
            var results: [slots]Packed(.bf16) = undefined;
            var amax: f32 = 0;
            inline for (&results, loaded_x, 0..) |*result, x_bits, slot| {
                result.* = @splat(0);
                if (position.holds(slot)) result.* = outputBf16(x_bits, inv_rms, a, factors, position, slot);
                amax = fp8.maxNan(amax, fp8.amaxOfBf16(result.*));
            }
            const maximum = overRow(fp8.maxNan, false, position, amax);
            const scale = if (comptime scale_format == .e8m0) fp8.e8m0OfBf16Amax(maximum) else fp8.scaleOf(.f32, maximum);
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            if (in_rows and position.lane == 0) {
                nvptx.cache.store(.{ .operator = .cache_streaming }, &row_scale[0], scale);
            }
            const Quantizer = fp8.Quantizer(scale_format);
            storeCodes(Quantizer, position, codes, @splat(.init(scale)), results);
        }

        /// Quantizes the slots of a work item with the tensorwise `scale`, choosing the division
        /// method once from the largest magnitude of the BF16 results of the work item.
        inline fn quantizeTensorwise(
            position: anytype,
            loaded_x: Row(options.x),
            inv_rms: f32,
            a: f32,
            factors: Factors,
            codes: [*]addrspace(.global) fp8.Codes,
            scale: f32,
        ) void {
            var words: [slots]Packed(.bf16) = undefined;
            var all_words: @Vector(slots * pairs_per_slot, u32) = @splat(0);
            inline for (&words, loaded_x, 0..) |*word, x_bits, slot| {
                word.* = @splat(0);
                if (position.holds(slot)) word.* = outputBf16(x_bits, inv_rms, a, factors, position, slot);
                inline for (0..pairs_per_slot) |index| {
                    all_words[slot * pairs_per_slot + index] = word.*[index];
                }
            }
            const quantizer: fp8.TensorwiseQuantizer = .init(scale);
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            if (quantizer.isPlainUpTo(fp8.amaxOfBf16(all_words))) {
                inline for (words, 0..) |word, slot| {
                    if (position.holds(slot)) {
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[position.chunk(slot)], quantizer.plainCodes(word));
                    }
                }
            } else {
                inline for (words, 0..) |word, slot| {
                    if (position.holds(slot)) {
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[position.chunk(slot)], quantizer.codes(word));
                    }
                }
            }
        }

        /// Stores the codes of the slots that the work item holds, choosing the division method
        /// once for all of them.
        inline fn storeCodes(
            comptime Quantizer: type,
            position: anytype,
            codes: [*]addrspace(.global) fp8.Codes,
            quantizers: [slots]Quantizer,
            words: [slots]Packed(.bf16),
        ) void {
            var plain = true;
            inline for (quantizers, 0..) |quantizer, slot| {
                if (position.holds(slot)) plain = plain and quantizer.isPlain();
            }
            if (plain) {
                inline for (quantizers, words, 0..) |quantizer, word, slot| {
                    if (position.holds(slot)) {
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[position.chunk(slot)], quantizer.plainCodes(word));
                    }
                }
            } else {
                inline for (quantizers, words, 0..) |quantizer, word, slot| {
                    if (position.holds(slot)) {
                        nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[position.chunk(slot)], quantizer.codes(word));
                    }
                }
            }
        }

        inline fn quantizeMulCodes(
            comptime with_prescale: bool,
            words: bf16.Chunk,
            inv_scale: f32,
            prescale: f32,
        ) fp8.Codes {
            const inv_pair: Pair = @splat(inv_scale);
            const ps_pair: Pair = @splat(prescale);
            var quotients: [4]Pair = undefined;
            inline for (&quotients, 0..) |*q, word| {
                const vals = bf16.unpack(words[word]);
                q.* = pair.mul(if (with_prescale) pair.mul(vals, ps_pair) else vals, inv_pair);
            }
            return fp8.packCodes(quotients);
        }

        inline fn loadRow(
            comptime element: Element,
            comptime streaming: bool,
            position: anytype,
            start: anytype,
        ) Row(element) {
            var row: Row(element) = undefined;
            inline for (&row, 0..) |*bits, slot| {
                if (position.holds(slot)) bits.* = load(element, streaming, start, position.chunk(slot), position.policy);
            }
            return row;
        }

        /// Returns `rsqrt(mean(v * v) + epsilon)` over the values `v` of the row.
        inline fn reciprocalRoot(
            comptime element: Element,
            comptime need_post_barrier: bool,
            position: anytype,
            row: Row(element),
            width: u32,
            epsilon: f32,
        ) f32 {
            var squares: Pair = @splat(0);
            inline for (row, 0..) |bits, slot| {
                if (position.holds(slot)) {
                    if (element == .bf16 and bf16.mixed_fma) {
                        inline for (0..pairs_per_slot) |word| {
                            squares[0] = bf16.fmaHalves(0, bits[word], bits[word], squares[0]);
                            squares[1] = bf16.fmaHalves(1, bits[word], bits[word], squares[1]);
                        }
                    } else {
                        for (unpack(element, bits)) |values| squares = pair.fma(.nearest_even, values, values, squares);
                    }
                }
            }
            const sum = overRow(add, need_post_barrier, position, squares[0] + squares[1]);
            const inv_width = nvptx.math.rcpApproxF32(true, @as(f32, @floatFromInt(width)));
            return nvptx.math.rsqrtApproxF32(false, sum * inv_width + epsilon);
        }

        /// Combines the values of the work items of a row with `combine`. Rows of whole warps
        /// exchange the warp results through `partials`. The barrier after reading `partials`
        /// keeps every warp from overwriting it on a subsequent `overRow` call before slower warps
        /// finish reading (PTX ISA 9.7.15.1).
        inline fn overRow(
            comptime combine: fn (f32, f32) callconv(.@"inline") f32,
            comptime need_post_barrier: bool,
            position: anytype,
            value: f32,
        ) f32 {
            var result = value;
            if (position.threads_per_row <= 32) {
                var mask = position.threads_per_row / 2;
                while (mask > 0) : (mask /= 2) result = combine(result, warp.shuffleXor(result, mask));
                return result;
            }
            const warps_per_row = position.threads_per_row / 32;
            const first_warp = @workItemId(1) * warps_per_row;
            result = overWarp(combine, result);
            if (position.lane % 32 == 0) partials[first_warp + position.lane / 32] = result;
            nvptx.barrierSyncAligned(.work_group, null);
            const lane = position.lane % 32;
            const partial = if (lane < warps_per_row) partials[first_warp + lane] else 0;
            if (need_post_barrier) nvptx.barrierSyncAligned(.work_group, null);
            return overWarp(combine, partial);
        }

        /// Returns the BF16 output of a slot of `x`.
        inline fn outputBf16(
            x_bits: Packed(options.x),
            inv_rms: f32,
            a: f32,
            factors: Factors,
            position: anytype,
            comptime slot: u32,
        ) Packed(.bf16) {
            const results = outputF32(x_bits, inv_rms, a, factors, position, slot);
            var bits: Packed(.bf16) = undefined;
            inline for (results, 0..) |result, word| bits[word] = bf16.pack(result[0], result[1]);
            return bits;
        }

        /// Computes `rms_norm(x) * (a + w) [+ r]` in FP32 pairs for one slot.
        inline fn outputF32(
            x_bits: Packed(options.x),
            inv_rms: f32,
            a: f32,
            factors: Factors,
            position: anytype,
            comptime slot: u32,
        ) SlotPairs {
            const x_values = unpack(options.x, x_bits);
            const inv_rms_pair: Pair = @splat(inv_rms);
            const a_inv_rms_pair: Pair = @splat(a * inv_rms);
            const w_values: SlotPairs = if (options.weight == .none)
                undefined
            else
                unpack(weight_element, factors.weightBits(position, slot));
            const r_values: SlotPairs = if (options.residual == .none)
                undefined
            else
                unpack(residual_element, factors.residualBits(position, slot));
            var results: SlotPairs = undefined;
            inline for (&results, x_values, 0..) |*result, x_pair, index| {
                const scale = if (options.weight == .none)
                    a_inv_rms_pair
                else
                    pair.fma(.nearest_even, w_values[index], inv_rms_pair, a_inv_rms_pair);
                result.* = if (options.residual == .none)
                    pair.mul(x_pair, scale)
                else
                    pair.fma(.nearest_even, x_pair, scale, r_values[index]);
            }
            return results;
        }

        /// Read-once inputs bypass L1 and use L2 evict-first; broadcast weights use read-only cache.
        inline fn loadPart(comptime streaming: bool, start: anytype, i: u32, policy: nvptx.cache.CachePolicy) std.meta.Elem(@TypeOf(start)) {
            return if (streaming)
                nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &start[i], policy)
            else
                nvptx.cache.loadNonCoherent(.cache_all_levels, &start[i]);
        }

        inline fn load(comptime element: Element, comptime streaming: bool, start: anytype, chunk: u32, shared: nvptx.cache.CachePolicy) Packed(element) {
            const policy = if (streaming and !share_policy) nvptx.cache.createpolicy(.evict_first, null, 1.0) else shared;
            switch (Packed(element)) {
                HalfChunk => {
                    const halves: [*]allowzero addrspace(.global) const HalfChunk = @ptrCast(start);
                    return loadPart(streaming, halves, chunk, policy);
                },
                Chunk => return loadPart(streaming, start, chunk, policy),
                else => {
                    const base: [*]addrspace(.global) const Chunk = @ptrCast(start);
                    const aligned32 = (@intFromPtr(base) & 31) == 0;
                    return if (streaming)
                        vec256.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, base + 2 * chunk, policy, aligned32)
                    else
                        vec256.load(.{ .operator = .cache_all_levels }, base + 2 * chunk, aligned32);
                },
            }
        }

        inline fn store(
            comptime element: Element,
            start: anytype,
            chunk: u32,
            bits: Packed(element),
        ) void {
            switch (Packed(element)) {
                HalfChunk => {
                    const halves: [*]allowzero addrspace(.global) HalfChunk = @ptrCast(start);
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &halves[chunk], bits);
                },
                Chunk => nvptx.cache.store(.{ .operator = .cache_streaming }, &start[chunk], bits),
                else => {
                    const base: [*]addrspace(.global) Chunk = @ptrCast(start);
                    vec256.store(.{ .operator = .cache_streaming }, base + 2 * chunk, bits, (@intFromPtr(base) & 31) == 0);
                },
            }
        }

        inline fn unpack(comptime element: Element, bits: Packed(element)) SlotPairs {
            var values: SlotPairs = undefined;
            switch (element) {
                .bf16 => inline for (&values, 0..) |*value, word| {
                    value.* = bf16.unpack(bits[word]);
                },
                .f32 => {
                    var floats: [values_per_slot]f32 = undefined;
                    inline for (0..values_per_slot / 4) |part| {
                        const words = if (Packed(element) == Chunk) bits else bits[part];
                        floats[4 * part ..][0..4].* = @bitCast(words);
                    }
                    inline for (&values, 0..) |*value, index| {
                        value.* = .{ floats[2 * index], floats[2 * index + 1] };
                    }
                },
            }
            return values;
        }

        inline fn pack(comptime element: Element, values: SlotPairs) Packed(element) {
            var bits: Packed(element) = undefined;
            switch (element) {
                .bf16 => inline for (values, 0..) |value, word| {
                    bits[word] = bf16.pack(value[0], value[1]);
                },
                .f32 => {
                    var floats: [values_per_slot]f32 = undefined;
                    inline for (values, 0..) |value, index| {
                        floats[2 * index] = value[0];
                        floats[2 * index + 1] = value[1];
                    }
                    inline for (0..values_per_slot / 4) |part| {
                        const words: Chunk = @bitCast(floats[4 * part ..][0..4].*);
                        if (Packed(element) == Chunk) bits = words else bits[part] = words;
                    }
                },
            }
            return bits;
        }
    };
}

inline fn overWarp(comptime combine: fn (f32, f32) callconv(.@"inline") f32, x: f32) f32 {
    var result = x;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| result = combine(result, warp.shuffleXor(result, mask));
    return result;
}

inline fn add(a: f32, b: f32) f32 {
    return a + b;
}

inline fn broadcastRow(
    comptime element: Element,
    base: OptionalInput,
    row: u32,
    stride: u32,
    group_rows: u32,
) OptionalInput {
    if (stride == 0) return base;
    const idx = if (group_rows <= 1) row else row / group_rows;
    return rowOf(element, base, idx, stride);
}

inline fn rowOf(comptime element: Element, base: anytype, row: u32, stride: u32) @TypeOf(base) {
    const elements_per_chunk = @sizeOf(Chunk) / @as(u32, if (element == .bf16) 2 else 4);
    return base + @as(u64, row) * (stride / elements_per_chunk);
}

inline fn fp8Row(base: Output, row: u32, stride: u32) [*]addrspace(.global) fp8.Codes {
    const codes: [*]addrspace(.global) fp8.Codes = @ptrCast(base);
    return codes + @as(u64, row) * (stride / @sizeOf(fp8.Codes));
}
