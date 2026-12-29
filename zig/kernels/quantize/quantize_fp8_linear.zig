//! The kernels quantize BF16 or FP32 values to E4M3 with the scales of `fp8.zig`. Input row `r`
//! starts at element `r * input_stride`, a multiple of 16 bytes. The codes form a dense matrix.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const arch = hw_base.arch;
const bf16 = hw_base.bf16;
const fp8 = hw_base.fp8;
const pair = hw_base.pair;
const vec256 = hw_base.vec256;
const warp = hw_base.warp;
const configurations = configs.quantize.quantize_fp8_linear;

const Chunk = bf16.Chunk;
const Codes = fp8.Codes;
const ScaleFormat = fp8.ScaleFormat;
const Element = configurations.Element;
const scale_group = configurations.scale_group;
const threads = configurations.threads;
const warps = threads / 32;
const scale_group_chunks = scale_group / 8;

inline fn loadStreaming128(ptr: *addrspace(.global) const Chunk) Chunk {
    if (comptime arch.prefer_l2_evict_first) {
        const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);
        return nvptx.cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, ptr, evict_first);
    }
    return nvptx.cache.load(.{ .l1_eviction_priority = .no_allocate }, ptr);
}

inline fn loadF32(
    input: [*]addrspace(.global) const Chunk,
    first: u64,
    aligned32: bool,
) [8]f32 {
    const raw = if (comptime arch.prefer_l2_evict_first) blk: {
        const evict_first = nvptx.cache.createpolicy(.evict_first, null, 1.0);
        break :blk vec256.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, input + first / 4, evict_first, aligned32);
    } else vec256.load(.{ .l1_eviction_priority = .no_allocate }, input + first / 4, aligned32);
    var values: [8]f32 = undefined;
    inline for (0..4) |i| {
        values[i] = @bitCast(raw[0][i]);
        values[4 + i] = @bitCast(raw[1][i]);
    }
    return values;
}

inline fn pairsOf(values: [8]f32) [4]pair.Pair {
    var pairs: [4]pair.Pair = undefined;
    inline for (&pairs, 0..) |*p, k| p.* = .{ values[2 * k], values[2 * k + 1] };
    return pairs;
}

/// Scale group `g` of row `r` gets the scale `scales[g * scale_stride + r]`.
pub fn QuantizeRows(comptime element: Element, comptime format: ScaleFormat) type {
    return struct {
        pub fn kernel(args_wire: anytype) void {
            const input = args_wire.input;
            const input_stride = args_wire.input_stride;
            const codes = args_wire.codes;
            const scales = args_wire.scales;
            const scale_stride = args_wire.scale_stride;
            const rows = args_wire.rows;
            const width = args_wire.width;

            if (rows == 0) return;
            const chunks = width / 8;
            const i = @workGroupId(0) * threads + @workItemId(0);
            const valid = i < rows * chunks;
            const row = @min(i / chunks, rows - 1);
            const chunk = i % chunks;
            const first = @as(u64, row) * input_stride + chunk * 8;
            const leader_lane = (@workItemId(0) % 32) & ~@as(u32, scale_group_chunks - 1);
            const is_leader = (@workItemId(0) % scale_group_chunks) == 0;
            const aligned32 = if (comptime element == .f32)
                ((@intFromPtr(input) & 31) == 0) and ((input_stride & 7) == 0)
            else
                false;
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
            switch (element) {
                .bf16 => {
                    const words = loadStreaming128(&input[first / 8]);
                    const amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(words), scale_group_chunks);
                    if (format == .e8m0) {
                        const scale = fp8.e8m0OfBf16Amax(amax);
                        if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                        if (!valid) return;
                        nvptx.cache.store(
                            .{ .operator = .cache_streaming },
                            &codes[@as(u64, row) * chunks + chunk],
                            fp8.Quantizer(.e8m0).init(scale).codes(words),
                        );
                        if (is_leader) {
                            scales[@as(u64, chunk / scale_group_chunks) * scale_stride + row] = scale;
                        }
                    } else {
                        var scale: f32 = 0;
                        var shared: u32 = 0;
                        if (is_leader) {
                            scale = fp8.scaleOf(.f32, amax);
                            shared = fp8.Quantizer(.f32).sharedPart(scale);
                        }
                        scale = warp.shuffleIdx(scale, leader_lane);
                        shared = warp.shuffleIdx(shared, leader_lane);
                        if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                        if (!valid) return;
                        nvptx.cache.store(
                            .{ .operator = .cache_streaming },
                            &codes[@as(u64, row) * chunks + chunk],
                            fp8.Quantizer(.f32).fromShared(scale, shared).codes(words),
                        );
                        if (is_leader) {
                            scales[@as(u64, chunk / scale_group_chunks) * scale_stride + row] = scale;
                        }
                    }
                },
                .f32 => {
                    const values = loadF32(input, first, aligned32);
                    const amax = fp8.maxNanOverLanes(fp8.amaxOf(values), scale_group_chunks);
                    var scale_bits: u32 = 0;
                    var shared: u32 = 0;
                    if (is_leader) {
                        const s = fp8.scaleOf(format, amax);
                        scale_bits = if (format == .f32) @bitCast(s) else s;
                        if (format == .f32) shared = fp8.Quantizer(.f32).sharedPart(s);
                    }
                    scale_bits = warp.shuffleIdx(scale_bits, leader_lane);
                    if (format == .f32) shared = warp.shuffleIdx(shared, leader_lane);
                    const scale: fp8.Scale(format) = if (format == .f32) @bitCast(scale_bits) else @truncate(scale_bits);
                    if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                    if (!valid) return;
                    const out_codes: Codes = switch (format) {
                        .f32 => fp8.packCodes(fp8.Divisor.withReciprocal(scale, @bitCast(shared)).divideAll(4, pairsOf(values))),
                        .e8m0 => fp8.quantize(.e8m0, values, scale),
                    };
                    nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[@as(u64, row) * chunks + chunk], out_codes);
                    if (is_leader) {
                        scales[@as(u64, chunk / scale_group_chunks) * scale_stride + row] = scale;
                    }
                },
            }
        }
    };
}

/// Work group `i * width / scale_group + j` quantizes the rows below `rows` of the `scale_group` by
/// `scale_group` tile `(i, j)` and writes the scale of the tile to `scales[i * scale_stride + j]`.
pub fn QuantizeTiles(comptime element: Element, comptime format: ScaleFormat) type {
    return struct {
        const passes = scale_group * scale_group / 8 / threads;
        const rows_per_pass = threads / scale_group_chunks;
        var partials: [warps]f32 addrspace(.shared) = undefined;

        pub fn kernel(args_wire: anytype) void {
            const input = args_wire.input;
            const input_stride = args_wire.input_stride;
            const codes = args_wire.codes;
            const scales = args_wire.scales;
            const scale_stride = args_wire.scale_stride;
            const rows = args_wire.rows;
            const width = args_wire.width;

            @setEvalBranchQuota(10_000);
            const tid = @workItemId(0);
            const tiles_k = width / scale_group;
            const tile_row = @workGroupId(0) / tiles_k;
            const tile_column = @workGroupId(0) % tiles_k;
            const first_row = tile_row * scale_group + tid / scale_group_chunks;
            const chunk = tile_column * scale_group_chunks + tid % scale_group_chunks;
            const aligned32 = if (comptime element == .f32)
                ((@intFromPtr(input) & 31) == 0) and ((input_stride & 7) == 0)
            else
                false;
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
            switch (element) {
                .bf16 => {
                    var words: [passes]Chunk = undefined;
                    var max_words: Chunk = @splat(0);
                    inline for (&words, 0..) |*pass_words, pass| {
                        const row = first_row + pass * rows_per_pass;
                        if (row < rows) {
                            const w = loadStreaming128(&input[(@as(u64, row) * input_stride + chunk * 8) / 8]);
                            pass_words.* = w;
                            inline for (0..4) |k| max_words[k] = fp8.maxMagnitudes(max_words[k], w[k]);
                        }
                    }
                    var amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(max_words), 32);
                    if (tid % 32 == 0) partials[tid / 32] = amax;
                    nvptx.barrierSyncAligned(.work_group, null);
                    if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                    inline for (0..warps) |w| amax = fp8.maxNan(amax, partials[w]);
                    const scale = if (format == .e8m0)
                        fp8.e8m0OfBf16Amax(amax)
                    else
                        fp8.scaleOf(format, amax);
                    const quantizer = fp8.Quantizer(format).init(scale);
                    if (quantizer.isPlain()) {
                        inline for (words, 0..) |pass_words, pass| {
                            const row = first_row + pass * rows_per_pass;
                            if (row < rows) {
                                nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &codes[@as(u64, row) * (width / 8) + chunk],
                                    quantizer.plainCodes(pass_words),
                                );
                            }
                        }
                    } else {
                        inline for (words, 0..) |pass_words, pass| {
                            const row = first_row + pass * rows_per_pass;
                            if (row < rows) {
                                nvptx.cache.store(
                                    .{ .operator = .cache_streaming },
                                    &codes[@as(u64, row) * (width / 8) + chunk],
                                    quantizer.codes(pass_words),
                                );
                            }
                        }
                    }
                    if (tid == 0) scales[@as(u64, tile_row) * scale_stride + tile_column] = scale;
                },
                .f32 => {
                    var values: [passes][8]f32 = undefined;
                    var amax: f32 = 0;
                    inline for (&values, 0..) |*pass_values, pass| {
                        const row = first_row + pass * rows_per_pass;
                        if (row < rows) {
                            pass_values.* = loadF32(input, @as(u64, row) * input_stride + chunk * 8, aligned32);
                            amax = fp8.maxNan(amax, fp8.amaxOf(pass_values.*));
                        }
                    }
                    amax = fp8.maxNanOverLanes(amax, 32);
                    if (tid % 32 == 0) partials[tid / 32] = amax;
                    nvptx.barrierSyncAligned(.work_group, null);
                    if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
                    inline for (0..warps) |w| amax = fp8.maxNan(amax, partials[w]);
                    const scale = fp8.scaleOf(format, amax);
                    const divisor: if (format == .f32) fp8.Divisor else void =
                        if (format == .f32) .init(scale) else {};
                    inline for (values, 0..) |pass_values, pass| {
                        const row = first_row + pass * rows_per_pass;
                        if (row < rows) {
                            nvptx.cache.store(
                                .{ .operator = .cache_streaming },
                                &codes[@as(u64, row) * (width / 8) + chunk],
                                switch (format) {
                                    .f32 => fp8.packCodes(divisor.divideAll(4, pairsOf(pass_values))),
                                    .e8m0 => fp8.quantize(.e8m0, pass_values, scale),
                                },
                            );
                        }
                    }
                    if (tid == 0) scales[@as(u64, tile_row) * scale_stride + tile_column] = scale;
                },
            }
        }
    };
}

/// With a zero `amax` address, the kernel reads the scale from `scale`. Otherwise the kernel
/// computes the scale from the largest magnitude that `Amax` wrote to `amax` and writes the scale
/// to `scale`. In that case the work groups take the input in reverse order, because `Amax` reads
/// the end of the input last and the L2 cache may still hold that end.
pub fn QuantizeTensorwise(comptime element: Element) type {
    return struct {
        pub fn kernel(args_wire: anytype) void {
            const input = args_wire.input;
            const input_stride = args_wire.input_stride;
            const codes = args_wire.codes;
            const rows = args_wire.rows;
            const width = args_wire.width;
            const scale = args_wire.scale;
            const amax = args_wire.amax;

            const chunks = width / 8;
            const block = if (amax == 0) @workGroupId(0) else nvptx.nctaid(0) - 1 - @workGroupId(0);
            const i = block * threads + @workItemId(0);
            if (i >= rows * chunks) return;
            const row = i / chunks;
            const chunk = i % chunks;
            const first = @as(u64, row) * input_stride + chunk * 8;
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
            const value_scale = if (amax == 0)
                nvptx.cache.loadNonCoherent(.cache_all_levels, &scale[0])
            else dynamic: {
                const bits: *addrspace(.global) const u32 = @ptrFromInt(amax);
                const computed = fp8.scaleOf(.f32, @bitCast(bits.*));
                if (i == 0) scale[0] = computed;
                break :dynamic computed;
            };
            const out_codes: Codes = switch (element) {
                .bf16 => blk: {
                    const words = loadStreaming128(&input[first / 8]);
                    const quantizer: fp8.TensorwiseQuantizer = .init(value_scale);
                    break :blk if (quantizer.isPlainUpTo(fp8.amaxOfBf16(words)))
                        quantizer.plainCodes(words)
                    else
                        quantizer.codes(words);
                },
                .f32 => blk: {
                    const aligned32 = ((@intFromPtr(input) & 31) == 0) and ((input_stride & 7) == 0);
                    break :blk fp8.packCodes(fp8.Divisor.init(value_scale).divideAllUnbounded(4, pairsOf(loadF32(input, first, aligned32))));
                },
            };
            if (comptime arch.has_pdl) nvptx.griddepcontrol(.launch_dependents);
            nvptx.cache.store(.{ .operator = .cache_streaming }, &codes[i], out_codes);
        }
    };
}

/// Raises the word at `amax` to the bits of the largest magnitude, compared as unsigned integers.
pub fn Amax(comptime element: Element) type {
    return struct {
        var partials: [warps]f32 addrspace(.shared) = undefined;

        pub fn kernel(args_wire: anytype) void {
            const input = args_wire.input;
            const input_stride = args_wire.input_stride;
            const rows = args_wire.rows;
            const width = args_wire.width;
            const amax: *addrspace(.global) u32 = @ptrCast(args_wire.amax);

            const chunks = width / 8;
            const tid = @workItemId(0);
            const step = @as(u64, nvptx.nctaid(0)) * threads;
            var i = @as(u64, @workGroupId(0)) * threads + tid;
            const aligned32 = if (comptime element == .f32)
                ((@intFromPtr(input) & 31) == 0) and ((input_stride & 7) == 0)
            else
                false;
            if (comptime arch.has_pdl) {
                nvptx.griddepcontrol(.wait);
                nvptx.griddepcontrol(.launch_dependents);
            }
            var result: f32 = 0;
            switch (element) {
                .bf16 => {
                    var max_words: Chunk = @splat(0);
                    while (i < @as(u64, rows) * chunks) : (i += step) {
                        const index: u32 = @intCast(i);
                        const first = @as(u64, index / chunks) * input_stride + (index % chunks) * 8;
                        const w = loadStreaming128(&input[first / 8]);
                        inline for (0..4) |k| max_words[k] = fp8.maxMagnitudes(max_words[k], w[k]);
                    }
                    result = fp8.amaxOfBf16(max_words);
                },
                .f32 => {
                    while (i < @as(u64, rows) * chunks) : (i += step) {
                        const index: u32 = @intCast(i);
                        const first = @as(u64, index / chunks) * input_stride + (index % chunks) * 8;
                        result = fp8.maxNan(result, fp8.amaxOf(loadF32(input, first, aligned32)));
                    }
                },
            }
            result = fp8.maxNanOverLanes(result, 32);
            if (tid % 32 == 0) partials[tid / 32] = result;
            nvptx.barrierSyncAligned(.work_group, null);
            if (tid == 0) {
                inline for (0..warps) |w| result = fp8.maxNan(result, partials[w]);
                nvptx.red(.gpu, .monotonic, .max, amax, @as(u32, @bitCast(result)));
            }
        }
    };
}
