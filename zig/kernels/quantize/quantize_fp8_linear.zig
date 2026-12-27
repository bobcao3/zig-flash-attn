//! The kernels quantize BF16 or FP32 values to E4M3 with the scales of `fp8.zig`. Input row `r`
//! starts at element `r * input_stride`, a multiple of 16 bytes. The codes form a dense matrix.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const cache = hw_base.cache;
const fp8 = hw_base.fp8;
const pair = hw_base.pair;
const configurations = configs.ops.quantize_fp8_linear;

const Chunk = bf16.Chunk;
const Codes = fp8.Codes;
const ScaleFormat = fp8.ScaleFormat;
const Element = configurations.Element;
const scale_group = configurations.scale_group;
const threads = configurations.threads;
const warps = threads / 32;
const scale_group_chunks = scale_group / 8;
const kernel_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = threads },
} };

inline fn loadF32(
    input: [*]addrspace(.global) const Chunk,
    first: u64,
) [8]f32 {
    const low = cache.loadWordsCs(input, first / 4);
    const high = cache.loadWordsCs(input, first / 4 + 1);
    var values: [8]f32 = undefined;
    inline for (0..4) |i| {
        values[i] = @bitCast(low[i]);
        values[4 + i] = @bitCast(high[i]);
    }
    return values;
}

inline fn pairsOf(values: [8]f32) [4]pair.Pair {
    var pairs: [4]pair.Pair = undefined;
    inline for (&pairs, 0..) |*p, k| p.* = .{ values[2 * k], values[2 * k + 1] };
    return pairs;
}

inline fn quantizeF32Bounded(
    comptime format: ScaleFormat,
    values: [8]f32,
    scale: fp8.Scale(format),
) Codes {
    return switch (format) {
        .f32 => fp8.packCodes(fp8.Divisor.init(scale).divideAll(4, pairsOf(values))),
        .e8m0 => fp8.quantize(.e8m0, values, scale),
    };
}

/// Scale group `g` of row `r` gets the scale `scales[g * scale_stride + r]`.
pub fn QuantizeRows(comptime element: Element, comptime format: ScaleFormat) type {
    return struct {
        pub fn kernel(
            input: [*]addrspace(.global) const Chunk,
            input_stride: u32,
            codes: [*]addrspace(.global) Codes,
            scales: [*]addrspace(.global) fp8.Scale(format),
            scale_stride: u32,
            rows: u32,
            width: u32,
        ) callconv(kernel_convention) void {
            const chunks = width / 8;
            const i = @workGroupId(0) * threads + @workItemId(0);
            const valid = i < rows * chunks;
            const row = @min(i / chunks, rows - 1);
            const chunk = i % chunks;
            const first = @as(u64, row) * input_stride + chunk * 8;
            switch (element) {
                .bf16 => {
                    const words = cache.loadWordsCs(input, first / 8);
                    const amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(words), scale_group_chunks);
                    const scale = if (format == .e8m0)
                        fp8.e8m0OfBf16Amax(amax)
                    else
                        fp8.scaleOf(format, amax);
                    if (!valid) return;
                    cache.storeCodesCs(codes, @as(u64, row) * chunks + chunk, fp8.Quantizer(format).init(scale).codes(words));
                    if (chunk % scale_group_chunks == 0) {
                        scales[@as(u64, chunk / scale_group_chunks) * scale_stride + row] = scale;
                    }
                },
                .f32 => {
                    const values = loadF32(input, first);
                    const amax = fp8.maxNanOverLanes(fp8.amaxOf(values), scale_group_chunks);
                    const scale = fp8.scaleOf(format, amax);
                    if (!valid) return;
                    cache.storeCodesCs(codes, @as(u64, row) * chunks + chunk, quantizeF32Bounded(format, values, scale));
                    if (chunk % scale_group_chunks == 0) {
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

        pub fn kernel(
            input: [*]addrspace(.global) const Chunk,
            input_stride: u32,
            codes: [*]addrspace(.global) Codes,
            scales: [*]addrspace(.global) fp8.Scale(format),
            scale_stride: u32,
            rows: u32,
            width: u32,
        ) callconv(kernel_convention) void {
            @setEvalBranchQuota(10_000);
            const tid = @workItemId(0);
            const tiles_k = width / scale_group;
            const tile_row = @workGroupId(0) / tiles_k;
            const tile_column = @workGroupId(0) % tiles_k;
            const first_row = tile_row * scale_group + tid / scale_group_chunks;
            const chunk = tile_column * scale_group_chunks + tid % scale_group_chunks;
            switch (element) {
                .bf16 => {
                    var words: [passes]Chunk = undefined;
                    var max_words: Chunk = @splat(0);
                    inline for (&words, 0..) |*pass_words, pass| {
                        const row = first_row + pass * rows_per_pass;
                        if (row < rows) {
                            const w = input[(@as(u64, row) * input_stride + chunk * 8) / 8];
                            pass_words.* = w;
                            inline for (0..4) |k| max_words[k] = fp8.maxMagnitudes(max_words[k], w[k]);
                        }
                    }
                    var amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(max_words), 32);
                    if (tid % 32 == 0) partials[tid / 32] = amax;
                    nvptx.barrierSyncAligned(.work_group, null);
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
                                codes[@as(u64, row) * (width / 8) + chunk] = quantizer.plainCodes(pass_words);
                            }
                        }
                    } else {
                        inline for (words, 0..) |pass_words, pass| {
                            const row = first_row + pass * rows_per_pass;
                            if (row < rows) {
                                codes[@as(u64, row) * (width / 8) + chunk] = quantizer.codes(pass_words);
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
                            pass_values.* = loadF32(input, @as(u64, row) * input_stride + chunk * 8);
                            amax = fp8.maxNan(amax, fp8.amaxOf(pass_values.*));
                        }
                    }
                    amax = fp8.maxNanOverLanes(amax, 32);
                    if (tid % 32 == 0) partials[tid / 32] = amax;
                    nvptx.barrierSyncAligned(.work_group, null);
                    inline for (0..warps) |w| amax = fp8.maxNan(amax, partials[w]);
                    const scale = fp8.scaleOf(format, amax);
                    const divisor: if (format == .f32) fp8.Divisor else void =
                        if (format == .f32) .init(scale) else {};
                    inline for (values, 0..) |pass_values, pass| {
                        const row = first_row + pass * rows_per_pass;
                        if (row < rows) {
                            codes[@as(u64, row) * (width / 8) + chunk] = switch (format) {
                                .f32 => fp8.packCodes(divisor.divideAll(4, pairsOf(pass_values))),
                                .e8m0 => fp8.quantize(.e8m0, pass_values, scale),
                            };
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
        pub fn kernel(
            input: [*]addrspace(.global) const Chunk,
            input_stride: u32,
            codes: [*]addrspace(.global) Codes,
            rows: u32,
            width: u32,
            scale: [*]addrspace(.global) f32,
            amax: u64,
        ) callconv(kernel_convention) void {
            const chunks = width / 8;
            if (amax != 0) {
                if (comptime nvptx.gpu.sm >= 90) nvptx.griddepcontrol(.wait);
            }
            const block = if (amax == 0) @workGroupId(0) else nvptx.nctaid(0) - 1 - @workGroupId(0);
            const i = block * threads + @workItemId(0);
            const value_scale = if (amax == 0) scale[0] else dynamic: {
                const bits: *addrspace(.global) const u32 = @ptrFromInt(amax);
                const computed = fp8.scaleOf(.f32, @bitCast(bits.*));
                if (i == 0) scale[0] = computed;
                break :dynamic computed;
            };
            if (i >= rows * chunks) return;
            const row = i / chunks;
            const chunk = i % chunks;
            const first = @as(u64, row) * input_stride + chunk * 8;
            const out_codes: Codes = switch (element) {
                .bf16 => blk: {
                    const words = cache.loadWordsCs(input, first / 8);
                    const quantizer: fp8.TensorwiseQuantizer = .init(value_scale);
                    break :blk if (quantizer.isPlainUpTo(fp8.amaxOfBf16(words)))
                        quantizer.plainCodes(words)
                    else
                        quantizer.codes(words);
                },
                .f32 => fp8.packCodes(fp8.Divisor.init(value_scale).divideAllUnbounded(4, pairsOf(loadF32(input, first)))),
            };
            cache.storeCodesCs(codes, i, out_codes);
        }
    };
}

/// Raises the word at `amax` to the bits of the largest magnitude, compared as unsigned integers.
pub fn Amax(comptime element: Element) type {
    return struct {
        var partials: [warps]f32 addrspace(.shared) = undefined;

        pub fn kernel(
            input: [*]addrspace(.global) const Chunk,
            input_stride: u32,
            rows: u32,
            width: u32,
            amax: *addrspace(.global) u32,
        ) callconv(kernel_convention) void {
            const chunks = width / 8;
            const tid = @workItemId(0);
            const step = @as(u64, nvptx.nctaid(0)) * threads;
            var i = @as(u64, @workGroupId(0)) * threads + tid;
            var result: f32 = 0;
            switch (element) {
                .bf16 => {
                    var max_words: Chunk = @splat(0);
                    while (i < @as(u64, rows) * chunks) : (i += step) {
                        const index: u32 = @intCast(i);
                        const first = @as(u64, index / chunks) * input_stride + (index % chunks) * 8;
                        const w = input[first / 8];
                        inline for (0..4) |k| max_words[k] = fp8.maxMagnitudes(max_words[k], w[k]);
                    }
                    result = fp8.amaxOfBf16(max_words);
                },
                .f32 => {
                    while (i < @as(u64, rows) * chunks) : (i += step) {
                        const index: u32 = @intCast(i);
                        const first = @as(u64, index / chunks) * input_stride + (index % chunks) * 8;
                        result = fp8.maxNan(result, fp8.amaxOf(loadF32(input, first)));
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
            if (comptime nvptx.gpu.sm >= 90) nvptx.griddepcontrol(.launch_dependents);
        }
    };
}
