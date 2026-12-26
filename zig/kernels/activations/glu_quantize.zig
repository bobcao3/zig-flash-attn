//! The kernels compute the GLU product `h` of a BF16 matrix `Z = [lo | hi]` and quantize `h` to
//! FP8 / MXFP8 (or write BF16 `h` for the two-kernel rowwise path). A work item loads 16
//! consecutive values of each half with 16-byte loads.

const std = @import("std");
const nvptx = std.nvptx;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const cache = hw_base.cache;
const fp8 = hw_base.fp8;
const fp8_swizzled = hw_base.fp8.swizzled;
const glu_activations = @import("glu.zig");
const configurations = configs.ops.glu_quantize;

const Activation = configurations.Activation;
const ScaleFormat = configurations.ScaleFormat;
const Words = @Vector(4, u32);
const Values = [chunk_values]f32;
const chunk_values = configurations.chunk_values;
const threads = configurations.threads;
const warps = threads / 32;
const row_chunks = configurations.row_chunks;
const atom_rows = fp8_swizzled.atom_rows;
const atom_blocks = fp8_swizzled.atom_blocks;
const kernel_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = threads },
} };

inline fn load(input: [*]addrspace(.global) const Words, first: u64) Values {
    var values: Values = undefined;
    inline for (0..2) |half| {
        const eight = bf16.unpackChunk(input[first / 8 + half]);
        inline for (0..8) |i| values[half * 8 + i] = eight[i];
    }
    return values;
}

inline fn loadCs(input: [*]addrspace(.global) const Words, first: u64) Values {
    var values: Values = undefined;
    const e0 = bf16.unpackChunk(cache.loadWordsCs(input, first / 8));
    const e1 = bf16.unpackChunk(cache.loadWordsCs(input, first / 8 + 1));
    inline for (0..8) |i| {
        values[i] = e0[i];
        values[8 + i] = e1[i];
    }
    return values;
}

/// Row `r` of `z` holds the `padded` columns of `lo` and then the `padded` columns of `hi`.
const Glu = struct {
    z: [*]addrspace(.global) const Words,
    padded: u32,
    hidden: u32,
    gate_first: bool,
    limit: f32,

    inline fn products(glu: Glu, comptime activation: Activation, comptime streaming: bool, row: u32, column: u32) Values {
        const row_first = @as(u64, row) * 2 * glu.padded;
        const lo = if (streaming) loadCs(glu.z, row_first + column) else load(glu.z, row_first + column);
        const hi = if (streaming) loadCs(glu.z, row_first + glu.padded + column) else load(glu.z, row_first + glu.padded + column);
        const up = if (glu.gate_first) hi else lo;
        const gate = if (glu.gate_first) lo else hi;
        var h: Values = undefined;
        inline for (&h, up, gate) |*value, u, g| {
            value.* = switch (activation) {
                .swiglu => glu_activations.swiglu(u, g, glu.limit),
                .geglu_tanh => glu_activations.gegluTanh(u, g),
            };
        }
        return h;
    }
};

/// The output has `code_width` columns, of which those past `hidden` hold zeros, and `block`
/// values of a row share a scale. The scale atoms cover `scale_width` columns and a multiple of
/// 128 rows. A block outside the product gets the scale of zero values, or 0 with `fill_padding`.
pub fn BlockGlu(
    comptime activation: Activation,
    comptime block: u32,
    comptime format: ScaleFormat,
    comptime fill_padding: bool,
) type {
    return struct {
        const lanes = block / chunk_values;

        pub fn kernel(
            z: [*]addrspace(.global) const Words,
            codes: [*]addrspace(.global) Words,
            scales: [*]addrspace(.global) fp8.Scale(format),
            rows: u32,
            padded: u32,
            hidden: u32,
            code_width: u32,
            scale_width: u32,
            gate_first: u32,
            limit: f32,
        ) callconv(kernel_convention) void {
            const scale_rows = std.mem.alignForward(u32, rows, atom_rows);
            const chunks_per_row = scale_width / chunk_values;
            const i = @workGroupId(0) * threads + @workItemId(0);
            const row = i / chunks_per_row;
            const column = (i % chunks_per_row) * chunk_values;
            const inside = row < rows and column < hidden;
            var values: Values = @splat(0);
            const glu: Glu = .{
                .z = z,
                .padded = padded,
                .hidden = hidden,
                .gate_first = gate_first != 0,
                .limit = limit,
            };
            if (inside) values = glu.products(activation, true, row, column);
            const amax = fp8.maxNanOverLanes(fp8.amaxOf(values), lanes);
            const scaling: fp8_swizzled.Scaling(format) = .init(amax);
            if (row < rows and column < code_width) {
                const index = (@as(u64, row) * code_width + column) / chunk_values;
                codes[index] = fp8_swizzled.scaledCodes(values, scaling.factor);
            }
            const blocks_per_row = scale_width / block;
            const atoms_per_row = blocks_per_row / atom_blocks;
            const padding = !(row < rows and column < code_width);
            if (format == .e8m0) {
                // Pack 4 contiguous E8M0 scales (one row of an atom) into one aligned u32 store.
                const byte: u8 = if (fill_padding and padding) 0 else scaling.scale;
                const s0123 = fp8_swizzled.packE8m0Quad(byte, lanes);
                if (row >= scale_rows or i % (atom_blocks * lanes) != 0) return;
                const offset = fp8_swizzled.atomIndex(row, column / block, atoms_per_row);
                const scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(scales));
                scales_u32[offset / 4] = s0123;
            } else {
                if (row >= scale_rows or i % lanes != 0) return;
                const offset = fp8_swizzled.atomIndex(row, column / block, atoms_per_row);
                scales[offset] = if (fill_padding and padding) 0 else scaling.scale;
            }
        }
    };
}

pub fn RowGlu(comptime activation: Activation) type {
    return struct {
        pub fn kernel(
            z: [*]addrspace(.global) const Words,
            h: [*]addrspace(.global) Words,
            rows: u32,
            padded: u32,
            hidden: u32,
            gate_first: u32,
            limit: f32,
        ) callconv(kernel_convention) void {
            const chunks_per_row = hidden / chunk_values;
            const i = @workGroupId(0) * threads + @workItemId(0);
            const row = i / chunks_per_row;
            if (row >= rows) return;
            const column = (i % chunks_per_row) * chunk_values;
            const glu: Glu = .{
                .z = z,
                .padded = padded,
                .hidden = hidden,
                .gate_first = gate_first != 0,
                .limit = limit,
            };
            const values = glu.products(activation, false, row, column);
            const first = (@as(u64, row) * hidden + column) / 8;
            h[first] = bf16.packChunk(values[0..8].*);
            h[first + 1] = bf16.packChunk(values[8..16].*);
        }
    };
}

/// Work group `r` keeps row `r` of `h` in registers and quantizes it by the rule of
/// `quantize_fp8_rowwise_bf16`. Assumes `hidden <= row_chunks * threads * 16`.
pub fn RowGluQuant(comptime activation: Activation) type {
    return struct {
        var partials: [warps]f32 addrspace(.shared) = undefined;

        pub fn kernel(
            z: [*]addrspace(.global) const Words,
            codes: [*]addrspace(.global) Words,
            scales: [*]addrspace(.global) f32,
            padded: u32,
            hidden: u32,
            gate_first: u32,
            limit: f32,
        ) callconv(kernel_convention) void {
            @setEvalBranchQuota(10_000);
            const row = @workGroupId(0);
            const tid = @workItemId(0);
            const chunks = hidden / chunk_values;
            const glu: Glu = .{
                .z = z,
                .padded = padded,
                .hidden = hidden,
                .gate_first = gate_first != 0,
                .limit = limit,
            };
            var h: [row_chunks][2]Words = undefined;
            var max_words: Words = @splat(0);
            inline for (&h, 0..) |*packed_h, j| {
                const chunk = tid + @as(u32, j * threads);
                if (chunk < chunks) {
                    const values = glu.products(activation, false, row, chunk * chunk_values);
                    packed_h[0] = bf16.packChunk(values[0..8].*);
                    packed_h[1] = bf16.packChunk(values[8..16].*);
                    inline for (0..4) |k| {
                        max_words[k] = fp8.maxMagnitudes(max_words[k], fp8.maxMagnitudes(packed_h[0][k], packed_h[1][k]));
                    }
                }
            }
            var amax = fp8.maxNanOverLanes(fp8.amaxOfBf16(max_words), 32);
            if (tid % 32 == 0) partials[tid / 32] = amax;
            nvptx.barrierSyncAligned(.work_group, null);
            inline for (0..warps) |w| amax = fp8.maxNan(amax, partials[w]);
            const scale = fp8_swizzled.rowScale(.bf16, amax);
            const quantizer = fp8.Quantizer(.f32).init(scale);
            if (quantizer.isPlain()) {
                inline for (h, 0..) |packed_h, j| {
                    const chunk = tid + @as(u32, j * threads);
                    if (chunk < chunks) {
                        const c0 = quantizer.plainCodes(packed_h[0]);
                        const c1 = quantizer.plainCodes(packed_h[1]);
                        codes[@as(u64, row) * chunks + chunk] = .{ c0[0], c0[1], c1[0], c1[1] };
                    }
                }
            } else {
                inline for (h, 0..) |packed_h, j| {
                    const chunk = tid + @as(u32, j * threads);
                    if (chunk < chunks) {
                        const c0 = quantizer.codes(packed_h[0]);
                        const c1 = quantizer.codes(packed_h[1]);
                        codes[@as(u64, row) * chunks + chunk] = .{ c0[0], c0[1], c1[0], c1[1] };
                    }
                }
            }
            if (tid == 0) scales[row] = scale;
        }
    };
}
