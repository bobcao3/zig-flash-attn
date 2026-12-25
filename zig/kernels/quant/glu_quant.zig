//! The kernels compute the GLU product `h` of a BF16 matrix `Z = [lo | hi]` and write the FP8 pack
//! of `h` by the rules of `tests/pack_references.py::glu_h_quant`, or the BF16 `h` itself for the
//! rowwise pack. A work item loads 16 consecutive values of each half with 16-byte loads.

const std = @import("std");
const nvptx = std.nvptx;
const math = nvptx.math;
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const fp8 = hw_base.fp8;
const fp8_pack = hw_base.fp8_pack;
const configurations = configs.ops.glu_quant;

const Activation = configurations.Activation;
const Pack = configurations.Pack;
const ScaleFormat = configurations.ScaleFormat;
const Words = @Vector(4, u32);
const Values = [chunk_values]f32;
const chunk_values = configurations.chunk_values;
const threads = configurations.threads;
const warps = threads / 32;
const row_chunks = configurations.row_chunks;
const atom_rows = 128;
const atom_blocks = 4;
const atom_bytes = 512;
const negative_log2e: f32 = @bitCast(@as(u32, 0xbfb8_aa3b));
const gelu_linear: f32 = @bitCast(@as(u32, 0x4013_5761));
const gelu_cubic: f32 = @bitCast(@as(u32, 0x3dd2_d3e8));
const kernel_convention: std.builtin.CallingConvention = .{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = threads },
} };

inline fn loadWordsCs(ptr: [*]addrspace(.global) const Words, index: u64) Words {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    asm volatile ("ld.global.cs.v4.u32 {%[r0], %[r1], %[r2], %[r3]}, [%[p]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [p] "l" (ptr + index),
        : .{ .memory = true });
    return .{ r0, r1, r2, r3 };
}

inline fn shuffleXorU32(x: u32, mask: u32) u32 {
    const clamp: nvptx.ShuffleClamp = .{ .clamp = 31, .segment_mask = 0 };
    return nvptx.shflSync(.bfly, u32, x, mask, clamp, .all);
}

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
    const e0 = bf16.unpackChunk(loadWordsCs(input, first / 8));
    const e1 = bf16.unpackChunk(loadWordsCs(input, first / 8 + 1));
    inline for (0..8) |i| {
        values[i] = e0[i];
        values[8 + i] = e1[i];
    }
    return values;
}

/// The sigmoid of the clamped gate `g` is `rcp.approx.ftz(1 + ex2.approx.ftz(-log2(e)·g))` as in
/// `triton_ops/fast_math.py` (PTX ISA 9.7.3.21, 9.7.3.13).
inline fn swiglu(up: f32, gate: f32, limit: f32) f32 {
    const g = @min(gate, limit);
    const u = @max(@min(up, limit), -limit);
    const exponent = math.mulF32(.nearest_even, .{ .ftz = true }, g, negative_log2e);
    const power = math.ex2ApproxF32(true, exponent);
    const sigmoid = math.rcpApproxF32(true, math.addF32(.nearest_even, .{ .ftz = true }, power, 1));
    const silu = bf16.round(math.mulF32(.nearest_even, .{}, g, sigmoid));
    return bf16.round(math.mulF32(.nearest_even, .{}, u, silu));
}

/// The tanh GELU computes `tanh(|t|)` as `1 - 2 / (2^(2·log2(e)·|t|) + 1)` with
/// `t = sqrt(2/π)·(gate + 0.044715·gate³)`, the formula of `triton_ops/geglu_tanh.py`.
inline fn gegluTanh(up: f32, gate: f32) f32 {
    const square = math.mulF32(.nearest_even, .{}, gate, gate);
    const inner = math.fmaF32(.nearest_even, .{}, gelu_cubic, square, gelu_linear);
    const power = math.ex2ApproxF32(true, math.mulF32(.nearest_even, .{}, @abs(gate), inner));
    const reciprocal = math.rcpApproxF32(true, math.addF32(.nearest_even, .{}, power, 1));
    const magnitude = math.fmaF32(.nearest_even, .{}, reciprocal, -2, 1);
    const sign: f32 = if (gate < 0) -0.5 else 0.5;
    const half = math.fmaF32(.nearest_even, .{}, sign, magnitude, 0.5);
    const gelu = bf16.round(math.mulF32(.nearest_even, .{}, gate, half));
    return bf16.round(math.mulF32(.nearest_even, .{}, gelu, up));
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
                .swiglu => swiglu(u, g, glu.limit),
                .geglu_tanh => gegluTanh(u, g),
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
            const scaling: fp8_pack.Scaling(format) = .init(amax);
            if (row < rows and column < code_width) {
                const index = (@as(u64, row) * code_width + column) / chunk_values;
                codes[index] = fp8_pack.scaledCodes(values, scaling.factor);
            }
            const blocks_per_row = scale_width / block;
            const padding = !(row < rows and column < code_width);
            if (format == .e8m0) {
                // Pack 4 contiguous E8M0 scales (one row of an atom) into one aligned u32 store.
                const byte: u32 = if (fill_padding and padding) 0 else scaling.scale;
                const s01 = byte | (shuffleXorU32(byte, lanes) << 8);
                const s0123 = s01 | (shuffleXorU32(s01, 2 * lanes) << 16);
                if (row >= scale_rows or i % (atom_blocks * lanes) != 0) return;
                const block_index = column / block;
                const atoms_per_row = blocks_per_row / atom_blocks;
                const atom = (row / atom_rows) * atoms_per_row + block_index / atom_blocks;
                const offset = atom * atom_bytes + (row % 32) * 16 +
                    (row % atom_rows) / 32 * atom_blocks + block_index % atom_blocks;
                const scales_u32: [*]addrspace(.global) u32 = @ptrCast(@alignCast(scales));
                scales_u32[offset / 4] = s0123;
            } else {
                if (row >= scale_rows or i % lanes != 0) return;
                const block_index = column / block;
                const atoms_per_row = blocks_per_row / atom_blocks;
                const atom = (row / atom_rows) * atoms_per_row + block_index / atom_blocks;
                const offset = atom * atom_bytes + (row % 32) * 16 +
                    (row % atom_rows) / 32 * atom_blocks + block_index % atom_blocks;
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
/// `fp8_rowwise_quant_bf16`. Assumes `hidden <= row_chunks * threads * 16`.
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
            var amax: f32 = 0;
            inline for (&h, 0..) |*packed_h, j| {
                const chunk = tid + @as(u32, j * threads);
                if (chunk < chunks) {
                    const values = glu.products(activation, false, row, chunk * chunk_values);
                    amax = fp8.maxNan(amax, fp8.amaxOf(values));
                    packed_h[0] = bf16.packChunk(values[0..8].*);
                    packed_h[1] = bf16.packChunk(values[8..16].*);
                }
            }
            amax = fp8.maxNanOverLanes(amax, 32);
            if (tid % 32 == 0) partials[tid / 32] = amax;
            nvptx.barrierSyncAligned(.work_group, null);
            inline for (0..warps) |w| amax = fp8.maxNan(amax, partials[w]);
            const scale = fp8_pack.rowScale(.bf16, amax);
            const divisor: fp8.Divisor = .init(scale);
            inline for (h, 0..) |packed_h, j| {
                const chunk = tid + @as(u32, j * threads);
                if (chunk < chunks) {
                    var values: Values = undefined;
                    inline for (0..2) |half| {
                        const eight = bf16.unpackChunk(packed_h[half]);
                        inline for (0..8) |i| values[half * 8 + i] = eight[i];
                    }
                    codes[@as(u64, row) * chunks + chunk] = fp8_pack.dividedCodes(divisor, values);
                }
            }
            if (tid == 0) scales[row] = scale;
        }
    };
}
