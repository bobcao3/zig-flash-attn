//! The value functions of the GEMM epilogues, which round to BF16 where the same PyTorch
//! operations on BF16 tensors round.

const std = @import("std");
const configs = @import("configs");
const hw_base = @import("hw_base");
const bf16 = hw_base.bf16;
const cuda_math = hw_base.cuda_math;
const pair = hw_base.pair;

const Chunk = bf16.Chunk;

pub const Activation = configs.device_module.Activation;

pub inline fn activate(comptime activation: Activation, x: f32) f32 {
    return switch (activation) {
        .none => x,
        .silu => cuda_math.silu(x),
        .gelu_tanh => cuda_math.geluTanh(x),
        .gelu => cuda_math.gelu(x),
    };
}

pub inline fn activateChunk(comptime activation: Activation, chunk: Chunk) Chunk {
    if (activation == .none) return chunk;
    var values = bf16.unpackChunk(chunk);
    inline for (&values) |*value| value.* = activate(activation, value.*);
    return bf16.packChunk(values);
}

pub inline fn gate(comptime activation: Activation, g: f32, u: f32) f32 {
    return bf16.round(activate(activation, g)) * u;
}

pub inline fn gateChunk(comptime activation: Activation, gates: Chunk, ups: Chunk) Chunk {
    var result: Chunk = undefined;
    inline for (0..4) |w| {
        const g = bf16.unpack(gates[w]);
        const u = bf16.unpack(ups[w]);
        const activated = bf16.unpack(bf16.pack(activate(activation, g[0]), activate(activation, g[1])));
        const prod = pair.mul(activated, u);
        result[w] = bf16.pack(prod[0], prod[1]);
    }
    return result;
}

pub inline fn addChunk(chunk: Chunk, other: Chunk) Chunk {
    var result: Chunk = undefined;
    inline for (0..4) |w| {
        const sum = pair.add(bf16.unpack(chunk[w]), bf16.unpack(other[w]));
        result[w] = bf16.pack(sum[0], sum[1]);
    }
    return result;
}
