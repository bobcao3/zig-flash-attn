const std = @import("std");
const ops = @import("root.zig");
pub const dispatch_bf16_threads: u32 = 256;
pub const dispatch_mxfp8_threads: u32 = 256;
pub const combine_bf16_threads: u32 = 32;

pub const Kind = enum { dispatch_tokens_bf16, combine_tokens_bf16, dispatch_tokens_mxfp8, grouped_gemm_bf16, grouped_gemm_bf16_gated, grouped_gemm_mxfp8, grouped_gemm_mxfp8_glu_quantize };
pub const Spec = struct {
    kind: Kind,
    activation: ops.GluActivation = .swiglu,
    pub fn name(comptime s: Spec) []const u8 {
        return switch (s.kind) {
            .grouped_gemm_bf16_gated => "grouped_gemm_bf16_gated_" ++ s.activation.gateActivationName(),
            .grouped_gemm_mxfp8_glu_quantize => "grouped_gemm_mxfp8_glu_" ++ s.activation.gateActivationName() ++ "_quantize",
            else => @tagName(s.kind),
        };
    }
    pub fn abiKind(comptime s: Spec) ops.abi.Kind {
        return switch (s.kind) {
            .dispatch_tokens_bf16 => .dispatch_tokens_bf16,
            .combine_tokens_bf16 => .combine_tokens_bf16,
            .dispatch_tokens_mxfp8 => .dispatch_tokens_mxfp8,
            .grouped_gemm_bf16, .grouped_gemm_bf16_gated => .grouped_bf16,
            .grouped_gemm_mxfp8, .grouped_gemm_mxfp8_glu_quantize => .grouped_mx,
        };
    }
    pub fn arch(comptime s: Spec) u32 {
        return switch (s.kind) {
            .dispatch_tokens_mxfp8, .grouped_gemm_mxfp8, .grouped_gemm_mxfp8_glu_quantize => 89,
            else => 80,
        };
    }
    pub fn launch(comptime s: Spec) ops.Launch {
        return switch (s.kind) {
            .grouped_gemm_bf16, .grouped_gemm_bf16_gated => .{ .threads = bf_tile.threads(), .shared_bytes = bf_tile.sharedBytes(), .tile_m = 128, .tile_n = if (s.kind == .grouped_gemm_bf16) 128 else 64, .tile_k = 32 },
            .grouped_gemm_mxfp8, .grouped_gemm_mxfp8_glu_quantize => blk: {
                const t = mxTile(s.kind);
                break :blk .{ .threads = t.threads(), .shared_bytes = t.sharedBytes(.mxfp8), .tile_m = 128, .tile_n = 128, .tile_k = 128 };
            },
            .combine_tokens_bf16 => .{ .threads = combine_bf16_threads },
            .dispatch_tokens_bf16 => .{ .threads = dispatch_bf16_threads },
            .dispatch_tokens_mxfp8 => .{ .threads = dispatch_mxfp8_threads },
        };
    }
};
pub const bf_tile = ops.gemm_bf16_sm80.tiling_128x128x32;
pub fn mxTile(comptime kind: Kind) ops.gemm_fp8_sm89.Tiling {
    return ops.gemm_fp8_sm89.mxfp8_tilings[if (kind == .grouped_gemm_mxfp8) 1 else 0];
}
pub const specs = [_]Spec{
    .{ .kind = .dispatch_tokens_bf16 }, .{ .kind = .combine_tokens_bf16 },             .{ .kind = .dispatch_tokens_mxfp8 },
    .{ .kind = .grouped_gemm_bf16 },    .{ .kind = .grouped_gemm_bf16_gated },         .{ .kind = .grouped_gemm_bf16_gated, .activation = .geglu_tanh },
    .{ .kind = .grouped_gemm_mxfp8 },   .{ .kind = .grouped_gemm_mxfp8_glu_quantize }, .{ .kind = .grouped_gemm_mxfp8_glu_quantize, .activation = .geglu_tanh },
};
pub const modules: []const ops.Module = blk: {
    var list: [specs.len]ops.Module = undefined;
    for (specs, 0..) |spec, i| {
        const token = spec.launch().tile_m == 0;
        const sm = std.fmt.comptimePrint("sm{d}", .{spec.arch()});
        const source = if (token) "tokens" else "grouped_gemm";
        const kernel = ops.Kernel{ .name = spec.name(), .abi = spec.abiKind(), .launch = spec.launch() };
        list[i] = .{
            .name = spec.name() ++ "_" ++ sm,
            .source = source,
            .arch = spec.arch(),
            .targets = null,
            .family = if (token) .moe else .gemm_mma_sync,
            .variant = i,
            .export_path = "zig/kernels/exports/" ++ sm ++ "/" ++ source ++ ".zig",
            .kernels = &.{kernel},
        };
    }
    const final = list;
    break :blk &final;
};
