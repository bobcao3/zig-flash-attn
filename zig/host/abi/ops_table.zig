const std = @import("std");
const elementwise = @import("../launch/elementwise.zig");
const norm = @import("../launch/norm.zig");
const quantize = @import("../launch/quantize.zig");
const activations = @import("../launch/activations.zig");
const moe = @import("../launch/moe.zig");
const gemm = @import("../launch/gemm.zig");
const attn = @import("../launch/attn.zig");

pub const Entry = struct {
    name: [:0]const u8,
    Op: type,
};

pub const all_ops = [_]Entry{
    // Elementwise
    .{ .name = "axpby", .Op = elementwise.axpby },
    .{ .name = "randn", .Op = elementwise.randn },
    // Normalization & RoPE
    .{ .name = "rms_norm", .Op = norm.rms_norm },
    .{ .name = "rms_norm_residual", .Op = norm.rms_norm_residual },
    .{ .name = "qk_rms_norm_rope", .Op = norm.qk_rms_norm_rope },
    // Quantization
    .{ .name = "quantize_fp8", .Op = quantize.quantize_fp8 },
    .{ .name = "quantize_mxfp8", .Op = quantize.quantize_mxfp8 },
    // Activations
    .{ .name = "glu_quantize", .Op = activations.glu_quantize },
    .{ .name = "glu_bwd", .Op = activations.glu_bwd },
    .{ .name = "glu_quantize_mxfp8_bwd", .Op = activations.glu_quantize_mxfp8_bwd },
    // GEMM & fused epilogues
    .{ .name = "gemm_bf16", .Op = gemm.gemm_bf16 },
    .{ .name = "gemm_fp8", .Op = gemm.gemm_fp8 },
    .{ .name = "gemm_mxfp8", .Op = gemm.gemm_mxfp8 },
    .{ .name = "gemm_glu_quantize", .Op = gemm.gemm_glu_quantize },
    .{ .name = "gemm_mxfp8_qk_rms_norm_rope", .Op = gemm.gemm_mxfp8_qk_rms_norm_rope },
    // FlashAttention
    .{ .name = "attn_fwd", .Op = attn.attn_fwd },
    .{ .name = "attn_bwd", .Op = attn.attn_bwd },
    .{ .name = "prepare_inter_seq_meta", .Op = attn.prepare_inter_seq_meta },
    .{ .name = "inter_seq_attn_fwd", .Op = attn.inter_seq_attn_fwd },
    .{ .name = "inter_seq_attn_bwd", .Op = attn.inter_seq_attn_bwd },
    .{ .name = "grouped_gemm_bf16", .Op = moe.grouped_gemm_bf16 },
    .{ .name = "grouped_gemm_bf16_gated", .Op = moe.grouped_gemm_bf16_gated },
    .{ .name = "dispatch_tokens_bf16", .Op = moe.dispatch_tokens_bf16 },
    .{ .name = "combine_tokens_bf16", .Op = moe.combine_tokens_bf16 },
    .{ .name = "dispatch_tokens_mxfp8", .Op = moe.dispatch_tokens_mxfp8 },
    .{ .name = "grouped_gemm_mxfp8", .Op = moe.grouped_gemm_mxfp8 },
    .{ .name = "grouped_gemm_mxfp8_glu_quantize", .Op = moe.grouped_gemm_mxfp8_glu_quantize },
    .{ .name = "rms_norm_varlen", .Op = norm.rms_norm_varlen },
    .{ .name = "select_experts", .Op = moe.select_experts },
    .{ .name = "sort_routing", .Op = moe.sort_routing },
};

pub const bindings = all_ops ++ [_]Entry{
    .{ .name = "gemm_glu_quantize_views", .Op = gemm.gemm_glu_quantize_views },
};

pub fn findIndex(comptime name: []const u8) u32 {
    inline for (all_ops, 0..) |entry, idx| {
        if (comptime std.mem.eql(u8, entry.name, name)) return @intCast(idx);
    }
    @compileError("Op not found in ops_table.all_ops: " ++ name);
}
