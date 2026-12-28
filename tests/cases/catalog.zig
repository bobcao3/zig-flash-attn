const std = @import("std");
pub const OpBuildInfo = struct {
    name: []const u8,
    family: []const u8,
};

pub const registered_ops = [_]OpBuildInfo{
    .{ .name = "axpby", .family = "elementwise" },
    .{ .name = "randn", .family = "elementwise" },
    .{ .name = "rms_norm", .family = "norm" },
    .{ .name = "rms_norm_residual", .family = "norm" },
    .{ .name = "qk_rms_norm_rope", .family = "norm" },
    .{ .name = "quantize_fp8", .family = "quantize" },
    .{ .name = "quantize_mxfp8", .family = "quantize" },
    .{ .name = "glu_quantize", .family = "activations" },
    .{ .name = "glu_bwd", .family = "activations" },
    .{ .name = "glu_quantize_mxfp8_bwd", .family = "activations" },
    .{ .name = "gemm_bf16", .family = "gemm" },
    .{ .name = "gemm_fp8", .family = "gemm" },
    .{ .name = "gemm_mxfp8", .family = "gemm" },
    .{ .name = "gemm_glu_quantize", .family = "gemm" },
    .{ .name = "gemm_mxfp8_qk_rms_norm_rope", .family = "gemm" },
    .{ .name = "attn_fwd", .family = "attn" },
    .{ .name = "attn_bwd", .family = "attn" },
    .{ .name = "prepare_inter_seq_meta", .family = "attn" },
    .{ .name = "inter_seq_attn_fwd", .family = "attn" },
    .{ .name = "inter_seq_attn_bwd", .family = "attn" },
    .{ .name = "grouped_gemm_bf16", .family = "moe" },
    .{ .name = "grouped_gemm_bf16_gated", .family = "moe" },
    .{ .name = "dispatch_tokens_bf16", .family = "moe" },
    .{ .name = "combine_tokens_bf16", .family = "moe" },
    .{ .name = "dispatch_tokens_mxfp8", .family = "moe" },
    .{ .name = "grouped_gemm_mxfp8", .family = "moe" },
    .{ .name = "grouped_gemm_mxfp8_glu_quantize", .family = "moe" },
    .{ .name = "rms_norm_varlen", .family = "norm" },
    .{ .name = "select_experts", .family = "moe" },
    .{ .name = "sort_routing", .family = "moe" },
};

pub fn owner(id: []const u8) ?[]const u8 {
    var best: ?[]const u8 = null;
    var length: usize = 0;
    inline for (registered_ops) |op| {
        const prefixes: []const []const u8 = comptime if (std.mem.eql(u8, op.name, "gemm_glu_quantize"))
            &.{ "gemm_fp8_glu_quantize_", "gemm_mxfp8_glu_quantize_" }
        else if (std.mem.eql(u8, op.name, "glu_quantize")) &.{ "glu_quantize_fp8_", "glu_quantize_mxfp8_" } else &.{op.name ++ "_"};
        for (prefixes) |prefix| {
            if (prefix.len > length and std.mem.startsWith(u8, id, prefix)) {
                length = prefix.len;
                best = op.name;
            }
        }
    }
    return best;
}
