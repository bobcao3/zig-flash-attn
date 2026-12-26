//! Aggregates declarative test and benchmark cases across all 20 registered ops.

const std = @import("std");
const host = @import("host");
const kc = @import("../kernel_case.zig");

pub const elementwise = @import("elementwise.zig");
pub const norm = @import("norm.zig");
pub const quantize = @import("quantize.zig");
pub const activations = @import("activations.zig");
pub const gemm = @import("gemm.zig");
pub const attn = @import("attn.zig");

pub const Family = enum {
    elementwise,
    norm,
    quantize,
    activations,
    gemm,
    attn,

    pub fn label(self: Family) []const u8 {
        return @tagName(self);
    }

    pub fn refModuleName(self: Family) []const u8 {
        return @tagName(self);
    }
};

pub fn familyForOp(comptime op_name: []const u8) Family {
    @setEvalBranchQuota(20_000);
    if (comptime std.mem.eql(u8, op_name, "axpby") or std.mem.eql(u8, op_name, "randn")) return .elementwise;
    if (comptime std.mem.eql(u8, op_name, "rms_norm") or
        std.mem.eql(u8, op_name, "rms_norm_residual") or
        std.mem.eql(u8, op_name, "qk_rms_norm_rope")) return .norm;
    if (comptime std.mem.eql(u8, op_name, "quantize_fp8") or
        std.mem.eql(u8, op_name, "quantize_mxfp8")) return .quantize;
    if (comptime std.mem.eql(u8, op_name, "glu_quantize") or
        std.mem.eql(u8, op_name, "glu_bwd") or
        std.mem.eql(u8, op_name, "glu_quantize_mxfp8_bwd")) return .activations;
    if (comptime std.mem.eql(u8, op_name, "gemm_bf16") or
        std.mem.eql(u8, op_name, "gemm_fp8") or
        std.mem.eql(u8, op_name, "gemm_mxfp8") or
        std.mem.eql(u8, op_name, "gemm_glu_quantize") or
        std.mem.eql(u8, op_name, "gemm_mxfp8_qk_rms_norm_rope")) return .gemm;
    return .attn;
}

pub fn casesForOp(comptime op_name: []const u8) []const kc.KernelCase(host.ops_table.all_ops[host.ops_table.findIndex(op_name)].Op.Params) {
    @setEvalBranchQuota(20_000);
    if (comptime std.mem.eql(u8, op_name, "axpby")) return elementwise.axpby_cases;
    if (comptime std.mem.eql(u8, op_name, "randn")) return elementwise.randn_cases;
    if (comptime std.mem.eql(u8, op_name, "rms_norm")) return norm.rms_norm_cases;
    if (comptime std.mem.eql(u8, op_name, "rms_norm_residual")) return norm.rms_norm_residual_cases;
    if (comptime std.mem.eql(u8, op_name, "qk_rms_norm_rope")) return norm.qk_rms_norm_rope_cases;
    if (comptime std.mem.eql(u8, op_name, "quantize_fp8")) return quantize.quantize_fp8_cases;
    if (comptime std.mem.eql(u8, op_name, "quantize_mxfp8")) return quantize.quantize_mxfp8_cases;
    if (comptime std.mem.eql(u8, op_name, "glu_quantize")) return activations.glu_quantize_cases;
    if (comptime std.mem.eql(u8, op_name, "glu_bwd")) return activations.glu_bwd_cases;
    if (comptime std.mem.eql(u8, op_name, "glu_quantize_mxfp8_bwd")) return activations.glu_quantize_mxfp8_bwd_cases;
    if (comptime std.mem.eql(u8, op_name, "gemm_bf16")) return gemm.gemm_bf16_cases;
    if (comptime std.mem.eql(u8, op_name, "gemm_fp8")) return gemm.gemm_fp8_cases;
    if (comptime std.mem.eql(u8, op_name, "gemm_mxfp8")) return gemm.gemm_mxfp8_cases;
    if (comptime std.mem.eql(u8, op_name, "gemm_glu_quantize")) return gemm.gemm_glu_quantize_cases;
    if (comptime std.mem.eql(u8, op_name, "gemm_mxfp8_qk_rms_norm_rope")) return gemm.gemm_mxfp8_qk_rms_norm_rope_cases;
    if (comptime std.mem.eql(u8, op_name, "attn_fwd")) return &attn.attn_fwd_cases;
    if (comptime std.mem.eql(u8, op_name, "attn_bwd")) return &attn.attn_bwd_cases;
    if (comptime std.mem.eql(u8, op_name, "prepare_inter_seq_meta")) return &attn.prepare_inter_seq_meta_cases;
    if (comptime std.mem.eql(u8, op_name, "inter_seq_attn_fwd")) return &attn.inter_seq_attn_fwd_cases;
    if (comptime std.mem.eql(u8, op_name, "inter_seq_attn_bwd")) return &attn.inter_seq_attn_bwd_cases;
    @compileError("Unknown op in casesForOp: " ++ op_name);
}
