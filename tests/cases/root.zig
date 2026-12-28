const std = @import("std");
const host = @import("host");
const kc = @import("../kernel_case.zig");

pub const elementwise = @import("elementwise.zig");
pub const norm = @import("norm.zig");
pub const quantize = @import("quantize.zig");
pub const activations = @import("activations.zig");
pub const moe = @import("moe.zig");
pub const gemm = @import("gemm.zig");
pub const attn = @import("attn.zig");

pub const Family = enum {
    elementwise,
    norm,
    quantize,
    activations,
    moe,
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
    inline for (catalog.registered_ops) |op| {
        if (comptime std.mem.eql(u8, op.name, op_name)) return @field(Family, op.family);
    }
    @compileError("Unknown op: " ++ op_name);
}

pub const catalog = @import("catalog.zig");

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
    if (comptime std.mem.eql(u8, op_name, "rms_norm_varlen")) return norm.rms_norm_varlen_cases;
    if (comptime familyForOp(op_name) == .moe) return @field(moe, op_name ++ "_cases");
    @compileError("Unknown op in casesForOp: " ++ op_name);
}
