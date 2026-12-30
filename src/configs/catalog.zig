const std = @import("std");
pub const OpBuildInfo = struct {
    name: [:0]const u8,
    family: []const u8,
};

/// Stable case indices. New public operators append to this list.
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
    .{ .name = "pixel_shuffle_varlen", .family = "conv" },
    .{ .name = "pixel_unshuffle_varlen", .family = "conv" },
    .{ .name = "conv2d_varlen", .family = "conv" },
    .{ .name = "conv2d_varlen_bwd", .family = "conv" },
};

/// The two-view projection shares the GLU case set but has its own binding.
pub const operators = registered_ops ++ [_]OpBuildInfo{.{ .name = "gemm_glu_quantize_views", .family = "gemm" }};
const device_module = @import("device_module.zig");
pub const Family = struct {
    name: []const u8,
    host_source: []const u8,
    cases_source: []const u8,
    family_deps: []const []const u8,
    config: type,
};
pub fn configFor(comptime name: []const u8) type {
    if (std.mem.eql(u8, name, "moe")) return @import("moe.zig");
    if (std.mem.eql(u8, name, "elementwise")) return @import("elementwise.zig");
    if (std.mem.eql(u8, name, "norm")) return @import("norm.zig");
    if (std.mem.eql(u8, name, "quantize")) return @import("quantize.zig");
    if (std.mem.eql(u8, name, "activations")) return @import("activations.zig");
    if (std.mem.eql(u8, name, "gemm")) return @import("gemm/root.zig");
    if (std.mem.eql(u8, name, "attn")) return @import("attn/root.zig");
    if (std.mem.eql(u8, name, "conv")) return @import("conv/root.zig");
    @compileError("missing family " ++ name);
}
pub fn operator(comptime source: type, comptime name: []const u8) type {
    if (!@hasDecl(source, name)) @compileError("missing operator " ++ name);
    return @field(source, name);
}
fn family(comptime name: []const u8, comptime host_source: []const u8, comptime cfg: type, comptime deps: []const []const u8) Family {
    return .{ .name = name, .host_source = host_source, .cases_source = "tests/cases/" ++ name ++ ".zig", .family_deps = deps, .config = cfg };
}
pub const families = [_]Family{
    family("moe", "src/host/ops/moe.zig", @import("moe.zig"), &.{ "quantize", "activations" }),
    family("elementwise", "src/host/ops/elementwise.zig", @import("elementwise.zig"), &.{}),
    family("norm", "src/host/ops/norm.zig", @import("norm.zig"), &.{"quantize"}),
    family("quantize", "src/host/ops/quantize.zig", @import("quantize.zig"), &.{}),
    family("activations", "src/host/ops/activations.zig", @import("activations.zig"), &.{"quantize"}),
    family("gemm", "src/host/ops/gemm/root.zig", @import("gemm/root.zig"), &.{ "norm", "quantize", "activations" }),
    family("attn", "src/host/ops/attn/root.zig", @import("attn/root.zig"), &.{}),
    family("conv", "src/host/ops/conv/root.zig", @import("conv/root.zig"), &.{"gemm"}),
};
pub const modules: []const device_module.DeviceModule = blk: {
    @setEvalBranchQuota(30_000_000);
    var result: []const device_module.DeviceModule = &.{};
    for (families) |f| result = result ++ f.config.modules;
    break :blk result;
};
pub fn validateFamilies() void {
    @setEvalBranchQuota(100_000);
    for (families, 0..) |f, i| {
        for (families[0..i]) |prev| {
            if (std.mem.eql(u8, f.name, prev.name)) @compileError("duplicate catalog family " ++ f.name);
        }
        for (f.family_deps) |dep| {
            if (std.mem.eql(u8, dep, f.name)) @compileError("self-dependent catalog family " ++ f.name);
            var found = false;
            for (families) |other| {
                if (std.mem.eql(u8, other.name, dep)) {
                    found = true;
                    break;
                }
            }
            if (!found) @compileError("unknown family_deps entry " ++ dep ++ " in " ++ f.name);
        }
    }
    var visited: [families.len]u8 = @splat(0);
    for (0..families.len) |i| checkFamilyAcyclic(i, &visited);
}

fn familyIndexIn(comptime list: anytype, comptime name: []const u8) usize {
    comptime {
        for (list, 0..) |f, i| if (std.mem.eql(u8, f.name, name)) return i;
        unreachable;
    }
}

fn familyIndex(comptime name: []const u8) usize {
    return familyIndexIn(families, name);
}

fn checkFamilyAcyclic(comptime idx: usize, comptime visited: *[families.len]u8) void {
    if (visited[idx] == 2) return;
    if (visited[idx] == 1) @compileError("cyclic family_deps involving " ++ families[idx].name);
    visited[idx] = 1;
    for (families[idx].family_deps) |dep| checkFamilyAcyclic(familyIndex(dep), visited);
    visited[idx] = 2;
}

pub fn familyNeedsIn(comptime list: anytype, comptime family_name: []const u8, target: []const u8) bool {
    if (std.mem.eql(u8, family_name, target)) return true;
    const f = comptime list[familyIndexIn(list, family_name)];
    inline for (f.family_deps) |dep| {
        if (familyNeedsIn(list, dep, target)) return true;
    }
    return false;
}

pub fn needs(op: OpBuildInfo, name: []const u8) bool {
    if (std.mem.eql(u8, op.family, name)) return true;
    inline for (families) |f| if (std.mem.eql(u8, op.family, f.name)) {
        return familyNeedsIn(families, f.name, name);
    };
    return false;
}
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
