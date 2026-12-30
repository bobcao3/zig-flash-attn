const std = @import("std");
const device_spec = @import("device_spec.zig");
const attn_types = @import("attn/types.zig");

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

// Pin all public operator ABI indices at compile time so existing indices never shift.
comptime {
    const expected_order = [_][]const u8{
        "axpby",
        "randn",
        "rms_norm",
        "rms_norm_residual",
        "qk_rms_norm_rope",
        "quantize_fp8",
        "quantize_mxfp8",
        "glu_quantize",
        "glu_bwd",
        "glu_quantize_mxfp8_bwd",
        "gemm_bf16",
        "gemm_fp8",
        "gemm_mxfp8",
        "gemm_glu_quantize",
        "gemm_mxfp8_qk_rms_norm_rope",
        "attn_fwd",
        "attn_bwd",
        "prepare_inter_seq_meta",
        "inter_seq_attn_fwd",
        "inter_seq_attn_bwd",
        "grouped_gemm_bf16",
        "grouped_gemm_bf16_gated",
        "dispatch_tokens_bf16",
        "combine_tokens_bf16",
        "dispatch_tokens_mxfp8",
        "grouped_gemm_mxfp8",
        "grouped_gemm_mxfp8_glu_quantize",
        "rms_norm_varlen",
        "select_experts",
        "sort_routing",
        "pixel_shuffle_varlen",
        "pixel_unshuffle_varlen",
        "conv2d_varlen",
        "conv2d_varlen_bwd",
    };
    if (registered_ops.len < expected_order.len) @compileError("registered_ops shrank");
    for (expected_order, 0..) |name, idx| {
        if (!std.mem.eql(u8, registered_ops[idx].name, name)) {
            @compileError("registered_ops index drift for " ++ name);
        }
    }
    if (operators.len != registered_ops.len + 1) @compileError("operators suffix length changed");
    if (!std.mem.eql(u8, operators[registered_ops.len].name, "gemm_glu_quantize_views")) {
        @compileError("operators suffix binding drifted");
    }
}

pub const Family = struct {
    name: []const u8,
    host_source: []const u8,
    cases_source: []const u8,
    config_source: []const u8,
    family_deps: []const []const u8,
    config: type,
};

pub const CatalogModule = struct {
    device: device_spec.DeviceModule,
    family: []const u8,
    config_source: []const u8,
    attention: ?attn_types.Instance = null,
};

pub fn configFor(comptime name: []const u8) type {
    if (std.mem.eql(u8, name, "moe")) return @import("moe.zig");
    if (std.mem.eql(u8, name, "elementwise")) return @import("elementwise.zig");
    if (std.mem.eql(u8, name, "norm")) return @import("norm.zig");
    if (std.mem.eql(u8, name, "quantize")) return @import("quantize.zig");
    if (std.mem.eql(u8, name, "activations")) return @import("activations.zig");
    if (std.mem.eql(u8, name, "gemm")) return @import("gemm.zig");
    if (std.mem.eql(u8, name, "attn")) return @import("attn.zig");
    if (std.mem.eql(u8, name, "conv")) return @import("conv.zig");
    @compileError("missing family " ++ name);
}

pub fn operator(comptime source: type, comptime name: []const u8) type {
    if (!@hasDecl(source, name)) @compileError("missing operator " ++ name);
    return @field(source, name);
}

fn family(comptime name: []const u8, comptime host_source: []const u8, comptime cfg: type, comptime deps: []const []const u8) Family {
    if (!@hasDecl(cfg, "device_spec") or !@hasDecl(cfg, "kernel_abi")) {
        @compileError("family config '" ++ name ++ "' must pub-export device_spec and kernel_abi for export_entry.zig");
    }
    return .{
        .name = name,
        .host_source = host_source,
        .cases_source = "tests/cases/" ++ name ++ ".zig",
        .config_source = "src/configs/" ++ name ++ ".zig",
        .family_deps = deps,
        .config = cfg,
    };
}

pub const families = [_]Family{
    family("moe", "src/host/ops/moe.zig", @import("moe.zig"), &.{ "quantize", "activations" }),
    family("elementwise", "src/host/ops/elementwise.zig", @import("elementwise.zig"), &.{}),
    family("norm", "src/host/ops/norm.zig", @import("norm.zig"), &.{"quantize"}),
    family("quantize", "src/host/ops/quantize.zig", @import("quantize.zig"), &.{}),
    family("activations", "src/host/ops/activations.zig", @import("activations.zig"), &.{"quantize"}),
    family("gemm", "src/host/ops/gemm/root.zig", @import("gemm.zig"), &.{ "norm", "quantize", "activations" }),
    family("attn", "src/host/ops/attn/root.zig", @import("attn.zig"), &.{}),
    family("conv", "src/host/ops/conv/root.zig", @import("conv.zig"), &.{"gemm"}),
};

const total_module_count: usize = blk: {
    @setEvalBranchQuota(10_000_000);
    var n: usize = 0;
    for (families) |f| {
        n += if (std.mem.eql(u8, f.name, "attn")) f.config.module_count else f.config.modules.len;
    }
    break :blk n;
};

pub const catalog_modules: []const CatalogModule = blk: {
    @setEvalBranchQuota(30_000_000);
    var out: [total_module_count]CatalogModule = undefined;
    var i: usize = 0;
    for (families) |f| {
        if (std.mem.eql(u8, f.name, "attn")) {
            for (f.config.catalog_entries) |e| {
                out[i] = .{
                    .device = e.device,
                    .family = f.name,
                    .config_source = f.config_source,
                    .attention = e.instance,
                };
                i += 1;
            }
        } else {
            for (f.config.modules) |m| {
                out[i] = .{
                    .device = m,
                    .family = f.name,
                    .config_source = f.config_source,
                    .attention = null,
                };
                i += 1;
            }
        }
    }
    std.debug.assert(i == total_module_count);
    const final = out;
    break :blk &final;
};

pub const modules: []const device_spec.DeviceModule = blk: {
    @setEvalBranchQuota(30_000_000);
    var out: [total_module_count]device_spec.DeviceModule = undefined;
    for (catalog_modules, 0..) |cm, i| out[i] = cm.device;
    const final = out;
    break :blk &final;
};

/// Pure-runtime device build graph records. Derives attention build records without
/// instantiating `attn/fields.zig`, keeping `build.zig` free of ABI/slot inventory work.
pub const build_modules: []const device_spec.BuildModule = blk: {
    @setEvalBranchQuota(30_000_000);
    var out: [total_module_count]device_spec.BuildModule = undefined;
    var i: usize = 0;
    for (families) |f| {
        if (std.mem.eql(u8, f.name, "attn")) {
            for (f.config.build_tables.modules) |bm| {
                out[i] = bm;
                i += 1;
            }
        } else {
            for (f.config.modules) |m| {
                var ks: [m.kernels.len]device_spec.BuildKernel = undefined;
                for (m.kernels, 0..) |k, j| {
                    ks[j] = .{
                        .symbol = k.Key.symbol,
                        .launch = k.launch,
                    };
                }
                const final_ks = ks;
                out[i] = .{
                    .name = m.name,
                    .family = f.name,
                    .config_source = f.config_source,
                    .package = m.package,
                    .arch = m.arch,
                    .own_cpu = device_spec.ownCpu(m),
                    .explicit_targets = m.targets != null,
                    .cubin_targets = device_spec.cubinTargets(m),
                    .default_targets = device_spec.defaultTargets(m),
                    .kernels = &final_ks,
                    .attn = null,
                };
                i += 1;
            }
        }
    }
    std.debug.assert(i == total_module_count);
    const final = out;
    break :blk &final;
};

pub const build_attn_launches: []const attn_types.Launch = &@import("attn.zig").build_tables.launches;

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
