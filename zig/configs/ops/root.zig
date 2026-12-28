//! Production operator configurations.

const std = @import("std");

pub const TensorMap = extern struct {
    bytes: [128]u8 align(64) = @splat(0),
};

pub const abi = @import("abi.zig");
pub const raster = @import("raster.zig");
pub const router = @import("router.zig");
pub const moe = @import("moe.zig");
pub const axpby = @import("axpby.zig");
pub const randn = @import("randn.zig");
pub const rms_norm_varlen = @import("rms_norm_varlen.zig");
pub const rms_norm = @import("rms_norm.zig");
pub const qk_rms_norm_rope = @import("qk_rms_norm_rope.zig");
pub const quantize_fp8_linear = @import("quantize_fp8_linear.zig");
pub const quantize_fp8_swizzled = @import("quantize_fp8_swizzled.zig");
pub const glu_quantize = @import("glu_quantize.zig");
pub const glu_bwd = @import("glu_bwd.zig");
pub const gemm_bf16_sm80 = @import("gemm_bf16_sm80.zig");
pub const gemm_fp8_sm89 = @import("gemm_fp8_sm89.zig");
pub const gemm_fp8_sm90 = @import("gemm_fp8_sm90.zig");
pub const gemm_fp8_sm100 = @import("gemm_fp8_sm100.zig");
pub const gemm_fp8_sm120 = @import("gemm_fp8_sm120.zig");
pub const gemm_decode_sm90 = @import("gemm_decode_sm90.zig");
pub const gemm_decode_sm100 = @import("gemm_decode_sm100.zig");
pub const gemm_decode_sm120 = @import("gemm_decode_sm120.zig");
pub const gemm_decode_reduce = @import("gemm_decode_reduce.zig");

pub const ScaleFormat = enum { f32, e8m0 };
pub const Activation = enum(u32) { none, silu, gelu_tanh, gelu };
pub const GluActivation = enum(u32) {
    swiglu,
    geglu_tanh,

    /// Canonical gate activation token for dataflow-ordered kernel names (`_glu_silu_quantize`,
    /// `_glu_gelu_tanh_quantize`), avoiding `_glu` + `_swiglu` stutter.
    pub fn gateActivationName(comptime self: GluActivation) []const u8 {
        return switch (self) {
            .swiglu => "silu",
            .geglu_tanh => "gelu_tanh",
        };
    }
};

pub const Family = enum {
    moe,
    elementwise,
    norm,
    quantize,
    activations,
    gemm_mma_sync,
    gemm_wgmma,
    gemm_tcgen05,
    gemm_sm120,
    gemm_decode_reduce,
};

pub const Launch = struct {
    threads: u32,
    shared_bytes: u32 = 0,
    tile_m: u32 = 0,
    tile_n: u32 = 0,
    tile_k: u32 = 0,
    stages: u32 = 0,
    warp_m: u32 = 0,
    warp_n: u32 = 0,
    max_width: u32 = 0,
    chunks_per_thread: u32 = 0,
    max_splits: u32 = 0,
};

pub const Kernel = struct {
    name: []const u8,
    abi: abi.Kind,
    launch: Launch,
};

pub const Module = struct {
    name: []const u8,
    source: []const u8,
    export_path: []const u8,
    family: Family,
    variant: u32 = 0,
    arch: u32,
    /// When a module names its targets, `build.zig` compiles one PTX file per target with the
    /// features of that target, for example those of `sm_90a` or of the family `sm_100f`.
    targets: ?[]const []const u8 = null,
    kernels: []const Kernel,
};

pub const Source = enum {
    router,
    moe,
    axpby,
    randn,
    rms_norm,
    rms_norm_varlen,
    qk_rms_norm_rope,
    quantize_fp8_linear,
    quantize_fp8_swizzled,
    glu_quantize,
    glu_bwd,
    gemm_bf16_sm80,
    gemm_fp8_sm89,
    gemm_fp8_sm90,
    gemm_fp8_sm100,
    gemm_fp8_sm120,
    gemm_decode_sm90,
    gemm_decode_sm100,
    gemm_decode_sm120,
    gemm_decode_reduce,

    pub fn modulesOf(comptime self: Source) []const Module {
        return switch (self) {
            .router => &router.modules,
            .moe => moe.modules,
            .axpby => axpby.modules,
            .randn => randn.modules,
            .rms_norm => rms_norm.modules,
            .rms_norm_varlen => rms_norm_varlen.modules,
            .qk_rms_norm_rope => qk_rms_norm_rope.modules,
            .quantize_fp8_linear => quantize_fp8_linear.modules,
            .quantize_fp8_swizzled => quantize_fp8_swizzled.modules,
            .glu_quantize => glu_quantize.modules,
            .glu_bwd => glu_bwd.modules,
            .gemm_bf16_sm80 => gemm_bf16_sm80.modules,
            .gemm_fp8_sm89 => gemm_fp8_sm89.modules,
            .gemm_fp8_sm90 => gemm_fp8_sm90.modules,
            .gemm_fp8_sm100 => gemm_fp8_sm100.modules,
            .gemm_fp8_sm120 => gemm_fp8_sm120.modules,
            .gemm_decode_sm90 => gemm_decode_sm90.modules,
            .gemm_decode_sm100 => gemm_decode_sm100.modules,
            .gemm_decode_sm120 => gemm_decode_sm120.modules,
            .gemm_decode_reduce => gemm_decode_reduce.modules,
        };
    }
};

pub const modules: []const Module = blk: {
    @setEvalBranchQuota(4_000_000);
    var total: usize = 0;
    for (std.enums.values(Source)) |src| total += src.modulesOf().len;
    var list: [total]Module = undefined;
    var cursor: usize = 0;
    for (std.enums.values(Source)) |src| {
        const ms = src.modulesOf();
        @memcpy(list[cursor .. cursor + ms.len], ms);
        cursor += ms.len;
    }
    const final = list;
    break :blk &final;
};

pub const ResolvedKernel = struct {
    index: u16,
    abi: abi.Kind,
};

pub fn kernelOffset(comptime source: Source) usize {
    return comptime blk: {
        @setEvalBranchQuota(4_000_000);
        var offset: usize = 0;
        for (std.enums.values(Source)) |src| {
            if (src == source) break :blk offset;
            for (src.modulesOf()) |m| offset += m.kernels.len;
        }
        unreachable;
    };
}

/// Resolves a kernel within a single `Source`, returning its global index in `ops_kernels`
/// and its authoritative `abi.Kind`. Fails compilation if `symbol_name` is not registered
/// in `source`.
pub fn findInSource(comptime source: Source, comptime symbol_name: []const u8) ResolvedKernel {
    return comptime blk: {
        @setEvalBranchQuota(4_000_000);
        var idx = kernelOffset(source);
        for (source.modulesOf()) |m| {
            for (m.kernels) |k| {
                if (std.mem.eql(u8, k.name, symbol_name)) {
                    break :blk .{ .index = @intCast(idx), .abi = k.abi };
                }
                idx += 1;
            }
        }
        @compileError("Kernel '" ++ symbol_name ++ "' not found in ops.Source." ++ @tagName(source));
    };
}

pub fn ptxTarget(comptime arch: u32) []const u8 {
    return std.fmt.comptimePrint("sm_{d}", .{arch});
}

pub fn isPtxTarget(target: []const u8) bool {
    return std.mem.startsWith(u8, target, "ptx_");
}

pub fn targetSmSuffix(target: []const u8) []const u8 {
    if (std.mem.startsWith(u8, target, "sm_")) return target["sm_".len..];
    if (std.mem.startsWith(u8, target, "ptx_")) return target["ptx_".len..];
    @panic("unsupported target: expected sm_* or ptx_*");
}

/// ptxas compiles the cubin of `target` from PTX for the returned CPU. The cubins of `sm_90`,
/// `sm_100f` and `sm_120f` come from PTX for their own architecture, which has the bulk prefetch /
/// griddepcontrol (`sm_90`) and the packed FP32 instructions (`sm_100`) that older PTX lacks.
pub fn ptxCpu(comptime module: Module, target: []const u8) []const u8 {
    if (module.targets != null) return target;
    if (isPtxTarget(target)) return comptime ptxTarget(module.arch);
    inline for (.{
        .{ 89, "sm_89" },
        .{ 90, "sm_90" },
        .{ 90, "sm_90a" },
        .{ 100, "sm_100" },
        .{ 100, "sm_100f" },
        .{ 120, "sm_120" },
        .{ 120, "sm_120f" },
    }) |entry| {
        if (std.mem.eql(u8, target, entry[1]) and module.arch < entry[0]) return entry[1];
    }
    return comptime ptxTarget(module.arch);
}

/// `build.zig` installs the PTX for this CPU as `ptx/<module name>.ptx`.
pub fn ownCpu(comptime module: Module) []const u8 {
    return if (module.targets) |targets| targets[0] else comptime ptxTarget(module.arch);
}

/// All cubin/PTX targets accepted via `-Dsm` for this module.
pub fn cubinTargets(comptime module: Module) []const []const u8 {
    return module.targets orelse switch (module.arch) {
        80 => &.{ "sm_80", "sm_86", "sm_89", "sm_90", "sm_90a", "sm_100", "sm_100f", "sm_120", "sm_120f", "ptx_80" },
        89 => &.{ "sm_89", "sm_90", "sm_90a", "sm_100", "sm_100f", "sm_120", "sm_120f" },
        else => @compileError("unsupported architecture"),
    };
}

/// A build without `-Dsm` assembles these targets of `cubinTargets`.
pub fn defaultTargets(comptime module: Module) []const []const u8 {
    return module.targets orelse switch (module.arch) {
        80 => &.{ "sm_80", "sm_89", "sm_90", "sm_100f", "sm_120f", "ptx_80" },
        89 => &.{ "sm_89", "sm_90", "sm_100f", "sm_120f" },
        else => @compileError("unsupported architecture"),
    };
}

pub const max_kernels_per_module: usize = 16;

comptime {
    if (!@import("builtin").cpu.arch.isNvptx()) {
        @setEvalBranchQuota(32_000_000);
        abi.validateAllAbiStructs();
        var mod_names: [modules.len][]const u8 = undefined;
        var total_kernels: usize = 0;
        for (modules, 0..) |module, mi| {
            for (mod_names[0..mi]) |existing| {
                if (std.mem.eql(u8, existing, module.name)) @compileError("two ops.Modules are named " ++ module.name);
            }
            mod_names[mi] = module.name;
            total_kernels += module.kernels.len;
        }
        var names: [total_kernels][]const u8 = undefined;
        var count: usize = 0;
        for (modules) |module| {
            if (module.kernels.len > max_kernels_per_module) {
                @compileError(std.fmt.comptimePrint(
                    "ops.Module '{s}' has {d} kernels (max {d}); split into parallel modules using module.variant + build_options (see zig/configs/ops/gemm_fp8_sm89.zig)",
                    .{ module.name, module.kernels.len, max_kernels_per_module },
                ));
            }
            for (module.kernels) |kernel| {
                for (names[0..count]) |name| {
                    if (std.mem.eql(u8, name, kernel.name)) @compileError("two kernels are named " ++ name);
                }
                names[count] = kernel.name;
                count += 1;
            }
        }
    }
}
