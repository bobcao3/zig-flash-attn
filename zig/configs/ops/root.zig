//! Production operator configurations.

const std = @import("std");

pub const TensorMap = extern struct {
    bytes: [128]u8 align(64) = @splat(0),
};

pub const abi = @import("abi.zig");
pub const raster = @import("raster.zig");
pub const axpby = @import("axpby.zig");
pub const randn = @import("randn.zig");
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

pub const Family = enum {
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

pub const modules: []const Module = axpby.modules ++ randn.modules ++
    rms_norm.modules ++ qk_rms_norm_rope.modules ++
    quantize_fp8_linear.modules ++ quantize_fp8_swizzled.modules ++
    glu_quantize.modules ++ glu_bwd.modules ++
    gemm_bf16_sm80.modules ++ gemm_fp8_sm89.modules ++
    gemm_fp8_sm90.modules ++ gemm_fp8_sm100.modules ++ gemm_fp8_sm120.modules ++
    gemm_decode_sm90.modules ++ gemm_decode_sm100.modules ++ gemm_decode_sm120.modules ++
    gemm_decode_reduce.modules;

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

comptime {
    @setEvalBranchQuota(4_000_000);
    var names: []const []const u8 = &.{};
    for (modules) |module| {
        for (module.kernels) |kernel| {
            for (names) |name| {
                if (std.mem.eql(u8, name, kernel.name)) @compileError("two kernels are named " ++ name);
            }
            names = names ++ .{kernel.name};
        }
    }
}
