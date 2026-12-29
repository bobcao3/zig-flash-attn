const std = @import("std");
const wire = @import("wire.zig");
const catalog = @import("catalog.zig");
pub const sm = if (@import("builtin").cpu.arch.isNvptx()) std.nvptx.gpu.sm else 0;
pub const packed_float = sm == 100 or sm == 103 or sm == 110;
pub const TensorMap = wire.TensorMap;
pub const raster = @import("raster.zig");
pub const moe_family = catalog.configFor("moe");
pub const elementwise = catalog.configFor("elementwise");
pub const norm = catalog.configFor("norm");
pub const quantize = catalog.configFor("quantize");
pub const activations = catalog.configFor("activations");
pub const gemm = catalog.configFor("gemm");
pub const router = moe_family.router;
pub const moe = moe_family.moe;
pub const axpby = elementwise.axpby;
pub const randn = elementwise.randn;
pub const rms_norm = norm.rms_norm;
pub const rms_norm_varlen = norm.rms_norm_varlen;
pub const qk_rms_norm_rope = norm.qk_rms_norm_rope;
pub const quantize_fp8_linear = quantize.quantize_fp8_linear;
pub const quantize_fp8_swizzled = quantize.quantize_fp8_swizzled;
pub const glu_quantize = activations.glu_quantize;
pub const glu_bwd = activations.glu_bwd;
pub const gemm_bf16_sm80 = gemm.gemm_bf16_sm80;
pub const gemm_fp8_sm89 = gemm.gemm_fp8_sm89;
pub const gemm_fp8_sm90 = gemm.gemm_fp8_sm90;
pub const gemm_fp8_sm100 = gemm.gemm_fp8_sm100;
pub const gemm_fp8_sm120 = gemm.gemm_fp8_sm120;
pub const gemm_decode_sm90 = gemm.gemm_decode_sm90;
pub const gemm_decode_sm100 = gemm.gemm_decode_sm100;
pub const gemm_decode_sm120 = gemm.gemm_decode_sm120;
pub const gemm_decode_reduce = gemm.gemm_decode_reduce;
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
pub fn ptxCpu(comptime module: DeviceModule, target: []const u8) []const u8 {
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
pub fn ownCpu(comptime module: DeviceModule) []const u8 {
    return if (module.targets) |targets| targets[0] else comptime ptxTarget(module.arch);
}

/// All cubin/PTX targets accepted via `-Dsm` for this module.
pub fn cubinTargets(comptime module: DeviceModule) []const []const u8 {
    return module.targets orelse switch (module.arch) {
        80 => &.{ "sm_80", "sm_86", "sm_89", "sm_90", "sm_90a", "sm_100", "sm_100f", "sm_120", "sm_120f", "ptx_80" },
        89 => &.{ "sm_89", "sm_90", "sm_90a", "sm_100", "sm_100f", "sm_120", "sm_120f" },
        else => @compileError("unsupported architecture"),
    };
}

/// A build without `-Dsm` assembles these targets of `cubinTargets`.
pub fn defaultTargets(comptime module: DeviceModule) []const []const u8 {
    return module.targets orelse switch (module.arch) {
        80 => &.{ "sm_80", "sm_89", "sm_90", "sm_100f", "sm_120f", "ptx_80" },
        89 => &.{ "sm_89", "sm_90", "sm_100f", "sm_120f" },
        else => @compileError("unsupported architecture"),
    };
}

pub const max_kernels_per_module: usize = 16;

pub const BlockPolicy = enum { required, maximum, unspecified };
pub const KernelSpec = struct {
    Key: type,
    Contract: type,
    launch: Launch,
    block: BlockPolicy,
    max_registers: ?u32 = null,
    min_blocks: ?u32 = null,
    cluster: ?u32 = null,

    pub fn options(comptime k: KernelSpec) std.lang.CallingConvention.NvptxKernelOptions {
        var result: std.lang.CallingConvention.NvptxKernelOptions = .{ .max_registers_per_work_item = k.max_registers, .min_work_groups_per_sm = k.min_blocks };
        switch (k.block) {
            .required => result.required_work_group_size = .{ .x = k.launch.threads },
            .maximum => result.max_work_group_size = .{ .x = k.launch.threads },
            .unspecified => {},
        }
        if (k.cluster) |x| result.cluster_size = .{ .x = x };
        return result;
    }
};

pub const DeviceImport = struct {
    name: []const u8,
    path: []const u8,
    imports: []const DeviceImport = &.{},
};
pub const hw = DeviceImport{ .name = "hw_base", .path = "zig/hw/base/root.zig" };
pub const async_hw = DeviceImport{ .name = "hw_async", .path = "zig/hw/async/root.zig", .imports = &.{hw} };
pub const wgmma = DeviceImport{ .name = "hw_wgmma", .path = "zig/hw/wgmma/root.zig" };
pub const tcgen05 = DeviceImport{ .name = "hw_tcgen05", .path = "zig/hw/tcgen05/root.zig", .imports = &.{hw} };
pub const mma120 = DeviceImport{ .name = "hw_mma_sm120", .path = "zig/hw/mma_sm120/mma_sm120.zig" };
pub const DeviceModule = struct {
    name: []const u8,
    package: DeviceImport,
    attention: ?@import("attn/root.zig").Instance = null,
    arch: u32,
    targets: ?[]const []const u8 = null,
    kernels: []const KernelSpec,
};

pub fn validate(comptime ms: []const DeviceModule) void {
    @setEvalBranchQuota(80_000_000);
    for (ms, 0..) |m, i| {
        if (m.kernels.len == 0) @compileError("empty device module " ++ m.name);
        if (m.kernels.len > max_kernels_per_module) @compileError("more than 16 kernels in module " ++ m.name);
        for (ms[0..i]) |prev| if (std.mem.eql(u8, m.name, prev.name)) @compileError("duplicate device module");
        for (m.kernels, 0..) |k, j| {
            if (k.block != .unspecified and k.launch.threads == 0) @compileError("zero threads for explicit block policy in " ++ m.name);
            wire.validate(k.Contract);
            for (ms[0 .. i + 1], 0..) |p, h| {
                for (p.kernels[0..if (h == i) j else p.kernels.len]) |other| {
                    if (k.Key == other.Key) @compileError("duplicate specialization key");
                    if ((h == i or (p.attention == null and m.attention == null)) and std.mem.eql(u8, k.Key.symbol, other.Key.symbol)) @compileError("duplicate kernel symbol");
                }
            }
        }
    }
}

pub const modules = catalog.modules;

/// The enum values are global kernel IDs. A slot can only name an entry
/// whose physical contract matches C, even when symbols repeat across cubins.
pub fn Slots(comptime C: type) type {
    comptime {
        @setEvalBranchQuota(4_000_000);
        var count: usize = 0;
        for (modules) |m| for (m.kernels) |k| {
            if (k.Contract == C) count += 1;
        };
        var names: [count][]const u8 = undefined;
        var values: [count]u16 = undefined;
        var i: usize = 0;
        var id: u16 = 0;
        for (modules) |m| for (m.kernels) |k| {
            if (k.Contract == C) {
                names[i] = m.name ++ "." ++ k.Key.symbol;
                values[i] = id;
                i += 1;
            }
            id += 1;
        };
        return @Enum(u16, .exhaustive, &names, &values);
    }
}

pub fn byId(comptime id: u16) KernelSpec {
    var base: usize = 0;
    for (modules) |m| {
        if (id < base + m.kernels.len) return m.kernels[id - base];
        base += m.kernels.len;
    }
    unreachable;
}
pub fn ContractOf(comptime S: type) type {
    comptime {
        const C = byId(@backingInt(std.enums.values(S)[0])).Contract;
        if (S != Slots(C)) @compileError("invalid kernel slot");
        return C;
    }
}
fn index(comptime Key: type) u16 {
    @setEvalBranchQuota(4_000_000);
    var i: u16 = 0;
    for (modules) |m| for (m.kernels) |k| {
        if (k.Key == Key) return i;
        i += 1;
    };
    @compileError("absent specialization key");
}
pub fn slot(comptime Key: type) Slots(byId(index(Key)).Contract) {
    return @fromBackingInt(@intCast(comptime index(Key)));
}
