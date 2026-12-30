//! Pure leaf kernel declaration types, target-selection policy, and runtime build records.
//! Zero catalog, inventory, or family imports.

const std = @import("std");
const kernel_abi = @import("kernel_abi.zig");

pub const sm = if (@import("builtin").cpu.arch.isNvptx()) std.nvptx.gpu.sm else 0;
pub const packed_float = sm == 100 or sm == 103 or sm == 110;
pub const TensorMap = kernel_abi.TensorMap;

pub const ScaleFormat = enum { f32, e8m0 };
pub const Activation = enum(u32) { none, silu, gelu_tanh, gelu };
pub const Fp8Format = enum(i64) {
    mxfp8 = 0,
    fp8_block128_e8m0 = 1,
    fp8_block128_f32 = 2,
    fp8_rowwise = 3,
};
pub const GluActivation = enum(i64) {
    swiglu = 0,
    geglu_tanh = 1,

    /// Canonical gate activation token for dataflow-ordered kernel names (`_glu_silu_quantize`,
    /// `_glu_gelu_tanh_quantize`), avoiding `_glu` + `_swiglu` stutter.
    pub fn gateActivationName(comptime self: GluActivation) []const u8 {
        return switch (self) {
            .swiglu => "silu",
            .geglu_tanh => "gelu_tanh",
        };
    }
};

pub const SwizzledFp8Element = enum { bf16, f32 };
pub const swizzled_chunk_values: u32 = 16;

pub const LaunchMeta = struct {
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

pub fn ptxTarget(arch: u32) []const u8 {
    return switch (arch) {
        80 => "sm_80",
        89 => "sm_89",
        90 => "sm_90",
        100 => "sm_100",
        120 => "sm_120",
        else => @panic("unsupported architecture"),
    };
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
pub fn ptxCpuFor(arch: u32, explicit_targets: bool, target: []const u8) []const u8 {
    if (explicit_targets) return target;
    if (isPtxTarget(target)) return ptxTarget(arch);
    inline for (.{
        .{ 89, "sm_89" },
        .{ 90, "sm_90" },
        .{ 90, "sm_90a" },
        .{ 100, "sm_100" },
        .{ 100, "sm_100f" },
        .{ 120, "sm_120" },
        .{ 120, "sm_120f" },
    }) |entry| {
        if (std.mem.eql(u8, target, entry[1]) and arch < entry[0]) return entry[1];
    }
    return ptxTarget(arch);
}

pub fn ptxCpu(module: DeviceModule, target: []const u8) []const u8 {
    return ptxCpuFor(module.arch, module.targets != null, target);
}

/// `build.zig` installs the PTX for this CPU as `ptx/<module name>.ptx`.
pub fn ownCpu(module: DeviceModule) []const u8 {
    return if (module.targets) |targets| targets[0] else ptxTarget(module.arch);
}

/// All cubin/PTX targets accepted via `-Dsm` for this module.
pub fn cubinTargetsFor(arch: u32, targets: ?[]const []const u8) []const []const u8 {
    return targets orelse switch (arch) {
        80 => &.{ "sm_80", "sm_86", "sm_89", "sm_90", "sm_90a", "sm_100", "sm_100f", "sm_120", "sm_120f", "ptx_80" },
        89 => &.{ "sm_89", "sm_90", "sm_90a", "sm_100", "sm_100f", "sm_120", "sm_120f" },
        else => @panic("unsupported architecture"),
    };
}

pub fn cubinTargets(module: DeviceModule) []const []const u8 {
    return cubinTargetsFor(module.arch, module.targets);
}

/// A build without `-Dsm` assembles these targets of `cubinTargets`.
pub fn defaultTargetsFor(arch: u32, targets: ?[]const []const u8) []const []const u8 {
    return targets orelse switch (arch) {
        80 => &.{ "sm_80", "sm_89", "sm_90", "sm_100f", "sm_120f", "ptx_80" },
        89 => &.{ "sm_89", "sm_90", "sm_100f", "sm_120f" },
        else => @panic("unsupported architecture"),
    };
}

pub fn defaultTargets(module: DeviceModule) []const []const u8 {
    return defaultTargetsFor(module.arch, module.targets);
}

pub const max_kernels_per_module: usize = 16;

pub const BlockPolicy = enum { required, maximum, unspecified };

pub const KernelSpec = struct {
    Key: type,
    KernelAbi: type,
    launch: LaunchMeta,
    block: BlockPolicy,
    max_registers: ?u32 = null,
    min_blocks: ?u32 = null,
    cluster: ?u32 = null,

    pub fn options(comptime k: KernelSpec) std.lang.CallingConvention.NvptxKernelOptions {
        var result: std.lang.CallingConvention.NvptxKernelOptions = .{
            .max_registers_per_work_item = k.max_registers,
            .min_work_groups_per_sm = k.min_blocks,
        };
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

pub const hw = DeviceImport{ .name = "hw_base", .path = "src/hw/base/root.zig" };
pub const hw_fp8 = DeviceImport{ .name = "hw_fp8", .path = "src/hw/base/fp8.zig", .imports = &.{hw} };
pub const async_hw = DeviceImport{ .name = "hw_async", .path = "src/hw/async/root.zig", .imports = &.{hw} };
pub const wgmma = DeviceImport{ .name = "hw_wgmma", .path = "src/hw/wgmma/root.zig" };
pub const tcgen05 = DeviceImport{ .name = "hw_tcgen05", .path = "src/hw/tcgen05/root.zig", .imports = &.{hw} };
pub const mma120 = DeviceImport{ .name = "hw_mma_sm120", .path = "src/hw/mma_sm120/mma_sm120.zig" };

pub const pointwise = DeviceImport{ .name = "pointwise", .path = "src/kernels/activations/pointwise.zig", .imports = &.{hw} };
pub const glu = DeviceImport{ .name = "glu", .path = "src/kernels/activations/glu.zig", .imports = &.{hw} };
pub const qk_rms_norm_rope = DeviceImport{ .name = "qk_rms_norm_rope", .path = "src/kernels/norm/qk_rms_norm_rope.zig", .imports = &.{hw} };

pub const DeviceModule = struct {
    name: []const u8,
    package: DeviceImport,
    arch: u32,
    targets: ?[]const []const u8 = null,
    kernels: []const KernelSpec,
};

pub const Image = struct {
    target: []const u8,
    cpu: []const u8,
    is_ptx: bool,
};

pub const BuildKernel = struct {
    symbol: []const u8,
    launch: LaunchMeta,
};

pub const AttnBuildInfo = struct {
    source: []const u8,
    head_dim: u32,
    variant_index: usize,
    launch_index: usize,
};

pub const BuildModule = struct {
    name: []const u8,
    family: []const u8,
    config_source: []const u8,
    package: DeviceImport,
    arch: u32,
    own_cpu: []const u8,
    fixed_ptx_cpu: ?[]const u8 = null,
    explicit_targets: bool = false,
    cubin_targets: []const []const u8,
    default_targets: []const []const u8,
    kernels: []const BuildKernel,
    attn: ?AttnBuildInfo = null,

    pub fn ptxCpu(self: BuildModule, target: []const u8) []const u8 {
        if (self.fixed_ptx_cpu) |cpu| return cpu;
        return ptxCpuFor(self.arch, self.explicit_targets, target);
    }

    pub fn selectImages(
        self: BuildModule,
        allocator: std.mem.Allocator,
        filter: ?[]const []const u8,
    ) []const Image {
        const candidates = if (filter == null) self.default_targets else self.cubin_targets;
        var out: std.ArrayList(Image) = .empty;
        for (candidates) |target| {
            if (filter) |names| {
                const matched = for (names) |candidate| {
                    if (std.mem.eql(u8, candidate, target)) break true;
                } else false;
                if (!matched) continue;
            }
            out.append(allocator, .{
                .target = target,
                .cpu = self.ptxCpu(target),
                .is_ptx = isPtxTarget(target),
            }) catch @panic("OOM");
        }
        return out.items;
    }
};

pub fn select(comptime modules: []const DeviceModule, comptime name: []const u8) DeviceModule {
    for (modules) |m| {
        if (std.mem.eql(u8, m.name, name)) return m;
    }
    @compileError("unknown device module " ++ name);
}

pub fn validateLocal(comptime m: DeviceModule) void {
    if (m.kernels.len == 0) @compileError("empty device module " ++ m.name);
    if (m.kernels.len > max_kernels_per_module) @compileError("more than 16 kernels in module " ++ m.name);
    for (m.kernels, 0..) |k, j| {
        if (k.block != .unspecified and k.launch.threads == 0) {
            @compileError("zero threads for explicit block policy in " ++ m.name);
        }
        kernel_abi.validate(k.KernelAbi);
        for (m.kernels[0..j]) |other| {
            if (k.Key == other.Key) @compileError("duplicate specialization key");
            if (std.mem.eql(u8, k.Key.symbol, other.Key.symbol)) @compileError("duplicate kernel symbol");
        }
    }
}
