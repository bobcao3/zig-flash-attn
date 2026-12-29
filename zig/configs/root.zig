pub const profiling: bool = if (@hasDecl(@import("root"), "dependencies"))
    false
else
    @import("profiling_opts").profiling;

pub const swizzle = @import("swizzle.zig");
pub const policy = @import("policy.zig");
pub const sm80 = @import("attn/sm80.zig");
pub const sm90 = @import("attn/sm90.zig");
pub const sm100 = @import("attn/sm100.zig");
pub const sm120 = @import("attn/sm120.zig");
pub const inter_sequence = @import("attn/inter_sequence.zig");
pub const attn = @import("attn/root.zig");
pub const kernel_abi = @import("kernel_abi.zig");
pub const device_module = @import("device_module.zig");
pub const raster = @import("raster.zig");
pub const catalog = @import("catalog.zig");
pub const moe = @import("moe.zig");
pub const elementwise = @import("elementwise.zig");
pub const norm = @import("norm.zig");
pub const quantize = @import("quantize.zig");
pub const activations = @import("activations.zig");
pub const gemm = @import("gemm/root.zig");
pub const conv = @import("conv/root.zig");

pub const warps_per_warp_group = swizzle.warps_per_warp_group;
pub const registers_per_cta = swizzle.registers_per_cta;
pub const head_dims = swizzle.head_dims;
pub const chunk_bytes = swizzle.chunk_bytes;
pub const chunk_elements = swizzle.chunk_elements;
pub const element_bytes = swizzle.element_bytes;
pub const maxRegistersPerThread = swizzle.maxRegistersPerThread;
pub const rowSwizzleBytes = swizzle.rowSwizzleBytes;
pub const pitchChunks = swizzle.pitchChunks;
pub const swizzleBytes = swizzle.swizzleBytes;
pub const wgmmaSwizzleBytes = swizzle.wgmmaSwizzleBytes;
pub const boxChunks = swizzle.boxChunks;

pub const SchedulingMode = policy.SchedulingMode;
pub const Mask = policy.Mask;
pub const BlockOrder = policy.BlockOrder;
pub const Ex2EmulationPlacement = policy.Ex2EmulationPlacement;
pub const Inputs = policy.Inputs;
pub const SequenceLimits = policy.SequenceLimits;
pub const Specialization = policy.Specialization;
pub const Variant = policy.Variant;
pub const Variants = policy.Variants;
pub const L2SwizzleRule = policy.L2SwizzleRule;
pub const L2SwizzlePolicy = policy.L2SwizzlePolicy;
pub const inter_sequence_head_dims = policy.inter_sequence_head_dims;
pub const inter_sequence_splits = policy.inter_sequence_splits;

pub const Sm80BwdSchedule = sm80.Sm80BwdSchedule;
pub const Sm80FwdTiling = sm80.Sm80FwdTiling;
pub const Sm80BwdTiling = sm80.Sm80BwdTiling;
pub const forwardSm80 = sm80.forwardSm80;
pub const forwardSm80SmallTiles = sm80.forwardSm80SmallTiles;
pub const forwardSm80Variants = sm80.forwardSm80Variants;
pub const backwardSm80 = sm80.backwardSm80;
pub const backwardSm80SmallTiles = sm80.backwardSm80SmallTiles;
pub const backwardSm80Variants = sm80.backwardSm80Variants;

pub const backwardSm120 = sm120.backwardSm120;
pub const backwardSm120Variants = sm120.backwardSm120Variants;
pub const forwardSm120Variants = sm120.forwardSm120Variants;

pub const registerRequirements = sm90.registerRequirements;
pub const Sm90FwdTiling = sm90.Sm90FwdTiling;
pub const Sm90BwdTiling = sm90.Sm90BwdTiling;
pub const forwardSm90 = sm90.forwardSm90;
pub const forwardSm90Bounded = sm90.forwardSm90Bounded;
pub const forwardSm90Variants = sm90.forwardSm90Variants;
pub const backwardSm90 = sm90.backwardSm90;
pub const backwardSm90Variants = sm90.backwardSm90Variants;

pub const Sm100FwdTiling = sm100.Sm100FwdTiling;
pub const Sm100BwdTiling = sm100.Sm100BwdTiling;
pub const forwardSm100 = sm100.forwardSm100;
pub const forwardSm100OneQueryStage = sm100.forwardSm100OneQueryStage;
pub const forwardSm100Bounded = sm100.forwardSm100Bounded;
pub const forwardSm100Variants = sm100.forwardSm100Variants;
pub const backwardSm100 = sm100.backwardSm100;
pub const backwardSm100Variants = sm100.backwardSm100Variants;

pub const inter_sequence_persistent = inter_sequence.inter_sequence_persistent;
pub const PersistentTiling = inter_sequence.PersistentTiling;
pub const inter_sequence_sm120 = inter_sequence.inter_sequence_sm120;
pub const PersistentSm120Tiling = inter_sequence.PersistentSm120Tiling;
pub const inter_sequence_sm90 = inter_sequence.inter_sequence_sm90;
pub const PersistentSm90Tiling = inter_sequence.PersistentSm90Tiling;
pub const inter_sequence_sm100 = inter_sequence.inter_sequence_sm100;
pub const PersistentSm100Tiling = inter_sequence.PersistentSm100Tiling;

pub const KernelFamily = attn.KernelFamily;
pub const Source = attn.Source;
pub const Launch = attn.Launch;
pub const variants = attn.variants;
pub const launch = attn.launch;
