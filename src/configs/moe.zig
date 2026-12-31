const std = @import("std");
pub const device_spec = @import("device_spec.zig");
pub const kernel_abi = @import("kernel_abi.zig");
pub const smem_layout = @import("smem_layout.zig");
pub const tile_order = @import("tile_order.zig");

const ops = device_spec;
const gemm_cfg = @import("gemm.zig");
pub const gemm_bf16_sm80 = gemm_cfg.gemm_bf16_sm80;
pub const gemm_fp8_sm89 = gemm_cfg.gemm_fp8_sm89;
pub const gemm_fp8_sm120 = gemm_cfg.gemm_fp8_sm120;
pub const GroupedBf16 = struct {
    a: [*]const u16,
    gate: [*]const u16,
    up: [*]const u16,
    offsets: [*]const u32,
    out: [*]@Vector(4, u32),
    gate_stride: u64,
    up_stride: u64,
    a_stride: u32,
    b_stride: u32,
    out_stride: u32,
    experts: u32,
    n: u32,
    k: u32,
    limit: f32,
};
pub fn GroupedMxfp8(comptime gated: bool) type {
    return struct {
        a: [*]const u8,
        gate: [*]const u8,
        up: [*]const u8,
        offsets: [*]const u32,
        out: if (gated) [*]align(16) u8 else [*]@Vector(4, u32),
        sa: [*]align(16) const u8,
        sg: [*]align(16) const u8,
        su: [*]align(16) const u8,
        scales: if (gated) [*]align(16) u8 else [*]allowzero align(16) u8,
        gate_stride: u64,
        up_stride: u64,
        sg_stride: u64,
        su_stride: u64,
        a_stride: u32,
        b_stride: u32,
        out_stride: u32,
        experts: u32,
        m: u32,
        n: u32,
        k: u32,
        hidden: u32,
        limit: f32,
    };
}
pub const GroupedMxfp8Host = kernel_abi.HostArgs(GroupedMxfp8(false));
pub const GroupedMxfp8Sm120 = struct {
    a_map: kernel_abi.TensorMap,
    b_map: kernel_abi.TensorMap,
    offsets: [*]const u32,
    out: [*]align(16) u16,
    scale_a: [*]align(16) const u32,
    scale_b: [*]align(16) const u32,
    scale_b_stride: u64,
    out_stride: u32,
    experts: u32,
    m: u32,
    n: u32,
    weight_n: u32,
    k: u32,
    panel: u32,
};
pub const GroupedMxfp8GluSm120 = struct {
    a_map: kernel_abi.TensorMap,
    gate_map: kernel_abi.TensorMap,
    up_map: kernel_abi.TensorMap,
    offsets: [*]const u32,
    out: [*]align(16) u8,
    scales_out: [*]align(16) u8,
    scale_a: [*]align(16) const u32,
    scale_gate: [*]align(16) const u32,
    scale_up: [*]align(16) const u32,
    scale_gate_stride: u64,
    scale_up_stride: u64,
    experts: u32,
    m: u32,
    n: u32,
    hidden: u32,
    k: u32,
    limit: f32,
    panel: u32,
};
pub const SelectExperts = struct {
    logits: [*]const f32,
    bias: [*]allowzero const f32,
    bias_rows: [*]allowzero const u32,
    expert_scale: [*]allowzero const f32,
    expert_ids: [*]u32,
    combine_weights: [*]f32,
    tokens: u32,
    experts: u32,
    k: u32,
    groups: u32,
    keep: u32,
    rows: u32,
    route_scale: f32,
    eps: f32,
};
pub const SortRouting = struct {
    expert_ids: [*]const u32,
    combine_weights: [*]const u32,
    bias_rows: [*]allowzero const u32,
    padded_order: [*]u32,
    padded_offsets: [*]u32,
    gather_index: [*]u32,
    padded_to_src: [*]u32,
    combine_sorted: [*]u32,
    counts: [*]u32,
    row_counts: [*]allowzero u32,
    workspace: [*]allowzero u32,
    pairs: u32,
    experts: u32,
    k: u32,
    rows: u32,
    alignment: u32,
    start: i32,
    capacity: u32,
    tiles: u32,
};
pub const DispatchTokensBf16 = struct {
    x: [*]const @Vector(4, u32),
    padded_order: [*]const i32,
    padded_offsets: [*]const i32,
    out: [*]@Vector(4, u32),
    x_stride: u32,
    out_stride: u32,
    num_experts: u32,
    capacity: u32,
    cols: u32,
    top_k: u32,
};
pub const CombineTokensBf16 = struct {
    y: [*]const @Vector(4, u32),
    gather_index: [*]const i32,
    padded_to_src: [*]const i32,
    combine_sorted: [*]const f32,
    out: [*]@Vector(4, u32),
    y_stride: u32,
    out_stride: u32,
    tokens: u32,
    cols: u32,
    top_k: u32,
};
pub const DispatchTokensMxfp8 = struct {
    x: [*]const @Vector(4, u32),
    x_scale: [*]const u32,
    padded_order: [*]const i32,
    padded_offsets: [*]const i32,
    out: [*]@Vector(4, u32),
    out_scale: [*]@Vector(4, u32),
    x_stride: u32,
    out_stride: u32,
    num_experts: u32,
    capacity: u32,
    cols: u32,
    top_k: u32,
};
pub const router = struct {
    pub const ScoreMode = enum(i64) { softmax, softmax_renorm, sigmoid_renorm, sqrtsoftplus_renorm };
    pub const PadAlign = enum(i64) { unaligned = 1, align128 = 128 };
    pub const max_experts = 1024;
    pub const select_threads = 128;
    pub const tile = 256;
    pub const small_limit = 512;

    pub const Policy = struct {
        mode: ScoreMode,
        grouped: bool = false,

        pub fn Key(comptime self: Policy) type {
            return struct {
                pub const symbol = self.name();

                pub fn Body(comptime pkg: type) type {
                    return struct {
                        pub const run = pkg.Select(self).run;
                    };
                }
            };
        }
        pub fn name(comptime self: Policy) []const u8 {
            return "select_experts_" ++ @tagName(self.mode) ++ (if (self.grouped) "_group_top2_sum" else "");
        }
    };
    pub const policies = [_]Policy{
        .{ .mode = .softmax },
        .{ .mode = .softmax_renorm },
        .{ .mode = .sigmoid_renorm },
        .{ .mode = .sqrtsoftplus_renorm },
        .{ .mode = .sigmoid_renorm, .grouped = true },
    };
    pub const Stage = enum {
        small_cta,
        count_tiles,
        scan,
        scatter_stable,

        pub fn Key(comptime self: Stage) type {
            return struct {
                pub const symbol = self.name();

                pub fn Body(comptime pkg: type) type {
                    return struct {
                        pub const run = pkg.Sort(self).run;
                    };
                }
            };
        }
        pub fn name(comptime self: Stage) []const u8 {
            return "sort_routing_" ++ @tagName(self);
        }
    };
    pub const stages = [_]Stage{ .small_cta, .count_tiles, .scan, .scatter_stable };

    fn module(comptime op: []const u8, comptime specs: anytype, comptime kind: type, comptime threads: u32) ops.DeviceModule {
        var kernels: [specs.len]ops.KernelSpec = undefined;
        for (specs, 0..) |spec, i| {
            kernels[i] = .{ .Key = spec.Key(), .block = .required, .KernelAbi = kind, .launch = .{ .threads = threads } };
        }
        const final = kernels;
        return .{
            .name = op ++ "_sm80",

            .arch = 80,
            .targets = null,
            .package = .{ .name = "moe", .path = "src/kernels/moe/root.zig", .imports = &.{ops.hw} },
            .kernels = &final,
        };
    }

    pub const modules = [_]ops.DeviceModule{
        module("select_experts", policies, SelectExperts, select_threads),
        module("sort_routing", stages, SortRouting, tile),
    };
};
pub const moe = struct {
    pub const dispatch_bf16_threads: u32 = 256;
    pub const dispatch_mxfp8_threads: u32 = 256;
    pub const combine_bf16_threads: u32 = 32;

    pub const Kind = enum { dispatch_tokens_bf16, combine_tokens_bf16, dispatch_tokens_mxfp8, grouped_gemm_bf16, grouped_gemm_bf16_gated, grouped_gemm_mxfp8, grouped_gemm_mxfp8_glu_quantize };
    pub const Spec = struct {
        kind: Kind,
        activation: ops.GluActivation = .swiglu,
        pub fn Key(comptime s: Spec) type {
            return struct {
                pub const symbol = s.name();

                pub fn Body(comptime pkg: type) type {
                    return struct {
                        pub const run = switch (s.kind) {
                            .dispatch_tokens_bf16 => pkg.dispatchTokensBf16,
                            .dispatch_tokens_mxfp8 => pkg.dispatchTokensMxfp8,
                            .combine_tokens_bf16 => pkg.combineTokensBf16,
                            .grouped_gemm_bf16, .grouped_gemm_bf16_gated => pkg.TileBody(if (s.kind == .grouped_gemm_bf16) .store_bf16 else .gated, if (s.kind == .grouped_gemm_bf16) .none else if (s.activation == .swiglu) .silu else .gelu_tanh, bf_tile, true).groupedKernel,
                            else => pkg.Gemm(.{ .scaling = .mxfp8 }, if (s.kind == .grouped_gemm_mxfp8) .store else .glu, .{ .grouped = true, .glu_activation = s.activation }, mxTile(s.kind)).groupedKernel,
                        };
                    };
                }
            };
        }
        pub fn name(comptime s: Spec) []const u8 {
            return switch (s.kind) {
                .grouped_gemm_bf16_gated => "grouped_gemm_bf16_gated_" ++ s.activation.gateActivationName(),
                .grouped_gemm_mxfp8_glu_quantize => "grouped_gemm_mxfp8_glu_" ++ s.activation.gateActivationName() ++ "_quantize",
                else => @tagName(s.kind),
            };
        }
        pub fn KernelAbi(comptime s: Spec) type {
            return switch (s.kind) {
                .dispatch_tokens_bf16 => DispatchTokensBf16,
                .combine_tokens_bf16 => CombineTokensBf16,
                .dispatch_tokens_mxfp8 => DispatchTokensMxfp8,
                .grouped_gemm_bf16, .grouped_gemm_bf16_gated => GroupedBf16,
                .grouped_gemm_mxfp8 => GroupedMxfp8(false),
                .grouped_gemm_mxfp8_glu_quantize => GroupedMxfp8(true),
            };
        }
        pub fn arch(comptime s: Spec) u32 {
            return switch (s.kind) {
                .dispatch_tokens_mxfp8, .grouped_gemm_mxfp8, .grouped_gemm_mxfp8_glu_quantize => 89,
                else => 80,
            };
        }
        pub fn launch(comptime s: Spec) ops.LaunchMeta {
            return switch (s.kind) {
                .grouped_gemm_bf16, .grouped_gemm_bf16_gated => .{ .threads = bf_tile.threads(), .shared_bytes = bf_tile.sharedBytes(), .tile_m = 128, .tile_n = if (s.kind == .grouped_gemm_bf16) 128 else 64, .tile_k = 32 },
                .grouped_gemm_mxfp8, .grouped_gemm_mxfp8_glu_quantize => blk: {
                    const t = mxTile(s.kind);
                    break :blk .{ .threads = t.threads(), .shared_bytes = t.sharedBytes(.mxfp8), .tile_m = 128, .tile_n = 128, .tile_k = 128 };
                },
                .combine_tokens_bf16 => .{ .threads = combine_bf16_threads },
                .dispatch_tokens_bf16 => .{ .threads = dispatch_bf16_threads },
                .dispatch_tokens_mxfp8 => .{ .threads = dispatch_mxfp8_threads },
            };
        }
    };
    pub const bf_tile = gemm_bf16_sm80.tiling_128x128x32;
    pub fn mxTile(comptime kind: Kind) gemm_fp8_sm89.Tiling {
        return gemm_fp8_sm89.mxfp8_tilings[if (kind == .grouped_gemm_mxfp8) 1 else 0];
    }
    pub const specs = [_]Spec{
        .{ .kind = .dispatch_tokens_bf16 }, .{ .kind = .combine_tokens_bf16 },             .{ .kind = .dispatch_tokens_mxfp8 },
        .{ .kind = .grouped_gemm_bf16 },    .{ .kind = .grouped_gemm_bf16_gated },         .{ .kind = .grouped_gemm_bf16_gated, .activation = .geglu_tanh },
        .{ .kind = .grouped_gemm_mxfp8 },   .{ .kind = .grouped_gemm_mxfp8_glu_quantize }, .{ .kind = .grouped_gemm_mxfp8_glu_quantize, .activation = .geglu_tanh },
    };
    pub const modules: []const ops.DeviceModule = blk: {
        var list: [specs.len]ops.DeviceModule = undefined;
        for (specs, 0..) |spec, i| {
            const token = spec.launch().tile_m == 0;
            const sm = std.fmt.comptimePrint("sm{d}", .{spec.arch()});

            const kernel = ops.KernelSpec{ .Key = spec.Key(), .block = .required, .min_blocks = if (!token and spec.arch() == 89) 1 else null, .KernelAbi = spec.KernelAbi(), .launch = spec.launch() };
            const pkg = switch (spec.kind) {
                .dispatch_tokens_bf16, .combine_tokens_bf16, .dispatch_tokens_mxfp8 => ops.DeviceImport{
                    .name = "moe",
                    .path = "src/kernels/moe/root.zig",
                    .imports = &.{ops.hw},
                },
                .grouped_gemm_bf16, .grouped_gemm_bf16_gated => gemm_cfg.bf16_sm80,
                .grouped_gemm_mxfp8, .grouped_gemm_mxfp8_glu_quantize => gemm_cfg.fp8_sm89,
            };
            list[i] = .{
                .name = spec.name() ++ "_" ++ sm,

                .arch = spec.arch(),
                .targets = null,
                .package = pkg,

                .kernels = &.{kernel},
            };
        }
        const final = list;
        break :blk &final;
    };
};
pub const sm120 = struct {
    const Tile = gemm_fp8_sm120.Tile;

    pub const store_wide: Tile = .{ .m = 128, .n = 256, .stages = 2, .producer_warp = true };
    pub const store_tiles = [_]Tile{ gemm_fp8_sm120.square, store_wide };
    pub const store_wide_producer_warps: u32 = 4;
    pub const store_wide_producer_registers: u32 = 40;
    pub const store_wide_consumer_registers: u32 = 232;
    pub const glu_tile = gemm_fp8_sm120.dense_wide;
    pub const glu_activations = [_]ops.GluActivation{ .swiglu, .geglu_tanh };

    pub fn storeThreads(comptime tile: Tile) u32 {
        if (tile.n > 128 and tile.producer_warp) {
            return (gemm_fp8_sm120.consumer_warps + store_wide_producer_warps) * 32;
        }
        return tile.threads();
    }

    pub fn storeMaxRegisters(comptime tile: Tile) ?u32 {
        if (tile.n > 128 and tile.producer_warp) {
            return 65536 / storeThreads(tile) / 8 * 8;
        }
        return null;
    }

    const segments = ops.DeviceImport{
        .name = "segments",
        .path = "src/kernels/gemm/mma_sync/segments.zig",
    };

    pub const store_package = ops.DeviceImport{
        .name = "grouped_gemm_mxfp8_sm120",
        .path = "src/kernels/gemm/sm120/grouped_gemm_mxfp8_sm120.zig",
        .imports = &.{ ops.hw, ops.hw_fp8, ops.async_hw, ops.mma120, gemm_cfg.quad_transpose, segments },
    };

    pub const glu_package = ops.DeviceImport{
        .name = "grouped_gemm_mxfp8_glu_sm120",
        .path = "src/kernels/gemm/sm120/grouped_gemm_mxfp8_glu_sm120.zig",
        .imports = &.{ ops.hw, ops.hw_fp8, ops.async_hw, ops.mma120, gemm_cfg.quad_transpose, ops.glu, segments },
    };

    pub fn storeKernelName(comptime tile: Tile) []const u8 {
        return std.fmt.comptimePrint("grouped_gemm_mxfp8_sm120_{d}x{d}x{d}", .{
            tile.m,
            tile.n,
            tile.k,
        });
    }

    pub fn StoreKey(comptime tile: Tile) type {
        return struct {
            pub const symbol = storeKernelName(tile);

            pub fn Body(comptime pkg: type) type {
                return struct {
                    pub const run = pkg.GroupedStore(tile).kernelStore;
                };
            }
        };
    }

    pub fn gluKernelName(comptime act: ops.GluActivation) []const u8 {
        return std.fmt.comptimePrint("grouped_gemm_mxfp8_glu_{s}_quantize_sm120_{d}x{d}x{d}", .{
            act.gateActivationName(),
            glu_tile.m,
            glu_tile.n,
            glu_tile.k,
        });
    }

    pub fn GluKey(comptime act: ops.GluActivation) type {
        return struct {
            pub const symbol = gluKernelName(act);

            pub fn Body(comptime pkg: type) type {
                const activation = if (act == .swiglu) .swiglu else .geglu_tanh;
                return struct {
                    pub const run = pkg.GroupedGlu(glu_tile, activation).kernelGlu;
                };
            }
        };
    }

    fn launchMeta(comptime tile: Tile, comptime glu: bool) ops.LaunchMeta {
        return .{
            .threads = if (glu) tile.threads() else storeThreads(tile),
            .shared_bytes = tile.sharedBytes(),
            .tile_m = tile.m,
            .tile_n = if (glu) tile.n / 2 else tile.n,
            .tile_k = tile.k,
            .stages = tile.stages,
            .warp_m = tile.m / tile.warps_m,
            .warp_n = tile.n / tile.warps_n,
        };
    }

    const store_kernels: []const ops.KernelSpec = blk: {
        var list: [store_tiles.len]ops.KernelSpec = undefined;
        for (store_tiles, 0..) |tile, i| {
            list[i] = .{
                .Key = StoreKey(tile),
                .block = .required,
                .max_registers = storeMaxRegisters(tile),
                .KernelAbi = GroupedMxfp8Sm120,
                .launch = launchMeta(tile, false),
            };
        }
        const final = list;
        break :blk &final;
    };

    const glu_kernels: []const ops.KernelSpec = blk: {
        var list: [glu_activations.len]ops.KernelSpec = undefined;
        for (glu_activations, 0..) |act, i| {
            list[i] = .{
                .Key = GluKey(act),
                .block = .required,
                .max_registers = glu_tile.entryMaxRegisters(),
                .KernelAbi = GroupedMxfp8GluSm120,
                .launch = launchMeta(glu_tile, true),
            };
        }
        const final = list;
        break :blk &final;
    };

    pub const modules: []const ops.DeviceModule = &.{
        .{
            .name = "grouped_gemm_mxfp8_sm120",
            .package = store_package,
            .arch = 120,
            .targets = &.{"sm_120f"},
            .kernels = store_kernels,
        },
        .{
            .name = "grouped_gemm_mxfp8_glu_quantize_sm120",
            .package = glu_package,
            .arch = 120,
            .targets = &.{"sm_120f"},
            .kernels = glu_kernels,
        },
    };
};
pub const modules: []const ops.DeviceModule = &router.modules ++ moe.modules ++ sm120.modules;

comptime {
    std.debug.assert(kernel_abi.pointerAlign(GroupedMxfp8(true), "out") == 16);
    std.debug.assert(kernel_abi.pointerAlign(GroupedMxfp8Sm120, "out") == 16);
    std.debug.assert(kernel_abi.pointerAlign(GroupedMxfp8Sm120, "scale_a") == 16);
    std.debug.assert(kernel_abi.pointerAlign(GroupedMxfp8Sm120, "scale_b") == 16);
    std.debug.assert(kernel_abi.pointerAlign(GroupedMxfp8GluSm120, "out") == 16);
    std.debug.assert(kernel_abi.pointerAlign(GroupedMxfp8GluSm120, "scales_out") == 16);
    std.debug.assert(kernel_abi.pointerAlign(GroupedMxfp8GluSm120, "scale_a") == 16);
    std.debug.assert(kernel_abi.pointerAlign(GroupedMxfp8GluSm120, "scale_gate") == 16);
    std.debug.assert(kernel_abi.pointerAlign(GroupedMxfp8GluSm120, "scale_up") == 16);
}
