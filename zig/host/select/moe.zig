const std = @import("std");
const ops = @import("configs").ops;
const types = @import("types.zig");

pub const Activation = enum(i64) { silu, gelu_tanh };
pub const GluActivation = enum(i64) { swiglu, geglu_tanh };
pub fn Plan(comptime kind: ops.moe.Kind) type {
    const Args = (ops.moe.Spec{ .kind = kind }).abiKind().Struct();
    return struct {
        kernel: types.Kernel(Args),
        launch: types.LaunchConfig,
    };
}

pub fn validateClamp(gelu: bool, limit: f64) !void {
    if (!(limit > 0) or (gelu and !std.math.isPositiveInf(limit))) return error.InvalidClamp;
}

pub fn select(dev: types.DeviceInfo, comptime kind: ops.moe.Kind, act: ops.GluActivation, rows: u64, columns: u64, experts: u64) !Plan(kind) {
    const gen = dev.smGen() orelse return error.UnsupportedArch;
    inline for (ops.moe.specs) |spec| {
        if (comptime spec.kind == kind) {
            if (spec.activation == act) {
                if (dev.sm_arch < spec.arch()) return error.UnsupportedArch;
                const l = comptime spec.launch();
                if (l.shared_bytes > dev.max_shared_mem_optin) return error.InsufficientSharedMemory;
                if (rows > std.math.maxInt(i32) or columns > std.math.maxInt(i32) or experts > std.math.maxInt(i32)) return error.ShapeOverflow;
                const grid: [3]u32 = switch (kind) {
                    .dispatch_tokens_bf16 => .{ @intCast(rows), 1, 1 },
                    .combine_tokens_bf16 => blk: {
                        const chunks = columns / 8;
                        const gy = types.ceilDiv(chunks, ops.moe.combine_bf16_threads);
                        if (gy > std.math.maxInt(u16)) return error.GridDimOverflow;
                        break :blk .{ @intCast(rows), @intCast(gy), 1 };
                    },
                    .dispatch_tokens_mxfp8 => blk: {
                        const scale_ctas = types.ceilDiv(rows, 128);
                        const total = rows + scale_ctas;
                        if (total > std.math.maxInt(i32)) return error.GridDimOverflow;
                        break :blk .{ @intCast(total), 1, 1 };
                    },
                    .grouped_gemm_bf16, .grouped_gemm_bf16_gated, .grouped_gemm_mxfp8, .grouped_gemm_mxfp8_glu_quantize => blk: {
                        const tiles = if (spec.arch() == 80) rows / 128 + experts else types.ceilDiv(rows, 128);
                        const gx = tiles * types.ceilDiv(columns, l.tile_n);
                        if (gx > std.math.maxInt(i32)) return error.GridDimOverflow;
                        break :blk .{ @intCast(gx), 1, 1 };
                    },
                };
                return .{
                    .kernel = types.kernel(.moe, spec.name()),
                    .launch = .{
                        .grid = grid,
                        .block = .{ l.threads, 1, 1 },
                        .shared_bytes = l.shared_bytes,
                        .pdl = gen.resources().has_pdl,
                    },
                };
            }
        }
    }
    return error.UnsupportedActivation;
}

const router = ops.router;

fn RouterPlan(comptime Abi: type) type {
    return struct {
        kernel: types.Kernel(Abi),
        launch: types.LaunchConfig,
    };
}
fn routerPlan(dev: types.DeviceInfo, kernel: anytype, blocks: u64) !RouterPlan(@TypeOf(kernel).Abi) {
    const gen = dev.smGen() orelse return error.UnsupportedArch;
    if (blocks > std.math.maxInt(i32)) return error.GridDimOverflow;
    return .{
        .kernel = kernel,
        .launch = .{
            .grid = .{ @intCast(blocks), 1, 1 },
            .block = .{ kernel.launch().threads, 1, 1 },
            .pdl = gen.resources().has_pdl,
        },
    };
}

pub fn selectExperts(dev: types.DeviceInfo, tokens: u64, experts: u64, mode: router.ScoreMode, grouped: bool) !RouterPlan(ops.abi.SelectExperts) {
    inline for (router.policies) |policy| {
        if (mode == policy.mode and grouped == policy.grouped) {
            const blocks = if (!grouped and experts <= 32) types.ceilDiv(tokens, router.select_threads / 32) else tokens;
            return routerPlan(dev, types.kernel(.router, policy.name()), blocks);
        }
    }
    return error.InvalidScoreMode;
}

pub const SortPlan = struct {
    steps: [3]RouterPlan(ops.abi.SortRouting) = undefined,
    len: usize = 0,
};

pub fn sortRouting(dev: types.DeviceInfo, pairs: u64, experts: u64, capacity: u64, alignment: u64) !SortPlan {
    var result: SortPlan = .{};
    inline for (router.stages) |stage| {
        if ((pairs <= router.small_limit) == (stage == .small_cta)) {
            const blocks = switch (stage) {
                .small_cta => 1 + types.ceilDiv(capacity -| (pairs * alignment), router.tile * 4),
                .count_tiles, .scatter_stable => types.ceilDiv(pairs, router.tile),
                .scan => types.ceilDiv(experts, router.tile / 32),
            };
            result.steps[result.len] = try routerPlan(dev, types.kernel(.router, stage.name()), blocks);
            result.len += 1;
        }
    }
    return result;
}
