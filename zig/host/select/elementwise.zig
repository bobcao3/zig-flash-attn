//! Pure CPU launch planner for elementwise operators.

const std = @import("std");
const configs = @import("configs");
const types = @import("types.zig");

pub const RandnDtype = configs.ops.randn.Dtype;

pub const RandnPlan = struct {
    kernel_id: u16,
    launch: types.LaunchConfig,
};

pub fn selectRandn(dev: types.DeviceInfo, dtype: RandnDtype, count: u64) !RandnPlan {
    if (dev.sm_arch < 80) return error.UnsupportedArch;

    const kernel_id = switch (dtype) {
        .f32 => types.opsKernelId("randn_f32"),
        .bf16 => types.opsKernelId("randn_bf16"),
        .f16 => types.opsKernelId("randn_f16"),
        .fp8_e4m3 => types.opsKernelId("randn_fp8_e4m3"),
        .fp8_e5m2 => types.opsKernelId("randn_fp8_e5m2"),
    };

    const threads: u32 = configs.ops.randn.threads;
    const block: [3]u32 = .{ threads, 1, 1 };

    if (count == 0) {
        return .{
            .kernel_id = kernel_id,
            .launch = .{
                .grid = .{ 0, 1, 1 },
                .block = block,
                .shared_bytes = 0,
            },
        };
    }

    const elems_per_thread: u64 = 4 * @as(u64, configs.ops.randn.quadsPerThread(dtype));
    const groups = types.ceilDiv(count, elems_per_thread);
    const grid_x_u64 = types.ceilDiv(groups, @as(u64, threads));
    if (grid_x_u64 > std.math.maxInt(u32)) return error.GridTooLarge;

    return .{
        .kernel_id = kernel_id,
        .launch = .{
            .grid = .{ @intCast(grid_x_u64), 1, 1 },
            .block = block,
            .shared_bytes = 0,
        },
    };
}

pub const Element = enum { bf16, f32 };

pub const AxpbyPlan = struct {
    kernel_id: u16,
    launch: types.LaunchConfig,
};

pub fn selectAxpby(
    dev: types.DeviceInfo,
    elem: Element,
    count: u64,
    alpha_nonzero: bool,
    beta_nonzero: bool,
    same_xy: bool,
    out_aliases_x: bool,
    out_aliases_y: bool,
) !AxpbyPlan {
    if (dev.sm_arch < 80) return error.UnsupportedArch;

    const kernel_id = switch (elem) {
        .bf16 => types.opsKernelId("axpby_bf16"),
        .f32 => types.opsKernelId("axpby_f32"),
    };

    const threads: u32 = configs.ops.axpby.threads;
    const chunks_per_thread: u64 = configs.ops.axpby.chunks_per_thread;
    const block: [3]u32 = .{ threads, 1, 1 };

    if (count == 0) {
        return .{
            .kernel_id = kernel_id,
            .launch = .{
                .grid = .{ 0, 1, 1 },
                .block = block,
                .shared_bytes = 0,
            },
        };
    }

    const values_per_chunk: u64 = switch (elem) {
        .bf16 => 8,
        .f32 => 4,
    };
    const elem_bytes: u64 = switch (elem) {
        .bf16 => 2,
        .f32 => 4,
    };

    const chunks = count / values_per_chunk;
    const grid_x_u64 = @max(@as(u64, 1), types.ceilDiv(chunks, @as(u64, threads) * chunks_per_thread));
    if (grid_x_u64 > std.math.maxInt(u32)) return error.GridTooLarge;

    const read_x = alpha_nonzero;
    const read_y = beta_nonzero and (!same_xy or !read_x);
    const active_reads: u64 = @as(u64, @intFromBool(read_x)) + @as(u64, @intFromBool(read_y));
    const distinct_reads: u64 = @as(u64, @intFromBool(read_x and !out_aliases_x)) + @as(u64, @intFromBool(read_y and !out_aliases_y));
    const active_tensors: u64 = 1 + distinct_reads;
    const total_bytes: u64 = active_tensors *| count *| elem_bytes;

    var shared_bytes: u32 = 0;
    if (active_reads > 0 and dev.max_shared_mem_per_sm > 0 and total_bytes >= dev.l2_cache_bytes / 2) {
        const target_ctas: u32 = if (active_reads == 1) 4 else 1;
        const raw_smem: u32 = dev.max_shared_mem_per_sm / (target_ctas + 1) + 1;
        const aligned_smem: u32 = types.alignUp(raw_smem, @as(u32, 1024));
        shared_bytes = @min(aligned_smem, dev.max_shared_mem_optin);
    }

    return .{
        .kernel_id = kernel_id,
        .launch = .{
            .grid = .{ @intCast(grid_x_u64), 1, 1 },
            .block = block,
            .shared_bytes = shared_bytes,
        },
    };
}
