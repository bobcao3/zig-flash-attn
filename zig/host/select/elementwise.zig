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
    const gen = dev.smGen() orelse return error.UnsupportedArch;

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
                .pdl = gen.resources().has_pdl,
            },
        };
    }

    const elems_per_thread: u64 = 4 * @as(u64, configs.ops.randn.quadsPerThread(dtype));
    const groups = types.ceilDiv(count, elems_per_thread);
    const gx = try types.toGridDim(types.ceilDiv(groups, @as(u64, threads)));

    return .{
        .kernel_id = kernel_id,
        .launch = .{
            .grid = .{ gx, 1, 1 },
            .block = block,
            .shared_bytes = 0,
            .pdl = gen.resources().has_pdl,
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
    const gen = dev.smGen() orelse return error.UnsupportedArch;
    const res = gen.resources();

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
                .pdl = res.has_pdl,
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
    const gx = try types.toGridDim(@max(@as(u64, 1), types.ceilDiv(chunks, @as(u64, threads) * chunks_per_thread)));

    const read_x = alpha_nonzero;
    const read_y = beta_nonzero and (!same_xy or !read_x);
    const active_reads: u64 = @as(u64, @intFromBool(read_x)) + @as(u64, @intFromBool(read_y));
    const distinct_reads: u64 = @as(u64, @intFromBool(read_x and !out_aliases_x)) + @as(u64, @intFromBool(read_y and !out_aliases_y));
    const total_bytes: u64 = (1 + distinct_reads) *| count *| elem_bytes;

    // SM-generation concurrency policy:
    // - HBM / Hopper / Blackwell (sm80, sm90, sm100, sm120): never throttle via dummy SMEM.
    //   HBM3/HBM3e need >= 12.7-27 KiB/SM in flight (Little's Law), whereas 1 CTA of 64 threads
    //   holds only 8 KiB/SM (3.1% occupancy on SM90/SM100).
    // - GDDR6 Ampere/Ada (sm86, sm89): low BW/SM (~6.8 GB/s/SM on Ada) saturates at ~3 KiB/SM;
    //   capping streaming CTAs/SM once total I/O exceeds half of L2 avoids GDDR6/L2 contention
    //   (measured +4.4% to +6.0% speedup on RTX 6000 Ada).
    const shared_bytes: u32 = switch (gen) {
        .sm80, .sm90, .sm100, .sm120 => 0,
        .sm86, .sm89 => if (active_reads > 0 and dev.l2_cache_bytes > 0 and total_bytes >= dev.l2_cache_bytes / 2)
            res.smemCapForCtas(if (active_reads == 1) 4 else 2)
        else
            0,
    };

    return .{
        .kernel_id = kernel_id,
        .launch = .{
            .grid = .{ gx, 1, 1 },
            .block = block,
            .shared_bytes = shared_bytes,
            .pdl = res.has_pdl,
        },
    };
}
