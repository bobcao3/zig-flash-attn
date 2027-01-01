const std = @import("std");
const cfg = @import("configs");
const driver = @import("driver.zig");
const registry = @import("registry.zig");
const dt = @import("device_table.zig");
const bind = @import("bind.zig");
const tma = @import("tma.zig");
const profiling = @import("profiling.zig");
pub const WorkspaceSlice = @import("workspace.zig").Slice;
pub const PlanEnv = struct { dev: dt.DeviceInfo, workspace: WorkspaceSlice = .{} };
pub const State = struct { env: PlanEnv, stream: driver.CUstream };

pub const Context = *const opaque {
    fn state(ctx: Context) *const State {
        return @ptrCast(@alignCast(ctx));
    }
    pub fn device(ctx: Context) dt.DeviceInfo {
        return ctx.state().env.dev;
    }
    pub fn workspace(ctx: Context) WorkspaceSlice {
        return ctx.state().env.workspace;
    }
    pub fn profilingBuf(ctx: Context) u64 {
        return profiling.get(ctx.device().device_id);
    }
    pub fn launch(ctx: Context, k: anytype, config: dt.LaunchConfig, args: cfg.device_module.HostArgsOf(@TypeOf(k))) !void {
        const dev = ctx.device();
        std.debug.assert(config.shared_bytes <= dev.max_shared_mem_optin);
        if (config.pdl) std.debug.assert(dev.sm_arch >= 90);
        const dev_id = dev.device_id;
        const func: driver.Function(@TypeOf(args)) = .{ .raw = try registry.getFunction(dev_id, @backingInt(k), config.shared_bytes) };
        func.launch(config, ctx.state().stream, args) catch |err| switch (err) {
            error.CudaInvalidContext => {
                // PyTorch autograd worker threads may invoke backward kernels before binding a CUDA
                // primary context; push the cached device primary context for the retry launch.
                const drv = try driver.get();
                const primary = try registry.primaryContext(dev_id);
                if (drv.cuCtxPushCurrent(primary) != driver.CUDA_SUCCESS) return err;
                var popped: driver.CUcontext = null;
                defer _ = drv.cuCtxPopCurrent(&popped);
                try func.launch(config, ctx.state().stream, args);
            },
            else => return err,
        };
    }
    pub fn occupancy(ctx: Context, k: dt.AttnFwdSlot, threads: u32, smem: u32) !u32 {
        const func = try registry.getFunction(ctx.device().device_id, @backingInt(k), smem);
        return driver.occupancyMaxActiveBlocks(func, threads, smem);
    }
    const CounterInit = enum { reuse_sm89_mxfp8, memset };

    /// Only one launch at a time may use the reserved array. Always validate
    /// the planned range, even when this launch can omit the memset.
    pub inline fn counters(ctx: Context, comptime init: CounterInit, count: u32, planned_addr: u64) !u64 {
        if (count == 0) return 0;
        const ws = ctx.workspace();
        if (ws.ptr == 0 or ws.bytes == 0) return error.WorkspaceRequired;
        const size = @as(u64, count) * @sizeOf(u32);
        if (size > ws.bytes or planned_addr < ws.ptr or planned_addr - ws.ptr > ws.bytes - size)
            return error.WorkspaceTooSmall;
        if (planned_addr % @alignOf(u32) != 0) return error.AlignmentRequired;
        std.debug.assert(ws.ptr != 0);
        std.debug.assert(ws.bytes >= size);
        if (comptime init == .reuse_sm89_mxfp8) {
            if (ws.reservedCounters(count)) |addr| return addr;
        }
        try ctx.memsetD32(planned_addr, 0, count);
        return planned_addr;
    }
    pub fn memsetD32(ctx: Context, addr: u64, value: u32, n: usize) !void {
        driver.memsetD32Async(addr, value, n, ctx.state().stream) catch |err| switch (err) {
            error.CudaInvalidContext => {
                const drv = try driver.get();
                const primary = try registry.primaryContext(ctx.device().device_id);
                if (drv.cuCtxPushCurrent(primary) != driver.CUDA_SUCCESS) return err;
                var popped: driver.CUcontext = null;
                defer _ = drv.cuCtxPopCurrent(&popped);
                try driver.memsetD32Async(addr, value, n, ctx.state().stream);
            },
            else => return err,
        };
    }
    pub fn memsetD8(ctx: Context, addr: u64, value: u8, n: usize) !void {
        driver.memsetD8Async(addr, value, n, ctx.state().stream) catch |err| switch (err) {
            error.CudaInvalidContext => {
                const drv = try driver.get();
                const primary = try registry.primaryContext(ctx.device().device_id);
                if (drv.cuCtxPushCurrent(primary) != driver.CUDA_SUCCESS) return err;
                var popped: driver.CUcontext = null;
                defer _ = drv.cuCtxPopCurrent(&popped);
                try driver.memsetD8Async(addr, value, n, ctx.state().stream);
            },
            else => return err,
        };
    }
    pub fn call(ctx: Context, comptime Op: type, p: Op.Params) !void {
        return bind.invokeOnContext(Op, p, ctx.state());
    }
    pub fn encodeTma2D(_: Context, data_type: i32, global_addr: u64, rows: u64, cols: u64, row_stride_bytes: u64, box_rows: u32, box_cols: u32, swizzle: i32) !tma.CUtensorMap {
        return tma.encode2D(data_type, global_addr, rows, cols, row_stride_bytes, box_rows, box_cols, swizzle);
    }
    pub fn encodeTma3D(_: Context, data_type: i32, global_addr: u64, d0: u64, d1: u64, d2: u64, s0_bytes: u64, s1_bytes: u64, b0: u32, b1: u32, b2: u32, swizzle: i32) !tma.CUtensorMap {
        return tma.encode3D(data_type, global_addr, d0, d1, d2, s0_bytes, s1_bytes, b0, b1, b2, swizzle);
    }
    pub fn encodeTmaScaleAtoms(_: Context, global_addr: u64, num_atoms: u64) !tma.CUtensorMap {
        return tma.encodeScaleAtoms(global_addr, num_atoms);
    }
    pub fn encodeTmaAttn4D(_: Context, global_addr: u64, b: u64, s: u64, h: u64, d: u64, sb_elems: u64, ss_elems: u64, sh_elems: u64, box_cols: u32, box_heads: u32, box_rows: u32, swizzle_bytes: u32) !tma.CUtensorMap {
        return tma.encodeAttn4D(global_addr, b, s, h, d, sb_elems, ss_elems, sh_elems, box_cols, box_heads, box_rows, swizzle_bytes);
    }
    pub fn encodeTmaDqAccum4D(_: Context, global_addr: u64, h: u64, accum_rows: u64, d: u64, box_cols: u32, box_rows: u32) !tma.CUtensorMap {
        return tma.encodeDqAccum4D(global_addr, h, accum_rows, d, box_cols, box_rows);
    }
    pub fn encodeTmaDqAccum5D(_: Context, global_addr: u64, h: u64, accum_rows: u64, d: u64, block_m: u32, box_cols: u32) !tma.CUtensorMap {
        return tma.encodeDqAccum5D(global_addr, h, accum_rows, d, block_m, box_cols);
    }
};
