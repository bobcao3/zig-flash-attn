const cfg = @import("configs");
const driver = @import("driver.zig");
const registry = @import("registry.zig");
const types = @import("catalog.zig");
const bind = @import("bind.zig");
pub const WorkspaceSlice = @import("workspace.zig").Slice;
pub const PlanEnv = struct { dev: types.DeviceInfo, workspace: WorkspaceSlice = .{} };
pub const State = struct { env: PlanEnv, stream: driver.CUstream };

pub const Context = *const opaque {
    fn state(ctx: Context) *const State {
        return @ptrCast(@alignCast(ctx));
    }
    pub fn device(ctx: Context) types.DeviceInfo {
        return ctx.state().env.dev;
    }
    pub fn workspace(ctx: Context) WorkspaceSlice {
        return ctx.state().env.workspace;
    }
    pub fn launch(ctx: Context, k: anytype, config: types.LaunchConfig, args: cfg.wire.Host(cfg.contract.ContractOf(@TypeOf(k)))) !void {
        const func: driver.Function(@TypeOf(args)) = .{ .raw = try registry.getFunction(ctx.device().device_id, @backingInt(k), config.shared_bytes) };
        try func.launch(config, ctx.state().stream, args);
    }
    pub fn occupancy(ctx: Context, k: types.AttnSlot, threads: u32, smem: u32) !u32 {
        const func = try registry.getFunction(ctx.device().device_id, @backingInt(k), smem);
        return driver.occupancyMaxActiveBlocks(func, threads, smem);
    }
    pub fn memsetD32(ctx: Context, addr: u64, value: u32, n: usize) !void {
        try driver.memsetD32Async(addr, value, n, ctx.state().stream);
    }
    pub fn call(ctx: Context, comptime Op: type, p: Op.Params) !void {
        return bind.invokeOnContext(Op, p, ctx.state());
    }
    pub inline fn tma(_: Context) type {
        return @import("tma.zig");
    }
};
