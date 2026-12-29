//! Pure planning and layout API. Execution requires a Context from the binding.
const runtime = @import("runtime");
pub const types = runtime.catalog;
pub const layout = runtime.layout;
pub const Dim = layout.Dim;
pub const PlanEnv = runtime.context.PlanEnv;
pub const WorkspaceSlice = runtime.context.WorkspaceSlice;
pub const Context = runtime.context.Context;
pub const byteCounts = runtime.bind.byteCounts;
pub const Tensor = layout.Tensor;
pub const MutTensor = layout.MutTensor;
pub const DeviceInfo = types.DeviceInfo;
pub const LaunchConfig = types.LaunchConfig;
pub const WorkCounts = layout.WorkCounts;
pub const LayoutArgs = layout.OutputLayoutArgs;
pub const LayoutResults = layout.OutputLayouts;
pub const resolveHostOutputLayouts = runtime.bind.resolveHostOutputLayouts;
pub const layoutArgsFromParams = runtime.bind.layoutArgsFromParams;
pub const validateOutputBuffers = runtime.bind.validateOutputBuffers;

pub fn Launch(comptime Contract: type) type {
    return struct {
        slot: types.Slots(Contract),
        config: LaunchConfig,
        args: @import("configs").wire.Host(Contract),

        pub fn submit(self: @This(), ctx: Context) !void {
            try ctx.launch(self.slot, self.config, self.args);
        }
    };
}

pub const test_arches = [_]u32{ 80, 86, 89, 90, 100, 120 };
pub const test_sm_counts = [_]u32{ 16, 48, 84, 108, 132, 142, 170, 256 };
