const std = @import("std");
const configs = @import("configs");
const gemm_sm120 = @import("gemm_sm120");

const configurations = configs.ops.gemm_fp8_sm120;
const gemm_fp8 = gemm_sm120.gemm_fp8_sm120;
const Recipe = configurations.Recipe;
const Epilogue = configurations.Epilogue;

comptime {
    for (std.enums.values(Recipe)) |recipe| {
        for (configurations.tiles) |tile| {
            @export(&gemm_fp8.Gemm(tile, .store).Kernel(recipe).kernel, .{
                .name = configurations.kernelName(recipe, tile),
            });
        }
    }
    for (configurations.tiles) |tile| {
        if (configurations.hasSplit(tile)) {
            for (std.enums.values(Recipe)) |recipe| {
                @export(&gemm_fp8.Gemm(tile, .split).Kernel(recipe).kernelSplit, .{
                    .name = configurations.splitKernelName(recipe, tile),
                });
            }
        }
        @export(&gemm_fp8.Gemm(tile, .low_rank).Kernel(.mxfp8).kernelLowRank, .{
            .name = configurations.lowRankKernelName(tile),
        });
        if (!configurations.hasGlu(tile)) continue;
        @export(&gemm_fp8.Gemm(tile, .qk_rms_norm_rope).Kernel(.mxfp8).kernelQkv, .{
            .name = configurations.qkRmsNormRopeKernelName(tile),
        });
        for (std.enums.values(Recipe)) |recipe| {
            for ([_]Epilogue{ .swiglu, .geglu_tanh }) |activation| {
                @export(&gemm_fp8.Gemm(tile, activation).Kernel(recipe).kernelGlu, .{
                    .name = configurations.gluKernelName(recipe, activation, tile),
                });
            }
        }
    }
}
