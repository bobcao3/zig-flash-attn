const std = @import("std");
const configs = @import("configs");
const gemm_sm120 = @import("gemm_sm120");

const abi = configs.ops.abi;
const configurations = configs.ops.gemm_fp8_sm120;
const gemm_fp8 = gemm_sm120.gemm_fp8_sm120;
const Recipe = configurations.Recipe;
const Epilogue = configurations.Epilogue;

comptime {
    for (std.enums.values(Recipe)) |recipe| {
        for (configurations.tiles) |tile| {
            abi.exportKernel(abi.Sm120Store, &gemm_fp8.Gemm(tile, .store).Kernel(recipe).kernel, configurations.kernelName(recipe, tile));
        }
    }
    for (configurations.tiles) |tile| {
        if (configurations.hasSplit(tile)) {
            for (std.enums.values(Recipe)) |recipe| {
                abi.exportKernel(abi.Sm120Split, &gemm_fp8.Gemm(tile, .split).Kernel(recipe).kernelSplit, configurations.splitKernelName(recipe, tile));
            }
        }
        abi.exportKernel(abi.Sm120LowRank, &gemm_fp8.Gemm(tile, .low_rank).Kernel(.mxfp8).kernelLowRank, configurations.lowRankKernelName(tile));
        if (!configurations.hasGlu(tile)) continue;
        abi.exportKernel(abi.Sm120Qkv, &gemm_fp8.Gemm(tile, .qk_rms_norm_rope).Kernel(.mxfp8).kernelQkv, configurations.qkRmsNormRopeKernelName(tile));
        for (std.enums.values(Recipe)) |recipe| {
            for ([_]Epilogue{ .swiglu, .geglu_tanh }) |activation| {
                abi.exportKernel(abi.Sm120Glu, &gemm_fp8.Gemm(tile, activation).Kernel(recipe).kernelGlu, configurations.gluKernelName(recipe, activation, tile));
            }
        }
    }
}
