const std = @import("std");
const build_options = @import("build_options");
const configs = @import("configs");
const gemm_mma_sync = @import("gemm_mma_sync");

const abi = configs.ops.abi;
const configurations = configs.ops.gemm_fp8_sm89;
const gemm_fp8 = gemm_mma_sync.gemm_fp8_sm89;

const spec = configurations.module_specs[build_options.variant];

comptime {
    @setEvalBranchQuota(1_000_000);
    var exporter = abi.Exporter(configurations.modules[build_options.variant]).init();
    switch (spec) {
        .store => |s| {
            const ep: gemm_fp8.Epilogue = .{ .activation = s.activation };
            const variant: configurations.Variant = .{ .scaling = s.scaling, .accumulation = s.accumulation };
            for (configurations.tilingsOf(variant)) |tiling| {
                const Store = gemm_fp8.Gemm(variant, .store, ep, tiling);
                exporter.exportKernel(abi.Sm89Store, &Store.storeKernel, configurations.gemmName(variant, .store, s.activation, tiling));
            }
            if (s.accumulation == .promoted) {
                if (s.scaling == .mxfp8) {
                    exporter.exportKernel(abi.Sm89Store, &gemm_fp8.FewRowsMxfp8(s.activation).storeKernel, configurations.mxfp8FewRowsName(s.activation));
                } else {
                    exporter.exportKernel(abi.Sm89Store, &gemm_fp8.decode.DecodeContiguous(s.scaling, s.activation).storeKernel, configurations.decodeContigName(s.scaling, s.activation));
                    for (configurations.decode_max_ms) |max_m| {
                        exporter.exportKernel(abi.Sm89Store, &gemm_fp8.decode.Decode(s.scaling, s.activation, max_m, configurations.decode_k_warps).storeKernel, configurations.decodeName(s.scaling, s.activation, max_m));
                    }
                }
            }
        },
        .gated => |g| {
            const ep: gemm_fp8.Epilogue = .{ .activation = g.activation };
            const variant: configurations.Variant = .{ .scaling = g.scaling, .accumulation = g.accumulation };
            for (configurations.tilingsOf(variant)) |tiling| {
                const Gated = gemm_fp8.Gemm(variant, .gated, ep, tiling);
                exporter.exportKernel(abi.Sm89Gated, &Gated.gatedKernel, configurations.gemmName(variant, .gated, g.activation, tiling));
            }
        },
        .low_rank => {
            const ep: gemm_fp8.Epilogue = .{};
            for (configurations.accumulationsOf(.mxfp8)) |acc| {
                const variant: configurations.Variant = .{ .scaling = .mxfp8, .accumulation = acc };
                for (configurations.mxfp8_tilings) |tiling| {
                    const Store = gemm_fp8.Gemm(variant, .store, ep, tiling);
                    exporter.exportKernel(abi.Sm89LowRank, &Store.lowRankKernel, configurations.lowRankName(variant, tiling));
                }
            }
        },
        .fp8_glu_quantize => |g| {
            const variant: configurations.Variant = .{ .scaling = g.scaling, .accumulation = g.accumulation };
            for (configurations.gluTilingsOf(g.scaling)) |tiling| {
                for (configurations.gluScaleFormats(g.scaling)) |scale_fmt| {
                    for (std.enums.values(configurations.GluActivation)) |glu_act| {
                        const ep: gemm_fp8.Epilogue = .{
                            .glu_activation = glu_act,
                            .glu_scale_format = scale_fmt,
                        };
                        exporter.exportKernel(
                            abi.Sm89Glu,
                            &gemm_fp8.Gemm(variant, .glu, ep, tiling).gluKernel,
                            configurations.gluName(variant, glu_act, scale_fmt, tiling),
                        );
                    }
                }
            }
        },
        .mxfp8_glu_quantize => {
            for (configurations.accumulationsOf(.mxfp8)) |acc| {
                const variant: configurations.Variant = .{ .scaling = .mxfp8, .accumulation = acc };
                for (configurations.gluTilingsOf(.mxfp8)) |tiling| {
                    for (std.enums.values(configurations.GluActivation)) |glu_act| {
                        const ep: gemm_fp8.Epilogue = .{ .glu_activation = glu_act };
                        exporter.exportKernel(
                            abi.Sm89Glu,
                            &gemm_fp8.Gemm(variant, .glu, ep, tiling).gluKernel,
                            configurations.gluName(variant, glu_act, .e8m0, tiling),
                        );
                    }
                }
            }
        },
        .qk_rms_norm_rope => {
            const ep: gemm_fp8.Epilogue = .{};
            for (configurations.accumulationsOf(.mxfp8)) |acc| {
                const variant: configurations.Variant = .{ .scaling = .mxfp8, .accumulation = acc };
                for (configurations.mxfp8_tilings) |tiling| {
                    if (!configurations.hasQkRmsNormRope(variant, tiling)) continue;
                    exporter.exportKernel(
                        abi.Sm89Qkv,
                        &gemm_fp8.Gemm(variant, .qk_rms_norm_rope, ep, tiling).qkRmsNormRopeKernel,
                        configurations.gemmName(variant, .qk_rms_norm_rope, .none, tiling),
                    );
                }
            }
        },
    }
    exporter.finish();
}
