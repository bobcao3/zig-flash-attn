const build_options = @import("build_options");
const configs = @import("configs");
const gemm_mma_sync = @import("gemm_mma_sync");

const abi = configs.ops.abi;
const configurations = configs.ops.gemm_bf16_sm80;
const gemm = gemm_mma_sync.gemm_bf16_sm80;

comptime {
    var exporter = abi.Exporter(configurations.modules[build_options.variant]).init();
    const spec = configurations.module_specs[build_options.variant];
    const Args = switch (spec.kind) {
        .store_bf16 => abi.Sm80Bf16,
        .store_f32 => abi.Sm80F32,
        .gated => abi.Sm80Gated,
    };
    for (configurations.tilingsOf(spec.kind)) |tiling| {
        const name = configurations.kernelName(spec.kind, spec.activation, tiling);
        exporter.exportKernel(Args, &gemm.Entry(spec.kind, gemm.Tiled(spec.kind, spec.activation, tiling)).kernel, name);
    }
    for (configurations.few_rows) |shape| {
        const name = configurations.fewRowsName(spec.kind, spec.activation, shape);
        exporter.exportKernel(Args, &gemm.Entry(spec.kind, gemm.FewRowsGemm(spec.kind, spec.activation, shape)).kernel, name);
    }
    exporter.finish();
}
