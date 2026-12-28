const build_options = @import("build_options");
const ops = @import("configs").ops;

comptime {
    var exporter = ops.abi.Exporter(ops.moe.modules[build_options.variant]).init();
    const s = ops.moe.specs[build_options.variant];
    const gated = s.kind == .grouped_gemm_bf16_gated;
    const Body = @import("gemm_mma_sync").gemm_bf16_sm80.TileBody(if (gated) .gated else .store_bf16, if (!gated) .none else if (s.activation == .swiglu) .silu else .gelu_tanh, ops.moe.bf_tile, true);
    exporter.exportKernel(ops.abi.GroupedBf16, &Body.groupedKernel, s.name());
    exporter.finish();
}
