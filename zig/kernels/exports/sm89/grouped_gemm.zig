const build_options = @import("build_options");
const ops = @import("configs").ops;

comptime {
    var exporter = ops.abi.Exporter(ops.moe.modules[build_options.variant]).init();
    const s = ops.moe.specs[build_options.variant];
    const Body = @import("gemm_mma_sync").gemm_fp8_sm89.Gemm(.{ .scaling = .mxfp8 }, if (s.kind == .grouped_gemm_mxfp8) .store else .glu, .{ .grouped = true, .glu_activation = s.activation }, ops.moe.mxTile(s.kind));
    exporter.exportKernel(ops.abi.GroupedMx, &Body.groupedKernel, s.name());
    exporter.finish();
}
