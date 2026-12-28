const build_options = @import("build_options");
const ops = @import("configs").ops;

comptime {
    var exporter = ops.abi.Exporter(ops.moe.modules[build_options.variant]).init();
    const s = ops.moe.specs[build_options.variant];
    const moe = @import("moe");
    switch (s.kind) {
        .dispatch_tokens_mxfp8 => exporter.exportKernel(ops.abi.DispatchTokensMxfp8, &moe.dispatchTokensMxfp8, s.name()),
        else => @compileError("sm89 tokens export expects MXFP8 token kind"),
    }
    exporter.finish();
}
