const build_options = @import("build_options");
const ops = @import("configs").ops;

comptime {
    var exporter = ops.abi.Exporter(ops.moe.modules[build_options.variant]).init();
    const s = ops.moe.specs[build_options.variant];
    const moe = @import("moe");
    switch (s.kind) {
        .dispatch_tokens_bf16 => exporter.exportKernel(ops.abi.DispatchTokensBf16, &moe.dispatchTokensBf16, s.name()),
        .combine_tokens_bf16 => exporter.exportKernel(ops.abi.CombineTokensBf16, &moe.combineTokensBf16, s.name()),
        else => @compileError("sm80 tokens export expects BF16 token kind"),
    }
    exporter.finish();
}
