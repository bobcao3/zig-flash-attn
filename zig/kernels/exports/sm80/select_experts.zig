const ops = @import("configs").ops;
const moe = @import("moe");

comptime {
    var exporter = ops.abi.Exporter(ops.router.modules[0]).init();
    for (ops.router.policies) |spec| {
        exporter.exportKernel(ops.abi.SelectExperts, &moe.Select(spec).run, spec.name());
    }
    exporter.finish();
}
