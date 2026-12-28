const ops = @import("configs").ops;
const moe = @import("moe");

comptime {
    var exporter = ops.abi.Exporter(ops.router.modules[1]).init();
    for (ops.router.stages) |spec| {
        exporter.exportKernel(ops.abi.SortRouting, &moe.Sort(spec).run, spec.name());
    }
    exporter.finish();
}
