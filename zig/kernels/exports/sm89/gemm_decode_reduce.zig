const std = @import("std");
const configs = @import("configs");
const gemm_decode_reduce = @import("gemm_decode_reduce");

const abi = configs.ops.abi;
const configurations = configs.ops.gemm_decode_reduce;

comptime {
    var exporter = abi.Exporter(configurations.modules[0]).init();
    for (std.enums.values(configurations.Recipe)) |recipe| {
        for (std.enums.values(configurations.Epilogue)) |epilogue| {
            exporter.exportKernel(abi.Reduce, &gemm_decode_reduce.Reduce(recipe, epilogue).kernel, configurations.kernelName(recipe, epilogue));
        }
    }
    exporter.finish();
}
