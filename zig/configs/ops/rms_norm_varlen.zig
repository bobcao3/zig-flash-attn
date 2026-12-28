const std = @import("std");
const ops = @import("root.zig");
const dense = ops.rms_norm;
pub const instances = blk: {
    var list: [13]dense.Options = undefined;
    var count: usize = 0;
    for (dense.instances) |opts| {
        if (opts.residual != .none or opts.weight == .none or opts.output == .fp8_tensorwise) continue;
        list[count] = opts;
        count += 1;
    }
    std.debug.assert(count == list.len);
    break :blk list;
};
fn instanceName(comptime options: dense.Options) []const u8 {
    return "rms_norm_varlen_" ++ dense.instanceName(options)["rms_norm_".len..];
}
pub fn kernelName(comptime options: dense.Options, comptime size: dense.Size) []const u8 {
    return "rms_norm_varlen_" ++ dense.kernelName(options, size)["rms_norm_".len..];
}
pub const modules: []const ops.Module = modules: {
    @setEvalBranchQuota(400_000);
    var list: [instances.len]ops.Module = undefined;
    for (instances, 0..) |options, index| {
        const options_sizes = dense.sizesOf(options);
        var kernels: [options_sizes.len]ops.Kernel = undefined;
        for (&kernels, options_sizes) |*kernel, size| kernel.* = .{
            .name = kernelName(options, size),
            .abi = .rms_norm_varlen,
            .launch = .{
                .threads = size.threads,
                .max_width = size.maxWidth(),
                .chunks_per_thread = size.chunks_per_thread,
            },
        };
        const final = kernels;
        const module_arch = dense.arch(options);
        const export_path = if (module_arch == 89)
            "zig/kernels/exports/sm89/rms_norm_varlen.zig"
        else
            "zig/kernels/exports/sm80/rms_norm_varlen.zig";
        list[index] = .{
            .name = std.fmt.comptimePrint("{s}_sm{d}", .{ instanceName(options), module_arch }),
            .source = "rms_norm_varlen",
            .export_path = export_path,
            .family = .norm,
            .variant = index,
            .arch = module_arch,
            .kernels = &final,
        };
    }
    const final = list;
    break :modules &final;
};
