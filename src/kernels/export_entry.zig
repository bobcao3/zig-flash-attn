const configs = @import("configs");
const options = @import("build_options");
const pkg = @import("device");
comptime {
    @setEvalBranchQuota(4_000_000);
    const module = if (@hasDecl(options, "source"))
        configs.deviceModule(@field(configs.Source, options.source), options.head_dim, options.variant)
    else
        configs.device_spec.select(configs.modules, options.module_name);
    configs.device_spec.validateLocal(module);
    for (module.kernels) |k| {
        const Impl = k.Key.Body(pkg);
        const Entry = configs.kernel_abi.Entry(k.KernelAbi, k.options(), Impl);
        @export(&Entry.entry, .{ .name = k.Key.symbol });
    }
}
