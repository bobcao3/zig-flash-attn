const configs = @import("configs");
const options = @import("build_options");
const pkg = @import("device");
comptime {
    @setEvalBranchQuota(4_000_000);
    const module = if (@hasDecl(options, "source"))
        configs.attn.deviceModule(@field(configs.Source, options.source), options.head_dim, options.variant)
    else
        configs.catalog.configFor(options.family).modules[options.module_index];
    for (module.kernels) |k| {
        const Impl = k.Key.Body(pkg);
        const Contract = if (module.attention != null and k.Key.kind == .fwd and pkg.profile.enabled) blk: {
            pkg.profile.exportZones(pkg.profile.Zone);
            break :blk configs.wire.withProfile(k.Contract);
        } else k.Contract;
        const Entry = configs.wire.Entry(Contract, k.Key, k.options(), Impl);
        @export(&Entry.entry, .{ .name = k.Key.symbol });
    }
}
