pub const enabled: bool = if (@hasDecl(@import("root"), "dependencies"))
    false
else
    @import("profiling_opts").profiling;
