//! Pure-data accuracy tolerance types and shared GEMM/GLU tolerance presets.
//! Zero imports -- shared by `kernel_case.zig`, `ref_compare.zig`, and `tests/cases/*.zig`.

pub const Tolerance = union(enum) {
    bitwise,
    ulp: struct {
        max_ulp: u32,
    },
    ulp_split: struct {
        normal_ulp: u32,
        subnormal_ulp: u32,
        flush_subnormal_to_zero: bool = false,
    },
    atol_rtol: struct {
        atol: f64,
        rtol: f64,
        max_outlier_fraction: f64 = 0.0,
    },
};

pub const OutputTolerance = struct {
    default: Tolerance,
    on_split_k: ?Tolerance = null,
    require_finite: bool = true,
};

pub const tol_gemm_bf16: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 5e-2, .rtol = 2e-2 } },
    .on_split_k = .{ .atol_rtol = .{ .atol = 1e-1, .rtol = 3e-2 } },
};

pub const tol_gemm_fp8: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 5e-2, .rtol = 2e-2 } },
    .on_split_k = .{ .atol_rtol = .{ .atol = 1e-1, .rtol = 3e-2 } },
};

pub const tol_glu_codes: OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 4.0, .rtol = 0.20, .max_outlier_fraction = 0.05 } },
    .on_split_k = .{ .atol_rtol = .{ .atol = 8.0, .rtol = 0.25, .max_outlier_fraction = 0.08 } },
};

pub const tol_glu_scale_e8m0: OutputTolerance = .{
    .default = .{ .ulp = .{ .max_ulp = 1 } },
    .on_split_k = .{ .ulp = .{ .max_ulp = 1 } },
};
