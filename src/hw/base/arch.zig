//! Compile-time device ISA capability flags keyed by `std.nvptx.gpu.sm`.
//! Single source of truth for device-side instruction selection across `hw_base` and kernels.

const nvptx = @import("std").nvptx;

pub const sm: u32 = nvptx.gpu.sm;

/// `cvt.rn.f16x2.f32` (PTX 7.0, sm_80+).
pub const has_f16x2_cvt: bool = sm >= 80;

/// `cvt.rn.satfinite.{e4m3,e5m2}x2.f32` (PTX 7.8/8.1, sm_89+).
pub const has_fp8_cvt: bool = sm >= 89;

/// Programmatic Dependent Launch `griddepcontrol` (PTX 7.8, sm_90+).
pub const has_pdl: bool = sm >= 90;

/// Hardware packed FP32x2 (`add/mul/fma.f32x2` -> `FADD2`/`FMUL2`/`FFMA2`, PTX 8.6, sm_100/103/110).
/// sm_120 (RTX PRO 6000 / consumer Blackwell) does not have native F32x2 pipes.
pub const has_f32x2: bool = sm == 100 or sm == 103 or sm == 110;

/// Mixed-precision `fma.rn.f32.bf16` (`FHFMA.BF16`, PTX 8.6, sm_100+ including sm_120).
pub const has_bf16_mixed_fma: bool = sm >= 100;

/// 256-bit global loads/stores (`ld/st.global.v8.b32`, PTX 8.8, sm_100+).
pub const has_vec256: bool = sm >= 100;

/// Large-L2 architectures (Ada 96 MB, Blackwell 96-128 MB) where streaming inputs should carry
/// `L2::evict_first` so read-once inputs do not evict dirty write-back lines. On Hopper (50 MB L2,
/// 3.35 TB/s HBM3) the 64-bit policy register adds pressure without improving L2 residency.
pub const prefer_l2_evict_first: bool = sm < 90 or sm >= 100;
