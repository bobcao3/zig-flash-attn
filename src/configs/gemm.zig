pub const device_spec = @import("device_spec.zig");
pub const kernel_abi = @import("kernel_abi.zig");
pub const smem_layout = @import("smem_layout.zig");
pub const tile_order = @import("tile_order.zig");

const ops = device_spec;

pub const Reduce = struct {
    partials: [*]const @Vector(4, f32),
    y: [*]@Vector(2, u32),
    bias: [*]allowzero const @Vector(2, u32),
    residual: [*]allowzero const @Vector(2, u32),
    scale_a: [*]allowzero const f32,
    scale_w: [*]allowzero const @Vector(4, f32),
    m: u32,
    n: u32,
    padded_n: u32,
    k: u32,
    ctas: u32,
    token_tile: u32,
};
pub const Sm80Bf16 = struct {
    a: [*]const u16,
    b: [*]const u16,
    out: [*]@Vector(4, u32),
    bias: [*]allowzero const @Vector(4, u32),
    residual: [*]allowzero const @Vector(4, u32),
    partials: [*]allowzero @Vector(4, f32),
    counters: [*]allowzero u32,
    a_stride: u32,
    b_stride: u32,
    out_stride: u32,
    res_stride: u32,
    m: u32,
    n: u32,
    k: u32,
    panel: u32,
    by_columns: u32,
    splits: u32,
    dp_tiles: u32,
};
pub const Sm80F32 = struct {
    a: [*]const u16,
    b: [*]const u16,
    out: [*]@Vector(4, f32),
    bias: [*]allowzero const @Vector(2, u32),
    partials: [*]allowzero @Vector(4, f32),
    counters: [*]allowzero u32,
    a_stride: u32,
    b_stride: u32,
    out_stride: u32,
    m: u32,
    n: u32,
    k: u32,
    panel: u32,
    by_columns: u32,
    splits: u32,
    dp_tiles: u32,
};
pub const Sm80Gated = struct {
    a: [*]const u16,
    b: [*]const u16,
    b_up: [*]const u16,
    out: [*]@Vector(4, u32),
    bias: [*]allowzero const @Vector(4, u32),
    bias_up: [*]allowzero const @Vector(4, u32),
    residual: [*]allowzero const @Vector(4, u32),
    partials: [*]allowzero @Vector(4, f32),
    counters: [*]allowzero u32,
    a_stride: u32,
    b_stride: u32,
    out_stride: u32,
    res_stride: u32,
    m: u32,
    n: u32,
    k: u32,
    panel: u32,
    by_columns: u32,
    splits: u32,
    dp_tiles: u32,
};
pub fn Sm89Store(comptime scaling: gemm_fp8_sm89.Scaling) type {
    const Scale = scaling.ScaleType();
    const Residual = if (scaling == .mxfp8) [*]allowzero align(16) const u8 else [*]allowzero const @Vector(4, u32);
    return struct {
        a: [*]const u8,
        b: [*]const u8,
        scale_a: [*]const Scale,
        scale_b: [*]const Scale,
        out: [*]@Vector(4, u32),
        bias: if (scaling == .mxfp8) [*]allowzero const @Vector(4, u32) else [*]allowzero const u32,
        residual: Residual,
        workspace: [*]allowzero @Vector(4, f32),
        counters: [*]allowzero u32,
        a_stride: u32,
        b_stride: u32,
        sa_rows: u32,
        sa_blocks: u32,
        sb_rows: u32,
        sb_blocks: u32,
        a_scale_swizzled: u32,
        residual_f32: u32,
        out_stride: u32,
        res_stride: u32,
        m: u32,
        n: u32,
        k: u32,
        panel: u32,
        along_m: u32,
        dp_tiles: u32,
    };
}
pub const Sm89StoreHost = kernel_abi.HostArgs(Sm89Store(.rowwise));
pub const Sm89LowRank = struct {
    a: [*]const u8,
    b: [*]const u8,
    scale_a: [*]const u8,
    scale_b: [*]const u8,
    out: [*]@Vector(4, u32),
    bias: [*]allowzero const u32,
    residual: [*]allowzero align(16) const u8,
    low: [*]const u32,
    up: [*]const u32,
    workspace: [*]allowzero @Vector(4, f32),
    counters: [*]allowzero u32,
    a_stride: u32,
    b_stride: u32,
    sa_rows: u32,
    sa_blocks: u32,
    sb_rows: u32,
    sb_blocks: u32,
    residual_f32: u32,
    out_stride: u32,
    res_stride: u32,
    m: u32,
    n: u32,
    k: u32,
    rank: u32,
    panel: u32,
    along_m: u32,
    dp_tiles: u32,
};
pub fn Sm89Gated(comptime scaling: gemm_fp8_sm89.Scaling) type {
    const Scale = scaling.ScaleType();
    return struct {
        a: [*]const u8,
        gate: [*]const u8,
        up: [*]const u8,
        scale_a: [*]const Scale,
        scale_gate: [*]const Scale,
        scale_up: [*]const Scale,
        out: [*]@Vector(4, u32),
        bias_gate: [*]allowzero const u32,
        bias_up: [*]allowzero const u32,
        residual: [*]allowzero const @Vector(4, u32),
        workspace: [*]allowzero @Vector(4, f32),
        counters: [*]allowzero u32,
        a_stride: u32,
        b_stride: u32,
        sa_rows: u32,
        sa_blocks: u32,
        sg_rows: u32,
        sg_blocks: u32,
        su_rows: u32,
        su_blocks: u32,
        a_scale_swizzled: u32,
        out_stride: u32,
        res_stride: u32,
        m: u32,
        n: u32,
        k: u32,
        panel: u32,
        along_m: u32,
        dp_tiles: u32,
    };
}
pub const Sm89GatedHost = kernel_abi.HostArgs(Sm89Gated(.rowwise));
pub fn Sm89Glu(comptime scaling: gemm_fp8_sm89.Scaling) type {
    const Scale = scaling.ScaleType();
    const Codes = if (scaling == .rowwise) [*]@Vector(4, u32) else [*]@Vector(2, u32);
    return struct {
        a: [*]const u8,
        gate: [*]const u8,
        up: [*]const u8,
        scale_a: [*]const Scale,
        scale_gate: [*]const Scale,
        scale_up: [*]const Scale,
        z_gate: [*]allowzero @Vector(4, u32),
        z_up: [*]allowzero @Vector(4, u32),
        codes: Codes,
        h_scales: [*]Scale,
        workspace: [*]allowzero @Vector(4, f32),
        counters: [*]allowzero u32,
        a_stride: u32,
        b_stride: u32,
        sa_rows: u32,
        sa_blocks: u32,
        sg_rows: u32,
        sg_blocks: u32,
        su_rows: u32,
        su_blocks: u32,
        a_scale_swizzled: u32,
        z_stride: u32,
        code_stride: u32,
        scale_span: u32,
        m: u32,
        half: u32,
        hidden: u32,
        k: u32,
        limit: f32,
        panel: u32,
        along_m: u32,
        dp_tiles: u32,
    };
}
pub const Sm89GluHost = kernel_abi.HostArgs(Sm89Glu(.rowwise));
pub const Sm89Qkv = struct {
    a: [*]const u8,
    b: [*]const u8,
    scale_a: [*]const u8,
    scale_b: [*]const u8,
    q: [*]@Vector(4, u32),
    kv: [*]@Vector(4, u32),
    z: [*]allowzero @Vector(4, u32),
    qk_scales: [*]const u16,
    rope: [*]const f32,
    workspace: [*]allowzero @Vector(4, f32),
    counters: [*]allowzero u32,
    a_stride: u32,
    b_stride: u32,
    scales_bf16: u32,
    m: u32,
    attn_dim: u32,
    k: u32,
    rope_width: u32,
    eps: f32,
    panel: u32,
    along_m: u32,
    dp_tiles: u32,
};
pub fn Sm90Decode(comptime Scale: type, comptime block_scaled: bool) type {
    return struct {
        w_map: kernel_abi.TensorMap,
        a_map: kernel_abi.TensorMap,
        y: [*]u16,
        workspace: [*]allowzero f32,
        s_a: if (block_scaled) [*]align(16) const Scale else [*]const Scale,
        s_w: [*]const Scale,
        bias: [*]allowzero const u16,
        m: u32,
        n: u32,
        tiles: u32,
        k_blocks: u32,
        scale_blocks: u32,
    };
}
pub const Sm90DecodeHost = kernel_abi.HostArgs(Sm90Decode(f32, false));
pub fn Sm90Store(comptime Scale: type, comptime block_scaled: bool) type {
    return struct {
        a_map: kernel_abi.TensorMap,
        b_map: kernel_abi.TensorMap,
        y: [*]u32,
        s_a: if (block_scaled) [*]align(16) const Scale else [*]const Scale,
        s_b: [*]const Scale,
        bias: [*]allowzero const u32,
        m: u32,
        width: u32,
        k_blocks: u32,
        scale_blocks: u32,
        tiles_n: u32,
        panel: u32,
        by_columns: u32,
    };
}
pub const Sm90StoreHost = kernel_abi.HostArgs(Sm90Store(f32, false));
pub fn Sm90Split(comptime Scale: type) type {
    return struct {
        a_map: kernel_abi.TensorMap,
        b_map: kernel_abi.TensorMap,
        y: [*]u32,
        s_a: [*]align(16) const Scale,
        s_b: [*]const Scale,
        partials: [*]@Vector(4, f32),
        counters: [*]u32,
        m: u32,
        width: u32,
        k_blocks: u32,
        scale_blocks: u32,
        tiles_n: u32,
        whole: u32,
        splits: u32,
        panel: u32,
        by_columns: u32,
    };
}
pub const Sm90SplitHost = kernel_abi.HostArgs(Sm90Split(f32));
pub fn Sm90Glu(comptime Scale: type, comptime block_scaled: bool) type {
    return struct {
        a_map: kernel_abi.TensorMap,
        b_map: kernel_abi.TensorMap,
        codes: [*]align(16) u32,
        h_scales: [*]Scale,
        z: [*]allowzero align(16) u32,
        s_a: if (block_scaled) [*]align(16) const Scale else [*]const Scale,
        s_b: [*]const Scale,
        m: u32,
        half: u32,
        hidden: u32,
        k_blocks: u32,
        scale_blocks: u32,
        gate_first: u32,
        limit: f32,
        panel: u32,
        by_columns: u32,
    };
}
pub const Sm90GluHost = kernel_abi.HostArgs(Sm90Glu(f32, false));
pub const Sm100Decode = struct {
    weight_map: kernel_abi.TensorMap,
    activation_map: kernel_abi.TensorMap,
    weight_scale_map: kernel_abi.TensorMap,
    activation_scale_map: kernel_abi.TensorMap,
    weight_words: [*]allowzero const u32,
    row_scales: [*]allowzero const f32,
    column_scales: [*]allowzero const f32,
    bias: [*]allowzero const u16,
    residual: [*]allowzero const u16,
    y: [*]u16,
    workspace: [*]allowzero f32,
    m: u32,
    n: u32,
    k_blocks: u32,
    tiles: u32,
    scale_blocks: u32,
    y_stride: u32,
    residual_stride: u32,
};
pub const Sm100Store = struct {
    a_map: kernel_abi.TensorMap,
    b_map: kernel_abi.TensorMap,
    a_scale_map: kernel_abi.TensorMap,
    b_scale_map: kernel_abi.TensorMap,
    y_map: kernel_abi.TensorMap,
    weight_scales: [*]allowzero const u32,
    row_scales: [*]allowzero const f32,
    column_scales: [*]allowzero const @Vector(4, f32),
    bias: [*]allowzero const @Vector(4, u32),
    residual: [*]allowzero const @Vector(4, u32),
    rows: u32,
    width: u32,
    k_blocks: u32,
    tiles_m: u32,
    tiles_n: u32,
    scale_blocks: u32,
    b_blocks: u32,
    residual_stride: u32,
    panel: u32,
    by_columns: u32,
};
pub const Sm100LowRank = struct {
    a_map: kernel_abi.TensorMap,
    b_map: kernel_abi.TensorMap,
    a_scale_map: kernel_abi.TensorMap,
    b_scale_map: kernel_abi.TensorMap,
    y_map: kernel_abi.TensorMap,
    low_map: kernel_abi.TensorMap,
    up_map: kernel_abi.TensorMap,
    bias: [*]allowzero const @Vector(4, u32),
    residual: [*]allowzero const @Vector(4, u32),
    rows: u32,
    width: u32,
    k_blocks: u32,
    tiles_m: u32,
    tiles_n: u32,
    scale_blocks: u32,
    rank_steps: u32,
    panel: u32,
    by_columns: u32,
};
pub const Sm100Glu = struct {
    a_map: kernel_abi.TensorMap,
    b_map: kernel_abi.TensorMap,
    a_scale_map: kernel_abi.TensorMap,
    b_scale_map: kernel_abi.TensorMap,
    z_map: kernel_abi.TensorMap,
    codes: [*]@Vector(4, u32),
    h_scales: [*]u32,
    z: [*]allowzero @Vector(4, u32),
    rows: u32,
    hidden: u32,
    k_blocks: u32,
    tiles_m: u32,
    tiles_n: u32,
    b_blocks: u32,
    gate_first: u32,
    limit: f32,
    panel: u32,
    by_columns: u32,
};
pub const Sm100Qkv = struct {
    a_map: kernel_abi.TensorMap,
    b_map: kernel_abi.TensorMap,
    a_scale_map: kernel_abi.TensorMap,
    b_scale_map: kernel_abi.TensorMap,
    q: [*]@Vector(4, u32),
    kv: [*]@Vector(4, u32),
    z: [*]allowzero @Vector(4, u32),
    qk_scales: [*]const u16,
    rope: [*]const f32,
    scales_bf16: u32,
    rows: u32,
    attn_dim: u32,
    k_blocks: u32,
    tiles_m: u32,
    tiles_n: u32,
    rope_width: u32,
    eps: f32,
    panel: u32,
    by_columns: u32,
};
fn Sm120Scale(comptime recipe: gemm_fp8_sm120.Recipe) type {
    return switch (recipe) {
        .mxfp8 => u32,
        .fp8_block128_e8m0 => u8,
        .fp8_block128_f32, .fp8_rowwise => f32,
    };
}
pub fn Sm120Decode(comptime recipe: gemm_fp8_sm120.Recipe) type {
    const Scale = Sm120Scale(recipe);
    return struct {
        w_map: kernel_abi.TensorMap,
        x_map: kernel_abi.TensorMap,
        out: [*]u16,
        bias: [*]allowzero const u16,
        residual: [*]allowzero const u16,
        scale_x: [*]const Scale,
        scale_w: [*]const Scale,
        partials: [*]allowzero f32,
        m: u32,
        n: u32,
        padded_n: u32,
        k: u32,
        ctas: u32,
    };
}
pub const Sm120DecodeHost = kernel_abi.HostArgs(Sm120Decode(.mxfp8));
pub fn Sm120Store(comptime recipe: gemm_fp8_sm120.Recipe) type {
    const Scale = Sm120Scale(recipe);
    return struct {
        a_map: kernel_abi.TensorMap,
        b_map: kernel_abi.TensorMap,
        out: [*]u32,
        bias: [*]allowzero const u32,
        residual: [*]allowzero const u32,
        scale_a: [*]const Scale,
        scale_b: [*]const Scale,
        m: u32,
        n: u32,
        padded_n: u32,
        k: u32,
        panel: u32,
        by_columns: u32,
    };
}
pub const Sm120StoreHost = kernel_abi.HostArgs(Sm120Store(.mxfp8));
pub fn Sm120Split(comptime recipe: gemm_fp8_sm120.Recipe) type {
    const Scale = Sm120Scale(recipe);
    return struct {
        a_map: kernel_abi.TensorMap,
        b_map: kernel_abi.TensorMap,
        out: [*]u32,
        bias: [*]allowzero const u32,
        residual: [*]allowzero const u32,
        scale_a: [*]const Scale,
        scale_b: [*]const Scale,
        m: u32,
        n: u32,
        padded_n: u32,
        k: u32,
        partials: [*]allowzero @Vector(2, f32),
        splits: u32,
        panel: u32,
        by_columns: u32,
    };
}
pub const Sm120SplitHost = kernel_abi.HostArgs(Sm120Split(.mxfp8));
pub const Sm120LowRank = struct {
    a_map: kernel_abi.TensorMap,
    b_map: kernel_abi.TensorMap,
    out: [*]u32,
    bias: [*]allowzero const u32,
    residual: [*]allowzero const u32,
    scale_a: [*]const u32,
    scale_b: [*]const u32,
    m: u32,
    n: u32,
    padded_n: u32,
    k: u32,
    low: [*]const u32,
    up: [*]const u32,
    rank: u32,
    panel: u32,
    by_columns: u32,
};
pub fn Sm120Glu(comptime recipe: gemm_fp8_sm120.Recipe) type {
    const Scale = Sm120Scale(recipe);
    const HScale = switch (recipe) {
        .mxfp8, .fp8_block128_e8m0 => u8,
        .fp8_block128_f32, .fp8_rowwise => f32,
    };
    const Codes = if (recipe == .fp8_rowwise) [*]u32 else [*]@Vector(2, u32);
    return struct {
        a_map: kernel_abi.TensorMap,
        b_map: kernel_abi.TensorMap,
        b_hi_map: kernel_abi.TensorMap,
        codes: Codes,
        h_scales: [*]HScale,
        z: [*]allowzero u32,
        scale_a: [*]const Scale,
        scale_b: [*]const Scale,
        scale_b_hi: [*]const Scale,
        m: u32,
        half: u32,
        hidden: u32,
        k: u32,
        gate_first: u32,
        limit: f32,
        panel: u32,
        by_columns: u32,
    };
}
pub const Sm120GluHost = kernel_abi.HostArgs(Sm120Glu(.mxfp8));
pub const Sm120Qkv = struct {
    a_map: kernel_abi.TensorMap,
    b_map: kernel_abi.TensorMap,
    q: [*]@Vector(4, u32),
    kv: [*]@Vector(4, u32),
    z: [*]allowzero @Vector(4, u32),
    scale_a: [*]const u32,
    scale_b: [*]const u32,
    qk_scales: [*]const u16,
    rope: [*]const f32,
    scales_bf16: u32,
    m: u32,
    attn_dim: u32,
    k: u32,
    rope_width: u32,
    eps: f32,
    panel: u32,
    by_columns: u32,
};
pub const gemm_bf16_sm80 = @import("gemm/gemm_bf16_sm80.zig");
pub const gemm_fp8_sm89 = @import("gemm/gemm_fp8_sm89.zig");
pub const gemm_fp8_sm90 = @import("gemm/gemm_fp8_sm90.zig");
pub const gemm_fp8_sm100 = @import("gemm/gemm_fp8_sm100.zig");
pub const gemm_fp8_sm120 = @import("gemm/gemm_fp8_sm120.zig");
pub const gemm_decode_sm90 = @import("gemm/gemm_decode_sm90.zig");
pub const gemm_decode_sm100 = @import("gemm/gemm_decode_sm100.zig");
pub const gemm_decode_sm120 = @import("gemm/gemm_decode_sm120.zig");
pub const gemm_decode_reduce = @import("gemm/gemm_decode_reduce.zig");
pub const modules: []const ops.DeviceModule = gemm_bf16_sm80.modules ++ gemm_fp8_sm89.modules ++ gemm_fp8_sm90.modules ++ gemm_fp8_sm100.modules ++ gemm_fp8_sm120.modules ++ gemm_decode_sm90.modules ++ gemm_decode_sm100.modules ++ gemm_decode_sm120.modules ++ gemm_decode_reduce.modules;

pub const decode_schedule = ops.DeviceImport{ .name = "decode_schedule", .path = "src/kernels/gemm/common/decode_schedule.zig" };
pub const quad_transpose = ops.DeviceImport{ .name = "quad_transpose", .path = "src/kernels/gemm/common/quad_transpose.zig", .imports = &.{ops.hw} };
pub const qkv_store = ops.DeviceImport{ .name = "qkv_store", .path = "src/kernels/gemm/common/qkv_store.zig", .imports = &.{ ops.hw, quad_transpose, ops.qk_rms_norm_rope } };
pub const bf16_sm80 = ops.DeviceImport{
    .name = "gemm_bf16_sm80",
    .path = "src/kernels/gemm/mma_sync/gemm_bf16_sm80.zig",
    .imports = &.{ ops.hw, ops.pointwise, ops.glu },
};
pub const fp8_sm89 = ops.DeviceImport{
    .name = "gemm_fp8_sm89",
    .path = "src/kernels/gemm/mma_sync/gemm_fp8_sm89.zig",
    .imports = &.{ ops.hw, ops.hw_fp8, quad_transpose, ops.pointwise, ops.glu },
};
const decode_sm89 = ops.DeviceImport{
    .name = "gemm_decode_sm89",
    .path = "src/kernels/gemm/mma_sync/gemm_decode_sm89.zig",
    .imports = &.{ ops.hw, ops.hw_fp8, ops.pointwise },
};
const few_rows_mxfp8_sm89 = ops.DeviceImport{
    .name = "few_rows_mxfp8_sm89",
    .path = "src/kernels/gemm/mma_sync/few_rows_mxfp8_sm89.zig",
    .imports = &.{ ops.hw, ops.hw_fp8, ops.pointwise },
};
pub const fp8_sm89_store_decode = ops.DeviceImport{
    .name = "gemm_fp8_sm89_store_decode",
    .path = "src/kernels/gemm/mma_sync/gemm_fp8_sm89_store_decode.zig",
    .imports = &.{ fp8_sm89, decode_sm89 },
};
pub const fp8_sm89_store_few_rows = ops.DeviceImport{
    .name = "gemm_fp8_sm89_store_few_rows",
    .path = "src/kernels/gemm/mma_sync/gemm_fp8_sm89_store_few_rows.zig",
    .imports = &.{ fp8_sm89, few_rows_mxfp8_sm89 },
};
pub const fp8_sm89_qkv = ops.DeviceImport{
    .name = "gemm_fp8_sm89_qkv",
    .path = "src/kernels/gemm/mma_sync/gemm_fp8_sm89_qkv.zig",
    .imports = &.{ fp8_sm89, qkv_store },
};
pub const wgmma = ops.DeviceImport{ .name = "gemm_wgmma", .path = "src/kernels/gemm/wgmma/root.zig", .imports = &.{ ops.hw, ops.hw_fp8, ops.async_hw, ops.wgmma, decode_schedule, quad_transpose, ops.glu } };
pub const tcgen05 = ops.DeviceImport{ .name = "gemm_tcgen05", .path = "src/kernels/gemm/tcgen05/root.zig", .imports = &.{ ops.hw, ops.hw_fp8, ops.async_hw, ops.tcgen05, decode_schedule, ops.glu, ops.qk_rms_norm_rope } };
pub const sm120 = ops.DeviceImport{ .name = "gemm_sm120", .path = "src/kernels/gemm/sm120/root.zig", .imports = &.{ ops.hw, ops.hw_fp8, ops.async_hw, ops.mma120, decode_schedule, quad_transpose, qkv_store, ops.glu } };
pub const decode_reduce = ops.DeviceImport{ .name = "gemm_decode_reduce", .path = "src/kernels/gemm/gemm_decode_reduce.zig", .imports = &.{ ops.hw, decode_schedule } };

comptime {
    const assert = @import("std").debug.assert;
    assert(kernel_abi.pointerAlign(Reduce, "bias") == 8);
    assert(kernel_abi.pointerAlign(Sm120Split(.mxfp8), "partials") == 8);
    assert(kernel_abi.pointerAlign(Sm90Glu(f32, false), "codes") == 16);
}
