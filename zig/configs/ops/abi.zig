//! Compile-time host<->device ABI contracts for all operator kernels.
//!
//! Host launchers construct one of these named structs and pass it to `driver.launchArgs`, while
//! each device export calls `exportKernel` to verify exact argument count and types against the
//! compiled NVPTX entry point. Global pointers cross the driver boundary as 64-bit device
//! addresses.

const std = @import("std");
const TensorMap = @import("root.zig").TensorMap;

/// Concatenates the fields of a tuple of struct types into a single flat struct type so shared
/// ABI prefixes and suffixes are declared once per family.
fn Compose(comptime parts: anytype) type {
    comptime {
        var total: usize = 0;
        for (parts) |P| total += @typeInfo(P).@"struct".field_names.len;
        var names: [total][]const u8 = undefined;
        var types: [total]type = undefined;
        var i: usize = 0;
        for (parts) |P| {
            const info = @typeInfo(P).@"struct";
            for (info.field_names, info.field_types) |name, T| {
                names[i] = name;
                types[i] = T;
                i += 1;
            }
        }
        return @Struct(.auto, null, &names, &types, &@splat(.{}));
    }
}

// --- Shared ABI building blocks ---

const RasterTail = struct { panel: u32, by_columns: u32 };
const Sm89Raster = struct { panel: u32, along_m: u32, dp_tiles: u32 };
const GluTail = struct { gate_first: u32, limit: f32 };
const QuantBase = struct { input: u64, codes: u64, scales: u64 };
const QkvPtrs = struct { q: u64, kv: u64, z: u64, qk_scales: u64, rope: u64 };
const MapsAB = struct { a_map: TensorMap, b_map: TensorMap };
const MapsAB120 = struct { map_a: TensorMap, map_b: TensorMap };
const Sm100Maps = struct { a_map: TensorMap, b_map: TensorMap, a_scale_map: TensorMap, b_scale_map: TensorMap };
const Sm100Grid = struct { k_blocks: u32, tiles_m: u32, tiles_n: u32 };
const Sm80Dims = struct { m: u32, n: u32, k: u32, panel: u32, by_columns: u32, splits: u32, dp_tiles: u32 };
const Sm89Head = struct { a: u64, b: u64, scale_a: u64, scale_b: u64, out: u64, bias: u64, residual: u64 };
const Sm89GatedHead = struct { a: u64, gate: u64, up: u64, scale_a: u64, scale_gate: u64, scale_up: u64 };
const Sm89Ws = struct { workspace: u64, counters: u64, a_stride: u32, b_stride: u32 };
const Sm89Scales2 = struct { sa_rows: u32, sa_blocks: u32, sb_rows: u32, sb_blocks: u32, flags: u32 };
const Sm89Scales3 = struct { sa_rows: u32, sa_blocks: u32, sg_rows: u32, sg_blocks: u32, su_rows: u32, su_blocks: u32, flags: u32 };
const Sm89OutDims = struct { out_stride: u32, res_stride: u32, m: u32, n: u32, k: u32, activation: u32 };
const Sm90Dims = struct { m: u32, width: u32, k_blocks: u32, scale_blocks: u32, tiles_n: u32 };
const Sm120OutHead = Compose(.{
    MapsAB120,
    struct { out: u64, bias: u64, residual: u64, scale_a: u64, scale_b: u64, m: u32, n: u32, padded_n: u32, k: u32 },
});

// --- Norm ---

pub const RmsNorm = struct {
    x: u64,
    x_stride: u32,
    w: u64,
    w_stride: u32,
    w_group_rows: u32,
    r: u64,
    r_stride: u32,
    r_group_rows: u32,
    y: u64,
    y_stride: u32,
    y_scales: u64,
    y_scale_stride: u32,
    rows: u32,
    width: u32,
    a: f32,
    eps: f32,
};

pub const QkRope = struct {
    z: u64,
    q: u64,
    kv: u64,
    qk_scales: u64,
    scales_bf16: u32,
    rope: u64,
    rows: u32,
    attn_dim: u32,
    rope_width: u32,
    eps: f32,
};

// --- Activations ---

pub const GluBlock = Compose(.{
    struct { z: u64, codes: u64, scales: u64, rows: u32, padded: u32, hidden: u32, zero_pad: u32, scale_width: u32 },
    GluTail,
});
pub const GluRow = Compose(.{ struct { z: u64, out: u64, rows: u32, padded: u32, hidden: u32 }, GluTail });
pub const GluRowQuant = Compose(.{ struct { z: u64, codes: u64, scales: u64, padded: u32, hidden: u32 }, GluTail });
pub const GluBackward = Compose(.{ struct { dh: u64, z: u64, dz: u64, dz_q: u64, s_dz: u64, h: u64, rows: u32, hidden: u32 }, GluTail });
pub const GluOperands = Compose(.{
    struct { dh: u64, z: u64, dz_rw: u64, s_dz_rw: u64, dz_cw: u64, s_dz_cw: u64, h_cw: u64, s_h_cw: u64, rows: u32, hidden: u32, padded: u32 },
    GluTail,
});

// --- Quantize ---

pub const QuantizeLinear = struct { input: u64, input_stride: u32, codes: u64, scales: u64, scale_stride: u32, rows: u32, width: u32 };
pub const QuantizeTensor = struct { input: u64, input_stride: u32, codes: u64, rows: u32, width: u32, scale: u64, amax: u64 };
pub const Amax = struct { input: u64, input_stride: u32, rows: u32, width: u32, amax: u64 };
pub const QuantizeBlock = Compose(.{ QuantBase, struct { rows: u32, width: u32, code_rows: u32, code_width: u32, scale_width: u32 } });
pub const QuantizeTile = Compose(.{ QuantBase, struct { width: u32, scale_width: u32 } });
pub const QuantizeRow = Compose(.{ QuantBase, struct { rows: u32, width: u32 } });
pub const QuantizeHeld = Compose(.{ QuantBase, struct { width: u32 } });
pub const QuantizeColumn = struct { input: u64, row_codes: u64, row_scales: u64, col_codes: u64, col_scales: u64, rows: u32, width: u32, code_width: u32 };

// --- GEMM Decode Reduce ---

pub const Reduce = struct {
    partials: u64,
    y: u64,
    bias: u64,
    residual: u64,
    scale_a: u64,
    scale_w: u64,
    m: u32,
    n: u32,
    padded_n: u32,
    k: u32,
    ctas: u32,
    token_tile: u32,
};

// --- GEMM BF16 SM80 ---

pub const Sm80Bf16 = Compose(.{
    struct { a: u64, b: u64, out: u64, bias: u64, residual: u64, partials: u64, counters: u64, a_stride: u32, b_stride: u32, out_stride: u32, res_stride: u32 },
    Sm80Dims,
    struct { activation: u32 },
});
pub const Sm80F32 = Compose(.{
    struct { a: u64, b: u64, out: u64, bias: u64, partials: u64, counters: u64, a_stride: u32, b_stride: u32, out_stride: u32 },
    Sm80Dims,
});
pub const Sm80Gated = Compose(.{
    struct { a: u64, b: u64, b_up: u64, out: u64, bias: u64, bias_up: u64, residual: u64, partials: u64, counters: u64, a_stride: u32, b_stride: u32, out_stride: u32, res_stride: u32 },
    Sm80Dims,
    struct { activation: u32 },
});

// --- GEMM FP8 SM89 ---

pub const Sm89Store = Compose(.{ Sm89Head, Sm89Ws, Sm89Scales2, Sm89OutDims, Sm89Raster });
pub const Sm89LowRank = Compose(.{ Sm89Head, struct { low: u64, up: u64 }, Sm89Ws, Sm89Scales2, Sm89OutDims, struct { rank: u32 }, Sm89Raster });
pub const Sm89Gated = Compose(.{
    Sm89GatedHead,
    struct { out: u64, bias_gate: u64, bias_up: u64, residual: u64 },
    Sm89Ws,
    Sm89Scales3,
    Sm89OutDims,
    Sm89Raster,
});
pub const Sm89Glu = Compose(.{
    Sm89GatedHead,
    struct { z_gate: u64, z_up: u64, codes: u64, h_scales: u64 },
    Sm89Ws,
    Sm89Scales3,
    struct { z_stride: u32, code_stride: u32, scale_span: u32, m: u32, half: u32, hidden: u32, k: u32, activation: u32, limit: f32 },
    Sm89Raster,
});
pub const Sm89Qkv = Compose(.{
    struct { a: u64, b: u64, scale_a: u64, scale_b: u64 },
    QkvPtrs,
    Sm89Ws,
    struct { scales_bf16: u32, m: u32, attn_dim: u32, k: u32, rope_width: u32, eps: f32 },
    Sm89Raster,
});

// --- GEMM FP8 SM90 ---

pub const Sm90Decode = struct {
    w_map: TensorMap,
    a_map: TensorMap,
    y: u64,
    workspace: u64,
    s_a: u64,
    s_w: u64,
    bias: u64,
    m: u32,
    n: u32,
    tiles: u32,
    k_blocks: u32,
    scale_blocks: u32,
};
pub const Sm90Store = Compose(.{ MapsAB, struct { y: u64, s_a: u64, s_b: u64, bias: u64 }, Sm90Dims, RasterTail });
pub const Sm90Split = Compose(.{
    MapsAB,
    struct { y: u64, s_a: u64, s_b: u64, partials: u64, counters: u64 },
    Sm90Dims,
    struct { whole: u32, splits: u32 },
    RasterTail,
});
pub const Sm90Glu = Compose(.{
    MapsAB,
    struct { codes: u64, h_scales: u64, z: u64, s_a: u64, s_b: u64, m: u32, half: u32, hidden: u32, k_blocks: u32, scale_blocks: u32 },
    GluTail,
    RasterTail,
});

// --- GEMM FP8 SM100 ---

pub const Sm100Decode = struct {
    weight_map: TensorMap,
    activation_map: TensorMap,
    weight_scale_map: TensorMap,
    activation_scale_map: TensorMap,
    weight_words: u64,
    row_scales: u64,
    column_scales: u64,
    bias: u64,
    residual: u64,
    y: u64,
    workspace: u64,
    m: u32,
    n: u32,
    k_blocks: u32,
    tiles: u32,
    scale_blocks: u32,
    y_stride: u32,
    residual_stride: u32,
};
pub const Sm100Store = Compose(.{
    Sm100Maps,
    struct { y_map: TensorMap, weight_scales: u64, row_scales: u64, column_scales: u64, bias: u64, residual: u64, rows: u32, width: u32 },
    Sm100Grid,
    struct { scale_blocks: u32, b_blocks: u32, residual_stride: u32 },
    RasterTail,
});
pub const Sm100LowRank = Compose(.{
    Sm100Maps,
    struct { y_map: TensorMap, low_map: TensorMap, up_map: TensorMap, bias: u64, residual: u64, rows: u32, width: u32 },
    Sm100Grid,
    struct { scale_blocks: u32, rank_steps: u32 },
    RasterTail,
});
pub const Sm100Glu = Compose(.{
    Sm100Maps,
    struct { z_map: TensorMap, codes: u64, h_scales: u64, z: u64, rows: u32, hidden: u32 },
    Sm100Grid,
    struct { b_blocks: u32 },
    GluTail,
    RasterTail,
});
pub const Sm100Qkv = Compose(.{
    Sm100Maps,
    QkvPtrs,
    struct { scales_bf16: u32, rows: u32, attn_dim: u32 },
    Sm100Grid,
    struct { rope_width: u32, eps: f32 },
    RasterTail,
});

// --- GEMM FP8 SM120 ---

pub const Sm120Decode = struct {
    map_w: TensorMap,
    map_x: TensorMap,
    out: u64,
    bias: u64,
    residual: u64,
    scale_x: u64,
    scale_w: u64,
    partials: u64,
    m: u32,
    n: u32,
    padded_n: u32,
    k: u32,
    ctas: u32,
};
pub const Sm120Store = Compose(.{ Sm120OutHead, RasterTail });
pub const Sm120Split = Compose(.{ Sm120OutHead, struct { partials: u64, splits: u32 }, RasterTail });
pub const Sm120LowRank = Compose(.{ Sm120OutHead, struct { low: u64, up: u64, rank: u32 }, RasterTail });
pub const Sm120Glu = Compose(.{
    MapsAB120,
    struct { codes: u64, h_scales: u64, z: u64, scale_a: u64, scale_b: u64, m: u32, half: u32, hidden: u32, k: u32 },
    GluTail,
    RasterTail,
});
pub const Sm120Qkv = Compose(.{
    MapsAB120,
    struct { q: u64, kv: u64, z: u64, scale_a: u64, scale_b: u64, qk_scales: u64, rope: u64, scales_bf16: u32, m: u32, attn_dim: u32, k: u32, rope_width: u32, eps: f32 },
    RasterTail,
});

pub fn exportKernel(comptime Args: type, comptime entry: anytype, comptime name: []const u8) void {
    const params = @typeInfo(@TypeOf(entry.*)).@"fn".param_types;
    const s_info = @typeInfo(Args).@"struct";
    if (params.len != s_info.field_types.len) @compileError(name ++ " argument count mismatch");
    for (params, s_info.field_names, s_info.field_types, 0..) |param, fname, expected, i| {
        const actual = param.?;
        const T = if (@typeInfo(actual) == .optional) @typeInfo(actual).optional.child else actual;
        if (@typeInfo(T) == .pointer and @sizeOf(actual) == 8 and expected == u64) continue;
        if (actual != expected) @compileError(std.fmt.comptimePrint(
            "{s} argument {d} ({s}): device {s}, host {s}",
            .{ name, i, fname, @typeName(actual), @typeName(expected) },
        ));
    }
    @export(entry, .{ .name = name });
}
