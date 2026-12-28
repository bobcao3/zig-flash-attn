//! Compile-time host<->device ABI contracts for all operator kernels.
//!
//! Host launchers construct one of these named structs and pass it through typed `registry.launch`,
//! while each device export calls `abi.Exporter(module).exportKernel` to verify exact module
//! membership, ABI kind, calling convention, thread count, and argument types at compile time.
//! Global pointers cross the driver boundary as 64-bit device addresses.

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
const Sm89OutDims = struct { out_stride: u32, res_stride: u32, m: u32, n: u32, k: u32 };
const Sm90Dims = struct { m: u32, width: u32, k_blocks: u32, scale_blocks: u32, tiles_n: u32 };
const Sm120OutHead = Compose(.{
    MapsAB120,
    struct { out: u64, bias: u64, residual: u64, scale_a: u64, scale_b: u64, m: u32, n: u32, padded_n: u32, k: u32 },
});

// --- Elementwise ---

pub const Axpby = struct {
    x: u64,
    y: u64,
    out: u64,
    count: u64,
    alpha: f32,
    beta: f32,
};

pub const Randn = struct {
    out: u64,
    count: u64,
    k0: u32,
    k1: u32,
    n0: u32,
    n1: u32,
    mean: f32,
    std_dev: f32,
};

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

pub const RmsNormVarlen = struct {
    x: u64,
    x_stride: u32,
    w: u64,
    w_stride: u32,
    cu_seqlens: u64,
    batch: u32,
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
    struct { z: u64, codes: u64, scales: u64, rows: u32, padded: u32, hidden: u32, zero_pad: u32, scale_width: u32, z_row_stride: u32, z_hi_offset: u64 },
    GluTail,
});
pub const GluRow = Compose(.{ struct { z: u64, out: u64, rows: u32, padded: u32, hidden: u32, z_row_stride: u32, z_hi_offset: u64 }, GluTail });
pub const GluRowQuant = Compose(.{ struct { z: u64, codes: u64, scales: u64, padded: u32, hidden: u32, z_row_stride: u32, z_hi_offset: u64 }, GluTail });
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
});
pub const Sm80F32 = Compose(.{
    struct { a: u64, b: u64, out: u64, bias: u64, partials: u64, counters: u64, a_stride: u32, b_stride: u32, out_stride: u32 },
    Sm80Dims,
});
pub const Sm80Gated = Compose(.{
    struct { a: u64, b: u64, b_up: u64, out: u64, bias: u64, bias_up: u64, residual: u64, partials: u64, counters: u64, a_stride: u32, b_stride: u32, out_stride: u32, res_stride: u32 },
    Sm80Dims,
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
    struct { z_stride: u32, code_stride: u32, scale_span: u32, m: u32, half: u32, hidden: u32, k: u32, limit: f32 },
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

pub const GroupedBf16 = struct {
    a: u64,
    gate: u64,
    up: u64,
    offsets: u64,
    out: u64,
    gate_stride: u64,
    up_stride: u64,
    a_stride: u32,
    b_stride: u32,
    out_stride: u32,
    experts: u32,
    n: u32,
    k: u32,
    limit: f32,
};

pub const GroupedMx = struct {
    a: u64,
    gate: u64,
    up: u64,
    offsets: u64,
    out: u64,
    sa: u64,
    sg: u64,
    su: u64,
    scales: u64,
    gate_stride: u64,
    up_stride: u64,
    sg_stride: u64,
    su_stride: u64,
    a_stride: u32,
    b_stride: u32,
    out_stride: u32,
    experts: u32,
    m: u32,
    n: u32,
    k: u32,
    hidden: u32,
    limit: f32,
};

pub const DispatchTokensBf16 = struct {
    x: u64,
    padded_order: u64,
    padded_offsets: u64,
    out: u64,
    x_stride: u32,
    out_stride: u32,
    num_experts: u32,
    capacity: u32,
    cols: u32,
    top_k: u32,
};

pub const CombineTokensBf16 = struct {
    y: u64,
    gather_index: u64,
    padded_to_src: u64,
    combine_sorted: u64,
    out: u64,
    y_stride: u32,
    out_stride: u32,
    tokens: u32,
    cols: u32,
    top_k: u32,
};

pub const DispatchTokensMxfp8 = struct {
    x: u64,
    x_scale: u64,
    padded_order: u64,
    padded_offsets: u64,
    out: u64,
    out_scale: u64,
    x_stride: u32,
    out_stride: u32,
    num_experts: u32,
    capacity: u32,
    cols: u32,
    top_k: u32,
};

pub const SelectExperts = struct {
    logits: u64,
    bias: u64,
    bias_rows: u64,
    expert_scale: u64,
    expert_ids: u64,
    combine_weights: u64,
    tokens: u32,
    experts: u32,
    k: u32,
    groups: u32,
    keep: u32,
    rows: u32,
    route_scale: f32,
    eps: f32,
};

pub const SortRouting = struct {
    expert_ids: u64,
    combine_weights: u64,
    bias_rows: u64,
    padded_order: u64,
    padded_offsets: u64,
    gather_index: u64,
    padded_to_src: u64,
    combine_sorted: u64,
    counts: u64,
    row_counts: u64,
    workspace: u64,
    pairs: u32,
    experts: u32,
    k: u32,
    rows: u32,
    alignment: u32,
    start: i32,
    capacity: u32,
    tiles: u32,
};

pub const Kind = enum(u8) {
    select_experts,
    sort_routing,
    axpby,
    randn,
    rms_norm,
    rms_norm_varlen,
    qk_rope,
    grouped_bf16,
    grouped_mx,
    dispatch_tokens_bf16,
    combine_tokens_bf16,
    dispatch_tokens_mxfp8,
    glu_block,
    glu_row,
    glu_row_quant,
    glu_backward,
    glu_operands,
    quantize_linear,
    quantize_tensor,
    amax,
    quantize_block,
    quantize_tile,
    quantize_row,
    quantize_held,
    quantize_column,
    reduce,
    sm80_bf16,
    sm80_f32,
    sm80_gated,
    sm89_store,
    sm89_low_rank,
    sm89_gated,
    sm89_glu,
    sm89_qkv,
    sm90_decode,
    sm90_store,
    sm90_split,
    sm90_glu,
    sm100_decode,
    sm100_store,
    sm100_low_rank,
    sm100_glu,
    sm100_qkv,
    sm120_decode,
    sm120_store,
    sm120_split,
    sm120_low_rank,
    sm120_glu,
    sm120_qkv,

    pub fn Struct(comptime self: Kind) type {
        return switch (self) {
            .axpby => Axpby,
            .randn => Randn,
            .rms_norm => RmsNorm,
            .rms_norm_varlen => RmsNormVarlen,
            .qk_rope => QkRope,
            .grouped_bf16 => GroupedBf16,
            .grouped_mx => GroupedMx,
            .select_experts => SelectExperts,
            .sort_routing => SortRouting,
            .dispatch_tokens_bf16 => DispatchTokensBf16,
            .combine_tokens_bf16 => CombineTokensBf16,
            .dispatch_tokens_mxfp8 => DispatchTokensMxfp8,
            .glu_block => GluBlock,
            .glu_row => GluRow,
            .glu_row_quant => GluRowQuant,
            .glu_backward => GluBackward,
            .glu_operands => GluOperands,
            .quantize_linear => QuantizeLinear,
            .quantize_tensor => QuantizeTensor,
            .amax => Amax,
            .quantize_block => QuantizeBlock,
            .quantize_tile => QuantizeTile,
            .quantize_row => QuantizeRow,
            .quantize_held => QuantizeHeld,
            .quantize_column => QuantizeColumn,
            .reduce => Reduce,
            .sm80_bf16 => Sm80Bf16,
            .sm80_f32 => Sm80F32,
            .sm80_gated => Sm80Gated,
            .sm89_store => Sm89Store,
            .sm89_low_rank => Sm89LowRank,
            .sm89_gated => Sm89Gated,
            .sm89_glu => Sm89Glu,
            .sm89_qkv => Sm89Qkv,
            .sm90_decode => Sm90Decode,
            .sm90_store => Sm90Store,
            .sm90_split => Sm90Split,
            .sm90_glu => Sm90Glu,
            .sm100_decode => Sm100Decode,
            .sm100_store => Sm100Store,
            .sm100_low_rank => Sm100LowRank,
            .sm100_glu => Sm100Glu,
            .sm100_qkv => Sm100Qkv,
            .sm120_decode => Sm120Decode,
            .sm120_store => Sm120Store,
            .sm120_split => Sm120Split,
            .sm120_low_rank => Sm120LowRank,
            .sm120_glu => Sm120Glu,
            .sm120_qkv => Sm120Qkv,
        };
    }

    pub fn of(comptime Args: type) Kind {
        @setEvalBranchQuota(10_000);
        inline for (std.enums.values(Kind)) |kind| {
            if (kind.Struct() == Args) return kind;
        }
        @compileError("Unregistered ops ABI struct: " ++ @typeName(Args));
    }
};

pub fn validateArgsStruct(comptime label: []const u8, comptime Args: type) void {
    @setEvalBranchQuota(20_000);
    const forbidden_runtime_fields = [_][]const u8{
        "activation",
        "glu_activation",
        "scale_format",
        "score_mode",
    };
    for (@typeInfo(Args).@"struct".field_names) |field| {
        for (forbidden_runtime_fields) |bad| {
            if (std.mem.eql(u8, field, bad)) {
                @compileError(label ++ " must not pass runtime `" ++ bad ++
                    "`; specialize epilogues/formats at comptime in zig/configs/ops/ and dispatch in zig/host/select/");
            }
        }
    }
}

pub fn validateAllAbiStructs() void {
    for (@typeInfo(@This()).@"struct".decl_names) |decl_name| {
        const val = @field(@This(), decl_name);
        if (@TypeOf(val) != type) continue;
        if (@typeInfo(val) != .@"struct") continue;
        validateArgsStruct("abi." ++ decl_name, val);
        _ = Kind.of(val);
    }
}

fn checkParamsAndExport(comptime Args: type, comptime entry: anytype, comptime name: []const u8) void {
    validateArgsStruct(name, Args);
    _ = Kind.of(Args);
    const fn_info = switch (@typeInfo(@TypeOf(entry.*))) {
        .@"fn" => |f| f,
        else => @compileError(name ++ " export target must be a function"),
    };
    switch (fn_info.attrs.@"callconv") {
        .nvptx_kernel => {},
        else => @compileError(name ++ " must use callconv(.nvptx_kernel)"),
    }
    const params = fn_info.param_types;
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
/// Compile-time module exporter that verifies every exported kernel belongs to `module`,
/// matches the declared `abi.Kind`, uses `.nvptx_kernel` with compatible thread counts,
/// and that no declared kernel is omitted or duplicated.
pub fn Exporter(comptime module: @import("root.zig").Module) type {
    return struct {
        exported: [module.kernels.len]bool = @splat(false),

        pub fn init() @This() {
            return .{};
        }

        pub fn exportKernel(
            comptime self: *@This(),
            comptime Args: type,
            comptime entry: anytype,
            comptime name: []const u8,
        ) void {
            const idx = comptime blk: {
                for (module.kernels, 0..) |k, i| {
                    if (std.mem.eql(u8, k.name, name)) break :blk i;
                }
                @compileError("Exported kernel '" ++ name ++ "' is not declared in ops.Module '" ++ module.name ++ "'");
            };
            if (self.exported[idx]) {
                @compileError("Kernel '" ++ name ++ "' exported twice in ops.Module '" ++ module.name ++ "'");
            }
            const spec = module.kernels[idx];
            const actual_kind = comptime Kind.of(Args);
            if (actual_kind != spec.abi) {
                @compileError(std.fmt.comptimePrint(
                    "Kernel '{s}' ABI mismatch: module declares .{s}, export uses .{s}",
                    .{ name, @tagName(spec.abi), @tagName(actual_kind) },
                ));
            }
            const fn_info = switch (@typeInfo(@TypeOf(entry.*))) {
                .@"fn" => |f| f,
                else => @compileError(name ++ " export target must be a function"),
            };
            const nv_opts = switch (fn_info.attrs.@"callconv") {
                .nvptx_kernel => |opts| opts,
                else => @compileError(name ++ " must use callconv(.nvptx_kernel)"),
            };
            if (nv_opts.required_work_group_size) |dim| {
                const req = dim.x * dim.y * dim.z;
                if (req != spec.launch.threads) {
                    @compileError(std.fmt.comptimePrint(
                        "Kernel '{s}' required_work_group_size ({d}) != ops.Launch.threads ({d})",
                        .{ name, req, spec.launch.threads },
                    ));
                }
            } else if (nv_opts.max_work_group_size) |dim| {
                const max_t = dim.x * dim.y * dim.z;
                if (spec.launch.threads > max_t) {
                    @compileError(std.fmt.comptimePrint(
                        "Kernel '{s}' ops.Launch.threads ({d}) > max_work_group_size ({d})",
                        .{ name, spec.launch.threads, max_t },
                    ));
                }
            }
            checkParamsAndExport(Args, entry, name);
            self.exported[idx] = true;
        }

        pub fn finish(comptime self: *const @This()) void {
            for (module.kernels, self.exported) |k, did_export| {
                if (!did_export) {
                    @compileError("ops.Module '" ++ module.name ++ "' declares kernel '" ++ k.name ++ "' which was never exported");
                }
            }
        }
    };
}
