//! Pure-CPU output-layout evaluation, buffer validation, and roofline work-counting
//! primitives for `BindOp`.
//!
//! Imports ONLY `std` and `device_info` -- zero `configs`, CUDA driver, `dlopen`, or Python
//! dependencies.
//!
//! - `HostLayoutEvaluator` (`is_symbolic = false`, `Extent = u64`) compiles every arithmetic
//!   helper into plain `u64` inline instructions with zero runtime symbolic tape in `libzigfa.so`.
//! - Build-time `PythonLayoutEmitter` (in `src/tools/emit_python_allocators.zig`, never linked
//!   into `libzigfa.so`) implements the same evaluator interface with `is_symbolic = true` to
//!   emit straight-line Python allocators into `python/zigfa/_output_allocators.py`.

const std = @import("std");
const device_info = @import("device_info");

pub const DeviceInfo = device_info.DeviceInfo;

pub const Fp8Granularity = enum(i64) {
    tensorwise = 0,
    rowwise = 1,
    block128 = 2,
    tile128 = 3,
};

pub const ScaleLayout = enum(i64) {
    linear = 0,
    swizzled_128x4 = 1,
};

pub const Mxfp8Axis = enum(i64) {
    row = 0,
    col = 1,
    dual = 2,
};

pub const kDLCPU: i32 = 1;
pub const kDLCUDA: i32 = 2;
pub const kDLInt: u8 = 0;
pub const kDLUInt: u8 = 1;
pub const kDLFloat: u8 = 2;
pub const kDLBfloat: u8 = 4;
pub const kDLBool: u8 = 6;
pub const kDLFloat8_e4m3fn: u8 = 10;
pub const kDLFloat8_e5m2: u8 = 12;
pub const kDLFloat8_e8m0fnu: u8 = 14;

pub const DLDevice = extern struct { device_type: i32, device_id: i32 };
pub const DLDataType = extern struct { code: u8, bits: u8, lanes: u16 };
comptime {
    std.debug.assert(@sizeOf(DLDevice) == 8);
    std.debug.assert(@sizeOf(DLDataType) == 4);
    std.debug.assert(@sizeOf(DLTensor) == 48);
    std.debug.assert(@offsetOf(DLTensor, "device") == 8);
    std.debug.assert(@offsetOf(DLTensor, "ndim") == 16);
    std.debug.assert(@offsetOf(DLTensor, "dtype") == 20);
    std.debug.assert(@offsetOf(DLTensor, "shape") == 24);
    std.debug.assert(@offsetOf(DLTensor, "strides") == 32);
    std.debug.assert(@offsetOf(DLTensor, "byte_offset") == 40);
}
pub const DLTensor = extern struct {
    data: ?*anyopaque,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: ?[*]i64,
    strides: ?[*]i64,
    byte_offset: u64,

    pub fn addr(self: *const DLTensor) u64 {
        std.debug.assert(@intFromPtr(self.data) <= std.math.maxInt(u64) - self.byte_offset);
        return @intFromPtr(self.data) + self.byte_offset;
    }

    pub fn checkedAddr(self: *const DLTensor) !u64 {
        return std.math.add(u64, @intFromPtr(self.data), self.byte_offset) catch return error.AddressOverflow;
    }

    pub fn checkedDim(self: *const DLTensor, idx: usize) !u64 {
        if (self.ndim < 0 or idx >= @as(usize, @intCast(self.ndim))) return error.InvalidRank;
        if (self.shape == null) return error.InvalidShape;
        const d = self.shape.?[idx];
        if (d < 0) return error.InvalidShape;
        return @intCast(d);
    }

    pub fn dim(self: *const DLTensor, idx: usize) u64 {
        std.debug.assert(self.ndim >= 0);
        std.debug.assert(idx < @as(usize, @intCast(self.ndim)));
        std.debug.assert(self.shape != null);
        std.debug.assert(self.shape.?[idx] >= 0);
        return @intCast(self.shape.?[idx]);
    }

    pub fn checkedStride(self: *const DLTensor, idx: usize) !u64 {
        if (self.ndim < 0 or self.ndim > @as(i32, @intCast(max_ndim))) return error.InvalidRank;
        const nd: usize = @intCast(self.ndim);
        if (idx >= nd) return error.InvalidRank;
        if (self.strides) |s| {
            if (s[idx] < 0) return error.InvalidStride;
            return @intCast(s[idx]);
        }
        if (self.shape == null) return error.InvalidShape;
        var st: u64 = 1;
        var i: usize = nd;
        while (i > idx + 1) {
            i -= 1;
            const d = self.shape.?[i];
            if (d < 0) return error.InvalidShape;
            st = std.math.mul(u64, st, @intCast(d)) catch return error.ShapeOverflow;
        }
        return st;
    }

    pub fn stride(self: *const DLTensor, idx: usize) u64 {
        std.debug.assert(self.ndim >= 0);
        std.debug.assert(idx < @as(usize, @intCast(self.ndim)));
        if (self.strides) |s| {
            std.debug.assert(s[idx] >= 0);
            return @intCast(s[idx]);
        }
        std.debug.assert(self.shape != null);
        var st: u64 = 1;
        var i: usize = @intCast(self.ndim);
        while (i > idx + 1) {
            i -= 1;
            std.debug.assert(self.shape.?[i] >= 0);
            st *= @intCast(self.shape.?[i]);
        }
        return st;
    }

    pub fn checkedNumel(self: *const DLTensor) !u64 {
        if (self.ndim < 0 or self.ndim > @as(i32, @intCast(max_ndim))) return error.InvalidRank;
        const nd: usize = @intCast(self.ndim);
        if (nd > 0 and self.shape == null) return error.InvalidShape;
        var n: u64 = 1;
        for (0..nd) |i| {
            const d = self.shape.?[i];
            if (d < 0) return error.InvalidShape;
            n = std.math.mul(u64, n, @intCast(d)) catch return error.ShapeOverflow;
        }
        return n;
    }

    pub fn numel(self: *const DLTensor) u64 {
        std.debug.assert(self.ndim >= 0);
        var n: u64 = 1;
        const nd: usize = @intCast(self.ndim);
        if (nd > 0) std.debug.assert(self.shape != null);
        for (0..nd) |i| {
            std.debug.assert(self.shape.?[i] >= 0);
            n *= @intCast(self.shape.?[i]);
        }
        return n;
    }

    pub fn elemBytes(self: *const DLTensor) u64 {
        return (@as(u64, self.dtype.bits) * @as(u64, self.dtype.lanes) + 7) / 8;
    }

    pub fn checkedNbytes(self: *const DLTensor) !u64 {
        const n = try self.checkedNumel();
        return std.math.mul(u64, n, self.elemBytes()) catch return error.ShapeOverflow;
    }

    /// Physical byte span from `addr()` to one byte past the highest-offset element.
    pub fn checkedSpanBytes(self: *const DLTensor) !u64 {
        const n = try self.checkedNumel();
        if (n == 0) return 0;
        const eb = self.elemBytes();
        if (self.strides == null or self.ndim == 0) {
            return std.math.mul(u64, n, eb) catch return error.ShapeOverflow;
        }
        const nd: usize = @intCast(self.ndim);
        var max_off: u64 = 0;
        for (0..nd) |i| {
            const d = try self.checkedDim(i);
            const st = try self.checkedStride(i);
            if (d > 1) {
                const span = std.math.mul(u64, d - 1, st) catch return error.ShapeOverflow;
                max_off = std.math.add(u64, max_off, span) catch return error.ShapeOverflow;
            }
        }
        const span_elems = std.math.add(u64, max_off, 1) catch return error.ShapeOverflow;
        return std.math.mul(u64, span_elems, eb) catch return error.ShapeOverflow;
    }

    /// Rejects writable strided views whose active axes (`dim > 1`) can alias
    /// the same element address (for example, zero broadcast strides or
    /// overlapping outer strides).
    pub fn requireNonOverlapping(self: *const DLTensor) !void {
        const n = try self.checkedNumel();
        if (n <= 1 or self.strides == null) return;
        const nd: usize = @intCast(self.ndim);
        const AxisSpan = struct { st: u64, d: u64 };
        var active: [max_ndim]AxisSpan = undefined;
        var count: usize = 0;
        for (0..nd) |i| {
            const d = try self.checkedDim(i);
            const st = try self.checkedStride(i);
            if (d > 1) {
                if (st == 0) return error.InvalidStride;
                active[count] = .{ .st = st, .d = d };
                count += 1;
            }
        }
        // Sort active axes by ascending stride (count <= max_ndim = 8).
        var i: usize = 1;
        while (i < count) : (i += 1) {
            const key = active[i];
            var j = i;
            while (j > 0 and active[j - 1].st > key.st) : (j -= 1) {
                active[j] = active[j - 1];
            }
            active[j] = key;
        }
        var max_off: u64 = 0;
        for (active[0..count]) |ax| {
            if (ax.st <= max_off) return error.InvalidStride;
            const span = std.math.mul(u64, ax.d - 1, ax.st) catch return error.ShapeOverflow;
            max_off = std.math.add(u64, max_off, span) catch return error.ShapeOverflow;
        }
    }

    pub fn nbytes(self: *const DLTensor) u64 {
        return self.numel() * self.elemBytes();
    }

    pub fn isContiguous(self: *const DLTensor) bool {
        if (self.ndim < 0) return false;
        const nd: usize = @intCast(self.ndim);
        if (nd == 0) return true;
        if (self.shape == null) return false;
        for (0..nd) |j| {
            if (self.shape.?[j] < 0) return false;
        }
        if (self.strides) |s| {
            for (0..nd) |j| {
                if (s[j] < 0) return false;
            }
        } else return true;
        var expected: i64 = 1;
        var i: usize = nd;
        while (i > 0) {
            i -= 1;
            const sz = self.shape.?[i];
            if (sz == 0) return true;
            const st = self.strides.?[i];
            if (sz > 1 and st != expected) return false;
            expected = std.math.mul(i64, expected, sz) catch return false;
        }
        return true;
    }

    pub fn isCpu(self: *const DLTensor) bool {
        return self.device.device_type == kDLCPU;
    }

    pub fn isCuda(self: *const DLTensor) bool {
        return self.device.device_type == kDLCUDA;
    }

    pub fn isBf16(self: *const DLTensor) bool {
        return self.dtype.code == kDLBfloat and self.dtype.bits == 16 and self.dtype.lanes == 1;
    }

    pub fn isF16(self: *const DLTensor) bool {
        return self.dtype.code == kDLFloat and self.dtype.bits == 16 and self.dtype.lanes == 1;
    }

    pub fn isF32(self: *const DLTensor) bool {
        return self.dtype.code == kDLFloat and self.dtype.bits == 32 and self.dtype.lanes == 1;
    }

    pub fn isFp8E4m3(self: *const DLTensor) bool {
        return self.dtype.code == kDLFloat8_e4m3fn and self.dtype.bits == 8 and self.dtype.lanes == 1;
    }

    pub fn isFp8E5m2(self: *const DLTensor) bool {
        return self.dtype.code == kDLFloat8_e5m2 and self.dtype.bits == 8 and self.dtype.lanes == 1;
    }

    pub fn isE8m0(self: *const DLTensor) bool {
        return (self.dtype.code == kDLFloat8_e8m0fnu or self.dtype.code == kDLUInt) and
            self.dtype.bits == 8 and self.dtype.lanes == 1;
    }

    pub fn isI32(self: *const DLTensor) bool {
        return self.dtype.code == kDLInt and self.dtype.bits == 32 and self.dtype.lanes == 1;
    }

    pub fn isU8(self: *const DLTensor) bool {
        return self.dtype.code == kDLUInt and self.dtype.bits == 8 and self.dtype.lanes == 1;
    }
};

pub const Tensor = struct { dl: *const DLTensor };
pub const MutTensor = struct { dl: *const DLTensor };

pub const ParamKind = enum {
    tensor,
    opt_tensor,
    mut_tensor,
    opt_mut_tensor,
    int,
    int_enum,
    float,
    bool,

    pub fn fromZigType(comptime T: type) ParamKind {
        if (T == Tensor) return .tensor;
        if (T == ?Tensor) return .opt_tensor;
        if (T == MutTensor) return .mut_tensor;
        if (T == ?MutTensor) return .opt_mut_tensor;
        if (T == i64 or T == Dim) return .int;
        if (T == f64) return .float;
        if (T == bool) return .bool;
        if (@typeInfo(T) == .@"enum" and @typeInfo(T).@"enum".tag_type == i64) return .int_enum;
        @compileError("Unsupported op parameter type: " ++ @typeName(T) ++
            " (allowed: Tensor, ?Tensor, MutTensor, ?MutTensor, i64, Dim, enum(i64), f64, bool)");
    }
};

pub const ElementType = enum(u8) {
    bf16 = 1,
    f16 = 2,
    f32 = 3,
    fp8_e4m3 = 4,
    fp8_e5m2 = 5,
    e8m0 = 6,
    u8 = 7,
    i32 = 8,
    i64 = 9,
    bool = 10,

    pub fn toDL(self: ElementType) DLDataType {
        return switch (self) {
            .bf16 => .{ .code = kDLBfloat, .bits = 16, .lanes = 1 },
            .f16 => .{ .code = kDLFloat, .bits = 16, .lanes = 1 },
            .f32 => .{ .code = kDLFloat, .bits = 32, .lanes = 1 },
            .fp8_e4m3 => .{ .code = kDLFloat8_e4m3fn, .bits = 8, .lanes = 1 },
            .fp8_e5m2 => .{ .code = kDLFloat8_e5m2, .bits = 8, .lanes = 1 },
            .e8m0 => .{ .code = kDLFloat8_e8m0fnu, .bits = 8, .lanes = 1 },
            .u8 => .{ .code = kDLUInt, .bits = 8, .lanes = 1 },
            .i32 => .{ .code = kDLInt, .bits = 32, .lanes = 1 },
            .i64 => .{ .code = kDLInt, .bits = 64, .lanes = 1 },
            .bool => .{ .code = kDLBool, .bits = 8, .lanes = 1 },
        };
    }

    pub fn fromDL(dt: DLDataType) !ElementType {
        if (dt.lanes != 1) return error.UnsupportedDtype;
        if (dt.code == kDLBfloat and dt.bits == 16) return .bf16;
        if (dt.code == kDLFloat and dt.bits == 16) return .f16;
        if (dt.code == kDLFloat and dt.bits == 32) return .f32;
        if (dt.code == kDLFloat8_e4m3fn and dt.bits == 8) return .fp8_e4m3;
        if (dt.code == kDLFloat8_e5m2 and dt.bits == 8) return .fp8_e5m2;
        if (dt.code == kDLFloat8_e8m0fnu and dt.bits == 8) return .e8m0;
        if (dt.code == kDLUInt and dt.bits == 8) return .u8;
        if (dt.code == kDLInt and dt.bits == 32) return .i32;
        if (dt.code == kDLInt and dt.bits == 64) return .i64;
        if (dt.code == kDLBool and dt.bits == 8) return .bool;
        return error.UnsupportedDtype;
    }

    pub fn byteSize(self: ElementType) u64 {
        return switch (self) {
            .fp8_e4m3, .fp8_e5m2, .e8m0, .u8, .bool => 1,
            .bf16, .f16 => 2,
            .f32, .i32 => 4,
            .i64 => 8,
        };
    }

    pub fn isE8m0Compatible(self: ElementType) bool {
        return self == .e8m0 or self == .u8;
    }

    pub fn matchesActual(expected: ElementType, actual: ElementType) bool {
        if (expected == actual) return true;
        if (expected == .e8m0 and actual == .u8) return true;
        if (expected == .u8 and actual == .e8m0) return true;
        return false;
    }

    /// Maps Zig `ElementType` to the PyTorch dtype expression used in `_output_allocators.py`.
    /// `.e8m0` maps to `torch.uint8` because PyTorch 2.16 AOTInductor's `aoti_torch_empty_strided`
    /// has no C-shim dtype entry for `float8_e8m0fnu` and falls back to `proxy_executor`;
    /// `torch.uint8` has identical 1-byte layout and is accepted by `DLTensor.isE8m0()`.
    pub fn pythonDtypeExpr(self: ElementType) []const u8 {
        return switch (self) {
            .bf16 => "torch.bfloat16",
            .f16 => "torch.float16",
            .f32 => "torch.float32",
            .fp8_e4m3 => "torch.float8_e4m3fn",
            .fp8_e5m2 => "torch.float8_e5m2",
            .e8m0 => "torch.uint8",
            .u8 => "torch.uint8",
            .i32 => "torch.int32",
            .i64 => "torch.int64",
            .bool => "torch.bool",
        };
    }

    pub fn jsonName(self: ElementType) []const u8 {
        return @tagName(self);
    }

    pub fn fromJsonName(name: []const u8) !ElementType {
        return std.meta.stringToEnum(ElementType, name) orelse error.UnsupportedDtype;
    }
};

pub const max_ndim: usize = 8;
pub const max_params: usize = 24;
pub const max_outputs: usize = 8;

/// Orthogonal semantic role of an output buffer.
pub const BufferRole = enum(u8) {
    output = 0,
    workspace = 1,
};

/// Orthogonal memory stride and shape validation rule for an output buffer.
pub const StrideRule = enum(u8) {
    contiguous = 0,
    row_major_strided = 1,
    col_major_2d = 2,
    last_axis_contiguous = 3,
    trailing_singleton_or_1d = 4,
    byte_capacity_at_least = 5,
};

/// Whether a caller left an output defaulted, explicitly omitted it, or requested it.
pub const OutputPresence = enum(u8) {
    default = 0,
    omitted = 1,
    requested = 2,
};

/// Hardware compute unit that bounds an op's FLOP rate for Speed-of-Light roofline analysis.
pub const ComputeUnit = enum(u8) {
    none = 0,
    bf16_tensor_core = 1,
    fp8_tensor_core = 2,
    mxfp8_tensor_core = 3,
};

pub const WorkCounts = extern struct {
    flop_count: u64,
    read_bytes: u64,
    write_bytes: u64,
    compute_unit: ComputeUnit,
    pad: [7]u8 = @splat(0),

    pub fn totalBytes(self: WorkCounts) u64 {
        return self.read_bytes +| self.write_bytes;
    }
};

/// Declarative per-field branching metadata read at build time by `emit_python_allocators.zig`
/// so every op's `layouts` is lowered generically into straight-line Python.
pub const LayoutBranch = union(enum) {
    /// Enumerate every variant of an `enum(i64)` parameter field.
    enum_values,
    /// Branch on `false` / `true` for a `bool` scalar field.
    bool_values,
    /// Branch on `null` vs present for an `?Tensor` or `?MutTensor` field.
    presence,
    /// Branch on caller-selected `ElementType` for a `MutTensor` or `?MutTensor`.
    element_types: []const ElementType,
    /// Caller may override the trailing axis extent (e.g. unpadded `n <= padded_n`).
    last_extent_override,
    /// Caller supplies full output shape, element type, and device (e.g. `randn`).
    caller_shape_and_element,
    /// Branch on input tensor rank (e.g. 2D vs 3D `quantize_mxfp8`).
    ranks: []const u8,
};

/// ABI int64 whose value participates in symbolic shape arithmetic.
pub const Dim = enum(i64) { _ };
pub fn countMutOutputs(comptime Params: type) usize {
    const s_info = @typeInfo(Params).@"struct";
    var m: usize = 0;
    for (s_info.field_types) |ft| {
        const k = ParamKind.fromZigType(ft);
        if (k == .mut_tensor or k == .opt_mut_tensor) m += 1;
    }
    return m;
}

pub fn OutputLayoutArgs(comptime Evaluator: type, comptime Params: type) type {
    @setEvalBranchQuota(10_000);
    const s_info = @typeInfo(Params).@"struct";
    const N = s_info.field_names.len;
    var names: [N][]const u8 = undefined;
    var ftypes: [N]type = undefined;
    var attrs: [N]std.builtin.Type.Struct.FieldAttributes = undefined;

    const default_opt_desc: ?Evaluator.TensorDescriptor = null;
    const default_caller_out: Evaluator.CallerOutput = .{};

    for (0..N) |i| {
        const fname = s_info.field_names[i];
        const kind = ParamKind.fromZigType(s_info.field_types[i]);
        names[i] = fname;
        switch (kind) {
            .tensor => {
                ftypes[i] = Evaluator.TensorDescriptor;
                attrs[i] = .{};
            },
            .opt_tensor => {
                ftypes[i] = ?Evaluator.TensorDescriptor;
                attrs[i] = .{ .default_value_ptr = &default_opt_desc };
            },
            .mut_tensor, .opt_mut_tensor => {
                ftypes[i] = Evaluator.CallerOutput;
                attrs[i] = .{ .default_value_ptr = &default_caller_out };
            },
            .int => {
                ftypes[i] = if (s_info.field_types[i] == Dim) Evaluator.Extent else i64;
                attrs[i] = .{};
            },
            .int_enum => {
                ftypes[i] = s_info.field_types[i];
                attrs[i] = .{};
            },
            .float => {
                ftypes[i] = f64;
                attrs[i] = .{};
            },
            .bool => {
                ftypes[i] = bool;
                attrs[i] = .{};
            },
        }
    }
    return @Struct(.auto, null, &names, &ftypes, &attrs);
}

pub fn OutputLayouts(comptime Evaluator: type, comptime Params: type) type {
    const s_info = @typeInfo(Params).@"struct";
    const M = countMutOutputs(Params);
    var names: [M][]const u8 = undefined;
    var ftypes: [M]type = undefined;
    var attrs: [M]std.builtin.Type.Struct.FieldAttributes = undefined;
    const default_null_buf: ?Evaluator.OutputBuffer = null;

    var out_idx: usize = 0;
    for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = ParamKind.fromZigType(ft);
        if (k == .mut_tensor) {
            names[out_idx] = fname;
            ftypes[out_idx] = Evaluator.OutputBuffer;
            attrs[out_idx] = .{};
            out_idx += 1;
        } else if (k == .opt_mut_tensor) {
            names[out_idx] = fname;
            ftypes[out_idx] = ?Evaluator.OutputBuffer;
            attrs[out_idx] = .{ .default_value_ptr = &default_null_buf };
            out_idx += 1;
        }
    }
    return @Struct(.auto, null, &names, &ftypes, &attrs);
}

// ============================================================================
// Common work-counting helpers on concrete `DLTensor` / `Tensor` / `MutTensor`.
// ============================================================================

pub inline fn checkedAddU64(a: u64, b: u64) !u64 {
    return std.math.add(u64, a, b) catch return error.ShapeOverflow;
}

pub inline fn checkedMulU64(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b) catch return error.ShapeOverflow;
}

pub inline fn checkedLeadingAxisProductDL(dl: *const DLTensor) !u64 {
    if (dl.ndim < 0 or dl.ndim > @as(i32, @intCast(max_ndim))) return error.InvalidRank;
    if (dl.ndim <= 1) return 1;
    var rows: u64 = 1;
    const lead: usize = @intCast(dl.ndim - 1);
    for (0..lead) |i| rows = try checkedMulU64(rows, try dl.checkedDim(i));
    return rows;
}

pub inline fn checkedLastAxisDL(dl: *const DLTensor) !u64 {
    if (dl.ndim < 0 or dl.ndim > @as(i32, @intCast(max_ndim))) return error.InvalidRank;
    if (dl.ndim == 0) return 0;
    return dl.checkedDim(@intCast(dl.ndim - 1));
}

pub inline fn checkedOptionalBytesDL(t: ?Tensor) !u64 {
    return if (t) |x| x.dl.checkedNbytes() else 0;
}

pub inline fn checkedOptionalMutBytesDL(t: ?MutTensor) !u64 {
    return if (t) |x| x.dl.checkedNbytes() else 0;
}

pub inline fn leadingAxisProductDL(dl: *const DLTensor) u64 {
    if (dl.ndim <= 1) return 1;
    var rows: u64 = 1;
    const lead: usize = @intCast(dl.ndim - 1);
    for (0..lead) |i| rows *= dl.dim(i);
    return rows;
}

pub inline fn lastAxisDL(dl: *const DLTensor) u64 {
    if (dl.ndim <= 0) return 0;
    return dl.dim(@intCast(dl.ndim - 1));
}

pub inline fn optionalBytesDL(t: ?Tensor) u64 {
    return if (t) |x| x.dl.nbytes() else 0;
}

pub inline fn optionalMutBytesDL(t: ?MutTensor) u64 {
    return if (t) |x| x.dl.nbytes() else 0;
}

// ============================================================================
// HostLayoutEvaluator: concrete `u64` inline arithmetic, zero symbolic tape.
// ============================================================================

const Descriptors = struct {
    pub const is_symbolic = false;
    pub const Extent = u64;
    pub const ElementVal = ElementType;
    pub const Device = DLDevice;

    device: DeviceInfo,

    pub const TensorDescriptor = struct {
        element_type: ElementType,
        ndim: u8,
        shape: [max_ndim]u64 = @splat(0),
        device: DLDevice = .{ .device_type = kDLCUDA, .device_id = 0 },

        pub fn init(dims: []const u64, element_type: ElementType) TensorDescriptor {
            return initCuda(dims, element_type, 0);
        }

        pub fn initCuda(dims: []const u64, element_type: ElementType, device_id: i32) TensorDescriptor {
            std.debug.assert(dims.len <= max_ndim);
            var d: TensorDescriptor = .{
                .element_type = element_type,
                .ndim = @intCast(dims.len),
                .device = .{ .device_type = kDLCUDA, .device_id = device_id },
            };
            for (dims, 0..) |v, i| d.shape[i] = v;
            return d;
        }

        pub fn fromDL(dl: *const DLTensor) !TensorDescriptor {
            if (dl.ndim < 0 or dl.ndim > @as(i32, @intCast(max_ndim))) return error.InvalidRank;
            const nd: usize = @intCast(dl.ndim);
            if (nd > 0 and dl.shape == null) return error.InvalidShape;
            var d: TensorDescriptor = .{
                .element_type = try ElementType.fromDL(dl.dtype),
                .ndim = @intCast(nd),
                .device = dl.device,
            };
            for (0..nd) |i| {
                const v = dl.shape.?[i];
                if (v < 0) return error.InvalidShape;
                d.shape[i] = @intCast(v);
            }
            return d;
        }

        pub inline fn is4DScaleAtom(self: TensorDescriptor) bool {
            return self.ndim == 4 and self.shape[2] == 32 and self.shape[3] == 16;
        }

        pub inline fn numel(self: TensorDescriptor) u64 {
            var total: u64 = 1;
            for (0..self.ndim) |i| total *|= self.shape[i];
            return total;
        }
    };

    pub const CallerOutput = struct {
        presence: OutputPresence = .default,
        element_type: ?ElementType = null,
        ndim: ?u8 = null,
        shape: [max_ndim]u64 = @splat(0),
        last_extent: ?u64 = null,
        device: ?DLDevice = null,

        pub const default: CallerOutput = .{};
        pub const omitted: CallerOutput = .{ .presence = .omitted };
        pub const requested: CallerOutput = .{ .presence = .requested };

        pub fn withElementType(et: ElementType) CallerOutput {
            return .{ .presence = .requested, .element_type = et };
        }

        pub fn withShape(dims: []const u64, et: ElementType) CallerOutput {
            return withShapeOn(dims, et, .{ .device_type = kDLCUDA, .device_id = 0 });
        }

        pub fn withShapeOn(dims: []const u64, et: ElementType, dev: DLDevice) CallerOutput {
            var c: CallerOutput = .{
                .presence = .requested,
                .element_type = et,
                .ndim = @intCast(dims.len),
                .last_extent = if (dims.len > 0) dims[dims.len - 1] else null,
                .device = dev,
            };
            for (dims, 0..) |d, i| c.shape[i] = d;
            return c;
        }

        pub fn withLastExtent(n: u64) CallerOutput {
            return .{ .presence = .requested, .last_extent = n };
        }

        pub inline fn effectiveLastExtent(self: CallerOutput) ?u64 {
            if (self.last_extent) |le| return le;
            if (self.ndim) |nd| {
                if (nd > 0) return self.shape[nd - 1];
            }
            return null;
        }

        pub fn fromDL(dl: *const DLTensor) !CallerOutput {
            if (dl.ndim < 0 or dl.ndim > @as(i32, @intCast(max_ndim))) return error.InvalidRank;
            const nd: usize = @intCast(dl.ndim);
            if (nd > 0 and dl.shape == null) return error.InvalidShape;
            var c: CallerOutput = .{
                .presence = .requested,
                .element_type = try ElementType.fromDL(dl.dtype),
                .ndim = @intCast(nd),
                .last_extent = null,
                .device = dl.device,
            };
            for (0..nd) |i| {
                const v = dl.shape.?[i];
                if (v < 0) return error.InvalidShape;
                c.shape[i] = @intCast(v);
            }
            if (nd > 0) c.last_extent = c.shape[nd - 1];
            return c;
        }

        pub fn fromOptDL(opt_t: ?MutTensor) !CallerOutput {
            if (opt_t) |t| return fromDL(t.dl);
            return .{ .presence = .default };
        }
    };

    pub const OutputBuffer = struct {
        role: BufferRole = .output,
        stride_rule: StrideRule = .contiguous,
        element_type: ElementType,
        ndim: u8,
        shape: [max_ndim]u64 = @splat(0),
        strides: [max_ndim]u64 = @splat(0),
        has_custom_strides: bool = false,
        device: DLDevice = .{ .device_type = kDLCUDA, .device_id = 0 },

        pub fn dims(self: *const OutputBuffer) []const u64 {
            return self.shape[0..self.ndim];
        }

        pub fn strideSlice(self: *const OutputBuffer) []const u64 {
            return self.strides[0..self.ndim];
        }

        pub fn numel(self: OutputBuffer) !u64 {
            var n: u64 = 1;
            for (0..self.ndim) |i| {
                n = std.math.mul(u64, n, self.shape[i]) catch return error.ShapeOverflow;
            }
            return n;
        }

        pub fn nbytes(self: OutputBuffer) !u64 {
            const n = try self.numel();
            return std.math.mul(u64, n, self.element_type.byteSize()) catch return error.ShapeOverflow;
        }

        pub fn allocBytes(self: OutputBuffer) !u64 {
            const n = try self.numel();
            if (n == 0) return 0;
            if (!self.has_custom_strides or self.ndim == 0) return self.nbytes();
            var max_off: u64 = 0;
            for (0..self.ndim) |i| {
                if (self.shape[i] > 1) {
                    const span = std.math.mul(u64, self.shape[i] - 1, self.strides[i]) catch return error.ShapeOverflow;
                    max_off = std.math.add(u64, max_off, span) catch return error.ShapeOverflow;
                }
            }
            const span_elems = std.math.add(u64, max_off, 1) catch return error.ShapeOverflow;
            return std.math.mul(u64, span_elems, self.element_type.byteSize()) catch return error.ShapeOverflow;
        }

        pub fn validateDL(self: OutputBuffer, dl: *const DLTensor) !void {
            std.debug.assert(self.ndim <= max_ndim);
            if (dl.device.device_type != self.device.device_type) {
                return if (self.device.device_type == kDLCUDA) error.ExpectedCudaTensor else error.DeviceMismatch;
            }
            if (self.device.device_type == kDLCUDA and dl.device.device_id != self.device.device_id) {
                return error.DeviceMismatch;
            }

            if (self.role == .workspace or self.stride_rule == .byte_capacity_at_least) {
                if (dl.dtype.lanes != 1 or dl.dtype.bits == 0) return error.UnsupportedDtype;
                const req_bytes = try self.nbytes();
                const dl_bytes = try dl.checkedNbytes();
                if (!dl.isContiguous()) return error.ExpectedContiguous;
                if (dl_bytes < req_bytes) return error.WorkspaceTooSmall;
                if (req_bytes > 0) {
                    if (dl.data == null) return error.NullPointer;
                    const base = try dl.checkedAddr();
                    _ = std.math.add(u64, base, req_bytes) catch return error.AddressOverflow;
                }
                return;
            }

            const actual_et = try ElementType.fromDL(dl.dtype);
            if (!self.element_type.matchesActual(actual_et)) return error.InvalidDtype;
            if (dl.ndim < 0) return error.InvalidRank;

            if (self.stride_rule == .trailing_singleton_or_1d) {
                const expected_rows = try self.numel();
                const nd: usize = @intCast(dl.ndim);
                if (nd == 0 or nd > max_ndim) return error.InvalidRank;
                if (dl.shape == null) return error.InvalidShape;
                for (0..nd) |i| {
                    if (dl.shape.?[i] < 0) return error.InvalidShape;
                }
                if (nd == 1) {
                    if (dl.dim(0) != expected_rows) return error.ShapeMismatch;
                } else if (nd == 2) {
                    if (dl.dim(0) != expected_rows or dl.dim(1) != 1) return error.ShapeMismatch;
                } else {
                    if (nd != self.ndim) return error.ShapeMismatch;
                    if (dl.dim(nd - 1) != 1 or (try dl.checkedNumel()) != expected_rows) {
                        return error.ShapeMismatch;
                    }
                }
                if (!dl.isContiguous()) return error.ExpectedContiguous;
                if (expected_rows > 0) {
                    if (dl.data == null) return error.NullPointer;
                    const base = try dl.checkedAddr();
                    const span = try dl.checkedSpanBytes();
                    _ = std.math.add(u64, base, span) catch return error.AddressOverflow;
                }
                return;
            }

            if (dl.ndim != @as(i32, self.ndim)) return error.InvalidRank;
            const nd: usize = self.ndim;
            if (nd > 0 and dl.shape == null) return error.InvalidShape;
            for (0..nd) |i| {
                if (dl.shape.?[i] < 0 or @as(u64, @intCast(dl.shape.?[i])) != self.shape[i]) return error.ShapeMismatch;
            }
            if (dl.strides) |s| {
                for (0..nd) |i| {
                    if (s[i] < 0) return error.InvalidStride;
                }
            }
            const total = try self.numel();
            if (total == 0) {
                _ = try dl.checkedAddr();
                return;
            }
            if (dl.data == null) return error.NullPointer;
            const base = try dl.checkedAddr();
            const span_bytes = try dl.checkedSpanBytes();
            _ = std.math.add(u64, base, span_bytes) catch return error.AddressOverflow;

            switch (self.stride_rule) {
                .contiguous => {
                    if (!dl.isContiguous()) return error.ExpectedContiguous;
                },
                .col_major_2d => {
                    if (nd != 2) return error.InvalidRank;
                    const rows = self.shape[0];
                    const cols = self.shape[1];
                    if (rows > 1 and (try dl.checkedStride(0)) != 1) return error.InvalidStride;
                    if (cols > 1 and (try dl.checkedStride(1)) < rows) return error.InvalidStride;
                },
                .row_major_strided => {
                    if (nd >= 1) {
                        const last = self.shape[nd - 1];
                        if (last > 1 and (try dl.checkedStride(nd - 1)) != 1) return error.InvalidStride;
                        var row_stride: ?u64 = null;
                        var running_span: u64 = last;
                        var i: usize = nd - 1;
                        while (i > 0) {
                            i -= 1;
                            const d_i = self.shape[i];
                            if (d_i <= 1) continue;
                            const st = try dl.checkedStride(i);
                            if (row_stride == null) {
                                if (st < last) return error.InvalidStride;
                                row_stride = st;
                                running_span = std.math.mul(u64, st, d_i) catch return error.InvalidStride;
                            } else {
                                if (st != running_span) return error.ExpectedContiguous;
                                running_span = std.math.mul(u64, st, d_i) catch return error.InvalidStride;
                            }
                        }
                    }
                },
                .last_axis_contiguous => {
                    if (nd >= 1) {
                        const last = self.shape[nd - 1];
                        if (last > 1 and (try dl.checkedStride(nd - 1)) != 1) return error.InvalidStride;
                    }
                    try dl.requireNonOverlapping();
                },
                .trailing_singleton_or_1d, .byte_capacity_at_least => unreachable,
            }
        }
    };

    // --- Pure inline u64 arithmetic ---
};
pub const HostLayoutEvaluator = HostEvaluator(.full);
pub fn HostEvaluator(comptime mode: enum { full, validate_outputs_only }) type {
    return struct {
        device: DeviceInfo,
        overflow: ?*bool = null,
        pub const is_symbolic = Descriptors.is_symbolic;
        pub const Extent = Descriptors.Extent;
        pub const ElementVal = Descriptors.ElementVal;
        pub const Device = Descriptors.Device;
        pub const TensorDescriptor = Descriptors.TensorDescriptor;
        pub const CallerOutput = Descriptors.CallerOutput;
        pub const OutputBuffer = Descriptors.OutputBuffer;

        inline fn noteOverflow(self: *const @This()) void {
            if (self.overflow) |p| p.* = true;
        }

        pub inline fn hasOverflow(self: *const @This()) bool {
            return if (self.overflow) |p| p.* else false;
        }

        pub inline fn constant(_: *const @This(), comptime v: u64) u64 {
            return v;
        }

        pub inline fn add(self: *const @This(), a: u64, b: u64) u64 {
            return std.math.add(u64, a, b) catch {
                self.noteOverflow();
                return 0;
            };
        }

        pub inline fn sub(self: *const @This(), a: u64, b: u64) u64 {
            return std.math.sub(u64, a, b) catch {
                self.noteOverflow();
                return 0;
            };
        }

        pub inline fn mul(self: *const @This(), a: u64, b: u64) u64 {
            return std.math.mul(u64, a, b) catch {
                self.noteOverflow();
                return 0;
            };
        }

        pub inline fn divExact(self: *const @This(), a: u64, b: u64) u64 {
            if (b == 0) {
                self.noteOverflow();
                return 0;
            }
            return a / b;
        }

        pub inline fn divFloor(self: *const @This(), a: u64, b: u64) u64 {
            if (b == 0) {
                self.noteOverflow();
                return 0;
            }
            return a / b;
        }

        pub inline fn ceilDiv(self: *const @This(), a: u64, b: u64) u64 {
            if (b == 0) {
                self.noteOverflow();
                return 0;
            }
            return if (a == 0) 0 else (a - 1) / b + 1;
        }

        pub inline fn alignUp(self: *const @This(), a: u64, comptime alignment: u64) u64 {
            comptime std.debug.assert(alignment > 0);
            if (a == 0) return 0;
            const q = (a - 1) / alignment + 1;
            return std.math.mul(u64, q, alignment) catch {
                self.noteOverflow();
                return 0;
            };
        }

        pub inline fn max(_: *const @This(), a: u64, b: u64) u64 {
            return @max(a, b);
        }

        pub inline fn min(_: *const @This(), a: u64, b: u64) u64 {
            return @min(a, b);
        }

        pub inline fn selectEq(_: *const @This(), lhs: u64, rhs: u64, when_eq: u64, when_ne: u64) u64 {
            return if (lhs == rhs) when_eq else when_ne;
        }

        pub inline fn axis(_: *const @This(), desc: TensorDescriptor, idx: usize) u64 {
            return desc.shape[idx];
        }

        pub inline fn lastAxis(_: *const @This(), desc: TensorDescriptor) u64 {
            return if (desc.ndim == 0) 0 else desc.shape[desc.ndim - 1];
        }

        pub inline fn leadingAxisProduct(self: *const @This(), desc: TensorDescriptor) u64 {
            if (desc.ndim <= 1) return 1;
            var acc: u64 = desc.shape[0];
            for (1..desc.ndim - 1) |i| {
                acc = std.math.mul(u64, acc, desc.shape[i]) catch {
                    self.noteOverflow();
                    return 0;
                };
            }
            return acc;
        }

        pub inline fn rankEquals(_: *const @This(), desc: TensorDescriptor, comptime rank: u8) bool {
            return desc.ndim == rank;
        }

        pub inline fn deviceSmCount(self: *const @This()) u64 {
            return self.device.sm_count;
        }

        pub inline fn deviceCcMajor(self: *const @This()) u64 {
            return self.device.cc_major;
        }

        // --- Element type, device & validation helpers ---
        pub inline fn elementOf(_: *const @This(), desc: TensorDescriptor) ElementType {
            return desc.element_type;
        }

        pub inline fn elementLit(_: *const @This(), comptime et: ElementType) ElementType {
            return et;
        }

        pub inline fn deviceOf(_: *const @This(), desc: TensorDescriptor) DLDevice {
            return desc.device;
        }

        pub inline fn requireRank(_: *const @This(), desc: TensorDescriptor, comptime expected: u8) !void {
            if (desc.ndim != expected) return error.InvalidRank;
        }

        pub inline fn requireMinRank(_: *const @This(), desc: TensorDescriptor, comptime min_r: u8) !void {
            if (desc.ndim < min_r) return error.InvalidRank;
        }

        pub inline fn requireElement(_: *const @This(), desc: TensorDescriptor, comptime expected: ElementType, comptime err: anyerror) !void {
            if (desc.element_type != expected) return err;
        }

        pub inline fn requireElementIn(_: *const @This(), desc: TensorDescriptor, comptime allowed: []const ElementType) !void {
            inline for (allowed) |et| {
                if (desc.element_type == et) return;
            }
            return error.InvalidDtype;
        }

        pub inline fn requireNotF32WithBf16Weight(_: *const @This(), x: TensorDescriptor, w: TensorDescriptor) !void {
            if (x.element_type == .f32 and w.element_type == .bf16) return error.InvalidDtype;
        }

        pub inline fn requireCuda(_: *const @This(), desc: TensorDescriptor) !void {
            if (desc.device.device_type != kDLCUDA) return error.ExpectedCudaTensor;
        }

        pub inline fn requireSameCudaDevice(_: *const @This(), a: TensorDescriptor, b: TensorDescriptor) !void {
            if (b.device.device_type != kDLCUDA) return error.ExpectedCudaTensor;
            if (b.device.device_id != a.device.device_id) return error.DeviceMismatch;
        }

        pub inline fn requireCpuOrCuda(_: *const @This(), dev: DLDevice) !void {
            if (dev.device_type != kDLCUDA and dev.device_type != kDLCPU) return error.UnsupportedDevice;
        }

        pub inline fn requireExtentEq(_: *const @This(), a: u64, b: u64) !void {
            if (a != b) return error.ShapeMismatch;
        }

        pub inline fn requireExtentEqIfPos(_: *const @This(), a: u64, b: u64) !void {
            if (a > 0 and b != a) return error.ShapeMismatch;
        }

        pub inline fn requireExtentLe(_: *const @This(), a: u64, b: u64, comptime err: anyerror) !void {
            if (a > b) return err;
        }

        pub inline fn requirePositive(_: *const @This(), a: u64, comptime err: anyerror) !void {
            if (a == 0) return err;
        }

        pub inline fn requireDivisibleBy(_: *const @This(), a: u64, b: u64, comptime err: anyerror) !u64 {
            if (b == 0 or a % b != 0) return err;
            return a / b;
        }
        pub inline fn requireDivisible(_: *const @This(), a: u64, comptime d: u64, comptime err: anyerror) !void {
            if (a > 0 and (a % d) != 0) return err;
        }

        pub inline fn requireU32(_: *const @This(), a: u64) !u32 {
            if (a > std.math.maxInt(u32)) return error.InvalidShape;
            return @intCast(a);
        }

        pub inline fn requireCallerElement(_: *const @This(), caller_out: CallerOutput) !ElementType {
            return caller_out.element_type orelse error.OutputDtypeRequired;
        }

        pub inline fn requireElementValueIn(_: *const @This(), et: ElementType, comptime allowed: []const ElementType) !void {
            inline for (allowed) |a| {
                if (et.matchesActual(a)) return;
            }
            return error.UnsupportedDtype;
        }

        pub inline fn requireCallerElementOpt(_: *const @This(), caller_out: CallerOutput, comptime allowed: []const ElementType) !void {
            if (caller_out.element_type) |et| {
                inline for (allowed) |a| {
                    if (et.matchesActual(a)) return;
                }
                return error.InvalidDtype;
            }
        }

        pub inline fn callerElementOr(_: *const @This(), caller_out: CallerOutput, default_et: ElementType) ElementType {
            return caller_out.element_type orelse default_et;
        }

        pub inline fn callerDeviceOrDefault(_: *const @This(), caller_out: CallerOutput) DLDevice {
            return caller_out.device orelse .{ .device_type = kDLCUDA, .device_id = 0 };
        }

        pub inline fn callerLastExtentOr(_: *const @This(), caller_out: CallerOutput, fallback: u64) u64 {
            return caller_out.effectiveLastExtent() orelse fallback;
        }

        // --- OutputBuffer constructors ---
        pub inline fn buffer(
            _: *const @This(),
            dims: []const u64,
            element_type: ElementType,
            dev: DLDevice,
            stride_rule: StrideRule,
        ) OutputBuffer {
            std.debug.assert(dims.len <= max_ndim);
            var b: OutputBuffer = .{
                .role = .output,
                .stride_rule = stride_rule,
                .element_type = element_type,
                .ndim = @intCast(dims.len),
                .has_custom_strides = false,
                .device = dev,
            };
            for (dims, 0..) |d, i| b.shape[i] = d;
            if (dims.len > 0) {
                b.strides[dims.len - 1] = 1;
                var i: usize = dims.len - 1;
                while (i > 0) {
                    i -= 1;
                    b.strides[i] = b.strides[i + 1] *| b.shape[i + 1];
                }
            }
            return b;
        }

        pub fn bufferFromCaller(
            self: *const @This(),
            caller_out: CallerOutput,
            element_type: ElementType,
            dev: DLDevice,
            stride_rule: StrideRule,
        ) !OutputBuffer {
            const ndim = caller_out.ndim orelse return error.OutputShapeRequired;
            if (ndim > max_ndim) return error.InvalidRank;
            var count: u64 = 1;
            for (0..ndim) |i| {
                count = std.math.mul(u64, count, caller_out.shape[i]) catch return error.ShapeOverflow;
            }
            return self.buffer(caller_out.shape[0..ndim], element_type, dev, stride_rule);
        }

        pub inline fn matchingShape(
            self: *const @This(),
            desc: TensorDescriptor,
            element_type: ElementType,
            stride_rule: StrideRule,
        ) OutputBuffer {
            return self.buffer(desc.shape[0..desc.ndim], element_type, desc.device, stride_rule);
        }

        pub inline fn leadingAxesWithLast(
            self: *const @This(),
            desc: TensorDescriptor,
            last_extent: u64,
            element_type: ElementType,
            stride_rule: StrideRule,
        ) !OutputBuffer {
            if (desc.ndim < 1) return error.InvalidRank;
            var dims: [max_ndim]u64 = undefined;
            for (0..desc.ndim - 1) |i| dims[i] = desc.shape[i];
            dims[desc.ndim - 1] = last_extent;
            return self.buffer(dims[0..desc.ndim], element_type, desc.device, stride_rule);
        }

        pub inline fn columnMajor2D(
            _: *const @This(),
            rows: u64,
            cols: u64,
            element_type: ElementType,
            dev: DLDevice,
        ) OutputBuffer {
            var b: OutputBuffer = .{
                .role = .output,
                .stride_rule = .col_major_2d,
                .element_type = element_type,
                .ndim = 2,
                .has_custom_strides = true,
                .device = dev,
            };
            b.shape[0] = rows;
            b.shape[1] = cols;
            b.strides[0] = 1;
            b.strides[1] = rows;
            return b;
        }

        pub inline fn mxfp8Scales2D(
            self: *const @This(),
            rows: u64,
            cols: u64,
            dev: DLDevice,
        ) OutputBuffer {
            return self.buffer(&.{ self.ceilDiv(rows, 128), self.ceilDiv(cols, 128), 32, 16 }, .e8m0, dev, .contiguous);
        }

        pub inline fn mxfp8Scales3D(
            self: *const @This(),
            batch: u64,
            rows: u64,
            cols: u64,
            dev: DLDevice,
        ) OutputBuffer {
            return self.buffer(&.{ batch, self.ceilDiv(rows, 128), self.ceilDiv(cols, 128), 32, 16 }, .e8m0, dev, .contiguous);
        }

        pub inline fn fp8SwizzledScales2D(
            self: *const @This(),
            rows: u64,
            cols: u64,
            element_type: ElementType,
            dev: DLDevice,
        ) OutputBuffer {
            return self.buffer(&.{ self.ceilDiv(rows, 128), self.ceilDiv(cols, 512), 32, 16 }, element_type, dev, .contiguous);
        }

        pub inline fn exactWorkspace(
            _: *const @This(),
            bytes: u64,
            dev: DLDevice,
        ) OutputBuffer {
            var b: OutputBuffer = .{
                .role = .workspace,
                .stride_rule = .byte_capacity_at_least,
                .element_type = .u8,
                .ndim = 1,
                .device = dev,
            };
            b.shape[0] = bytes;
            b.strides[0] = 1;
            return b;
        }

        pub inline fn symbolicWorkspace(
            self: *const @This(),
            bytes: u64,
            dev: DLDevice,
        ) OutputBuffer {
            return self.exactWorkspace(bytes, dev);
        }

        /// Evaluates a device-dependent workspace policy without branching on `is_symbolic` in op code.
        /// `Policy` must provide `fn exactBytes(dev: DeviceInfo, policy_args: ...) !u64` and
        /// `fn boundBytes(eval: anytype, policy_args: ...) @TypeOf(eval.*).Extent`.
        pub inline fn deviceWorkspace(
            self: *const @This(),
            comptime Policy: type,
            policy_args: anytype,
            dev: DLDevice,
        ) !OutputBuffer {
            if (self.hasOverflow()) return error.ShapeOverflow;
            if (comptime mode == .validate_outputs_only) return self.exactWorkspace(0, dev);
            const bytes = try Policy.exactBytes(self.device, policy_args);
            return self.exactWorkspace(bytes, dev);
        }
    };
}
