//! Pure-Zig accuracy comparator implementing all four `Tolerance` tiers against
//! content-addressed PyTorch reference caches (`.zigfa-ref-cache/<cache_key>/`).
//!
//! - `.bitwise`: hashes GPU output bytes via SHA-256 and compares against `meta.json`
//!   before ever opening `<field>.bin` (opens `.bin` only on mismatch for diagnostics).
//! - `.ulp`: integer ordered-ULP distance across BF16/FP16/FP32/FP8 E4M3/FP8 E5M2.
//! - `.ulp_split`: separate normal vs subnormal ULP limits with optional FTZ tolerance.
//! - `.atol_rtol`: standard `|got - ref| <= atol + rtol * |ref|` with optional outlier cap.

const std = @import("std");
const tl = @import("layout");
const tol_mod = @import("tolerance");
const hash_keys = @import("hash_keys.zig");

pub const ElementType = tl.ElementType;
pub const Tolerance = tol_mod.Tolerance;
pub const OutputTolerance = tol_mod.OutputTolerance;

pub const Heatmap2D = struct {
    width: u32,
    height: u32,
    max_val: f32,
    values: []f32,

    pub fn deinit(self: *Heatmap2D, gpa: std.mem.Allocator) void {
        gpa.free(self.values);
    }
};

pub const CompareResult = struct {
    passed: bool,
    tolerance_label: []const u8,
    total_elements: u64,
    mismatch_count: u64,
    non_finite_count: u64,
    max_abs_diff: f64,
    max_rel_diff: f64,
    max_ulp_diff: u64,
    first_bad_index: ?u64,
    first_bad_coords: [tl.max_ndim]u64 = @splat(0),
    ndim: u8 = 0,
    first_got_bits: u64 = 0,
    first_ref_bits: u64 = 0,
    first_got_f64: f64 = 0.0,
    first_ref_f64: f64 = 0.0,
    hash_only_mismatch: bool = false,
    heatmap: ?Heatmap2D = null,

    pub fn deinit(self: *CompareResult, gpa: std.mem.Allocator) void {
        if (self.heatmap) |*hm| hm.deinit(gpa);
    }
};

pub const RefFieldMeta = struct {
    sha256: [64]u8,
    nbytes: u64,
    element_type: ElementType,
    has_bin: bool,
};

fn decodeFp8E4m3(bits: u8) f64 {
    const sign: f64 = if ((bits & 0x80) != 0) -1.0 else 1.0;
    const exp: u8 = (bits >> 3) & 0x0f;
    const mant: u8 = bits & 0x07;
    if (exp == 0x0f and mant == 0x07) return std.math.nan(f64);
    if (exp == 0) {
        return sign * @as(f64, @floatFromInt(mant)) * std.math.ldexp(@as(f64, 1.0), -9);
    }
    const sig = 1.0 + @as(f64, @floatFromInt(mant)) / 8.0;
    return sign * std.math.ldexp(sig, @as(i32, exp) - 7);
}

fn decodeFp8E5m2(bits: u8) f64 {
    const sign: f64 = if ((bits & 0x80) != 0) -1.0 else 1.0;
    const exp: u8 = (bits >> 2) & 0x1f;
    const mant: u8 = bits & 0x03;
    if (exp == 0x1f) {
        if (mant == 0) return sign * std.math.inf(f64);
        return std.math.nan(f64);
    }
    if (exp == 0) {
        return sign * @as(f64, @floatFromInt(mant)) * std.math.ldexp(@as(f64, 1.0), -16);
    }
    const sig = 1.0 + @as(f64, @floatFromInt(mant)) / 4.0;
    return sign * std.math.ldexp(sig, @as(i32, exp) - 15);
}

fn decodeE8m0(bits: u8) f64 {
    if (bits == 0xff) return std.math.nan(f64);
    return std.math.ldexp(@as(f64, 1.0), @as(i32, bits) - 127);
}

fn decodeBf16(bits: u16) f64 {
    const f32_bits: u32 = @as(u32, bits) << 16;
    const v: f32 = @bitCast(f32_bits);
    return @floatCast(v);
}

fn decodeF16(bits: u16) f64 {
    const v: f16 = @bitCast(bits);
    return @floatCast(v);
}

fn readElementBits(et: ElementType, bytes: []const u8, idx: usize) u64 {
    return switch (et) {
        .fp8_e4m3, .fp8_e5m2, .e8m0, .u8, .bool => bytes[idx],
        .bf16, .f16 => std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little),
        .f32, .i32 => std.mem.readInt(u32, bytes[idx * 4 ..][0..4], .little),
        .i64 => std.mem.readInt(u64, bytes[idx * 8 ..][0..8], .little),
    };
}

fn decodeElementF64(et: ElementType, bits: u64) f64 {
    return switch (et) {
        .bf16 => decodeBf16(@truncate(bits)),
        .f16 => decodeF16(@truncate(bits)),
        .f32 => @floatCast(@as(f32, @bitCast(@as(u32, @truncate(bits))))),
        .fp8_e4m3 => decodeFp8E4m3(@truncate(bits)),
        .fp8_e5m2 => decodeFp8E5m2(@truncate(bits)),
        .e8m0 => decodeE8m0(@truncate(bits)),
        .u8 => @floatFromInt(@as(u8, @truncate(bits))),
        .i32 => @floatFromInt(@as(i32, @bitCast(@as(u32, @truncate(bits))))),
        .i64 => @floatFromInt(@as(i64, @bitCast(bits))),
        .bool => if (bits != 0) 1.0 else 0.0,
    };
}

fn isSubnormalOrZero(et: ElementType, bits: u64) bool {
    return switch (et) {
        .bf16 => ((@as(u16, @truncate(bits)) >> 7) & 0xff) == 0,
        .f16 => ((@as(u16, @truncate(bits)) >> 10) & 0x1f) == 0,
        .f32 => ((@as(u32, @truncate(bits)) >> 23) & 0xff) == 0,
        .fp8_e4m3 => ((@as(u8, @truncate(bits)) >> 3) & 0x0f) == 0,
        .fp8_e5m2 => ((@as(u8, @truncate(bits)) >> 2) & 0x1f) == 0,
        else => false,
    };
}

fn isZeroFloat(et: ElementType, bits: u64) bool {
    return switch (et) {
        .bf16, .f16 => (@as(u16, @truncate(bits)) & 0x7fff) == 0,
        .f32 => (@as(u32, @truncate(bits)) & 0x7fff_ffff) == 0,
        .fp8_e4m3, .fp8_e5m2 => (@as(u8, @truncate(bits)) & 0x7f) == 0,
        else => bits == 0,
    };
}

fn orderedSignedKey(et: ElementType, bits: u64) i64 {
    return switch (et) {
        .bf16, .f16 => blk: {
            const u: u16 = @truncate(bits);
            const mag: i64 = @intCast(u & 0x7fff);
            break :blk if ((u & 0x8000) != 0) -mag else mag;
        },
        .f32 => blk: {
            const u: u32 = @truncate(bits);
            const mag: i64 = @intCast(u & 0x7fff_ffff);
            break :blk if ((u & 0x8000_0000) != 0) -mag else mag;
        },
        .fp8_e4m3, .fp8_e5m2 => blk: {
            const u: u8 = @truncate(bits);
            const mag: i64 = @intCast(u & 0x7f);
            break :blk if ((u & 0x80) != 0) -mag else mag;
        },
        .e8m0, .u8, .bool => @intCast(bits),
        .i32 => @as(i32, @bitCast(@as(u32, @truncate(bits)))),
        .i64 => @bitCast(bits),
    };
}

fn ulpDistance(et: ElementType, a_bits: u64, b_bits: u64) u64 {
    const ka = orderedSignedKey(et, a_bits);
    const kb = orderedSignedKey(et, b_bits);
    const diff: i128 = @as(i128, ka) - @as(i128, kb);
    return @intCast(@abs(diff));
}

fn indexToCoords(idx: u64, shape: []const u64) [tl.max_ndim]u64 {
    var coords: [tl.max_ndim]u64 = @splat(0);
    var rem = idx;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        const d = shape[i];
        if (d > 0) {
            coords[i] = rem % d;
            rem /= d;
        }
    }
    return coords;
}

/// Downsamples elementwise `|got - ref|` into a 2D spatial heatmap (up to `64 x 32`)
/// for 2D/3D/4D tensors when a comparison fails.
pub fn buildHeatmap(
    gpa: std.mem.Allocator,
    et: ElementType,
    got_bytes: []const u8,
    ref_bytes: []const u8,
    shape: []const u64,
) !?Heatmap2D {
    if (shape.len > tl.max_ndim) return error.InvalidRank;
    if (shape.len < 2) return null;
    const elem_size: usize = @intCast(et.byteSize());
    if (got_bytes.len != ref_bytes.len or got_bytes.len % elem_size != 0) return error.BufferSizeMismatch;
    const cols: u64 = shape[shape.len - 1];
    var rows: u64 = 1;
    for (shape[0 .. shape.len - 1]) |d| {
        rows = std.math.mul(u64, rows, d) catch return error.BufferSizeMismatch;
    }
    const total_u64 = std.math.mul(u64, rows, cols) catch return error.BufferSizeMismatch;
    const n_elems: usize = got_bytes.len / elem_size;
    if (total_u64 != n_elems) return error.BufferSizeMismatch;
    if (rows == 0 or cols == 0) return null;

    const hm_w: u32 = @intCast(@min(cols, 64));
    const hm_h: u32 = @intCast(@min(rows, 32));
    const vals = try gpa.alloc(f32, @as(usize, hm_w) * @as(usize, hm_h));
    @memset(vals, 0.0);

    var max_v: f32 = 0.0;
    const total: usize = n_elems;
    const step: usize = @max(@as(usize, 1), total / 262144);
    var idx: usize = 0;
    while (idx < total) : (idx += step) {
        const g_bits = readElementBits(et, got_bytes, idx);
        const r_bits = readElementBits(et, ref_bytes, idx);
        const gf = decodeElementF64(et, g_bits);
        const rf = decodeElementF64(et, r_bits);
        const diff: f32 = if (!std.math.isFinite(gf) or !std.math.isFinite(rf))
            std.math.floatMax(f32)
        else
            @floatCast(@min(@abs(gf - rf), @as(f64, std.math.floatMax(f32))));
        const r: u64 = @as(u64, idx) / cols;
        const c: u64 = @as(u64, idx) % cols;
        const hy: usize = @intCast((r * hm_h) / rows);
        const hx: usize = @intCast((c * hm_w) / cols);
        const slot = &vals[hy * hm_w + hx];
        if (diff > slot.*) slot.* = diff;
        if (std.math.isFinite(diff) and diff > max_v) max_v = diff;
    }

    return .{
        .width = hm_w,
        .height = hm_h,
        .max_val = max_v,
        .values = vals,
    };
}

/// Fast SHA-256 check for `.bitwise` outputs using only `meta.json`'s digest.
pub fn checkBitwiseHash(got_bytes: []const u8, expected_sha256_hex: [64]u8) bool {
    const actual_hex = hash_keys.sha256Hex(got_bytes);
    return std.mem.eql(u8, &actual_hex, &expected_sha256_hex);
}

pub fn toleranceName(tol: Tolerance) []const u8 {
    return switch (tol) {
        .bitwise => "bitwise",
        .ulp => "ulp",
        .ulp_split => "ulp_split",
        .atol_rtol => "atol_rtol",
    };
}

/// Compares contiguous `got_bytes` against contiguous `ref_bytes` under `output_tol`.
/// If `is_split_k` is true and `output_tol.on_split_k` is set, uses the relaxed Split-K tier.
pub fn compareBuffers(
    gpa: std.mem.Allocator,
    et: ElementType,
    shape: []const u64,
    got_bytes: []const u8,
    ref_bytes: []const u8,
    output_tol: OutputTolerance,
    is_split_k: bool,
) !CompareResult {
    if (shape.len > tl.max_ndim) return error.InvalidRank;
    const tol = if (is_split_k) (output_tol.on_split_k orelse output_tol.default) else output_tol.default;
    const elem_size: usize = @intCast(et.byteSize());
    if (got_bytes.len != ref_bytes.len or got_bytes.len % elem_size != 0) {
        return error.BufferSizeMismatch;
    }
    const n_elems: usize = got_bytes.len / elem_size;
    if (shape.len > 0) {
        var shape_elems: u64 = 1;
        for (shape) |d| {
            shape_elems = std.math.mul(u64, shape_elems, d) catch return error.BufferSizeMismatch;
        }
        if (shape_elems != n_elems) return error.BufferSizeMismatch;
    }
    var res: CompareResult = .{
        .passed = true,
        .tolerance_label = toleranceName(tol),
        .total_elements = n_elems,
        .mismatch_count = 0,
        .non_finite_count = 0,
        .max_abs_diff = 0.0,
        .max_rel_diff = 0.0,
        .max_ulp_diff = 0,
        .first_bad_index = null,
        .ndim = @intCast(shape.len),
    };

    if (tol == .bitwise and std.mem.eql(u8, got_bytes, ref_bytes)) {
        return scanEqualBufferNonFinite(et, shape, got_bytes, n_elems, output_tol.require_finite);
    }

    for (0..n_elems) |i| {
        const gb = readElementBits(et, got_bytes, i);
        const rb = readElementBits(et, ref_bytes, i);
        const gf = decodeElementF64(et, gb);
        const rf = decodeElementF64(et, rb);

        const g_fin = std.math.isFinite(gf);
        const r_fin = std.math.isFinite(rf);
        if (!g_fin) res.non_finite_count += 1;

        var bad = false;
        if (output_tol.require_finite and !g_fin) {
            bad = true;
        } else if (!g_fin or !r_fin) {
            bad = (gb != rb);
        } else {
            const abs_diff = @abs(gf - rf);
            const rel_diff = if (@abs(rf) > 0.0) abs_diff / @abs(rf) else abs_diff;
            if (abs_diff > res.max_abs_diff) res.max_abs_diff = abs_diff;
            if (rel_diff > res.max_rel_diff) res.max_rel_diff = rel_diff;
            const ulp = ulpDistance(et, gb, rb);
            if (ulp > res.max_ulp_diff) res.max_ulp_diff = ulp;

            switch (tol) {
                .bitwise => bad = (gb != rb),
                .ulp => |u| bad = (ulp > u.max_ulp),
                .ulp_split => |us| {
                    const either_sub = isSubnormalOrZero(et, gb) or isSubnormalOrZero(et, rb);
                    if (either_sub) {
                        if (us.flush_subnormal_to_zero and isZeroFloat(et, gb) and isSubnormalOrZero(et, rb)) {
                            bad = false;
                        } else {
                            bad = (ulp > us.subnormal_ulp);
                        }
                    } else {
                        bad = (ulp > us.normal_ulp);
                    }
                },
                .atol_rtol => |ar| {
                    bad = abs_diff > (ar.atol + ar.rtol * @abs(rf));
                },
            }
        }

        if (bad) {
            res.mismatch_count += 1;
            if (res.first_bad_index == null) {
                recordFirstBad(&res, et, shape, i, gb, rb);
            }
        }
    }

    res.passed = switch (tol) {
        .atol_rtol => |ar| blk: {
            if (output_tol.require_finite and res.non_finite_count > 0) break :blk false;
            if (n_elems == 0) break :blk true;
            const frac = @as(f64, @floatFromInt(res.mismatch_count)) / @as(f64, @floatFromInt(n_elems));
            break :blk frac <= ar.max_outlier_fraction;
        },
        else => res.mismatch_count == 0,
    };

    if (!res.passed) {
        res.heatmap = try buildHeatmap(gpa, et, got_bytes, ref_bytes, shape);
    }
    return res;
}

fn isFloatElement(et: ElementType) bool {
    return switch (et) {
        .bf16, .f16, .f32, .fp8_e4m3, .fp8_e5m2, .e8m0 => true,
        .u8, .i32, .i64, .bool => false,
    };
}

fn recordFirstBad(
    res: *CompareResult,
    et: ElementType,
    shape: []const u64,
    idx: usize,
    gb: u64,
    rb: u64,
) void {
    res.first_bad_index = idx;
    res.first_bad_coords = indexToCoords(idx, shape);
    res.first_got_bits = gb;
    res.first_ref_bits = rb;
    res.first_got_f64 = decodeElementF64(et, gb);
    res.first_ref_f64 = decodeElementF64(et, rb);
}

fn scanEqualBufferNonFinite(
    et: ElementType,
    shape: []const u64,
    got_bytes: []const u8,
    n_elems: usize,
    require_finite: bool,
) CompareResult {
    var res: CompareResult = .{
        .passed = true,
        .tolerance_label = "bitwise",
        .total_elements = n_elems,
        .mismatch_count = 0,
        .non_finite_count = 0,
        .max_abs_diff = 0.0,
        .max_rel_diff = 0.0,
        .max_ulp_diff = 0,
        .first_bad_index = null,
        .ndim = @intCast(shape.len),
    };
    if (require_finite and isFloatElement(et)) {
        for (0..n_elems) |i| {
            const gb = readElementBits(et, got_bytes, i);
            if (!std.math.isFinite(decodeElementF64(et, gb))) {
                res.non_finite_count += 1;
                if (res.first_bad_index == null) {
                    recordFirstBad(&res, et, shape, i, gb, gb);
                }
            }
        }
        if (res.non_finite_count > 0) {
            res.passed = false;
            res.mismatch_count = res.non_finite_count;
        }
    }
    return res;
}

/// Parses `meta.json` payload bytes and returns validated metadata for `field_name`.
pub fn parseRefFieldMetaJson(
    gpa: std.mem.Allocator,
    meta_bytes: []const u8,
    field_name: []const u8,
) !RefFieldMeta {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, meta_bytes, .{});
    defer parsed.deinit();

    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidRefMeta,
    };
    const outputs = switch (root.get("outputs") orelse return error.InvalidRefMeta) {
        .object => |o| o,
        else => return error.InvalidRefMeta,
    };
    const field_val = switch (outputs.get(field_name) orelse return error.MissingRefField) {
        .object => |o| o,
        else => return error.InvalidRefMeta,
    };

    const sha_str = switch (field_val.get("sha256") orelse return error.InvalidRefMeta) {
        .string => |s| s,
        else => return error.InvalidRefMeta,
    };
    if (sha_str.len != 64) return error.InvalidRefMeta;
    var sha_hex: [64]u8 = undefined;
    for (sha_str, 0..) |c, i| {
        if (!std.ascii.isHex(c)) return error.InvalidRefMeta;
        sha_hex[i] = std.ascii.toLower(c);
    }

    const nbytes_val = switch (field_val.get("nbytes") orelse return error.InvalidRefMeta) {
        .integer => |n| n,
        else => return error.InvalidRefMeta,
    };
    if (nbytes_val < 0) return error.InvalidRefMeta;

    const et_str = switch (field_val.get("element_type") orelse return error.InvalidRefMeta) {
        .string => |s| s,
        else => return error.InvalidRefMeta,
    };
    const has_bin = if (field_val.get("has_bin")) |v| switch (v) {
        .bool => |b| b,
        else => return error.InvalidRefMeta,
    } else true;

    return .{
        .sha256 = sha_hex,
        .nbytes = @intCast(nbytes_val),
        .element_type = try ElementType.fromJsonName(et_str),
        .has_bin = has_bin,
    };
}

/// Parses `<cache_dir>/meta.json` and returns metadata for `field_name`.
pub fn readRefFieldMeta(
    gpa: std.mem.Allocator,
    io: std.Io,
    cache_dir: []const u8,
    field_name: []const u8,
) !RefFieldMeta {
    const meta_path = try std.fs.path.join(gpa, &.{ cache_dir, "meta.json" });
    defer gpa.free(meta_path);

    const meta_bytes = try std.Io.Dir.cwd().readFileAlloc(io, meta_path, gpa, .limited(4 * 1024 * 1024));
    defer gpa.free(meta_bytes);

    return parseRefFieldMetaJson(gpa, meta_bytes, field_name);
}

/// Verifies `got_bytes` against `<cache_dir>/meta.json` and `<cache_dir>/<field_name>.bin`.
/// Uses the SHA-256 fast path when effective tolerance is `.bitwise` and `got_bytes` matches.
pub fn compareAgainstCache(
    gpa: std.mem.Allocator,
    io: std.Io,
    cache_dir: []const u8,
    field_name: []const u8,
    et: ElementType,
    shape: []const u64,
    got_bytes: []const u8,
    output_tol: OutputTolerance,
    is_split_k: bool,
) !CompareResult {
    if (shape.len > tl.max_ndim) return error.InvalidRank;
    const meta = try readRefFieldMeta(gpa, io, cache_dir, field_name);
    if (meta.element_type != et) return error.InvalidRefMeta;
    const elem_size: usize = @intCast(et.byteSize());
    if (meta.nbytes != got_bytes.len or got_bytes.len % elem_size != 0) return error.BufferSizeMismatch;
    const n_elems: usize = got_bytes.len / elem_size;
    if (shape.len > 0) {
        var shape_elems: u64 = 1;
        for (shape) |d| {
            shape_elems = std.math.mul(u64, shape_elems, d) catch return error.BufferSizeMismatch;
        }
        if (shape_elems != n_elems) return error.BufferSizeMismatch;
    }

    const effective_tol = if (is_split_k) (output_tol.on_split_k orelse output_tol.default) else output_tol.default;
    if (effective_tol == .bitwise and checkBitwiseHash(got_bytes, meta.sha256)) {
        return scanEqualBufferNonFinite(et, shape, got_bytes, n_elems, output_tol.require_finite);
    }

    if (!meta.has_bin) {
        return .{
            .passed = false,
            .tolerance_label = toleranceName(effective_tol),
            .total_elements = n_elems,
            .mismatch_count = 1,
            .non_finite_count = 0,
            .max_abs_diff = 0.0,
            .max_rel_diff = 0.0,
            .max_ulp_diff = 0,
            .first_bad_index = null,
            .ndim = @intCast(shape.len),
            .hash_only_mismatch = true,
        };
    }

    const bin_name = try std.fmt.allocPrint(gpa, "{s}.bin", .{field_name});
    defer gpa.free(bin_name);
    const bin_path = try std.fs.path.join(gpa, &.{ cache_dir, bin_name });
    defer gpa.free(bin_path);

    const ref_bytes = try std.Io.Dir.cwd().readFileAlloc(io, bin_path, gpa, .limited(2 * 1024 * 1024 * 1024));
    defer gpa.free(ref_bytes);

    if (ref_bytes.len != meta.nbytes or !checkBitwiseHash(ref_bytes, meta.sha256)) {
        return error.CorruptRefCache;
    }

    return compareBuffers(gpa, et, shape, got_bytes, ref_bytes, output_tol, is_split_k);
}
