//! Pure cross-device benchmark aggregator and static Platinum report compiler core.
//!
//! Imports ONLY `std`, `layout`, `hash_keys.zig`, `sol_bench.zig`, and
//! `bench_clock.zig` -- zero `configs`, `host`, or `cases_index` dependencies.
//! Coverage metadata is passed as a plain runtime slice `[]const OpCoverage`
//! from `tests/report_gen.zig`.

const std = @import("std");
const tl = @import("layout");
const hash_keys = @import("hash_keys.zig");
const sol_bench = @import("sol_bench.zig");
const ClockSummary = @import("bench_clock.zig").Summary;

const Allocator = std.mem.Allocator;

pub const OpCoverage = struct {
    op: []const u8,
    family: []const u8,
    tests: usize,
    benchmarks: usize,
};

pub const Freshness = enum {
    current,
    unchanged_sass,
    stale,
    legacy,

    pub fn label(self: Freshness) []const u8 {
        return switch (self) {
            .current => "current",
            .unchanged_sass => "unchanged_sass",
            .stale => "stale",
            .legacy => "legacy",
        };
    }
};

pub const DeviceRecord = struct {
    id: []const u8,
    name: []const u8,
    short_name: []const u8,
    arch_str: []const u8,
    sm_arch: u32,
    sm_count: u32,
    l2_cache_bytes: u32,
    env: []const u8,
    git_rev: []const u8,
    timestamp_unix_s: i64,
    spec_bw_gbps: f64,
    spec_bf16_tflops: f64,
    spec_fp8_tflops: f64,
    spec_fp8_fast_accum_tflops: f64,
    spec_mxfp8_tflops: f64,
    meas_read_bw_gbps: f64,
    meas_write_bw_gbps: f64,
    meas_copy_bw_gbps: f64,
    meas_bf16_tflops: f64,
    meas_fp8_tflops: f64,
    sol_cal: sol_bench.SolCalibration,
    sm_clock: ?ClockSummary = null,
};

pub const CellMetric = struct {
    us: f64,
    p95_us: f64,
    tflops: f64,
    gbps: f64,
    pct_sol: f64,
    t_mem_us: f64,
    t_compute_us: f64,
    t_sol_us: f64,
    regime: []const u8,
    freshness: Freshness,
    git_rev: []const u8,
    delta_pct: ?f64 = null,
    priority: usize = 0,
    sm_clock: ?ClockSummary = null,
};

pub const CaseRecord = struct {
    case_id: []const u8,
    op_name: []const u8,
    family: []const u8,
    variant: []const u8,
    shape: []const u8,
    dynamic_group: ?[]const u8,
    dynamic_extent: u64,
    compute_unit: []const u8,
    flop_count: u64,
    read_bytes: u64,
    write_bytes: u64,
    ai: f64,
    fast_accum: bool,
    results: std.StringHashMapUnmanaged(CellMetric) = .empty,
};

pub const ParsedRun = struct {
    git_rev: []const u8 = "",
    env: []const u8 = "legacy",
    timestamp_unix_s: i64 = 0,
    cubin_hashes: std.StringHashMapUnmanaged([]const u8) = .empty,
    has_run_meta: bool = false,
    sm_clock: ?ClockSummary = null,
    has_sol: bool = false,
    device_name: []const u8 = "",
    sm_arch: u32 = 0,
    sm_count: u32 = 0,
    l2_cache_bytes: u32 = 0,
    driver_version: i32 = 0,
    spec_bw_gbps: f64 = 0.0,
    spec_bf16_tflops: f64 = 0.0,
    spec_fp8_tflops: f64 = 0.0,
    spec_fp8_fast_accum_tflops: f64 = 0.0,
    spec_mxfp8_tflops: f64 = 0.0,
    meas_read_bw_gbps: f64 = 0.0,
    meas_write_bw_gbps: f64 = 0.0,
    meas_copy_bw_gbps: f64 = 0.0,
    meas_bf16_tflops: f64 = 0.0,
    meas_fp8_tflops: f64 = 0.0,
    cases: std.ArrayList(RawBenchCase) = .empty,
};

pub const RawBenchCase = struct {
    op_name: []const u8,
    family: []const u8,
    case_id: []const u8,
    dynamic_group: ?[]const u8,
    shape: []const u8,
    dynamic_extent: u64,
    median_us: f64,
    p95_us: f64,
    achieved_tflops: f64,
    achieved_gbps: f64,
    arithmetic_intensity: f64,
    flop_count: ?u64,
    read_bytes: ?u64,
    write_bytes: ?u64,
    compute_unit: ?[]const u8,
    sm_clock: ?ClockSummary = null,
};

pub fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => {
                if (c < 0x20) {
                    try w.print("\\u{x:0>4}", .{c});
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
    try w.writeByte('"');
}

fn jsonFloat(val: std.json.Value) ?f64 {
    return switch (val) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn jsonU64(val: std.json.Value) ?u64 {
    return switch (val) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        .float => |f| blk: {
            if (!std.math.isFinite(f) or f < 0.0 or @trunc(f) != f) break :blk null;
            // 2^64 is exact in IEEE-754 f64; every integral f in [0, 2^64) fits in u64.
            if (f >= 18446744073709551616.0) break :blk null;
            break :blk @intFromFloat(f);
        },
        else => null,
    };
}

fn jsonI64(val: std.json.Value) ?i64 {
    return switch (val) {
        .integer => |i| i,
        else => null,
    };
}

fn jsonStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn parseClock(arena: Allocator, obj: std.json.ObjectMap) !?ClockSummary {
    const field = obj.get("sm_clock") orelse return null;
    const clock = std.json.parseFromValueLeaky(ClockSummary, arena, field, .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    if (clock.sample_count == 0 or clock.min_mhz == 0) return null;
    if (!std.math.isFinite(clock.median_mhz) or !std.math.isFinite(clock.drift_pct)) return null;
    if (clock.median_mhz < @as(f64, @floatFromInt(clock.min_mhz)) or
        clock.median_mhz > @as(f64, @floatFromInt(clock.max_mhz))) return null;
    if (clock.drift_pct < 0.0 or clock.drift_pct > 100.0) return null;
    return clock;
}

fn normalizeFamily(op_name: []const u8, raw_family: []const u8) []const u8 {
    if (std.mem.eql(u8, op_name, "glu_quantize") or
        std.mem.eql(u8, op_name, "glu_bwd") or
        std.mem.eql(u8, op_name, "glu_quantize_mxfp8_bwd")) return "activations";
    if (std.mem.eql(u8, op_name, "qk_rms_norm_rope")) return "norm";
    if (std.mem.eql(u8, raw_family, "quant")) return "quantize";
    return raw_family;
}

fn familyRank(fam: []const u8) u8 {
    if (std.mem.eql(u8, fam, "gemm")) return 0;
    if (std.mem.eql(u8, fam, "attn")) return 1;
    if (std.mem.eql(u8, fam, "norm")) return 2;
    if (std.mem.eql(u8, fam, "quantize")) return 3;
    if (std.mem.eql(u8, fam, "activations")) return 4;
    if (std.mem.eql(u8, fam, "elementwise")) return 5;
    if (std.mem.eql(u8, fam, "moe")) return 6;
    return 7;
}

fn inferComputeUnit(op_name: []const u8, case_id: []const u8) tl.ComputeUnit {
    if (std.mem.startsWith(u8, op_name, "grouped_gemm_mxfp8")) return .mxfp8_tensor_core;
    if (std.mem.startsWith(u8, op_name, "grouped_gemm_bf16")) return .bf16_tensor_core;
    if (std.mem.eql(u8, op_name, "gemm_bf16")) return .bf16_tensor_core;
    if (std.mem.eql(u8, op_name, "gemm_fp8")) return .fp8_tensor_core;
    if (std.mem.eql(u8, op_name, "gemm_mxfp8") or std.mem.eql(u8, op_name, "gemm_mxfp8_qk_rms_norm_rope")) {
        return .mxfp8_tensor_core;
    }
    if (std.mem.eql(u8, op_name, "gemm_glu_quantize")) {
        return if (std.mem.indexOf(u8, case_id, "mxfp8") != null) .mxfp8_tensor_core else .fp8_tensor_core;
    }
    if (std.mem.eql(u8, op_name, "attn_fwd") or
        std.mem.eql(u8, op_name, "attn_bwd") or
        std.mem.eql(u8, op_name, "inter_seq_attn_fwd") or
        std.mem.eql(u8, op_name, "inter_seq_attn_bwd")) return .bf16_tensor_core;
    return .none;
}

fn parseComputeUnit(name: []const u8) tl.ComputeUnit {
    if (std.mem.eql(u8, name, "bf16_tensor_core")) return .bf16_tensor_core;
    if (std.mem.eql(u8, name, "fp8_tensor_core")) return .fp8_tensor_core;
    if (std.mem.eql(u8, name, "mxfp8_tensor_core")) return .mxfp8_tensor_core;
    return .none;
}

fn archTag(sm_arch: u32) []const u8 {
    return switch (sm_arch) {
        80 => "sm_80",
        86 => "sm_86",
        89 => "sm_89",
        90 => "sm_90a",
        100 => "sm_100f",
        103 => "sm_103f",
        120 => "sm_120f",
        121 => "sm_121a",
        else => "sm_unknown",
    };
}

fn shortDeviceName(arena: Allocator, full_name: []const u8) ![]const u8 {
    if (std.mem.indexOf(u8, full_name, "A100") != null and std.mem.indexOf(u8, full_name, "40GB") != null) return "A100 40G";
    if (std.mem.indexOf(u8, full_name, "A100") != null and std.mem.indexOf(u8, full_name, "80GB") != null) return "A100 80G";
    if (std.mem.indexOf(u8, full_name, "A100") != null) return "A100";
    if (std.mem.indexOf(u8, full_name, "RTX PRO 6000") != null) return "PRO 6000";
    if (std.mem.indexOf(u8, full_name, "RTX 6000 Ada") != null) return "6000 Ada";
    if (std.mem.indexOf(u8, full_name, "H200") != null) return "H200";
    if (std.mem.indexOf(u8, full_name, "H100") != null) return "H100 SXM";
    if (std.mem.indexOf(u8, full_name, "B200") != null) return "B200";
    if (std.mem.indexOf(u8, full_name, "GB200") != null) return "GB200";
    if (std.mem.indexOf(u8, full_name, "B300") != null) return "B300";
    if (std.mem.indexOf(u8, full_name, "L40S") != null) return "L40S";
    if (std.mem.indexOf(u8, full_name, "L4") != null) return "L4";
    if (std.mem.indexOf(u8, full_name, "RTX 5090") != null) return "RTX 5090";
    if (std.mem.indexOf(u8, full_name, "RTX 4090") != null) return "RTX 4090";
    const trimmed = if (std.mem.startsWith(u8, full_name, "NVIDIA ")) full_name["NVIDIA ".len..] else full_name;
    return arena.dupe(u8, trimmed[0..@min(trimmed.len, 16)]);
}

pub fn canonicalDeviceId(arena: Allocator, sm_arch: u32, device_name: []const u8) ![]const u8 {
    var aw: std.Io.Writer.Allocating = .init(arena);
    try aw.writer.print("sm{d}_", .{sm_arch});
    var prev_us = true;
    for (device_name) |c| {
        if (std.ascii.isAlphanumeric(c)) {
            try aw.writer.writeByte(std.ascii.toLower(c));
            prev_us = false;
        } else if (!prev_us) {
            try aw.writer.writeByte('_');
            prev_us = true;
        }
    }
    var out = aw.written();
    while (out.len > 0 and out[out.len - 1] == '_') out = out[0 .. out.len - 1];
    return arena.dupe(u8, out);
}

fn extractVariant(arena: Allocator, op_name: []const u8, case_id: []const u8, shape: []const u8) ![]const u8 {
    if (std.mem.eql(u8, op_name, "rms_norm_varlen") or std.mem.startsWith(u8, op_name, "grouped_gemm_") or std.mem.startsWith(u8, op_name, "dispatch_tokens_") or std.mem.eql(u8, op_name, "combine_tokens_bf16") or std.mem.eql(u8, op_name, "select_experts") or std.mem.eql(u8, op_name, "sort_routing")) {
        const start = op_name.len + 1;
        if (std.mem.lastIndexOfScalar(u8, case_id, '_')) |i| {
            if (i > start and i + 1 < case_id.len and std.ascii.isDigit(case_id[i + 1])) return case_id[start..i];
        }
    }
    var rest = case_id;
    if (std.mem.startsWith(u8, rest, op_name) and rest.len > op_name.len and rest[op_name.len] == '_') {
        rest = rest[op_name.len + 1 ..];
    }
    if (shape.len > 0 and rest.len > shape.len and std.mem.endsWith(u8, rest, shape) and rest[rest.len - shape.len - 1] == '_') {
        rest = rest[0 .. rest.len - shape.len - 1];
    } else if (std.mem.startsWith(u8, op_name, "attn_") or std.mem.startsWith(u8, op_name, "inter_seq_attn_")) {
        if (std.mem.lastIndexOfScalar(u8, rest, '_')) |idx| {
            var all_digits = idx + 1 < rest.len;
            for (rest[idx + 1 ..]) |c| {
                if (!std.ascii.isDigit(c)) {
                    all_digits = false;
                    break;
                }
            }
            if (all_digits) rest = rest[0..idx];
        }
    }
    if (std.mem.eql(u8, op_name, "gemm_glu_quantize")) {
        if (std.mem.startsWith(u8, rest, "gemm_")) rest = rest["gemm_".len..];
        if (std.mem.indexOf(u8, rest, "_glu_quantize_")) |idx| {
            const left = rest[0..idx];
            const right = rest[idx + "_glu_quantize_".len ..];
            return std.fmt.allocPrint(arena, "{s} · {s}", .{ left, right });
        }
    }
    if (rest.len == 0 or std.mem.eql(u8, rest, shape)) return "default";
    return arena.dupe(u8, rest);
}

pub fn parseJsonlContent(arena: Allocator, content: []const u8) !ParsedRun {
    var run: ParsedRun = .{};
    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        const parsed = std.json.parseFromSlice(std.json.Value, arena, line, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => continue,
        };
        if (parsed.value != .object) continue;
        const obj = parsed.value.object;
        const kind = jsonStr(obj, "kind") orelse continue;

        if (std.mem.eql(u8, kind, "run_meta")) {
            run.has_run_meta = true;
            run.sm_clock = try parseClock(arena, obj);
            if (jsonStr(obj, "git_rev")) |s| run.git_rev = try arena.dupe(u8, s);
            if (jsonStr(obj, "env")) |s| run.env = try arena.dupe(u8, s);
            if (obj.get("timestamp_unix_s")) |v| {
                if (jsonI64(v)) |t| run.timestamp_unix_s = t;
            }
            if (obj.get("cubin_hashes")) |ch_val| {
                if (ch_val == .object) {
                    var it = ch_val.object.iterator();
                    while (it.next()) |kv| {
                        if (kv.value_ptr.* == .string) {
                            try run.cubin_hashes.put(
                                arena,
                                try arena.dupe(u8, kv.key_ptr.*),
                                try arena.dupe(u8, kv.value_ptr.*.string),
                            );
                        }
                    }
                }
            }
        } else if (std.mem.eql(u8, kind, "sol_calibration")) {
            run.has_sol = true;
            if (jsonStr(obj, "device_name")) |s| run.device_name = try arena.dupe(u8, s);
            if (obj.get("sm_arch")) |v| run.sm_arch = std.math.cast(u32, jsonU64(v) orelse 0) orelse 0;
            if (obj.get("sm_count")) |v| run.sm_count = std.math.cast(u32, jsonU64(v) orelse 0) orelse 0;
            if (obj.get("l2_cache_bytes")) |v| run.l2_cache_bytes = std.math.cast(u32, jsonU64(v) orelse 0) orelse 0;
            if (obj.get("driver_version")) |v| run.driver_version = std.math.cast(i32, jsonI64(v) orelse 0) orelse 0;
            if (obj.get("spec_bw_gbps")) |v| run.spec_bw_gbps = jsonFloat(v) orelse 0.0;
            if (obj.get("spec_bf16_tflops")) |v| run.spec_bf16_tflops = jsonFloat(v) orelse 0.0;
            if (obj.get("spec_fp8_tflops")) |v| run.spec_fp8_tflops = jsonFloat(v) orelse 0.0;
            if (obj.get("spec_fp8_fast_accum_tflops")) |v| run.spec_fp8_fast_accum_tflops = jsonFloat(v) orelse 0.0;
            if (obj.get("spec_mxfp8_tflops")) |v| run.spec_mxfp8_tflops = jsonFloat(v) orelse 0.0;
            // Support both v2 `measured_*` and legacy v1 unprefixed microbench fields.
            run.meas_read_bw_gbps = if (obj.get("measured_read_bw_gbps")) |v|
                jsonFloat(v) orelse 0.0
            else if (obj.get("read_bw_gbps")) |v|
                jsonFloat(v) orelse 0.0
            else
                0.0;
            run.meas_write_bw_gbps = if (obj.get("measured_write_bw_gbps")) |v|
                jsonFloat(v) orelse 0.0
            else if (obj.get("write_bw_gbps")) |v|
                jsonFloat(v) orelse 0.0
            else
                0.0;
            run.meas_copy_bw_gbps = if (obj.get("measured_copy_bw_gbps")) |v|
                jsonFloat(v) orelse 0.0
            else if (obj.get("copy_bw_gbps")) |v|
                jsonFloat(v) orelse 0.0
            else
                0.0;
            run.meas_bf16_tflops = if (obj.get("measured_bf16_gemm_tflops")) |v|
                jsonFloat(v) orelse 0.0
            else if (obj.get("bf16_gemm_tflops")) |v|
                jsonFloat(v) orelse 0.0
            else
                0.0;
            run.meas_fp8_tflops = if (obj.get("measured_fp8_gemm_tflops")) |v|
                jsonFloat(v) orelse 0.0
            else if (obj.get("fp8_gemm_tflops")) |v|
                jsonFloat(v) orelse 0.0
            else
                0.0;
        } else if (std.mem.eql(u8, kind, "bench_case")) {
            const op_name = jsonStr(obj, "op_name") orelse continue;
            const case_id = jsonStr(obj, "case_id") orelse continue;
            const med_val = obj.get("median_us") orelse continue;
            const median_us = jsonFloat(med_val) orelse continue;
            const p95_us = if (obj.get("p95_us")) |v| jsonFloat(v) orelse median_us else median_us;
            const fam_raw = jsonStr(obj, "family") orelse "other";
            const shape = jsonStr(obj, "shape") orelse "";
            const dyn_group = jsonStr(obj, "dynamic_group");
            const dyn_ext = if (obj.get("dynamic_extent")) |v| jsonU64(v) orelse 0 else 0;
            const tflops = if (obj.get("achieved_tflops")) |v| jsonFloat(v) orelse 0.0 else 0.0;
            const gbps = if (obj.get("achieved_gbps")) |v| jsonFloat(v) orelse 0.0 else 0.0;
            const ai = if (obj.get("arithmetic_intensity")) |v| jsonFloat(v) orelse 0.0 else 0.0;

            try run.cases.append(arena, .{
                .op_name = try arena.dupe(u8, op_name),
                .family = try arena.dupe(u8, normalizeFamily(op_name, fam_raw)),
                .case_id = try arena.dupe(u8, case_id),
                .dynamic_group = if (dyn_group) |g| try arena.dupe(u8, g) else null,
                .shape = try arena.dupe(u8, shape),
                .dynamic_extent = dyn_ext,
                .median_us = median_us,
                .p95_us = p95_us,
                .sm_clock = try parseClock(arena, obj),
                .achieved_tflops = tflops,
                .achieved_gbps = gbps,
                .arithmetic_intensity = ai,
                .flop_count = if (obj.get("flop_count")) |v| jsonU64(v) else null,
                .read_bytes = if (obj.get("read_bytes")) |v| jsonU64(v) else null,
                .write_bytes = if (obj.get("write_bytes")) |v| jsonU64(v) else null,
                .compute_unit = if (jsonStr(obj, "compute_unit")) |s| try arena.dupe(u8, s) else null,
            });
        }
    }
    return run;
}

fn cubinMatchesArchSuffix(cubin_stem: []const u8, sm_arch: u32) bool {
    var arch_buf: [16]u8 = undefined;
    const arch_num: u32 = switch (sm_arch) {
        103 => 100,
        121 => 120,
        else => sm_arch,
    };
    const exact = std.fmt.bufPrint(&arch_buf, "_sm{d}", .{arch_num}) catch return false;
    // Match exact architecture suffix (e.g. `_sm100` at end or followed by `_`).
    if (std.mem.indexOf(u8, cubin_stem, exact)) |pos| {
        const after = pos + exact.len;
        if (after == cubin_stem.len or cubin_stem[after] == '_') return true;
    }
    return false;
}

fn cubinHasSpecificArch(cubin_stem: []const u8) bool {
    return std.mem.indexOf(u8, cubin_stem, "_sm80") != null or
        std.mem.indexOf(u8, cubin_stem, "_sm89") != null or
        std.mem.indexOf(u8, cubin_stem, "_sm90") != null or
        std.mem.indexOf(u8, cubin_stem, "_sm100") != null or
        std.mem.indexOf(u8, cubin_stem, "_sm120") != null;
}

fn isSm89Fp8StoreOrGated(cubin_stem: []const u8) bool {
    return std.mem.startsWith(u8, cubin_stem, "gemm_fp8_") and
        cubinMatchesArchSuffix(cubin_stem, 89) and
        std.mem.indexOf(u8, cubin_stem, "_glu_quantize") == null;
}

fn isSm89Mxfp8Store(cubin_stem: []const u8) bool {
    return std.mem.startsWith(u8, cubin_stem, "gemm_mxfp8") and
        cubinMatchesArchSuffix(cubin_stem, 89) and
        std.mem.indexOf(u8, cubin_stem, "_low_rank") == null and
        std.mem.indexOf(u8, cubin_stem, "_glu_quantize") == null and
        std.mem.indexOf(u8, cubin_stem, "_qk_rms_norm_rope") == null;
}

fn isSm89Mxfp8PlainStore(cubin_stem: []const u8) bool {
    return std.mem.eql(u8, cubin_stem, "gemm_mxfp8_sm89") or
        std.mem.eql(u8, cubin_stem, "gemm_mxfp8_fast_accum_sm89");
}

pub fn cubinMatchesOpForArch(op_name: []const u8, sm_arch: u32, cubin_stem: []const u8) bool {
    if (std.mem.eql(u8, op_name, "rms_norm_varlen")) return std.mem.startsWith(u8, cubin_stem, "rms_norm_varlen_");
    if (std.mem.eql(u8, op_name, "grouped_gemm_mxfp8_glu_quantize")) {
        if (sm_arch < 89) return false;
        if (std.mem.eql(u8, cubin_stem, "grouped_gemm_mxfp8_glu_quantize_sm120")) return sm_arch >= 120;
        return std.mem.startsWith(u8, cubin_stem, "grouped_gemm_mxfp8_glu_") and cubinMatchesArchSuffix(cubin_stem, 89);
    }
    if (std.mem.eql(u8, op_name, "grouped_gemm_mxfp8")) {
        if (sm_arch < 89) return false;
        if (std.mem.eql(u8, cubin_stem, "grouped_gemm_mxfp8_sm120")) return sm_arch >= 120;
        return std.mem.eql(u8, cubin_stem, "grouped_gemm_mxfp8_sm89");
    }
    if (std.mem.eql(u8, op_name, "grouped_gemm_bf16")) return std.mem.eql(u8, cubin_stem, "grouped_gemm_bf16_sm80");
    if (std.mem.startsWith(u8, op_name, "dispatch_tokens_") or std.mem.eql(u8, op_name, "grouped_gemm_bf16_gated") or std.mem.eql(u8, op_name, "combine_tokens_bf16") or std.mem.eql(u8, op_name, "select_experts") or std.mem.eql(u8, op_name, "sort_routing")) return std.mem.startsWith(u8, cubin_stem, op_name);
    if (std.mem.eql(u8, op_name, "axpby")) return std.mem.eql(u8, cubin_stem, "axpby_sm80");
    if (std.mem.eql(u8, op_name, "randn")) return std.mem.eql(u8, cubin_stem, "randn_sm80");
    if (std.mem.eql(u8, op_name, "rms_norm") or std.mem.eql(u8, op_name, "rms_norm_residual")) {
        return std.mem.startsWith(u8, cubin_stem, "rms_norm_") and !std.mem.startsWith(u8, cubin_stem, "rms_norm_varlen_");
    }
    if (std.mem.eql(u8, op_name, "qk_rms_norm_rope")) return std.mem.startsWith(u8, cubin_stem, "qk_rms_norm_rope");
    if (std.mem.eql(u8, op_name, "quantize_fp8") or std.mem.eql(u8, op_name, "quantize_mxfp8")) {
        return std.mem.startsWith(u8, cubin_stem, "quantize_");
    }
    if (std.mem.eql(u8, op_name, "glu_quantize")) return std.mem.startsWith(u8, cubin_stem, "glu_quantize");
    if (std.mem.eql(u8, op_name, "glu_bwd") or std.mem.eql(u8, op_name, "glu_quantize_mxfp8_bwd")) {
        return std.mem.startsWith(u8, cubin_stem, "glu_bwd");
    }
    if (std.mem.eql(u8, op_name, "conv2d_varlen")) {
        return std.mem.startsWith(u8, cubin_stem, "conv2d_varlen_k") or
            std.mem.startsWith(u8, cubin_stem, "gemm_bf16_");
    }
    if (std.mem.eql(u8, op_name, "conv2d_varlen_bwd")) {
        return std.mem.startsWith(u8, cubin_stem, "conv2d_varlen_bwd_prep_") or
            std.mem.startsWith(u8, cubin_stem, "conv2d_varlen_grad_weight_") or
            std.mem.startsWith(u8, cubin_stem, "conv2d_varlen_k") or
            std.mem.startsWith(u8, cubin_stem, "gemm_bf16_");
    }
    if (std.mem.eql(u8, op_name, "pixel_shuffle_varlen") or std.mem.eql(u8, op_name, "pixel_unshuffle_varlen")) {
        return std.mem.startsWith(u8, cubin_stem, "pixel_shuffle_varlen_");
    }
    if (std.mem.eql(u8, op_name, "gemm_bf16")) return std.mem.startsWith(u8, cubin_stem, "gemm_bf16_");
    if (std.mem.eql(u8, op_name, "gemm_fp8")) {
        if (sm_arch < 89) return false;
        if (std.mem.startsWith(u8, cubin_stem, "gemm_decode_reduce")) return sm_arch >= 90;
        // Gated, activated, tensorwise, non-4D block128, and inferred-MXFP8 paths dispatch to SM89 store/gated kernels on SM89+.
        if (isSm89Fp8StoreOrGated(cubin_stem) or isSm89Mxfp8Store(cubin_stem)) return true;
        return switch (sm_arch) {
            89 => false,
            90 => std.mem.eql(u8, cubin_stem, "gemm_fp8_sm90") or
                (std.mem.startsWith(u8, cubin_stem, "gemm_decode_") and cubinMatchesArchSuffix(cubin_stem, 90)),
            100, 103 => std.mem.eql(u8, cubin_stem, "gemm_fp8_sm100") or
                std.mem.eql(u8, cubin_stem, "gemm_decode_sm100"),
            120, 121 => (std.mem.startsWith(u8, cubin_stem, "gemm_fp8_") and cubinMatchesArchSuffix(cubin_stem, 120)) or
                std.mem.eql(u8, cubin_stem, "gemm_decode_sm120"),
            else => false,
        };
    }
    if (std.mem.eql(u8, op_name, "gemm_mxfp8")) {
        if (sm_arch < 89 or sm_arch == 90) return false;
        if (std.mem.startsWith(u8, cubin_stem, "gemm_decode_reduce")) return sm_arch >= 100;
        return switch (sm_arch) {
            89 => isSm89Mxfp8PlainStore(cubin_stem) or std.mem.eql(u8, cubin_stem, "gemm_mxfp8_low_rank_sm89"),
            100, 103 => std.mem.eql(u8, cubin_stem, "gemm_fp8_sm100") or
                std.mem.eql(u8, cubin_stem, "gemm_decode_sm100"),
            120, 121 => std.mem.eql(u8, cubin_stem, "gemm_mxfp8_sm120") or
                std.mem.eql(u8, cubin_stem, "gemm_decode_sm120"),
            else => false,
        };
    }
    if (std.mem.eql(u8, op_name, "gemm_glu_quantize") or std.mem.eql(u8, op_name, "gemm_glu_quantize_views")) {
        if (sm_arch < 89) return false;
        if (std.mem.startsWith(u8, cubin_stem, "glu_quantize") or std.mem.startsWith(u8, cubin_stem, "quantize_")) {
            return true;
        }
        if (std.mem.startsWith(u8, cubin_stem, "gemm_decode_reduce")) return sm_arch >= 90;
        return switch (sm_arch) {
            89 => (std.mem.startsWith(u8, cubin_stem, "gemm_fp8_") and cubinMatchesArchSuffix(cubin_stem, 89) and std.mem.indexOf(u8, cubin_stem, "_gated") == null) or
                isSm89Mxfp8PlainStore(cubin_stem) or
                std.mem.eql(u8, cubin_stem, "gemm_mxfp8_glu_quantize_sm89"),
            90 => std.mem.eql(u8, cubin_stem, "gemm_fp8_sm90") or
                (std.mem.startsWith(u8, cubin_stem, "gemm_decode_") and cubinMatchesArchSuffix(cubin_stem, 90)),
            100, 103 => std.mem.eql(u8, cubin_stem, "gemm_fp8_sm100") or
                std.mem.eql(u8, cubin_stem, "gemm_decode_sm100") or
                (isSm89Fp8StoreOrGated(cubin_stem) and std.mem.indexOf(u8, cubin_stem, "_gated") == null),
            120, 121 => ((std.mem.startsWith(u8, cubin_stem, "gemm_fp8_") or std.mem.eql(u8, cubin_stem, "gemm_mxfp8_sm120")) and cubinMatchesArchSuffix(cubin_stem, 120)) or
                std.mem.eql(u8, cubin_stem, "gemm_decode_sm120"),
            else => false,
        };
    }
    if (std.mem.eql(u8, op_name, "gemm_mxfp8_qk_rms_norm_rope")) {
        if (sm_arch < 89 or sm_arch == 90) return false;
        if (std.mem.startsWith(u8, cubin_stem, "qk_rms_norm_rope")) return true;
        if (std.mem.startsWith(u8, cubin_stem, "gemm_decode_reduce")) return sm_arch >= 100;
        return switch (sm_arch) {
            89 => isSm89Mxfp8PlainStore(cubin_stem) or std.mem.eql(u8, cubin_stem, "gemm_mxfp8_qk_rms_norm_rope_sm89"),
            100, 103 => std.mem.eql(u8, cubin_stem, "gemm_fp8_sm100") or
                std.mem.eql(u8, cubin_stem, "gemm_decode_sm100"),
            120, 121 => std.mem.eql(u8, cubin_stem, "gemm_mxfp8_sm120") or
                std.mem.eql(u8, cubin_stem, "gemm_decode_sm120"),
            else => false,
        };
    }
    if (std.mem.eql(u8, op_name, "prepare_inter_seq_meta")) {
        const is_persist_hd64 = std.mem.startsWith(u8, cubin_stem, "flash_fwd_persistent_") and
            std.mem.endsWith(u8, cubin_stem, "_hd64");
        const is_inter_fwd = std.mem.startsWith(u8, cubin_stem, "flash_fwd_") and
            std.mem.indexOf(u8, cubin_stem, "inter_sequence") != null;
        if (!is_persist_hd64 and !is_inter_fwd) return false;
        return cubinMatchesArchSuffix(cubin_stem, sm_arch) or
            std.mem.indexOf(u8, cubin_stem, "_sm80_") != null or
            !cubinHasSpecificArch(cubin_stem);
    }
    if (std.mem.eql(u8, op_name, "attn_fwd")) {
        if (!std.mem.startsWith(u8, cubin_stem, "flash_fwd_")) return false;
        if (std.mem.startsWith(u8, cubin_stem, "flash_fwd_persistent_")) return false;
        if (std.mem.indexOf(u8, cubin_stem, "inter_sequence") != null) return false;
        return cubinMatchesArchSuffix(cubin_stem, sm_arch) or
            std.mem.startsWith(u8, cubin_stem, "flash_fwd_sm80_");
    }
    if (std.mem.eql(u8, op_name, "attn_bwd")) {
        if (!std.mem.startsWith(u8, cubin_stem, "flash_bwd_")) return false;
        if (std.mem.indexOf(u8, cubin_stem, "inter_sequence") != null) return false;
        return cubinMatchesArchSuffix(cubin_stem, sm_arch) or
            std.mem.startsWith(u8, cubin_stem, "flash_bwd_sm80_");
    }
    if (std.mem.eql(u8, op_name, "inter_seq_attn_fwd")) {
        const is_persist = std.mem.startsWith(u8, cubin_stem, "flash_fwd_persistent_");
        const is_inter = std.mem.startsWith(u8, cubin_stem, "flash_fwd_") and
            std.mem.indexOf(u8, cubin_stem, "inter_sequence") != null;
        if (!is_persist and !is_inter) return false;
        return cubinMatchesArchSuffix(cubin_stem, sm_arch) or
            std.mem.indexOf(u8, cubin_stem, "_sm80_") != null or
            !cubinHasSpecificArch(cubin_stem);
    }
    if (std.mem.eql(u8, op_name, "inter_seq_attn_bwd")) {
        if (!std.mem.startsWith(u8, cubin_stem, "flash_bwd_")) return false;
        if (std.mem.indexOf(u8, cubin_stem, "inter_sequence") == null) return false;
        return cubinMatchesArchSuffix(cubin_stem, sm_arch) or
            std.mem.startsWith(u8, cubin_stem, "flash_bwd_sm80_");
    }
    return false;
}

pub fn classifyFreshness(
    op_name: []const u8,
    sm_arch: u32,
    run_hashes: *const std.StringHashMapUnmanaged([]const u8),
    current_hashes: *const std.StringHashMapUnmanaged([]const u8),
    priority: usize,
) Freshness {
    if (run_hashes.count() == 0) return .legacy;
    if (current_hashes.count() == 0) {
        return if (priority == 0) .current else .unchanged_sass;
    }
    var checked: usize = 0;
    var it = current_hashes.iterator();
    while (it.next()) |kv| {
        const stem = kv.key_ptr.*;
        if (!cubinMatchesOpForArch(op_name, sm_arch, stem)) continue;
        checked += 1;
        const run_hash = run_hashes.get(stem) orelse return .stale;
        if (!std.mem.eql(u8, run_hash, kv.value_ptr.*)) return .stale;
    }
    if (checked == 0) return .stale;
    return if (priority == 0) .current else .unchanged_sass;
}

fn buildDeviceRecord(arena: Allocator, run: ParsedRun) !DeviceRecord {
    const dev_id = try canonicalDeviceId(arena, run.sm_arch, run.device_name);
    var sol: sol_bench.SolCalibration = .{
        .sm_arch = run.sm_arch,
        .sm_count = run.sm_count,
        .l2_cache_bytes = run.l2_cache_bytes,
        .driver_version = run.driver_version,
        .measured_read_bw_gbps = run.meas_read_bw_gbps,
        .measured_write_bw_gbps = run.meas_write_bw_gbps,
        .measured_copy_bw_gbps = run.meas_copy_bw_gbps,
        .measured_bf16_gemm_tflops = run.meas_bf16_tflops,
        .measured_fp8_gemm_tflops = run.meas_fp8_tflops,
        .measured_mxfp8_gemm_tflops = run.meas_fp8_tflops,
    };
    const nlen = @min(run.device_name.len, sol.device_name.len);
    @memcpy(sol.device_name[0..nlen], run.device_name[0..nlen]);
    sol.device_name_len = nlen;

    // Always evaluate against current authoritative spec sheet when known.
    if (sol_bench.lookupDeviceSpec(run.device_name)) |sp| {
        sol.sol_source = .spec_sheet;
        sol.spec_bw_gbps = sp.mem_bw_gbps;
        sol.spec_bf16_tflops = sp.bf16_tflops;
        sol.spec_fp8_tflops = sp.fp8_tflops;
        sol.spec_fp8_fast_accum_tflops = sp.fp8_fast_accum_tflops;
        sol.spec_mxfp8_tflops = if (run.sm_arch == 90) 0.0 else sp.fp8_tflops;
    } else {
        sol.sol_source = .cuda_derived;
        sol.spec_bw_gbps = run.spec_bw_gbps;
        sol.spec_bf16_tflops = run.spec_bf16_tflops;
        sol.spec_fp8_tflops = run.spec_fp8_tflops;
        sol.spec_fp8_fast_accum_tflops = run.spec_fp8_fast_accum_tflops;
        sol.spec_mxfp8_tflops = run.spec_mxfp8_tflops;
    }

    return .{
        .id = dev_id,
        .name = run.device_name,
        .short_name = try shortDeviceName(arena, run.device_name),
        .arch_str = archTag(run.sm_arch),
        .sm_arch = run.sm_arch,
        .sm_count = run.sm_count,
        .l2_cache_bytes = run.l2_cache_bytes,
        .env = run.env,
        .git_rev = run.git_rev,
        .timestamp_unix_s = run.timestamp_unix_s,
        .spec_bw_gbps = sol.spec_bw_gbps,
        .spec_bf16_tflops = sol.spec_bf16_tflops,
        .spec_fp8_tflops = sol.spec_fp8_tflops,
        .spec_fp8_fast_accum_tflops = sol.spec_fp8_fast_accum_tflops,
        .spec_mxfp8_tflops = sol.spec_mxfp8_tflops,
        .meas_read_bw_gbps = run.meas_read_bw_gbps,
        .meas_write_bw_gbps = run.meas_write_bw_gbps,
        .meas_copy_bw_gbps = run.meas_copy_bw_gbps,
        .meas_bf16_tflops = run.meas_bf16_tflops,
        .meas_fp8_tflops = run.meas_fp8_tflops,
        .sol_cal = sol,
        .sm_clock = run.sm_clock,
    };
}

pub fn collectJsonlFiles(arena: Allocator, io: std.Io, path: []const u8, out: *std.ArrayList([]const u8)) !void {
    if (std.mem.endsWith(u8, path, ".jsonl")) {
        try out.append(arena, try arena.dupe(u8, path));
        return;
    }
    var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch |err| {
        std.debug.print("report_gen: unable to open '{s}': {s}\n", .{ path, @errorName(err) });
        return err;
    };
    defer dir.close(io);

    var names: std.ArrayList([]const u8) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".jsonl")) continue;
        try names.append(arena, try arena.dupe(u8, entry.name));
    }
    std.mem.sortUnstable([]const u8, names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    for (names.items) |n| {
        try out.append(arena, try std.fs.path.join(arena, &.{ path, n }));
    }
}

fn readOptionalManifest(arena: Allocator, io: std.Io, cubins_dir: []const u8, filename: []const u8) !?[]u8 {
    const direct = try std.fs.path.join(arena, &.{ cubins_dir, filename });
    if (std.Io.Dir.cwd().readFileAlloc(io, direct, arena, .limited(8 * 1024 * 1024))) |data| {
        return data;
    } else |err| switch (err) {
        error.FileNotFound, error.NotDir => {},
        else => return err,
    }

    const trimmed = std.mem.trimEnd(u8, cubins_dir, "/");
    const parent_path = if (std.fs.path.dirname(trimmed)) |p|
        try std.fs.path.join(arena, &.{ p, filename })
    else
        filename;
    if (std.Io.Dir.cwd().readFileAlloc(io, parent_path, arena, .limited(8 * 1024 * 1024))) |data| {
        return data;
    } else |err| switch (err) {
        error.FileNotFound, error.NotDir => {},
        else => return err,
    }
    return null;
}

pub fn hashCubinDir(arena: Allocator, io: std.Io, cubins_dir: []const u8) !std.StringHashMapUnmanaged([]const u8) {
    var map: std.StringHashMapUnmanaged([]const u8) = .empty;
    var dir = std.Io.Dir.cwd().openDir(io, cubins_dir, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return map,
        else => return err,
    };
    defer dir.close(io);

    const ops_manifest = try readOptionalManifest(arena, io, cubins_dir, "ops.manifest");
    const kernels_manifest = try readOptionalManifest(arena, io, cubins_dir, "kernels.manifest");

    var ops_known: std.StringHashMapUnmanaged(void) = .empty;
    var ops_active: std.StringHashMapUnmanaged(void) = .empty;
    if (ops_manifest) |content| {
        var lines = std.mem.splitScalar(u8, content, '\n');
        while (lines.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (!std.mem.startsWith(u8, line, "# targets ")) continue;
            var toks = std.mem.tokenizeAny(u8, line, " \t");
            _ = toks.next() orelse continue; // "#"
            _ = toks.next() orelse continue; // "targets"
            const name = toks.next() orelse continue;
            try ops_known.put(arena, name, {});
            if (toks.next() != null) try ops_active.put(arena, name, {});
        }
    }

    var attn_active: std.StringHashMapUnmanaged(void) = .empty;
    if (kernels_manifest) |content| {
        var lines = std.mem.splitScalar(u8, content, '\n');
        while (lines.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0 or line[0] == '#') continue;
            var toks = std.mem.tokenizeAny(u8, line, " \t");
            const name = toks.next() orelse continue;
            try attn_active.put(arena, name, {});
        }
    }

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".cubin")) continue;
        const stem = entry.name[0 .. entry.name.len - ".cubin".len];
        if (!std.mem.eql(u8, stem, "sol_bw")) {
            if (ops_manifest != null and ops_known.contains(stem)) {
                if (!ops_active.contains(stem)) continue;
            } else if (kernels_manifest != null) {
                const is_attn_domain = ops_manifest != null or
                    std.mem.startsWith(u8, stem, "flash_") or
                    std.mem.startsWith(u8, stem, "inter_seq_");
                if (is_attn_domain and !attn_active.contains(stem)) continue;
            }
        }
        const data = try dir.readFileAlloc(io, entry.name, arena, .limited(256 * 1024 * 1024));
        defer arena.free(data);
        const hex = hash_keys.sha256Hex(data);
        try map.put(arena, try arena.dupe(u8, stem), try arena.dupe(u8, &hex));
    }
    return map;
}

pub const AggregatedReport = struct {
    devices: []DeviceRecord,
    cases: []CaseRecord,
    generated_unix_s: i64,
    cubins_checked: usize,
};

pub fn aggregateRuns(
    arena: Allocator,
    runs_by_priority: []const []const ParsedRun,
    baseline_runs: []const ParsedRun,
    current_cubin_hashes: *const std.StringHashMapUnmanaged([]const u8),
    generated_unix_s: i64,
) !AggregatedReport {
    var dev_map: std.StringHashMapUnmanaged(DeviceRecord) = .empty;
    var case_map: std.StringHashMapUnmanaged(CaseRecord) = .empty;

    // Index baseline median_us by "device_id\x00case_id"
    var base_map: std.StringHashMapUnmanaged(f64) = .empty;
    for (baseline_runs) |brun| {
        if (!brun.has_sol or brun.device_name.len == 0) continue;
        const dev_id = try canonicalDeviceId(arena, brun.sm_arch, brun.device_name);
        for (brun.cases.items) |c| {
            const key = try std.fmt.allocPrint(arena, "{s}\x00{s}", .{ dev_id, c.case_id });
            try base_map.put(arena, key, c.median_us);
        }
    }

    for (runs_by_priority, 0..) |runs, prio| {
        for (runs) |run| {
            if (!run.has_sol or run.device_name.len == 0) continue;
            const drec = try buildDeviceRecord(arena, run);
            if (!dev_map.contains(drec.id)) {
                try dev_map.put(arena, drec.id, drec);
            } else if (prio == 0) {
                // Keep richer microbenchmark readings if priority-0 lacks them
                const existing = dev_map.getPtr(drec.id).?;
                if (existing.meas_read_bw_gbps == 0.0 and drec.meas_read_bw_gbps > 0.0) {
                    existing.meas_read_bw_gbps = drec.meas_read_bw_gbps;
                    existing.meas_write_bw_gbps = drec.meas_write_bw_gbps;
                    existing.meas_copy_bw_gbps = drec.meas_copy_bw_gbps;
                    existing.meas_bf16_tflops = drec.meas_bf16_tflops;
                    existing.meas_fp8_tflops = drec.meas_fp8_tflops;
                }
            } else {
                const existing = dev_map.getPtr(drec.id).?;
                if (existing.meas_read_bw_gbps == 0.0 and drec.meas_read_bw_gbps > 0.0) {
                    existing.meas_read_bw_gbps = drec.meas_read_bw_gbps;
                    existing.meas_write_bw_gbps = drec.meas_write_bw_gbps;
                    existing.meas_copy_bw_gbps = drec.meas_copy_bw_gbps;
                    existing.meas_bf16_tflops = drec.meas_bf16_tflops;
                    existing.meas_fp8_tflops = drec.meas_fp8_tflops;
                }
            }

            const dev_spec = dev_map.get(drec.id).?;
            for (run.cases.items) |rc| {
                const cu: tl.ComputeUnit = if (rc.compute_unit) |s|
                    parseComputeUnit(s)
                else
                    inferComputeUnit(rc.op_name, rc.case_id);
                const flops: u64 = rc.flop_count orelse @intFromFloat(@max(0.0, rc.achieved_tflops * rc.median_us * 1e6));
                const total_bytes: u64 = if (rc.read_bytes != null and rc.write_bytes != null)
                    rc.read_bytes.? + rc.write_bytes.?
                else
                    @intFromFloat(@max(0.0, rc.achieved_gbps * rc.median_us * 1e3));
                const read_b: u64 = rc.read_bytes orelse total_bytes;
                const write_b: u64 = rc.write_bytes orelse 0;
                const fast_accum = std.mem.indexOf(u8, rc.case_id, "fast_accum") != null;

                const gop = try case_map.getOrPut(arena, rc.case_id);
                if (!gop.found_existing) {
                    gop.value_ptr.* = .{
                        .case_id = rc.case_id,
                        .op_name = rc.op_name,
                        .family = rc.family,
                        .variant = try extractVariant(arena, rc.op_name, rc.case_id, rc.shape),
                        .shape = rc.shape,
                        .dynamic_group = rc.dynamic_group,
                        .dynamic_extent = rc.dynamic_extent,
                        .compute_unit = @tagName(cu),
                        .flop_count = flops,
                        .read_bytes = read_b,
                        .write_bytes = write_b,
                        .ai = if (total_bytes > 0) @as(f64, @floatFromInt(flops)) / @as(f64, @floatFromInt(total_bytes)) else rc.arithmetic_intensity,
                        .fast_accum = fast_accum,
                    };
                } else if (rc.flop_count != null and gop.value_ptr.write_bytes == 0 and write_b > 0) {
                    // Prefer exact v2 byte split when available.
                    gop.value_ptr.flop_count = flops;
                    gop.value_ptr.read_bytes = read_b;
                    gop.value_ptr.write_bytes = write_b;
                }

                // Earlier priority directory wins per (device, case_id).
                if (gop.value_ptr.results.contains(drec.id)) continue;

                const work: tl.WorkCounts = .{
                    .flop_count = gop.value_ptr.flop_count,
                    .read_bytes = gop.value_ptr.read_bytes,
                    .write_bytes = gop.value_ptr.write_bytes,
                    .compute_unit = cu,
                };
                const roof = sol_bench.evaluateRooflineForOp(
                    dev_spec.sol_cal,
                    work,
                    rc.median_us,
                    dev_spec.sm_arch == 89 and fast_accum,
                );
                const regime_str: []const u8 = switch (roof.regime) {
                    .bf16_tc => "bf16_tc",
                    .fp8_tc => "fp8_tc",
                    .mxfp8_tc => "mxfp8_tc",
                    .read_bw, .write_bw, .copy_bw => "mem_bw",
                };
                const fresh = classifyFreshness(rc.op_name, dev_spec.sm_arch, &run.cubin_hashes, current_cubin_hashes, prio);
                const bkey = try std.fmt.allocPrint(arena, "{s}\x00{s}", .{ drec.id, rc.case_id });
                const delta_pct: ?f64 = if (base_map.get(bkey)) |bus| blk: {
                    break :blk if (rc.median_us > 0.0 and bus > 0.0) ((bus / rc.median_us) - 1.0) * 100.0 else null;
                } else null;

                try gop.value_ptr.results.put(arena, drec.id, .{
                    .us = rc.median_us,
                    .p95_us = rc.p95_us,
                    .sm_clock = rc.sm_clock,
                    .tflops = roof.achieved_tflops,
                    .gbps = roof.achieved_gbps,
                    .pct_sol = roof.pct_sol,
                    .t_mem_us = roof.t_mem_us,
                    .t_compute_us = roof.t_compute_us,
                    .t_sol_us = roof.t_sol_us,
                    .regime = regime_str,
                    .freshness = fresh,
                    .git_rev = run.git_rev,
                    .delta_pct = delta_pct,
                    .priority = prio,
                });
            }
        }
    }

    var devs: std.ArrayList(DeviceRecord) = .empty;
    var dit = dev_map.valueIterator();
    while (dit.next()) |d| try devs.append(arena, d.*);
    std.mem.sortUnstable(DeviceRecord, devs.items, {}, struct {
        fn lt(_: void, a: DeviceRecord, b: DeviceRecord) bool {
            if (a.sm_arch != b.sm_arch) return a.sm_arch < b.sm_arch;
            if (a.spec_bw_gbps != b.spec_bw_gbps) return a.spec_bw_gbps < b.spec_bw_gbps;
            return std.mem.lessThan(u8, a.name, b.name);
        }
    }.lt);

    var clist: std.ArrayList(CaseRecord) = .empty;
    var cit = case_map.valueIterator();
    while (cit.next()) |c| try clist.append(arena, c.*);
    std.mem.sortUnstable(CaseRecord, clist.items, {}, struct {
        fn lt(_: void, a: CaseRecord, b: CaseRecord) bool {
            const fa = familyRank(a.family);
            const fb = familyRank(b.family);
            if (fa != fb) return fa < fb;
            if (!std.mem.eql(u8, a.op_name, b.op_name)) return std.mem.lessThan(u8, a.op_name, b.op_name);
            if (!std.mem.eql(u8, a.variant, b.variant)) return std.mem.lessThan(u8, a.variant, b.variant);
            if (a.dynamic_extent != b.dynamic_extent) return a.dynamic_extent < b.dynamic_extent;
            return std.mem.lessThan(u8, a.case_id, b.case_id);
        }
    }.lt);

    return .{
        .devices = try devs.toOwnedSlice(arena),
        .cases = try clist.toOwnedSlice(arena),
        .generated_unix_s = generated_unix_s,
        .cubins_checked = current_cubin_hashes.count(),
    };
}

pub fn writeReportJson(w: *std.Io.Writer, report: AggregatedReport, coverage: []const OpCoverage) !void {
    try w.print("{{\"schema_version\":2,\"generated_unix_s\":{d},\"cubins_checked\":{d},\"devices\":[", .{
        report.generated_unix_s,
        report.cubins_checked,
    });
    for (report.devices, 0..) |d, di| {
        if (di > 0) try w.writeByte(',');
        try w.writeAll("{\"id\":");
        try writeJsonString(w, d.id);
        try w.writeAll(",\"name\":");
        try writeJsonString(w, d.name);
        try w.writeAll(",\"short\":");
        try writeJsonString(w, d.short_name);
        try w.writeAll(",\"arch\":");
        try writeJsonString(w, d.arch_str);
        try w.print(",\"sm_arch\":{d},\"sms\":{d},\"l2_bytes\":{d},\"env\":", .{
            d.sm_arch,
            d.sm_count,
            d.l2_cache_bytes,
        });
        try writeJsonString(w, d.env);
        try w.writeAll(",\"git_rev\":");
        try writeJsonString(w, d.git_rev);
        try ClockSummary.writeField(w, d.sm_clock);
        try w.print(
            ",\"timestamp_unix_s\":{d},\"bw\":{d:.2},\"bf16\":{d:.2},\"fp8\":{d:.2},\"mxfp8\":{d:.2},\"meas_bw\":",
            .{
                d.timestamp_unix_s,
                d.spec_bw_gbps,
                d.spec_bf16_tflops,
                d.spec_fp8_tflops,
                d.spec_mxfp8_tflops,
            },
        );
        if (d.meas_read_bw_gbps > 0.0) try w.print("{d:.1}", .{d.meas_read_bw_gbps}) else try w.writeAll("null");
        try w.writeAll(",\"meas_bf16\":");
        if (d.meas_bf16_tflops > 0.0) try w.print("{d:.1}", .{d.meas_bf16_tflops}) else try w.writeAll("null");
        try w.writeAll(",\"meas_fp8\":");
        if (d.meas_fp8_tflops > 0.0) try w.print("{d:.1}", .{d.meas_fp8_tflops}) else try w.writeAll("null");
        try w.writeByte('}');
    }

    try w.writeAll("],\"cases\":[");
    for (report.cases, 0..) |c, ci| {
        if (ci > 0) try w.writeByte(',');
        try w.writeAll("{\"case_id\":");
        try writeJsonString(w, c.case_id);
        try w.writeAll(",\"op\":");
        try writeJsonString(w, c.op_name);
        try w.writeAll(",\"family\":");
        try writeJsonString(w, c.family);
        try w.writeAll(",\"variant\":");
        try writeJsonString(w, c.variant);
        try w.writeAll(",\"shape\":");
        try writeJsonString(w, c.shape);
        try w.writeAll(",\"dynamic_group\":");
        if (c.dynamic_group) |g| try writeJsonString(w, g) else try w.writeAll("null");
        try w.print(
            ",\"dynamic_extent\":{d},\"compute_unit\":",
            .{c.dynamic_extent},
        );
        try writeJsonString(w, c.compute_unit);
        try w.print(
            ",\"flops\":{d},\"bytes\":{d},\"read_bytes\":{d},\"write_bytes\":{d},\"ai\":{d:.2},\"results\":{{",
            .{ c.flop_count, c.read_bytes + c.write_bytes, c.read_bytes, c.write_bytes, c.ai },
        );
        var first_dev = true;
        for (report.devices) |d| {
            const m = c.results.get(d.id) orelse continue;
            if (!first_dev) try w.writeByte(',');
            first_dev = false;
            try writeJsonString(w, d.id);
            try w.print(
                ":{{\"us\":{d:.2},\"p95_us\":{d:.2},\"tflops\":{d:.2},\"gbps\":{d:.1},\"pct_sol\":{d:.1},\"t_sol_us\":{d:.2},\"regime\":",
                .{ m.us, m.p95_us, m.tflops, m.gbps, m.pct_sol, m.t_sol_us },
            );
            try writeJsonString(w, m.regime);
            try w.writeAll(",\"freshness\":");
            try writeJsonString(w, m.freshness.label());
            try w.writeAll(",\"git_rev\":");
            try writeJsonString(w, m.git_rev);
            try ClockSummary.writeField(w, m.sm_clock);
            try w.writeAll(",\"delta\":");
            if (m.delta_pct) |dp| try w.print("{d:.2}", .{dp}) else try w.writeAll("null");
            try w.writeByte('}');
        }
        try w.writeAll("}}");
    }

    try w.writeAll("],\"coverage\":[");
    for (coverage, 0..) |cov, oi| {
        if (oi > 0) try w.writeByte(',');
        try w.writeAll("{\"op\":");
        try writeJsonString(w, cov.op);
        try w.writeAll(",\"family\":");
        try writeJsonString(w, cov.family);
        try w.print(",\"tests\":{d},\"benchmarks\":{d},\"devices_benched\":[", .{ cov.tests, cov.benchmarks });
        var first_db = true;
        for (report.devices) |d| {
            var has_op = false;
            for (report.cases) |cr| {
                if (std.mem.eql(u8, cr.op_name, cov.op) and cr.results.contains(d.id)) {
                    has_op = true;
                    break;
                }
            }
            if (has_op) {
                if (!first_db) try w.writeByte(',');
                first_db = false;
                try writeJsonString(w, d.id);
            }
        }
        try w.writeAll("]}");
    }
    try w.writeAll("]}\n");
}

fn writeSafeEmbeddedJson(w: *std.Io.Writer, raw_json: []const u8) !void {
    // Prevent premature closing of <script> tags if any string ever contained `</`.
    var i: usize = 0;
    while (i < raw_json.len) : (i += 1) {
        if (raw_json[i] == '<' and i + 1 < raw_json.len and raw_json[i + 1] == '/') {
            try w.writeAll("<\\/");
            i += 1;
        } else {
            try w.writeByte(raw_json[i]);
        }
    }
}

pub fn injectHtmlTemplate(arena: Allocator, template: []const u8, raw_json: []const u8) ![]const u8 {
    const marker = "__REPORT_DATA_JSON__";
    const idx = std.mem.indexOf(u8, template, marker) orelse return error.TemplateMarkerNotFound;
    var aw: std.Io.Writer.Allocating = .init(arena);
    try aw.writer.writeAll(template[0..idx]);
    try writeSafeEmbeddedJson(&aw.writer, raw_json);
    try aw.writer.writeAll(template[idx + marker.len ..]);
    return arena.dupe(u8, aw.written());
}

fn parseOptValue(args: []const []const u8, idx: *usize, prefix: []const u8) ?[]const u8 {
    const arg = args[idx.*];
    if (std.mem.startsWith(u8, arg, prefix)) {
        if (arg.len > prefix.len and arg[prefix.len] == '=') {
            return arg[prefix.len + 1 ..];
        }
        if (arg.len == prefix.len and idx.* + 1 < args.len) {
            idx.* += 1;
            return args[idx.*];
        }
    }
    return null;
}

pub fn runCli(init: std.process.Init, coverage: []const OpCoverage) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    var run_paths: std.ArrayList([]const u8) = .empty;
    var baseline_paths: std.ArrayList([]const u8) = .empty;
    var cubins_dir: ?[]const u8 = "zig-out/cubin";
    var template_path: []const u8 = "reports/assets/ops_perf_template.html";
    var out_json_path: ?[]const u8 = "reports/ops_perf_data.json";
    var out_html_path: ?[]const u8 = "reports/ops_perf.html";

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (parseOptValue(args, &i, "--runs")) |v| {
            var parts = std.mem.splitScalar(u8, v, ',');
            while (parts.next()) |p| {
                const trimmed = std.mem.trim(u8, p, " \t");
                if (trimmed.len > 0) try run_paths.append(arena, trimmed);
            }
        } else if (parseOptValue(args, &i, "--baseline")) |v| {
            var parts = std.mem.splitScalar(u8, v, ',');
            while (parts.next()) |p| {
                const trimmed = std.mem.trim(u8, p, " \t");
                if (trimmed.len > 0) try baseline_paths.append(arena, trimmed);
            }
        } else if (parseOptValue(args, &i, "--cubins")) |v| {
            cubins_dir = if (v.len == 0) null else v;
        } else if (parseOptValue(args, &i, "--template")) |v| {
            template_path = v;
        } else if (parseOptValue(args, &i, "--out-json")) |v| {
            out_json_path = if (v.len == 0) null else v;
        } else if (parseOptValue(args, &i, "--out-html")) |v| {
            out_html_path = if (v.len == 0) null else v;
        } else {
            std.debug.print("report_gen: unknown argument '{s}'\n", .{args[i]});
            return error.InvalidArguments;
        }
    }

    if (run_paths.items.len == 0) {
        try run_paths.append(arena, "reports/runs/latest");
    }

    var runs_by_prio: std.ArrayList([]const ParsedRun) = .empty;
    for (run_paths.items) |rp| {
        var files: std.ArrayList([]const u8) = .empty;
        try collectJsonlFiles(arena, io, rp, &files);
        var group: std.ArrayList(ParsedRun) = .empty;
        for (files.items) |fp| {
            const content = try std.Io.Dir.cwd().readFileAlloc(io, fp, arena, .limited(64 * 1024 * 1024));
            const parsed = try parseJsonlContent(arena, content);
            if (parsed.has_sol and parsed.cases.items.len > 0) try group.append(arena, parsed);
        }
        try runs_by_prio.append(arena, try group.toOwnedSlice(arena));
    }

    var base_runs: std.ArrayList(ParsedRun) = .empty;
    for (baseline_paths.items) |bp| {
        var files: std.ArrayList([]const u8) = .empty;
        try collectJsonlFiles(arena, io, bp, &files);
        for (files.items) |fp| {
            const content = try std.Io.Dir.cwd().readFileAlloc(io, fp, arena, .limited(64 * 1024 * 1024));
            const parsed = try parseJsonlContent(arena, content);
            if (parsed.has_sol and parsed.cases.items.len > 0) try base_runs.append(arena, parsed);
        }
    }

    const cubin_hashes = if (cubins_dir) |cd|
        try hashCubinDir(arena, io, cd)
    else
        std.StringHashMapUnmanaged([]const u8).empty;

    const now_s: i64 = @intCast(@divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));
    const report = try aggregateRuns(arena, runs_by_prio.items, base_runs.items, &cubin_hashes, now_s);

    var json_aw: std.Io.Writer.Allocating = .init(arena);
    try writeReportJson(&json_aw.writer, report, coverage);
    const json_bytes = json_aw.written();

    if (out_json_path) |jp| {
        if (std.fs.path.dirname(jp)) |parent| {
            if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
        }
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = jp, .data = json_bytes });
    }

    if (out_html_path) |hp| {
        const tmpl = try std.Io.Dir.cwd().readFileAlloc(io, template_path, arena, .limited(16 * 1024 * 1024));
        const html = try injectHtmlTemplate(arena, tmpl, json_bytes);
        if (std.fs.path.dirname(hp)) |parent| {
            if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
        }
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = hp, .data = html });
    }

    std.debug.print(
        "report_gen: {d} device(s), {d} case(s), {d} cubin hashes -> json={s} html={s}\n",
        .{
            report.devices.len,
            report.cases.len,
            report.cubins_checked,
            out_json_path orelse "(none)",
            out_html_path orelse "(none)",
        },
    );
}

// ============================================================================
// Unit tests (wired into `zig build test-host` without `configs`/`host`/`cases`)
// ============================================================================

test "report_gen merges priority runs, computes baseline delta, and checks cubin freshness" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const prio0_jsonl =
        \\{"kind":"run_meta","schema_version":2,"git_rev":"9e74581d","env":"modal","timestamp_unix_s":1700000100,"cubin_hashes":{"gemm_bf16_sm80":"aaaa1111"}}
        \\{"kind":"sol_calibration","device_name":"NVIDIA B200","sm_arch":100,"sm_count":148,"l2_cache_bytes":132644864,"driver_version":13050,"spec_bw_gbps":8000.0,"spec_bf16_tflops":2250.0,"spec_fp8_tflops":4500.0,"spec_mxfp8_tflops":4500.0,"measured_read_bw_gbps":6637.6,"measured_bf16_gemm_tflops":1505.2,"measured_fp8_gemm_tflops":2671.8}
        \\{"kind":"bench_case","op_name":"gemm_bf16","family":"gemm","case_id":"gemm_bf16_8392x6144x6144","dynamic_group":"gemm_bf16_6144x6144","shape":"8392x6144x6144","dynamic_extent":8392,"median_us":1200.0,"p95_us":1210.0,"achieved_tflops":528.0,"achieved_gbps":230.0,"arithmetic_intensity":2248.8,"regime":"bf16_tc","pct_sol":23.5,"suspect":false,"flop_count":633583140864,"read_bytes":178651136,"write_bytes":103120896,"compute_unit":"bf16_tensor_core","t_mem_us":35.22,"t_compute_us":281.59,"t_sol_us":281.59}
    ;
    const prio1_jsonl =
        \\{"kind":"run_meta","schema_version":2,"git_rev":"023810e6","env":"modal","timestamp_unix_s":1700000000,"cubin_hashes":{"gemm_bf16_sm80":"oldhash","randn_sm80":"bbbb2222"}}
        \\{"kind":"sol_calibration","device_name":"NVIDIA B200","sm_arch":100,"sm_count":148,"l2_cache_bytes":132644864,"driver_version":13050,"read_bw_gbps":6637.6,"bf16_gemm_tflops":1505.2,"fp8_gemm_tflops":2671.8}
        \\{"kind":"bench_case","op_name":"gemm_bf16","family":"gemm","case_id":"gemm_bf16_8392x6144x6144","dynamic_group":"gemm_bf16_6144x6144","shape":"8392x6144x6144","dynamic_extent":8392,"median_us":1500.0,"p95_us":1510.0,"achieved_tflops":422.4,"achieved_gbps":180.0,"arithmetic_intensity":2248.8,"regime":"bf16_tc","pct_sol":18.8,"suspect":false}
        \\{"kind":"bench_case","op_name":"randn","family":"elementwise","case_id":"randn_bf16_4096x4096","dynamic_group":null,"shape":"4096x4096","dynamic_extent":0,"median_us":40.0,"p95_us":41.0,"achieved_tflops":0.0,"achieved_gbps":838.86,"arithmetic_intensity":0.0,"regime":"write_bw","pct_sol":10.5,"suspect":false}
    ;
    const base_jsonl =
        \\{"kind":"sol_calibration","device_name":"NVIDIA B200","sm_arch":100,"sm_count":148,"l2_cache_bytes":132644864,"driver_version":13050}
        \\{"kind":"bench_case","op_name":"gemm_bf16","family":"gemm","case_id":"gemm_bf16_8392x6144x6144","dynamic_group":"gemm_bf16_6144x6144","shape":"8392x6144x6144","dynamic_extent":8392,"median_us":1320.0,"p95_us":1330.0,"achieved_tflops":480.0,"achieved_gbps":210.0,"arithmetic_intensity":2248.8,"regime":"bf16_tc","pct_sol":21.3,"suspect":false}
    ;

    const r0 = try parseJsonlContent(a, prio0_jsonl);
    const r1 = try parseJsonlContent(a, prio1_jsonl);
    const rb = try parseJsonlContent(a, base_jsonl);
    try std.testing.expectEqual(@as(?ClockSummary, null), rb.sm_clock);
    try std.testing.expectEqual(@as(?ClockSummary, null), rb.cases.items[0].sm_clock);

    var cur_hashes: std.StringHashMapUnmanaged([]const u8) = .empty;
    try cur_hashes.put(a, "gemm_bf16_sm80", "aaaa1111");
    try cur_hashes.put(a, "randn_sm80", "bbbb2222");

    const prio_groups = [_][]const ParsedRun{ &.{r0}, &.{r1} };
    const report = try aggregateRuns(a, &prio_groups, &.{rb}, &cur_hashes, 1700000200);

    try std.testing.expectEqual(@as(usize, 1), report.devices.len);
    try std.testing.expectEqual(@as(usize, 2), report.cases.len);

    // Priority-0 wins for gemm_bf16 (1200us vs 1500us) and gets +10.0% delta vs 1320us baseline.
    const gemm_case = report.cases[0];
    try std.testing.expectEqualStrings("gemm_bf16_8392x6144x6144", gemm_case.case_id);
    const m_gemm = gemm_case.results.get(report.devices[0].id).?;
    try std.testing.expectApproxEqAbs(@as(f64, 1200.0), m_gemm.us, 1e-6);
    try std.testing.expectEqual(Freshness.current, m_gemm.freshness);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), m_gemm.delta_pct.?, 0.01);

    // Fallback priority-1 supplies randn with matching cubin hash -> unchanged_sass.
    const randn_case = report.cases[1];
    try std.testing.expectEqualStrings("randn_bf16_4096x4096", randn_case.case_id);
    const m_randn = randn_case.results.get(report.devices[0].id).?;
    try std.testing.expectEqual(Freshness.unchanged_sass, m_randn.freshness);
    try std.testing.expectEqual(@as(?ClockSummary, null), report.devices[0].sm_clock);
    try std.testing.expectEqual(@as(?ClockSummary, null), m_randn.sm_clock);

    // Verify JSON serialization structurally with std.json so formatting changes survive, plus HTML script-tag escaping.
    const synthetic_coverage = [_]OpCoverage{
        .{ .op = "gemm_bf16", .family = "gemm", .tests = 10, .benchmarks = 4 },
        .{ .op = "randn", .family = "elementwise", .tests = 6, .benchmarks = 2 },
    };
    var aw: std.Io.Writer.Allocating = .init(a);
    try writeReportJson(&aw.writer, report, &synthetic_coverage);
    const json_str = aw.written();
    const parsed_json = try std.json.parseFromSlice(std.json.Value, a, json_str, .{});
    const root_obj = parsed_json.value.object;
    const cov_arr = root_obj.get("coverage").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), cov_arr.len);
    try std.testing.expectEqualStrings("gemm_bf16", cov_arr[0].object.get("op").?.string);
    const devs_benched = cov_arr[0].object.get("devices_benched").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), devs_benched.len);
    try std.testing.expectEqualStrings("sm100_nvidia_b200", devs_benched[0].string);

    const html = try injectHtmlTemplate(a, "<html><script>__REPORT_DATA_JSON__</script></html>", "{\"x\":\"</script>\"}");
    try std.testing.expect(std.mem.indexOf(u8, html, "<\\/script>") != null);
    try std.testing.expect(std.mem.indexOf(u8, html, "\"</script>\"") == null);
}

test "report_gen flags stale cubin hash only for affected arch and op" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var run_h: std.StringHashMapUnmanaged([]const u8) = .empty;
    var cur_h: std.StringHashMapUnmanaged([]const u8) = .empty;
    try run_h.put(a, "gemm_bf16_sm80", "old_sha");
    try cur_h.put(a, "gemm_bf16_sm80", "new_sha");
    try run_h.put(a, "gemm_fp8_rowwise_sm89", "same_89_fp8");
    try cur_h.put(a, "gemm_fp8_rowwise_sm89", "same_89_fp8");
    try run_h.put(a, "gemm_mxfp8_sm89", "same_89_mx");
    try cur_h.put(a, "gemm_mxfp8_sm89", "same_89_mx");
    try run_h.put(a, "gemm_fp8_sm100", "old_100");
    try cur_h.put(a, "gemm_fp8_sm100", "new_100");
    try run_h.put(a, "gemm_fp8_rowwise_sm120", "same_120_fp8");
    try cur_h.put(a, "gemm_fp8_rowwise_sm120", "same_120_fp8");
    try run_h.put(a, "gemm_mxfp8_sm120", "same_120_mx");
    try cur_h.put(a, "gemm_mxfp8_sm120", "same_120_mx");
    try run_h.put(a, "flash_fwd_sm80_hd128", "old_fwd");
    try cur_h.put(a, "flash_fwd_sm80_hd128", "new_fwd");
    try run_h.put(a, "conv2d_varlen_k3_rows_sm80", "old_conv");
    try cur_h.put(a, "conv2d_varlen_k3_rows_sm80", "new_conv");
    try run_h.put(a, "conv2d_varlen_bwd_prep_sm80", "same_prep");
    try cur_h.put(a, "conv2d_varlen_bwd_prep_sm80", "same_prep");
    try run_h.put(a, "pixel_shuffle_varlen_sm80", "old_shuf");
    try cur_h.put(a, "pixel_shuffle_varlen_sm80", "new_shuf");
    try run_h.put(a, "flash_fwd_persistent_sm89_hd64", "old_meta");
    try cur_h.put(a, "flash_fwd_persistent_sm89_hd64", "old_meta");

    try std.testing.expectEqual(Freshness.stale, classifyFreshness("gemm_bf16", 100, &run_h, &cur_h, 0));
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("gemm_bf16", 89, &run_h, &cur_h, 1));
    // Changing gemm_fp8_sm100 invalidates sm_100 but keeps sm_89 and sm_120 unchanged_sass.
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("gemm_fp8", 100, &run_h, &cur_h, 1));
    try std.testing.expectEqual(Freshness.unchanged_sass, classifyFreshness("gemm_fp8", 89, &run_h, &cur_h, 1));
    try std.testing.expectEqual(Freshness.unchanged_sass, classifyFreshness("gemm_fp8", 120, &run_h, &cur_h, 1));
    // Restore sm_100, mutate gemm_fp8_rowwise_sm89: affects gemm_fp8 on SM89/SM100/SM120, never gemm_mxfp8.
    try cur_h.put(a, "gemm_fp8_sm100", "old_100");
    try cur_h.put(a, "gemm_fp8_rowwise_sm89", "changed_89_fp8");
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("gemm_fp8", 89, &run_h, &cur_h, 1));
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("gemm_fp8", 100, &run_h, &cur_h, 1));
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("gemm_fp8", 120, &run_h, &cur_h, 1));
    try std.testing.expectEqual(Freshness.unchanged_sass, classifyFreshness("gemm_mxfp8", 89, &run_h, &cur_h, 1));
    try std.testing.expectEqual(Freshness.unchanged_sass, classifyFreshness("gemm_mxfp8", 100, &run_h, &cur_h, 1));
    try std.testing.expectEqual(Freshness.unchanged_sass, classifyFreshness("gemm_mxfp8", 120, &run_h, &cur_h, 1));
    // Restore gemm_fp8_rowwise_sm89, mutate gemm_mxfp8_sm89: gemm_fp8 dispatches inferred MXFP8 to SM89 store on SM89/100/120,
    // while gemm_mxfp8 on SM100/SM120 uses native kernels and stays unchanged_sass.
    try cur_h.put(a, "gemm_fp8_rowwise_sm89", "same_89_fp8");
    try cur_h.put(a, "gemm_mxfp8_sm89", "changed_89_mx");
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("gemm_fp8", 89, &run_h, &cur_h, 1));
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("gemm_fp8", 100, &run_h, &cur_h, 1));
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("gemm_fp8", 120, &run_h, &cur_h, 1));
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("gemm_mxfp8", 89, &run_h, &cur_h, 1));
    try std.testing.expectEqual(Freshness.unchanged_sass, classifyFreshness("gemm_mxfp8", 100, &run_h, &cur_h, 1));
    try std.testing.expectEqual(Freshness.unchanged_sass, classifyFreshness("gemm_mxfp8", 120, &run_h, &cur_h, 1));
    // Restore gemm_mxfp8_sm89, mutate gemm_fp8_rowwise_sm120: SM120 gemm_fp8 becomes stale, SM120 gemm_mxfp8 stays unchanged_sass.
    try cur_h.put(a, "gemm_mxfp8_sm89", "same_89_mx");
    try cur_h.put(a, "gemm_fp8_rowwise_sm120", "changed_120_fp8");
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("gemm_fp8", 120, &run_h, &cur_h, 1));
    try std.testing.expectEqual(Freshness.unchanged_sass, classifyFreshness("gemm_mxfp8", 120, &run_h, &cur_h, 1));
    // Direct positive and negative dependency isolation across real module stems on SM89, SM90, SM100, and SM120.
    try std.testing.expect(cubinMatchesOpForArch("gemm_mxfp8", 89, "gemm_mxfp8_low_rank_sm89"));
    try std.testing.expect(!cubinMatchesOpForArch("gemm_mxfp8", 89, "gemm_fp8_rowwise_sm89"));
    try std.testing.expect(!cubinMatchesOpForArch("gemm_mxfp8", 89, "gemm_mxfp8_glu_quantize_sm89"));
    try std.testing.expect(cubinMatchesOpForArch("gemm_fp8", 90, "gemm_fp8_sm90"));
    try std.testing.expect(cubinMatchesOpForArch("gemm_fp8", 90, "gemm_decode_fp8_rowwise_sm90"));
    try std.testing.expect(cubinMatchesOpForArch("gemm_fp8", 90, "gemm_fp8_rowwise_sm89"));
    try std.testing.expect(!cubinMatchesOpForArch("gemm_fp8", 90, "gemm_fp8_sm100"));
    try std.testing.expect(!cubinMatchesOpForArch("gemm_fp8", 90, "gemm_fp8_rowwise_sm120"));
    try std.testing.expect(!cubinMatchesOpForArch("gemm_mxfp8", 90, "gemm_fp8_sm90"));
    try std.testing.expect(!cubinMatchesOpForArch("gemm_mxfp8", 90, "gemm_mxfp8_sm89"));
    try std.testing.expect(!cubinMatchesOpForArch("gemm_mxfp8", 120, "gemm_fp8_block128_f32_sm120"));
    try std.testing.expect(!cubinMatchesOpForArch("gemm_mxfp8", 120, "gemm_fp8_block128_e8m0_sm120"));
    try std.testing.expect(cubinMatchesOpForArch("gemm_mxfp8", 120, "gemm_mxfp8_sm120"));
    try std.testing.expect(cubinMatchesOpForArch("gemm_fp8", 100, "gemm_mxfp8_silu_sm89"));
    try std.testing.expect(!cubinMatchesOpForArch("gemm_fp8", 120, "gemm_mxfp8_sm120"));
    try std.testing.expect(!cubinMatchesOpForArch("gemm_fp8", 100, "gemm_mxfp8_low_rank_sm89"));
    try std.testing.expect(!cubinMatchesOpForArch("gemm_fp8", 100, "gemm_fp8_rowwise_glu_quantize_sm89"));
    try std.testing.expect(cubinMatchesOpForArch("gemm_mxfp8_qk_rms_norm_rope", 89, "gemm_mxfp8_qk_rms_norm_rope_sm89"));
    try std.testing.expect(!cubinMatchesOpForArch("gemm_mxfp8_qk_rms_norm_rope", 89, "gemm_fp8_rowwise_sm89"));
    try std.testing.expect(!cubinMatchesOpForArch("gemm_mxfp8_qk_rms_norm_rope", 120, "gemm_fp8_rowwise_sm120"));
    try std.testing.expect(cubinMatchesOpForArch("grouped_gemm_mxfp8", 89, "grouped_gemm_mxfp8_sm89"));
    try std.testing.expect(!cubinMatchesOpForArch("grouped_gemm_mxfp8", 89, "grouped_gemm_mxfp8_sm120"));
    try std.testing.expect(cubinMatchesOpForArch("grouped_gemm_mxfp8", 120, "grouped_gemm_mxfp8_sm120"));
    try std.testing.expect(cubinMatchesOpForArch("grouped_gemm_mxfp8", 120, "grouped_gemm_mxfp8_sm89"));
    try std.testing.expect(!cubinMatchesOpForArch("grouped_gemm_mxfp8", 120, "grouped_gemm_mxfp8_glu_quantize_sm120"));
    try std.testing.expect(cubinMatchesOpForArch("grouped_gemm_mxfp8_glu_quantize", 89, "grouped_gemm_mxfp8_glu_silu_quantize_sm89"));
    try std.testing.expect(!cubinMatchesOpForArch("grouped_gemm_mxfp8_glu_quantize", 89, "grouped_gemm_mxfp8_glu_quantize_sm120"));
    try std.testing.expect(cubinMatchesOpForArch("grouped_gemm_mxfp8_glu_quantize", 120, "grouped_gemm_mxfp8_glu_quantize_sm120"));
    try std.testing.expect(cubinMatchesOpForArch("grouped_gemm_mxfp8_glu_quantize", 120, "grouped_gemm_mxfp8_glu_silu_quantize_sm89"));
    try std.testing.expect(!cubinMatchesOpForArch("grouped_gemm_mxfp8_glu_quantize", 120, "grouped_gemm_mxfp8_sm120"));
    // prepare_inter_seq_meta tracks inter-sequence metadata cubin changes and ignores unrelated ops.
    try std.testing.expectEqual(Freshness.unchanged_sass, classifyFreshness("prepare_inter_seq_meta", 89, &run_h, &cur_h, 1));
    try cur_h.put(a, "flash_fwd_persistent_sm89_hd64", "new_meta");
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("prepare_inter_seq_meta", 89, &run_h, &cur_h, 0));
    // Zero matching cubins in a non-empty current cubin map never certifies fresh.
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("rms_norm", 89, &run_h, &cur_h, 0));
    // FlashAttention and Conv family cubins match their respective ops.
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("attn_fwd", 89, &run_h, &cur_h, 0));
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("conv2d_varlen", 89, &run_h, &cur_h, 0));
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("conv2d_varlen_bwd", 89, &run_h, &cur_h, 0));
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("pixel_shuffle_varlen", 89, &run_h, &cur_h, 0));
    try std.testing.expectEqual(Freshness.stale, classifyFreshness("pixel_unshuffle_varlen", 89, &run_h, &cur_h, 0));

    // Out-of-range u32 integers and huge/non-integral JSON floats (e.g. 1e30, 2^64, 1.5, -1.0) never panic.
    const ovf_jsonl =
        "{\"kind\":\"sol_calibration\",\"device_name\":\"GPU\",\"sm_arch\":999999999999,\"sm_count\":1e30,\"l2_cache_bytes\":18446744073709551616.0}\n" ++
        "{\"kind\":\"bench_case\",\"op_name\":\"axpby\",\"family\":\"elementwise\",\"case_id\":\"c0\",\"shape\":\"1\",\"median_us\":1.0,\"flop_count\":1e30,\"read_bytes\":1.5,\"write_bytes\":-4.0}\n";
    const parsed_ovf = try parseJsonlContent(a, ovf_jsonl);
    try std.testing.expectEqual(@as(u32, 0), parsed_ovf.sm_arch);
    try std.testing.expectEqual(@as(u32, 0), parsed_ovf.sm_count);
    try std.testing.expectEqual(@as(u32, 0), parsed_ovf.l2_cache_bytes);
    try std.testing.expectEqual(@as(usize, 1), parsed_ovf.cases.items.len);
    try std.testing.expectEqual(@as(?u64, null), parsed_ovf.cases.items[0].flop_count);
    try std.testing.expectEqual(@as(?u64, null), parsed_ovf.cases.items[0].read_bytes);
    try std.testing.expectEqual(@as(?u64, null), parsed_ovf.cases.items[0].write_bytes);
}

test "report_gen preserves winning clock provenance across priority runs and rejects malformed clocks" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Priority 0 is a legacy run (no clock fields) winning `case_shared`;
    // Priority 1 has clocks on both `case_shared` (must not overwrite priority 0)
    // and `case_only_p1` (must retain its own cell clock).
    const p0_legacy =
        \\{"kind":"run_meta","schema_version":2,"git_rev":"aaa11111","env":"local","timestamp_unix_s":200,"cubin_hashes":{}}
        \\{"kind":"sol_calibration","device_name":"NVIDIA B200","sm_arch":100,"sm_count":148,"l2_cache_bytes":96000000,"spec_bw_gbps":8000.0,"spec_bf16_tflops":2250.0}
        \\{"kind":"bench_case","op_name":"randn","family":"elementwise","case_id":"case_shared","shape":"4096","median_us":10.0,"p95_us":11.0,"read_bytes":0,"write_bytes":8000000,"compute_unit":"none"}
    ;
    const p1_clocked =
        \\{"kind":"run_meta","schema_version":2,"git_rev":"bbb22222","env":"local","timestamp_unix_s":100,"sm_clock":{"min_mhz":2600,"max_mhz":2800,"median_mhz":2700.0,"sample_count":15,"drift_pct":7.14,"drifted":true},"cubin_hashes":{}}
        \\{"kind":"sol_calibration","device_name":"NVIDIA B200","sm_arch":100,"sm_count":148,"l2_cache_bytes":96000000,"spec_bw_gbps":8000.0,"spec_bf16_tflops":2250.0}
        \\{"kind":"bench_case","op_name":"randn","family":"elementwise","case_id":"case_shared","shape":"4096","median_us":20.0,"p95_us":21.0,"read_bytes":0,"write_bytes":8000000,"compute_unit":"none","sm_clock":{"min_mhz":2500,"max_mhz":2500,"median_mhz":2500.0,"sample_count":15,"drift_pct":0.0,"drifted":false}}
        \\{"kind":"bench_case","op_name":"randn","family":"elementwise","case_id":"case_only_p1","shape":"4096","median_us":12.0,"p95_us":13.0,"read_bytes":0,"write_bytes":8000000,"compute_unit":"none","sm_clock":{"min_mhz":2600,"max_mhz":2800,"median_mhz":2700.0,"sample_count":15,"drift_pct":7.14,"drifted":true}}
    ;
    const malformed =
        \\{"kind":"run_meta","schema_version":2,"sm_clock":{"min_mhz":2800,"max_mhz":2600,"median_mhz":2700.0,"sample_count":5,"drift_pct":7.14,"drifted":true}}
        \\{"kind":"bench_case","op_name":"randn","family":"elementwise","case_id":"bad_clk","shape":"4096","median_us":10.0,"sm_clock":{"min_mhz":2500,"max_mhz":2600,"median_mhz":2550.0,"sample_count":0,"drift_pct":150.0,"drifted":true}}
    ;

    const r0 = try parseJsonlContent(a, p0_legacy);
    const r1 = try parseJsonlContent(a, p1_clocked);
    const bad = try parseJsonlContent(a, malformed);
    try std.testing.expectEqual(@as(?ClockSummary, null), bad.sm_clock);
    try std.testing.expectEqual(@as(?ClockSummary, null), bad.cases.items[0].sm_clock);

    const p0_slice = [_]ParsedRun{r0};
    const p1_slice = [_]ParsedRun{r1};
    const prios = [_][]const ParsedRun{ &p0_slice, &p1_slice };
    const merged = try aggregateRuns(a, &prios, &.{}, &.empty, 300);
    try std.testing.expectEqual(@as(usize, 1), merged.devices.len);
    try std.testing.expectEqual(@as(?ClockSummary, null), merged.devices[0].sm_clock);

    const dev_id = merged.devices[0].id;
    var shared_cell: ?CellMetric = null;
    var p1_cell: ?CellMetric = null;
    for (merged.cases) |c| {
        if (std.mem.eql(u8, c.case_id, "case_shared")) shared_cell = c.results.get(dev_id);
        if (std.mem.eql(u8, c.case_id, "case_only_p1")) p1_cell = c.results.get(dev_id);
    }
    try std.testing.expectEqual(@as(f64, 10.0), shared_cell.?.us);
    try std.testing.expectEqual(@as(?ClockSummary, null), shared_cell.?.sm_clock);
    try std.testing.expectEqual(@as(u32, 2600), p1_cell.?.sm_clock.?.min_mhz);
    try std.testing.expect(p1_cell.?.sm_clock.?.drifted);
}

test "hashCubinDir filters managed cubin directories by manifests and preserves unmanaged staging dirs" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // 1. Managed install-prefix layout: manifests live in parent dir alongside `cubin/`.
    try tmp.dir.createDirPath(io, "managed/cubin");
    try tmp.dir.writeFile(io, .{ .sub_path = "managed/cubin/axpby_sm80.cubin", .data = "active-op" });
    try tmp.dir.writeFile(io, .{ .sub_path = "managed/cubin/gemm_fp8_sm100.cubin", .data = "stale-op" });
    try tmp.dir.writeFile(io, .{ .sub_path = "managed/cubin/flash_fwd_sm80_hd64.cubin", .data = "active-attn" });
    try tmp.dir.writeFile(io, .{ .sub_path = "managed/cubin/flash_fwd_sm120_hd64.cubin", .data = "stale-attn" });
    try tmp.dir.writeFile(io, .{ .sub_path = "managed/cubin/sol_bw.cubin", .data = "sol" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "managed/ops.manifest",
        .data = "# kernel module arch\n# options -Dsm=sm_89\n# targets axpby_sm80 sm_89\n# targets gemm_fp8_sm100\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "managed/kernels.manifest",
        .data = "# name block_m\nflash_fwd_sm80_hd64 128\n",
    });

    const tmp_root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const managed_dir = try std.fs.path.join(a, &.{ tmp_root, "managed", "cubin" });
    const managed_hashes = try hashCubinDir(a, io, managed_dir);
    try std.testing.expectEqual(@as(usize, 3), managed_hashes.count());
    try std.testing.expect(managed_hashes.contains("axpby_sm80"));
    try std.testing.expect(managed_hashes.contains("flash_fwd_sm80_hd64"));
    try std.testing.expect(managed_hashes.contains("sol_bw"));
    try std.testing.expect(!managed_hashes.contains("gemm_fp8_sm100"));
    try std.testing.expect(!managed_hashes.contains("flash_fwd_sm120_hd64"));

    // 2. Unmanaged staging directory (no manifests): hashes every `.cubin` file.
    try tmp.dir.createDirPath(io, "unmanaged");
    try tmp.dir.writeFile(io, .{ .sub_path = "unmanaged/gemm_fp8_sm100.cubin", .data = "staged" });
    try tmp.dir.writeFile(io, .{ .sub_path = "unmanaged/flash_fwd_sm120_hd64.cubin", .data = "staged-attn" });
    const unmanaged_dir = try std.fs.path.join(a, &.{ tmp_root, "unmanaged" });
    const unmanaged_hashes = try hashCubinDir(a, io, unmanaged_dir);
    try std.testing.expectEqual(@as(usize, 2), unmanaged_hashes.count());
    try std.testing.expect(unmanaged_hashes.contains("gemm_fp8_sm100"));
    try std.testing.expect(unmanaged_hashes.contains("flash_fwd_sm120_hd64"));

    // 3. Unexpected open/read errors (e.g. a regular file passed as cubins_dir) propagate instead of yielding an empty map.
    const not_a_dir = try std.fs.path.join(a, &.{ tmp_root, "unmanaged", "gemm_fp8_sm100.cubin" });
    try std.testing.expectError(error.NotDir, hashCubinDir(a, io, not_a_dir));
}
