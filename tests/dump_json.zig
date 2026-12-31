//! Deterministic JSON serializer for declarative `tests/cases/*.zig` specs.
//!
//! Emits exact case metadata, deterministic `randn` keys, and content-addressed
//! `ref_cache_key` digests consumed by `tests/torch/runner.py` and `tests/gpu_runner.zig`.
//!
//! CLI:
//!   dump_json --op=<op_name> --out=<path> [--ref-src=<path> ...]
//!   dump_json --all --out=<path> [--ref-src=<path> ...]

const std = @import("std");
const host = @import("host");
const tl = host.layout;
const kc = @import("cases_index").kc;
const hash_keys = @import("hash_keys.zig");
const cases = @import("cases_index");

pub const ref_cache_version_tag: []const u8 = "v1";

pub fn effectiveEpoch(case_epoch: u64, input_epoch: u64) u64 {
    return case_epoch +% input_epoch;
}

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

fn writeJsonFloat(w: *std.Io.Writer, raw: f64) !void {
    if (std.math.isPositiveInf(raw)) {
        try w.writeAll("\"inf\"");
        return;
    }
    if (std.math.isNegativeInf(raw)) {
        try w.writeAll("\"-inf\"");
        return;
    }
    if (std.math.isNan(raw)) {
        try w.writeAll("\"nan\"");
        return;
    }
    const v: f64 = if (raw == 0.0) 0.0 else raw;
    try w.print("{d}", .{v});
}

fn writeAxes(w: *std.Io.Writer, axes: []const kc.Axis) !void {
    try w.writeByte('[');
    for (axes, 0..) |ax, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{{\"extent\":{d},\"dynamic_name\":", .{ax.extent});
        if (ax.dynamic_name) |dn| {
            try writeJsonString(w, dn);
        } else {
            try w.writeAll("null");
        }
        if (ax.factor != 1 or ax.offset != 0) try w.print(",\"factor\":{d},\"offset\":{d}", .{ ax.factor, ax.offset });
        try w.print(",\"min\":{d},\"max\":{d},\"multiple_of\":{d}}}", .{
            ax.bounds.min,
            ax.bounds.max,
            ax.bounds.multiple_of,
        });
    }
    try w.writeByte(']');
}

fn writeShapeFromAxes(w: *std.Io.Writer, axes: []const kc.Axis) !void {
    try w.writeByte('[');
    for (axes, 0..) |ax, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{d}", .{ax.extent});
    }
    try w.writeByte(']');
}

fn initParentId(init: kc.InitRule) ?[]const u8 {
    return switch (init) {
        .fp8_quantized_data => |q| q.parent_id,
        .fp8_quantized_scale => |q| q.parent_id,
        .mxfp8_quantized_data => |q| q.parent_id,
        .mxfp8_quantized_scale => |q| q.parent_id,
        else => null,
    };
}

fn writeInitRule(w: *std.Io.Writer, init: kc.InitRule) !void {
    const tag = @tagName(init);
    try w.writeAll("{\"type\":");
    try writeJsonString(w, tag);
    try w.writeAll(",\"kind\":");
    try writeJsonString(w, tag);
    switch (init) {
        .offsets => |v| {
            try w.writeAll(",\"values\":");
            try std.json.Stringify.value(v, .{}, w);
        },
        .routing => |v| {
            try w.writeAll(",\"routing\":");
            try std.json.Stringify.value(v, .{}, w);
        },
        .gaussian => |g| {
            try w.writeAll(",\"mean\":");
            try writeJsonFloat(w, @floatCast(g.mean));
            try w.writeAll(",\"std_dev\":");
            try writeJsonFloat(w, @floatCast(g.std_dev));
        },
        .positive_scale => |p| {
            try w.writeAll(",\"min\":");
            try writeJsonFloat(w, @floatCast(p.min));
            try w.writeAll(",\"max\":");
            try writeJsonFloat(w, @floatCast(p.max));
        },
        .e8m0_exponents => |e| {
            try w.print(",\"min_exp\":{d},\"max_exp\":{d}", .{ e.min_exp, e.max_exp });
        },
        .constant_f32 => |v| {
            try w.writeAll(",\"value\":");
            try writeJsonFloat(w, @floatCast(v));
        },
        .cyclic_i32 => |modulus| {
            try w.print(",\"modulus\":{d}", .{modulus});
        },
        .constant_i32 => |v| {
            try w.print(",\"value\":{d}", .{v});
        },
        .fp8_quantized_data => |q| {
            try w.writeAll(",\"parent_id\":");
            try writeJsonString(w, q.parent_id);
            try w.print(",\"granularity\":{d},\"scale_layout\":{d},\"scale_element\":", .{
                @backingInt(q.granularity),
                @backingInt(q.scale_layout),
            });
            try writeJsonString(w, q.scale_element.jsonName());
            try w.writeAll(",\"std_dev\":");
            try writeJsonFloat(w, @floatCast(q.std_dev));
            try w.writeAll(",\"parent_element\":");
            try writeJsonString(w, q.parent_element.jsonName());
        },
        .fp8_quantized_scale => |q| {
            try w.writeAll(",\"parent_id\":");
            try writeJsonString(w, q.parent_id);
            try w.print(",\"granularity\":{d},\"scale_layout\":{d},\"scale_element\":", .{
                @backingInt(q.granularity),
                @backingInt(q.scale_layout),
            });
            try writeJsonString(w, q.scale_element.jsonName());
            try w.writeAll(",\"std_dev\":");
            try writeJsonFloat(w, @floatCast(q.std_dev));
            try w.writeAll(",\"parent_element\":");
            try writeJsonString(w, q.parent_element.jsonName());
        },
        .mxfp8_quantized_data => |q| {
            try w.writeAll(",\"parent_id\":");
            try writeJsonString(w, q.parent_id);
            try w.print(",\"axis_mode\":{d},\"std_dev\":", .{@backingInt(q.axis_mode)});
            try writeJsonFloat(w, @floatCast(q.std_dev));
            try w.writeAll(",\"parent_element\":");
            try writeJsonString(w, q.parent_element.jsonName());
        },
        .mxfp8_quantized_scale => |q| {
            try w.writeAll(",\"parent_id\":");
            try writeJsonString(w, q.parent_id);
            try w.print(",\"axis_mode\":{d},\"std_dev\":", .{@backingInt(q.axis_mode)});
            try writeJsonFloat(w, @floatCast(q.std_dev));
            try w.writeAll(",\"parent_element\":");
            try writeJsonString(w, q.parent_element.jsonName());
        },
        .rope_freqs => |r| {
            try w.writeAll(",\"base\":");
            try writeJsonFloat(w, @floatCast(r.base));
            try w.print(",\"head_dim\":{d}", .{r.head_dim});
        },
        .varlen_seqlens => |v| {
            try w.writeAll(",\"lengths\":[");
            for (v.lengths, 0..) |len, i| {
                if (i > 0) try w.writeByte(',');
                try w.print("{d}", .{len});
            }
            try w.writeByte(']');
        },
        .visibility_bits => |v| {
            try w.writeAll(",\"pattern\":");
            try writeJsonString(w, @tagName(v.pattern));
        },
        .window_sizes => |ws| {
            try w.print(",\"left\":{d},\"right\":{d}", .{ ws.left, ws.right });
        },
        .adversarial => |pat| {
            try w.writeAll(",\"pattern\":");
            try writeJsonString(w, @tagName(pat));
        },
    }
    try w.writeByte('}');
}

fn writeTensorInput(
    w: *std.Io.Writer,
    op_name: []const u8,
    case_id: []const u8,
    field_name: []const u8,
    case_seed_epoch: u64,
    input: kc.TensorInput,
) !void {
    const eff_epoch = effectiveEpoch(case_seed_epoch, input.seed_epoch);
    const key = hash_keys.randnKey(op_name, case_id, field_name, eff_epoch);

    try w.writeAll("{\"kind\":\"tensor\",\"element_type\":");
    try writeJsonString(w, input.element_type.jsonName());
    try w.writeAll(",\"shape\":");
    try writeShapeFromAxes(w, input.axes);
    try w.writeAll(",\"axes\":");
    try writeAxes(w, input.axes);
    try w.writeAll(",\"stride_override\":");
    if (input.stride_override) |strides| {
        try w.writeByte('[');
        for (strides, 0..) |st, i| {
            if (i > 0) try w.writeByte(',');
            try w.print("{d}", .{st});
        }
        try w.writeByte(']');
    } else {
        try w.writeAll("null");
    }
    try w.print(",\"is_cpu\":{},\"key\":\"{d}\",\"parent_key\":", .{ input.is_cpu, key });
    if (initParentId(input.init)) |pid| {
        const pkey = hash_keys.randnKey(op_name, case_id, pid, eff_epoch);
        try w.print("\"{d}\"", .{pkey});
    } else {
        try w.writeAll("null");
    }
    if (input.view) |v| {
        try w.writeAll(",\"view\":");
        try std.json.Stringify.value(v, .{}, w);
    }
    try w.writeAll(",\"init\":");
    try writeInitRule(w, input.init);
    try w.writeByte('}');
}

fn writeCallerOutputSpec(w: *std.Io.Writer, spec: kc.CallerOutputSpec) !void {
    try w.writeAll("{\"presence\":");
    try writeJsonString(w, @tagName(spec.presence));
    try w.writeAll(",\"element_type\":");
    if (spec.element_type) |et| {
        try writeJsonString(w, et.jsonName());
    } else {
        try w.writeAll("null");
    }
    try w.writeAll(",\"shape\":");
    if (spec.axes) |axes| {
        try writeShapeFromAxes(w, axes);
    } else {
        try w.writeAll("null");
    }
    try w.writeAll(",\"axes\":");
    if (spec.axes) |axes| {
        try writeAxes(w, axes);
    } else {
        try w.writeAll("null");
    }
    try w.writeAll(",\"last_extent\":");
    if (spec.last_extent) |le| {
        try w.print("{d}", .{le});
    } else {
        try w.writeAll("null");
    }
    if (spec.compare_rows) |rows| try w.print(",\"compare_rows\":{d}", .{rows});
    try w.print(",\"is_cpu\":{}}}", .{spec.is_cpu});
}

fn writeTolerance(w: *std.Io.Writer, tol: kc.Tolerance) !void {
    try w.writeAll("{\"kind\":");
    try writeJsonString(w, @tagName(tol));
    switch (tol) {
        .bitwise => {},
        .ulp => |u| {
            try w.print(",\"max_ulp\":{d}", .{u.max_ulp});
        },
        .ulp_split => |us| {
            try w.print(",\"normal_ulp\":{d},\"subnormal_ulp\":{d},\"flush_subnormal_to_zero\":{}", .{
                us.normal_ulp,
                us.subnormal_ulp,
                us.flush_subnormal_to_zero,
            });
        },
        .atol_rtol => |ar| {
            try w.writeAll(",\"atol\":");
            try writeJsonFloat(w, ar.atol);
            try w.writeAll(",\"rtol\":");
            try writeJsonFloat(w, ar.rtol);
            try w.writeAll(",\"max_outlier_fraction\":");
            try writeJsonFloat(w, ar.max_outlier_fraction);
        },
    }
    try w.writeByte('}');
}

fn writeOutputTolerance(w: *std.Io.Writer, opt_tol: ?kc.OutputTolerance) !void {
    const tol = opt_tol orelse {
        try w.writeAll("null");
        return;
    };
    try w.writeAll("{\"default\":");
    try writeTolerance(w, tol.default);
    try w.writeAll(",\"on_split_k\":");
    if (tol.on_split_k) |sk| {
        try writeTolerance(w, sk);
    } else {
        try w.writeAll("null");
    }
    try w.print(",\"require_finite\":{}}}", .{tol.require_finite});
}

/// Writes the canonical `{"inputs":{...},"outputs":{...}}` JSON for one case.
/// Both `dump_json` and `gpu_runner` hash this exact byte representation to derive
/// `ref_cache_key`, ensuring zero drift between reference generation and standalone runs.
pub fn writeCanonicalInputsOutputs(
    comptime Op: type,
    comptime op_name: []const u8,
    case: kc.KernelCase(Op.Params),
    w: *std.Io.Writer,
) !void {
    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";

    try w.writeAll("{\"inputs\":{");
    var first_in = true;
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        switch (k) {
            .mut_tensor, .opt_mut_tensor => {},
            .tensor => {
                if (!first_in) try w.writeByte(',');
                first_in = false;
                try writeJsonString(w, fname);
                try w.writeByte(':');
                try writeTensorInput(w, op_name, case.id, fname, case.seed_epoch, @field(case.inputs, fname));
            },
            .opt_tensor => {
                if (!first_in) try w.writeByte(',');
                first_in = false;
                try writeJsonString(w, fname);
                try w.writeByte(':');
                if (@field(case.inputs, fname)) |ti| {
                    try writeTensorInput(w, op_name, case.id, fname, case.seed_epoch, ti);
                } else {
                    try w.writeAll("null");
                }
            },
            .int => {
                if (!first_in) try w.writeByte(',');
                first_in = false;
                try writeJsonString(w, fname);
                try w.print(":{d}", .{@field(case.inputs, fname)});
            },
            .int_enum => {
                if (!first_in) try w.writeByte(',');
                first_in = false;
                try writeJsonString(w, fname);
                try w.print(":{d}", .{@backingInt(@field(case.inputs, fname))});
            },
            .float => {
                if (!first_in) try w.writeByte(',');
                first_in = false;
                try writeJsonString(w, fname);
                try w.writeByte(':');
                try writeJsonFloat(w, @field(case.inputs, fname));
            },
            .bool => {
                if (!first_in) try w.writeByte(',');
                first_in = false;
                try writeJsonString(w, fname);
                try w.print(":{}", .{@field(case.inputs, fname)});
            },
        }
    }

    try w.writeAll("},\"outputs\":{");
    var first_out = true;
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        if (k == .mut_tensor or k == .opt_mut_tensor) {
            if (!first_out) try w.writeByte(',');
            first_out = false;
            try writeJsonString(w, fname);
            try w.writeByte(':');
            try writeCallerOutputSpec(w, @field(case.outputs, fname));
        }
    }
    try w.writeAll("}}");
}

/// Computes the deterministic 64-character lowercase hex SHA-256 `ref_cache_key`
/// for a single case directly from `(op_name, case.id, canonical_inputs_outputs_json, "v1")`.
pub fn computeCaseRefCacheKey(
    comptime Op: type,
    comptime op_name: []const u8,
    case: kc.KernelCase(Op.Params),
    gpa: std.mem.Allocator,
) ![64]u8 {
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try writeCanonicalInputsOutputs(Op, op_name, case, &aw.writer);
    return hash_keys.refCacheKey(op_name, case.id, aw.written(), ref_cache_version_tag);
}

pub fn callerOutputFromSpec(spec: kc.CallerOutputSpec) tl.HostLayoutEvaluator.CallerOutput {
    var co: tl.HostLayoutEvaluator.CallerOutput = .{
        .presence = spec.presence,
        .element_type = spec.element_type,
        .last_extent = spec.last_extent,
        .device = .{ .device_type = if (spec.is_cpu) tl.kDLCPU else tl.kDLCUDA, .device_id = 0 },
    };
    if (spec.axes) |axes| {
        co.ndim = @intCast(axes.len);
        for (axes, 0..) |ax, i| co.shape[i] = ax.extent;
        if (co.last_extent == null and axes.len > 0) {
            co.last_extent = axes[axes.len - 1].extent;
        }
    }
    return co;
}

fn descriptor(input: kc.TensorInput) tl.HostLayoutEvaluator.TensorDescriptor {
    var dims: [tl.max_ndim]u64 = undefined;
    for (input.axes, 0..) |a, i| dims[i] = a.extent;
    return .init(dims[0..input.axes.len], input.element_type);
}

pub fn caseLayoutArgs(comptime Op: type, case: kc.KernelCase(Op.Params)) tl.OutputLayoutArgs(tl.HostLayoutEvaluator, Op.Params) {
    var args: tl.OutputLayoutArgs(tl.HostLayoutEvaluator, Op.Params) = undefined;
    const info = @typeInfo(Op.Params).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        @field(args, name) = switch (comptime tl.ParamKind.fromZigType(T)) {
            .tensor => descriptor(@field(case.inputs, name)),
            .opt_tensor => if (@field(case.inputs, name)) |input| descriptor(input) else null,
            .mut_tensor, .opt_mut_tensor => callerOutputFromSpec(@field(case.outputs, name)),
            .int => @intCast(@field(case.inputs, name)),
            else => @field(case.inputs, name),
        };
    }
    return args;
}

pub fn resolveCaseLayouts(comptime Op: type, case: kc.KernelCase(Op.Params)) !tl.OutputLayouts(tl.HostLayoutEvaluator, Op.Params) {
    return host.bind.resolveHostOutputLayouts(Op, .synthetic(case.min_sm_arch, 128), caseLayoutArgs(Op, case));
}

pub fn isReferenceOutput(name: []const u8, buffer: tl.HostLayoutEvaluator.OutputBuffer) bool {
    return buffer.role == .output and !std.mem.endsWith(u8, name, "_scratch");
}

fn writeSchema(comptime Op: type, case: kc.KernelCase(Op.Params), w: *std.Io.Writer) !void {
    const outputs = try resolveCaseLayouts(Op, case);
    const info = @typeInfo(Op.Params).@"struct";
    try w.writeAll(",\"schema\":{");
    var first = true;
    inline for (info.field_names, info.field_types) |name, T| {
        const k = comptime tl.ParamKind.fromZigType(T);
        if (k == .mut_tensor or k == .opt_mut_tensor) {
            const ob: ?tl.HostLayoutEvaluator.OutputBuffer = @field(outputs, name);
            if (ob) |b| {
                if (isReferenceOutput(name, b)) {
                    if (!first) try w.writeByte(',');
                    first = false;
                    try writeJsonString(w, name);
                    try w.writeAll(":{\"shape\":");
                    try std.json.Stringify.value(b.dims(), .{}, w);
                    try w.writeAll(",\"element_type\":");
                    try writeJsonString(w, b.element_type.jsonName());
                    try w.writeByte('}');
                }
            }
        }
    }
    try w.writeByte('}');
}

fn writeOpJson(
    comptime op_idx: usize,
    comptime entry: host.Entry,
    gpa: std.mem.Allocator,
    w: *std.Io.Writer,
) !void {
    const Op = entry.Op;
    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";
    const fam = comptime cases.familyForOp(entry.name);
    const op_cases = cases.casesForOp(entry.name);

    try w.writeAll("{\"op\":");
    try writeJsonString(w, entry.name);
    try w.print(",\"op_index\":{d},\"family\":", .{op_idx});
    try writeJsonString(w, fam);
    try w.writeAll(",\"cases\":[");

    for (op_cases, 0..) |case, ci| {
        if (ci > 0) try w.writeByte(',');
        var canon: std.Io.Writer.Allocating = .init(gpa);
        defer canon.deinit();
        try writeCanonicalInputsOutputs(Op, entry.name, case, &canon.writer);
        const ref_key = hash_keys.refCacheKey(entry.name, case.id, canon.written(), ref_cache_version_tag);

        try w.writeAll("{\"id\":");
        try writeJsonString(w, case.id);
        try w.writeAll(",\"ref_cache_key\":");
        try writeJsonString(w, &ref_key);
        try w.writeAll(",\"dynamic_group\":");
        if (case.dynamic_group) |dg| {
            try writeJsonString(w, dg);
        } else {
            try w.writeAll("null");
        }
        try w.print(",\"benchmark\":{},\"min_sm_arch\":{d},\"max_sm_arch\":{d},\"seed_epoch\":{d},", .{
            case.benchmark,
            case.min_sm_arch,
            case.max_sm_arch,
            case.seed_epoch,
        });

        // Embed the exact canonical `"inputs":{...},"outputs":{...}` fields (strip outer `{` and `}`).
        const canon_bytes = canon.written();
        try w.writeAll(canon_bytes[1 .. canon_bytes.len - 1]);

        try writeSchema(Op, case, w);
        try w.writeAll(",\"tolerances\":{");
        var first_tol = true;
        inline for (s_info.field_names, s_info.field_types) |fname, ft| {
            const k = comptime tl.ParamKind.fromZigType(ft);
            if (k == .mut_tensor or k == .opt_mut_tensor) {
                if (!first_tol) try w.writeByte(',');
                first_tol = false;
                try writeJsonString(w, fname);
                try w.writeByte(':');
                try writeOutputTolerance(w, @field(case.tolerances, fname));
            }
        }
        try w.writeAll("}}");
    }

    try w.writeAll("]}");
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

pub fn main(init: std.process.Init) !void {
    @setEvalBranchQuota(100_000);
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(arena);

    var op_name: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var dump_all = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--all")) {
            dump_all = true;
        } else if (parseOptValue(args, &i, "--op")) |v| {
            op_name = v;
        } else if (parseOptValue(args, &i, "--out")) |v| {
            out_path = v;
        } else if (parseOptValue(args, &i, "--ref-src")) |_| {
            // Accepted for build-graph compatibility; ref_cache_key intentionally depends
            // solely on (op_name, case_id, canonical_inputs_outputs_json, "v1").
        } else {
            return error.InvalidArguments;
        }
    }

    const out = out_path orelse return error.MissingOutPath;
    if (!dump_all and op_name == null) return error.MissingOpName;

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    if (dump_all) {
        try aw.writer.writeAll("{\"ops\":[");
        inline for (host.all_ops, 0..) |entry, op_idx| {
            if (op_idx > 0) try aw.writer.writeByte(',');
            try writeOpJson(op_idx, entry, gpa, &aw.writer);
        }
        try aw.writer.writeAll("]}\n");
    } else {
        const target = op_name.?;
        var matched = false;
        inline for (host.all_ops, 0..) |entry, op_idx| {
            if (std.mem.eql(u8, entry.name, target)) {
                try writeOpJson(op_idx, entry, gpa, &aw.writer);
                try aw.writer.writeByte('\n');
                matched = true;
            }
        }
        if (!matched) return error.UnknownOp;
    }

    if (std.fs.path.dirname(out)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(init.io, parent);
    }
    try std.Io.Dir.cwd().writeFile(init.io, .{
        .sub_path = out,
        .data = aw.written(),
    });
}
