//! Build-time Python output-allocator codegen (`emit_python_allocators`).
//!
//! Instantiates `Op.outputLayouts(&emitter, args)` with `PythonLayoutEmitter`
//! across every op in `host.ops_table.all_ops` and lowers each op's declarative
//! `layout_branches` into clean, straight-line, CSE'd Python functions
//! `allocate_<op_name>_outputs(...)`.
//!
//! `PythonLayoutEmitter` lives ONLY in this build-time generator executable and
//! is NEVER linked into `libzigfa.so`.

const std = @import("std");
const host = @import("host");
const tl = host.tensor_layout;
const ops_table = host.ops_table;

// ============================================================================
// CSE recorder & scope-local Common Subexpression Elimination
// ============================================================================

const CseRecorder = struct {
    alloc: std.mem.Allocator,
    candidates: std.ArrayList([]const u8) = .empty,

    fn record(self: *CseRecorder, expr: []const u8) void {
        if (expr.len < 6) return;
        for (self.candidates.items) |existing| {
            if (std.mem.eql(u8, existing, expr)) return;
        }
        self.candidates.append(self.alloc, expr) catch @panic("CseRecorder OOM");
    }
};

const TempAssign = struct {
    name: []const u8,
    expr: []const u8,
};

const CseResult = struct {
    temps: []const TempAssign,
    exprs: []const []const u8,
};

fn isIdentChar(c: u8) bool {
    return (c >= 'a' and c <= 'z') or
        (c >= 'A' and c <= 'Z') or
        (c >= '0' and c <= '9') or
        c == '_';
}

fn isBoundaryBefore(haystack: []const u8, pos: usize) bool {
    if (pos == 0) return true;
    const prev = haystack[pos - 1];
    return !isIdentChar(prev) and prev != '.';
}

fn isBoundaryAfter(haystack: []const u8, end: usize) bool {
    if (end >= haystack.len) return true;
    const next = haystack[end];
    return !isIdentChar(next) and next != '(';
}

fn countSafeOccurrences(haystack: []const u8, needle: []const u8) usize {
    if (needle.len == 0 or needle.len > haystack.len) return 0;
    var count: usize = 0;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) {
        if (std.mem.startsWith(u8, haystack[i..], needle) and
            isBoundaryBefore(haystack, i) and
            isBoundaryAfter(haystack, i + needle.len))
        {
            count += 1;
            i += needle.len;
        } else {
            i += 1;
        }
    }
    return count;
}

fn replaceSafeOccurrences(
    alloc: std.mem.Allocator,
    haystack: []const u8,
    needle: []const u8,
    replacement: []const u8,
) []const u8 {
    if (needle.len == 0 or needle.len > haystack.len) return haystack;
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    var changed = false;
    while (i < haystack.len) {
        if (i + needle.len <= haystack.len and
            std.mem.startsWith(u8, haystack[i..], needle) and
            isBoundaryBefore(haystack, i) and
            isBoundaryAfter(haystack, i + needle.len))
        {
            out.appendSlice(alloc, replacement) catch @panic("OOM");
            i += needle.len;
            changed = true;
        } else {
            out.append(alloc, haystack[i]) catch @panic("OOM");
            i += 1;
        }
    }
    return if (changed) out.items else haystack;
}

fn candidateLongerFirst(_: void, a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return a.len > b.len;
    return std.mem.lessThan(u8, a, b);
}

fn runCse(
    alloc: std.mem.Allocator,
    raw_candidates: []const []const u8,
    exprs_in: []const []const u8,
    prefix: []const u8,
) CseResult {
    if (raw_candidates.len == 0 or exprs_in.len == 0) {
        return .{ .temps = &.{}, .exprs = exprs_in };
    }

    const sorted = alloc.dupe([]const u8, raw_candidates) catch @panic("OOM");
    std.mem.sort([]const u8, sorted, {}, candidateLongerFirst);

    const work = alloc.dupe([]const u8, exprs_in) catch @panic("OOM");
    var hoisted_defs: std.ArrayList([]const u8) = .empty;
    var hoisted_toks: std.ArrayList([]const u8) = .empty;

    for (sorted) |cand| {
        if (cand.len < 6) continue;
        var total: usize = 0;
        for (work) |w| total += countSafeOccurrences(w, cand);
        for (hoisted_defs.items) |d| total += countSafeOccurrences(d, cand);
        if (total < 2) continue;

        const tok = std.fmt.allocPrint(alloc, "__CSE_{d}__", .{hoisted_defs.items.len}) catch @panic("OOM");
        for (work) |*w| w.* = replaceSafeOccurrences(alloc, w.*, cand, tok);
        for (hoisted_defs.items) |*d| d.* = replaceSafeOccurrences(alloc, d.*, cand, tok);
        hoisted_defs.append(alloc, cand) catch @panic("OOM");
        hoisted_toks.append(alloc, tok) catch @panic("OOM");
    }

    const n_hoisted = hoisted_defs.items.len;
    if (n_hoisted == 0) {
        return .{ .temps = &.{}, .exprs = work };
    }

    // Emit in reverse hoisting order (shortest / deepest dependencies first) so
    // every definition only references already-defined temporaries.
    const temps = alloc.alloc(TempAssign, n_hoisted) catch @panic("OOM");
    for (0..n_hoisted) |k| {
        const src_idx = n_hoisted - 1 - k;
        const final_name = std.fmt.allocPrint(alloc, "{s}{d}", .{ prefix, k }) catch @panic("OOM");
        const tok = hoisted_toks.items[src_idx];

        for (work) |*w| w.* = replaceSafeOccurrences(alloc, w.*, tok, final_name);
        for (0..src_idx) |j| {
            hoisted_defs.items[j] = replaceSafeOccurrences(alloc, hoisted_defs.items[j], tok, final_name);
        }
        temps[k] = .{
            .name = final_name,
            .expr = hoisted_defs.items[src_idx],
        };
    }

    return .{ .temps = temps, .exprs = work };
}

// ============================================================================
// PythonLayoutEmitter: symbolic evaluator for build-time Python codegen ONLY.
// ============================================================================

pub const PythonLayoutEmitter = struct {
    pub const is_symbolic = true;
    pub const Extent = []const u8;
    pub const ElementVal = []const u8;
    pub const Device = []const u8;

    alloc: std.mem.Allocator,
    cse: *CseRecorder,
    last_extent_fallback: *?[]const u8,

    pub const TensorDescriptor = struct {
        name: []const u8,
        element_type: tl.ElementType = .bf16,
        element_expr: []const u8,
        device: []const u8,
        /// `0` denotes arbitrary/unknown rank; `> 0` denotes a known rank from `.ranks`.
        ndim: u8 = 0,

        pub fn init(alloc: std.mem.Allocator, name: []const u8, ndim: u8) TensorDescriptor {
            return .{
                .name = name,
                .element_expr = std.fmt.allocPrint(alloc, "{s}.dtype", .{name}) catch @panic("OOM"),
                .device = std.fmt.allocPrint(alloc, "{s}.device", .{name}) catch @panic("OOM"),
                .ndim = ndim,
            };
        }

        pub fn is4DScaleAtom(self: TensorDescriptor) bool {
            return self.ndim == 4;
        }
    };

    pub const CallerOutput = struct {
        presence: tl.OutputPresence = .default,
        element_type: ?[]const u8 = null,
        shape_expr: ?[]const u8 = null,
        last_extent: ?[]const u8 = null,
        device: ?[]const u8 = null,

        pub const default: CallerOutput = .{};
        pub const omitted: CallerOutput = .{ .presence = .omitted };
        pub const requested: CallerOutput = .{ .presence = .requested };

        pub fn effectiveLastExtent(self: CallerOutput) ?[]const u8 {
            return self.last_extent;
        }
    };

    pub const OutputBuffer = struct {
        role: tl.BufferRole = .output,
        stride_rule: tl.StrideRule = .contiguous,
        shape_expr: []const u8,
        strides_expr: ?[]const u8 = null,
        dtype_expr: []const u8,
        device_expr: []const u8,
        workspace_bytes_expr: ?[]const u8 = null,

        pub fn allocExpr(self: OutputBuffer, alloc: std.mem.Allocator) []const u8 {
            if (self.strides_expr) |st| {
                return std.fmt.allocPrint(
                    alloc,
                    "torch.empty_strided({s}, {s}, dtype={s}, device={s})",
                    .{ self.shape_expr, st, self.dtype_expr, self.device_expr },
                ) catch @panic("OOM");
            }
            return std.fmt.allocPrint(
                alloc,
                "torch.empty({s}, dtype={s}, device={s})",
                .{ self.shape_expr, self.dtype_expr, self.device_expr },
            ) catch @panic("OOM");
        }
    };

    fn fmt(self: *const PythonLayoutEmitter, comptime pattern: []const u8, args: anytype) []const u8 {
        return std.fmt.allocPrint(self.alloc, pattern, args) catch @panic("OOM");
    }

    fn record(self: *const PythonLayoutEmitter, expr: []const u8) []const u8 {
        self.cse.record(expr);
        return expr;
    }

    fn parseConst(s: []const u8) ?u64 {
        return std.fmt.parseInt(u64, s, 10) catch null;
    }

    fn resolveElement(et: anytype) []const u8 {
        const T = @TypeOf(et);
        if (T == tl.ElementType) return et.pythonDtypeExpr();
        if (T == @TypeOf(.enum_literal)) return (@as(tl.ElementType, et)).pythonDtypeExpr();
        return et;
    }

    /// If `expr` has the exact parenthesized form `(<inner> * <factor>)` with balanced
    /// outer parens, returns `<inner>` so `ceilDiv(alignUp(x, C), C)` simplifies cleanly.
    fn stripRightMulFactor(self: *const PythonLayoutEmitter, expr: []const u8, factor: u64) ?[]const u8 {
        if (expr.len < 6 or expr[0] != '(' or expr[expr.len - 1] != ')') return null;
        var depth: usize = 0;
        for (expr, 0..) |c, idx| {
            if (c == '(') {
                depth += 1;
            } else if (c == ')') {
                if (depth == 0) return null;
                depth -= 1;
                if (depth == 0 and idx != expr.len - 1) return null;
            }
        }
        if (depth != 0) return null;
        const suffix = self.fmt(" * {d})", .{factor});
        if (!std.mem.endsWith(u8, expr, suffix)) return null;
        const inner = expr[1 .. expr.len - suffix.len];
        if (inner.len == 0) return null;
        // Verify inner itself has balanced parens.
        var inner_depth: i32 = 0;
        for (inner) |c| {
            if (c == '(') inner_depth += 1 else if (c == ')') inner_depth -= 1;
            if (inner_depth < 0) return null;
        }
        if (inner_depth != 0) return null;
        return inner;
    }

    // --- Symbolic arithmetic with constant folding & PyTorch 2.16 SymInt ops ---

    pub fn constant(_: *const PythonLayoutEmitter, comptime v: u64) Extent {
        return std.fmt.comptimePrint("{d}", .{v});
    }

    pub fn add(self: *const PythonLayoutEmitter, a: Extent, b: Extent) Extent {
        if (parseConst(a)) |av| {
            if (av == 0) return b;
            if (parseConst(b)) |bv| return self.fmt("{d}", .{av + bv});
        }
        if (parseConst(b)) |bv| {
            if (bv == 0) return a;
        }
        return self.record(self.fmt("({s} + {s})", .{ a, b }));
    }

    pub fn sub(self: *const PythonLayoutEmitter, a: Extent, b: Extent) Extent {
        if (std.mem.eql(u8, a, b)) return "0";
        if (parseConst(b)) |bv| {
            if (bv == 0) return a;
            if (parseConst(a)) |av| {
                if (av >= bv) return self.fmt("{d}", .{av - bv});
            }
        }
        return self.record(self.fmt("({s} - {s})", .{ a, b }));
    }

    pub fn mul(self: *const PythonLayoutEmitter, a: Extent, b: Extent) Extent {
        if (parseConst(a)) |av| {
            if (av == 0) return "0";
            if (av == 1) return b;
            if (parseConst(b)) |bv| return self.fmt("{d}", .{av * bv});
        }
        if (parseConst(b)) |bv| {
            if (bv == 0) return "0";
            if (bv == 1) return a;
        }
        return self.record(self.fmt("({s} * {s})", .{ a, b }));
    }

    pub fn divExact(self: *const PythonLayoutEmitter, a: Extent, b: Extent) Extent {
        if (parseConst(a)) |av| {
            if (av == 0) return "0";
            if (parseConst(b)) |bv| {
                if (bv > 0) return self.fmt("{d}", .{av / bv});
            }
        }
        if (parseConst(b)) |bv| {
            if (bv == 1) return a;
            if (bv > 1) {
                if (self.stripRightMulFactor(a, bv)) |inner| return inner;
            }
        }
        return self.record(self.fmt("({s} // {s})", .{ a, b }));
    }

    pub fn divFloor(self: *const PythonLayoutEmitter, a: Extent, b: Extent) Extent {
        return self.divExact(a, b);
    }

    pub fn ceilDiv(self: *const PythonLayoutEmitter, a: Extent, b: Extent) Extent {
        if (parseConst(a)) |av| {
            if (av == 0) return "0";
            if (parseConst(b)) |bv| {
                if (bv > 0) return self.fmt("{d}", .{(av + bv - 1) / bv});
            }
        }
        if (parseConst(b)) |bv| {
            if (bv == 1) return a;
            if (bv > 1) {
                if (self.stripRightMulFactor(a, bv)) |inner| return inner;
                return self.record(self.fmt("(({s} + {d}) // {d})", .{ a, bv - 1, bv }));
            }
        }
        return self.record(self.fmt("((({s} + {s}) - 1) // {s})", .{ a, b, b }));
    }

    pub fn alignUp(self: *const PythonLayoutEmitter, a: Extent, comptime alignment: u64) Extent {
        if (alignment <= 1) return a;
        return self.mul(self.ceilDiv(a, self.constant(alignment)), self.constant(alignment));
    }

    pub fn max(self: *const PythonLayoutEmitter, a: Extent, b: Extent) Extent {
        if (std.mem.eql(u8, a, b)) return a;
        if (parseConst(a)) |av| {
            if (parseConst(b)) |bv| return self.fmt("{d}", .{@max(av, bv)});
        }
        return self.record(self.fmt("torch.sym_max({s}, {s})", .{ a, b }));
    }

    pub fn min(self: *const PythonLayoutEmitter, a: Extent, b: Extent) Extent {
        if (std.mem.eql(u8, a, b)) return a;
        if (parseConst(a)) |av| {
            if (parseConst(b)) |bv| return self.fmt("{d}", .{@min(av, bv)});
        }
        return self.record(self.fmt("torch.sym_min({s}, {s})", .{ a, b }));
    }

    pub fn selectEq(
        self: *const PythonLayoutEmitter,
        lhs: Extent,
        rhs: Extent,
        when_eq: Extent,
        when_ne: Extent,
    ) Extent {
        if (std.mem.eql(u8, when_eq, when_ne)) return when_eq;
        if (std.mem.eql(u8, lhs, rhs)) return when_eq;
        if (parseConst(lhs)) |lv| {
            if (parseConst(rhs)) |rv| return if (lv == rv) when_eq else when_ne;
        }
        return self.record(self.fmt("({s} if {s} == {s} else {s})", .{ when_eq, lhs, rhs, when_ne }));
    }

    pub fn axis(self: *const PythonLayoutEmitter, desc: TensorDescriptor, idx: usize) Extent {
        return self.fmt("{s}.shape[{d}]", .{ desc.name, idx });
    }

    pub fn lastAxis(self: *const PythonLayoutEmitter, desc: TensorDescriptor) Extent {
        return self.fmt("{s}.shape[-1]", .{desc.name});
    }

    pub fn leadingAxisProduct(self: *const PythonLayoutEmitter, desc: TensorDescriptor) Extent {
        if (desc.ndim == 2) return self.fmt("{s}.shape[0]", .{desc.name});
        if (desc.ndim == 1) return "1";
        return self.record(self.fmt("math.prod({s}.shape[:-1])", .{desc.name}));
    }

    pub fn rankEquals(_: *const PythonLayoutEmitter, desc: TensorDescriptor, comptime rank: u8) bool {
        return desc.ndim == rank;
    }

    pub fn deviceSmCount(_: *const PythonLayoutEmitter) Extent {
        return "_DEV_SM_COUNT";
    }

    pub fn deviceCcMajor(_: *const PythonLayoutEmitter) Extent {
        return "_DEV_CC_MAJOR";
    }

    // --- Element type, device & validation helpers ---

    pub fn elementOf(_: *const PythonLayoutEmitter, desc: TensorDescriptor) ElementVal {
        return desc.element_expr;
    }

    pub fn elementLit(_: *const PythonLayoutEmitter, comptime et: tl.ElementType) ElementVal {
        return et.pythonDtypeExpr();
    }

    pub fn deviceOf(_: *const PythonLayoutEmitter, desc: TensorDescriptor) Device {
        return desc.device;
    }

    pub fn requireRank(_: *const PythonLayoutEmitter, desc: TensorDescriptor, comptime expected: u8) !void {
        if (desc.ndim != 0 and desc.ndim != expected) return error.InvalidRank;
    }

    pub fn requireMinRank(_: *const PythonLayoutEmitter, desc: TensorDescriptor, comptime min_r: u8) !void {
        if (desc.ndim != 0 and desc.ndim < min_r) return error.InvalidRank;
    }

    pub fn requireElement(_: *const PythonLayoutEmitter, _: TensorDescriptor, comptime _: tl.ElementType, comptime _: anyerror) !void {}
    pub fn requireElementIn(_: *const PythonLayoutEmitter, _: TensorDescriptor, comptime _: []const tl.ElementType) !void {}
    pub fn requireNotF32WithBf16Weight(_: *const PythonLayoutEmitter, _: TensorDescriptor, _: TensorDescriptor) !void {}
    pub fn requireCuda(_: *const PythonLayoutEmitter, _: TensorDescriptor) !void {}
    pub fn requireSameCudaDevice(_: *const PythonLayoutEmitter, _: TensorDescriptor, _: TensorDescriptor) !void {}
    pub fn requireCpuOrCuda(_: *const PythonLayoutEmitter, _: Device) !void {}
    pub fn requireExtentEq(_: *const PythonLayoutEmitter, _: Extent, _: Extent) !void {}
    pub fn requireExtentEqIfPos(_: *const PythonLayoutEmitter, _: Extent, _: Extent) !void {}
    pub fn requireExtentLe(_: *const PythonLayoutEmitter, _: Extent, _: Extent, comptime _: anyerror) !void {}
    pub fn requirePositive(_: *const PythonLayoutEmitter, _: Extent, comptime _: anyerror) !void {}
    pub fn requireDivisible(_: *const PythonLayoutEmitter, _: Extent, comptime _: u64, comptime _: anyerror) !void {}

    pub fn requireU32(_: *const PythonLayoutEmitter, _: Extent) !u32 {
        return 0;
    }

    pub fn requireCallerElement(_: *const PythonLayoutEmitter, caller_out: CallerOutput) !ElementVal {
        return caller_out.element_type orelse error.OutputDtypeRequired;
    }

    pub fn validateRandnElement(_: *const PythonLayoutEmitter, _: ElementVal) !void {}

    pub fn requireCallerElementOpt(
        _: *const PythonLayoutEmitter,
        caller_out: CallerOutput,
        comptime allowed: []const tl.ElementType,
    ) !void {
        const actual = caller_out.element_type orelse return;
        if (!std.mem.startsWith(u8, actual, "torch.")) return;
        inline for (allowed) |a| {
            if (std.mem.eql(u8, actual, a.pythonDtypeExpr())) return;
        }
        return error.InvalidDtype;
    }

    pub fn callerElementOr(_: *const PythonLayoutEmitter, caller_out: CallerOutput, default_et: anytype) ElementVal {
        return caller_out.element_type orelse resolveElement(default_et);
    }

    pub fn callerDeviceOrDefault(_: *const PythonLayoutEmitter, caller_out: CallerOutput) Device {
        return caller_out.device orelse "torch.device('cuda')";
    }

    pub fn callerLastExtentOr(self: *const PythonLayoutEmitter, caller_out: CallerOutput, fallback: Extent) Extent {
        if (caller_out.effectiveLastExtent()) |le| {
            self.last_extent_fallback.* = fallback;
            return le;
        }
        return fallback;
    }

    // --- OutputBuffer constructors ---

    fn formatTuple(self: *const PythonLayoutEmitter, dims: []const Extent) []const u8 {
        if (dims.len == 0) return "()";
        if (dims.len == 1) return self.fmt("({s},)", .{dims[0]});
        var out: std.ArrayList(u8) = .empty;
        out.append(self.alloc, '(') catch @panic("OOM");
        for (dims, 0..) |d, i| {
            if (i > 0) out.appendSlice(self.alloc, ", ") catch @panic("OOM");
            out.appendSlice(self.alloc, d) catch @panic("OOM");
        }
        out.append(self.alloc, ')') catch @panic("OOM");
        return out.items;
    }

    pub fn buffer(
        self: *const PythonLayoutEmitter,
        dims: []const Extent,
        element_type: anytype,
        dev: Device,
        stride_rule: tl.StrideRule,
    ) OutputBuffer {
        return .{
            .role = .output,
            .stride_rule = stride_rule,
            .shape_expr = self.formatTuple(dims),
            .dtype_expr = resolveElement(element_type),
            .device_expr = dev,
        };
    }

    pub fn bufferFromCaller(
        _: *const PythonLayoutEmitter,
        caller_out: CallerOutput,
        element_type: anytype,
        dev: Device,
        stride_rule: tl.StrideRule,
    ) !OutputBuffer {
        const sh = caller_out.shape_expr orelse return error.OutputShapeRequired;
        return .{
            .role = .output,
            .stride_rule = stride_rule,
            .shape_expr = sh,
            .dtype_expr = resolveElement(element_type),
            .device_expr = dev,
        };
    }

    pub fn matchingShape(
        self: *const PythonLayoutEmitter,
        desc: TensorDescriptor,
        element_type: anytype,
        stride_rule: tl.StrideRule,
    ) OutputBuffer {
        return .{
            .role = .output,
            .stride_rule = stride_rule,
            .shape_expr = self.fmt("{s}.shape", .{desc.name}),
            .dtype_expr = resolveElement(element_type),
            .device_expr = desc.device,
        };
    }

    pub fn leadingAxesWithLast(
        self: *const PythonLayoutEmitter,
        desc: TensorDescriptor,
        last_extent: Extent,
        element_type: anytype,
        stride_rule: tl.StrideRule,
    ) !OutputBuffer {
        const sh = if (desc.ndim == 2)
            self.fmt("({s}.shape[0], {s})", .{ desc.name, last_extent })
        else if (desc.ndim == 1)
            self.fmt("({s},)", .{last_extent})
        else
            self.fmt("(*{s}.shape[:-1], {s})", .{ desc.name, last_extent });
        return .{
            .role = .output,
            .stride_rule = stride_rule,
            .shape_expr = sh,
            .dtype_expr = resolveElement(element_type),
            .device_expr = desc.device,
        };
    }

    pub fn columnMajor2D(
        self: *const PythonLayoutEmitter,
        rows: Extent,
        cols: Extent,
        element_type: anytype,
        dev: Device,
    ) OutputBuffer {
        return .{
            .role = .output,
            .stride_rule = .col_major_2d,
            .shape_expr = self.fmt("({s}, {s})", .{ rows, cols }),
            .strides_expr = self.fmt("(1, {s})", .{rows}),
            .dtype_expr = resolveElement(element_type),
            .device_expr = dev,
        };
    }

    pub fn mxfp8Scales2D(
        self: *const PythonLayoutEmitter,
        rows: Extent,
        cols: Extent,
        dev: Device,
    ) OutputBuffer {
        return self.buffer(
            &.{ self.ceilDiv(rows, "128"), self.ceilDiv(cols, "128"), "32", "16" },
            self.elementLit(.e8m0),
            dev,
            .contiguous,
        );
    }

    pub fn mxfp8Scales3D(
        self: *const PythonLayoutEmitter,
        batch: Extent,
        rows: Extent,
        cols: Extent,
        dev: Device,
    ) OutputBuffer {
        return self.buffer(
            &.{ batch, self.ceilDiv(rows, "128"), self.ceilDiv(cols, "128"), "32", "16" },
            self.elementLit(.e8m0),
            dev,
            .contiguous,
        );
    }

    pub fn fp8SwizzledScales2D(
        self: *const PythonLayoutEmitter,
        rows: Extent,
        cols: Extent,
        element_type: anytype,
        dev: Device,
    ) OutputBuffer {
        return self.buffer(
            &.{ self.ceilDiv(rows, "128"), self.ceilDiv(cols, "512"), "32", "16" },
            element_type,
            dev,
            .contiguous,
        );
    }

    pub fn exactWorkspace(self: *const PythonLayoutEmitter, bytes: Extent, dev: Device) OutputBuffer {
        return .{
            .role = .workspace,
            .stride_rule = .byte_capacity_at_least,
            .shape_expr = self.fmt("({s},)", .{bytes}),
            .dtype_expr = self.elementLit(.u8),
            .device_expr = dev,
            .workspace_bytes_expr = bytes,
        };
    }

    pub fn symbolicWorkspace(self: *const PythonLayoutEmitter, bytes: Extent, dev: Device) OutputBuffer {
        return self.exactWorkspace(bytes, dev);
    }

    pub fn deviceWorkspace(
        self: *const PythonLayoutEmitter,
        comptime Policy: type,
        policy_args: anytype,
        dev: Device,
    ) !OutputBuffer {
        return self.symbolicWorkspace(Policy.boundBytes(self, policy_args), dev);
    }
};

// ============================================================================
// Generic decision-tree lowering & Python emission across `ops_table.all_ops`
// ============================================================================

fn fieldBranch(comptime Op: type, comptime fname: []const u8) ?tl.LayoutBranch {
    if (!@hasDecl(Op, "layout_branches")) return null;
    const lb = Op.layout_branches;
    if (@hasField(@TypeOf(lb), fname)) {
        return @as(tl.LayoutBranch, @field(lb, fname));
    }
    return null;
}

fn isBranchAxis(comptime lb: tl.LayoutBranch) bool {
    return switch (lb) {
        .enum_values, .bool_values, .presence, .element_types, .ranks => true,
        .last_extent_override, .caller_shape_and_element => false,
    };
}

fn opBranchAxisIndices(comptime Op: type) []const usize {
    const s_info = @typeInfo(Op.Params).@"struct";
    comptime var indices: [s_info.field_names.len]usize = undefined;
    comptime var count: usize = 0;
    inline for (s_info.field_names, 0..) |fname, i| {
        if (comptime fieldBranch(Op, fname)) |lb| {
            if (comptime isBranchAxis(lb)) {
                indices[count] = i;
                count += 1;
            }
        }
    }
    const final = indices[0..count].*;
    return &final;
}

const LeafData = struct {
    /// Non-workspace outputs indexed 0..M-1 (workspace slot is null here).
    outputs: []const ?PythonLayoutEmitter.OutputBuffer,
    ws_out_idx: ?usize,
    ws_buf: ?PythonLayoutEmitter.OutputBuffer,
    last_extent_out_name: ?[]const u8 = null,
    last_extent_fallback: ?[]const u8 = null,
    cse_candidates: []const []const u8,
};

const BranchCase = struct {
    cond: []const u8,
    child: *const Node,
};

const BranchNode = struct {
    prelude: ?[]const u8 = null,
    cases: []const BranchCase,
    else_raise: ?[]const u8 = null,
};

const Node = union(enum) {
    leaf: LeafData,
    err: []const u8,
    branch: BranchNode,
};

fn optStrEql(a: ?[]const u8, b: ?[]const u8) bool {
    if (a == null and b == null) return true;
    if (a == null or b == null) return false;
    return std.mem.eql(u8, a.?, b.?);
}

fn bufEql(a: ?PythonLayoutEmitter.OutputBuffer, b: ?PythonLayoutEmitter.OutputBuffer) bool {
    if (a == null and b == null) return true;
    if (a == null or b == null) return false;
    const x = a.?;
    const y = b.?;
    return x.role == y.role and
        x.stride_rule == y.stride_rule and
        std.mem.eql(u8, x.shape_expr, y.shape_expr) and
        optStrEql(x.strides_expr, y.strides_expr) and
        std.mem.eql(u8, x.dtype_expr, y.dtype_expr) and
        std.mem.eql(u8, x.device_expr, y.device_expr) and
        optStrEql(x.workspace_bytes_expr, y.workspace_bytes_expr);
}

fn nodeEql(a: *const Node, b: *const Node) bool {
    switch (a.*) {
        .err => |ae| switch (b.*) {
            .err => |be| return std.mem.eql(u8, ae, be),
            else => return false,
        },
        .leaf => |al| switch (b.*) {
            .leaf => |bl| {
                if (al.outputs.len != bl.outputs.len) return false;
                if (al.ws_out_idx != bl.ws_out_idx) return false;
                if (!bufEql(al.ws_buf, bl.ws_buf)) return false;
                if (!optStrEql(al.last_extent_out_name, bl.last_extent_out_name)) return false;
                if (!optStrEql(al.last_extent_fallback, bl.last_extent_fallback)) return false;
                for (al.outputs, bl.outputs) |ao, bo| {
                    if (!bufEql(ao, bo)) return false;
                }
                return true;
            },
            else => return false,
        },
        .branch => |ab| switch (b.*) {
            .branch => |bb| {
                if (!optStrEql(ab.prelude, bb.prelude)) return false;
                if (!optStrEql(ab.else_raise, bb.else_raise)) return false;
                if (ab.cases.len != bb.cases.len) return false;
                for (ab.cases, bb.cases) |ac, bc| {
                    if (!std.mem.eql(u8, ac.cond, bc.cond)) return false;
                    if (!nodeEql(ac.child, bc.child)) return false;
                }
                return true;
            },
            else => return false,
        },
    }
}

fn allocNode(alloc: std.mem.Allocator, value: Node) *const Node {
    const p = alloc.create(Node) catch @panic("OOM");
    p.* = value;
    return p;
}

/// Extracts the last element of a Python tuple expression like `(*a.shape[:-1], b.shape[0])`
/// or `(b.shape[0],)` as a fallback when an op reads `args.out.last_extent` directly.
fn extractTrailingTupleElem(shape_expr: []const u8) ?[]const u8 {
    if (shape_expr.len < 2 or shape_expr[0] != '(' or shape_expr[shape_expr.len - 1] != ')') return null;
    const inner = std.mem.trim(u8, shape_expr[1 .. shape_expr.len - 1], " ");
    if (inner.len == 0) return null;
    if (inner[inner.len - 1] == ',') {
        return std.mem.trim(u8, inner[0 .. inner.len - 1], " ");
    }
    var depth: usize = 0;
    var last_comma: ?usize = null;
    for (inner, 0..) |c, idx| {
        if (c == '(' or c == '[' or c == '{') {
            depth += 1;
        } else if (c == ')' or c == ']' or c == '}') {
            if (depth > 0) depth -= 1;
        } else if (c == ',' and depth == 0) {
            last_comma = idx;
        }
    }
    if (last_comma) |pos| {
        return std.mem.trim(u8, inner[pos + 1 ..], " ");
    }
    return inner;
}

/// Checks whether output slot `out_idx` is ever non-null in any leaf of `node`.
fn outputEverPresent(node: *const Node, out_idx: usize) bool {
    switch (node.*) {
        .err => return false,
        .leaf => |l| return l.outputs[out_idx] != null,
        .branch => |b| {
            for (b.cases) |c| {
                if (outputEverPresent(c.child, out_idx)) return true;
            }
            return false;
        },
    }
}

fn initBaseArgs(
    comptime Op: type,
    alloc: std.mem.Allocator,
) tl.OpOutputLayoutArgs(PythonLayoutEmitter, Op) {
    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";
    const extent_fields = comptime tl.opExtentScalarFields(Op);
    const ArgsT = tl.OpOutputLayoutArgs(PythonLayoutEmitter, Op);

    var args: ArgsT = undefined;
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        switch (k) {
            .tensor => @field(args, fname) = PythonLayoutEmitter.TensorDescriptor.init(alloc, fname, 0),
            .opt_tensor => @field(args, fname) = null,
            .mut_tensor, .opt_mut_tensor => {
                if (comptime fieldBranch(Op, fname)) |lb| {
                    switch (lb) {
                        .caller_shape_and_element => {
                            @field(args, fname) = .{
                                .presence = .requested,
                                .element_type = "dtype",
                                .shape_expr = "shape",
                                .device = "device",
                            };
                        },
                        .last_extent_override => {
                            @field(args, fname) = .{
                                .presence = .requested,
                                .last_extent = "_n",
                            };
                        },
                        else => @field(args, fname) = .default,
                    }
                } else {
                    @field(args, fname) = .default;
                }
            },
            .int => {
                if (comptime tl.isExtentScalarField(extent_fields, fname)) {
                    @field(args, fname) = fname;
                } else {
                    @field(args, fname) = 0;
                }
            },
            .int_enum => @field(args, fname) = comptime std.enums.values(ft)[0],
            .float => @field(args, fname) = 0.0,
            .bool => @field(args, fname) = false,
        }
    }
    return args;
}

fn fillNonBranchedOptTensors(
    comptime Op: type,
    alloc: std.mem.Allocator,
    args: *tl.OpOutputLayoutArgs(PythonLayoutEmitter, Op),
) bool {
    const s_info = @typeInfo(Op.Params).@"struct";
    var filled_any = false;
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        if (k == .opt_tensor) {
            const is_branched = comptime blk: {
                if (fieldBranch(Op, fname)) |lb| {
                    break :blk lb == .presence;
                }
                break :blk false;
            };
            if (!is_branched and @field(args.*, fname) == null) {
                @field(args.*, fname) = PythonLayoutEmitter.TensorDescriptor.init(alloc, fname, 0);
                filled_any = true;
            }
        }
    }
    return filled_any;
}

fn evalLeaf(
    comptime Op: type,
    alloc: std.mem.Allocator,
    args_in: tl.OpOutputLayoutArgs(PythonLayoutEmitter, Op),
) *const Node {
    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";
    const M = comptime tl.countMutOutputs(Params);

    var cse: CseRecorder = .{ .alloc = alloc };
    var le_fallback: ?[]const u8 = null;
    const emitter: PythonLayoutEmitter = .{
        .alloc = alloc,
        .cse = &cse,
        .last_extent_fallback = &le_fallback,
    };

    var effective_args = args_in;
    const layouts = Op.outputLayouts(&emitter, effective_args) catch |err| blk: {
        // Retry with non-branched `?Tensor` fields present (e.g. `rms_norm.fp8_scale_in`
        // required in `.tensorwise`, or `gemm_fp8.up_scale` required when `b_up != null`).
        if (err != error.InvalidRank and err != error.InvalidDtype) {
            var retry_args = args_in;
            if (fillNonBranchedOptTensors(Op, alloc, &retry_args)) {
                cse.candidates.clearRetainingCapacity();
                le_fallback = null;
                effective_args = retry_args;
                break :blk Op.outputLayouts(&emitter, effective_args) catch |err2| {
                    return allocNode(alloc, .{ .err = @errorName(err2) });
                };
            }
        }
        return allocNode(alloc, .{ .err = @errorName(err) });
    };

    const outputs = alloc.alloc(?PythonLayoutEmitter.OutputBuffer, M) catch @panic("OOM");
    var ws_out_idx: ?usize = null;
    var ws_buf: ?PythonLayoutEmitter.OutputBuffer = null;
    var last_extent_out_name: ?[]const u8 = null;

    comptime var out_idx: usize = 0;
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        if (k == .mut_tensor or k == .opt_mut_tensor) {
            const opt_buf: ?PythonLayoutEmitter.OutputBuffer = if (k == .mut_tensor)
                @field(layouts, fname)
            else
                @field(layouts, fname);

            if (opt_buf) |buf| {
                if (buf.role == .workspace) {
                    outputs[out_idx] = null;
                    ws_out_idx = out_idx;
                    ws_buf = buf;
                } else {
                    outputs[out_idx] = buf;
                    if (comptime fieldBranch(Op, fname)) |lb| {
                        if (lb == .last_extent_override) {
                            if (le_fallback != null) {
                                last_extent_out_name = fname;
                            } else if (std.mem.indexOf(u8, buf.shape_expr, "_n") != null) {
                                // Op accessed `args.<fname>.last_extent` directly without
                                // `eval.callerLastExtentOr`; probe with `last_extent = null`
                                // to recover the exact fallback trailing axis.
                                var probe_args = effective_args;
                                @field(probe_args, fname).last_extent = null;
                                var probe_cse: CseRecorder = .{ .alloc = alloc };
                                var probe_fb: ?[]const u8 = null;
                                const probe_emitter: PythonLayoutEmitter = .{
                                    .alloc = alloc,
                                    .cse = &probe_cse,
                                    .last_extent_fallback = &probe_fb,
                                };
                                if (Op.outputLayouts(&probe_emitter, probe_args)) |probe_layouts| {
                                    const pbuf: ?PythonLayoutEmitter.OutputBuffer = if (k == .mut_tensor)
                                        @field(probe_layouts, fname)
                                    else
                                        @field(probe_layouts, fname);
                                    if (pbuf) |pb| {
                                        if (extractTrailingTupleElem(pb.shape_expr)) |fb| {
                                            le_fallback = fb;
                                            last_extent_out_name = fname;
                                        }
                                    }
                                } else |_| {}
                            }
                        }
                    }
                }
            } else {
                outputs[out_idx] = null;
            }
            out_idx += 1;
        }
    }

    return allocNode(alloc, .{
        .leaf = .{
            .outputs = outputs,
            .ws_out_idx = ws_out_idx,
            .ws_buf = ws_buf,
            .last_extent_out_name = last_extent_out_name,
            .last_extent_fallback = le_fallback,
            .cse_candidates = cse.candidates.items,
        },
    });
}

fn buildTree(
    comptime op_name: []const u8,
    comptime Op: type,
    comptime axis_indices: []const usize,
    comptime depth: usize,
    alloc: std.mem.Allocator,
    args: tl.OpOutputLayoutArgs(PythonLayoutEmitter, Op),
) *const Node {
    if (depth >= axis_indices.len) {
        return evalLeaf(Op, alloc, args);
    }

    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";
    const fidx = axis_indices[depth];
    const fname = s_info.field_names[fidx];
    const ft = s_info.field_types[fidx];
    const kind = comptime tl.ParamKind.fromZigType(ft);
    const lb = comptime fieldBranch(Op, fname).?;

    switch (lb) {
        .enum_values => {
            const vals = comptime std.enums.values(ft);
            var cases_list: std.ArrayList(BranchCase) = .empty;
            var all_children: [vals.len]*const Node = undefined;
            inline for (vals, 0..) |v, vi| {
                var next_args = args;
                @field(next_args, fname) = v;
                const child = buildTree(op_name, Op, axis_indices, depth + 1, alloc, next_args);
                all_children[vi] = child;
                if (child.* != .err) {
                    const cond = std.fmt.allocPrint(alloc, "{s} == {d}", .{ fname, @backingInt(v) }) catch @panic("OOM");
                    cases_list.append(alloc, .{ .cond = cond, .child = child }) catch @panic("OOM");
                }
            }
            return finalizeBranch(alloc, &all_children, cases_list.items, null, std.fmt.allocPrint(
                alloc,
                "Invalid {s} for {s}: {{{s}}}",
                .{ fname, op_name, fname },
            ) catch @panic("OOM"));
        },
        .bool_values => {
            var args_f = args;
            @field(args_f, fname) = false;
            const child_f = buildTree(op_name, Op, axis_indices, depth + 1, alloc, args_f);

            var args_t = args;
            @field(args_t, fname) = true;
            const child_t = buildTree(op_name, Op, axis_indices, depth + 1, alloc, args_t);

            if (nodeEql(child_f, child_t)) return child_f;

            const cases = alloc.alloc(BranchCase, 2) catch @panic("OOM");
            cases[0] = .{
                .cond = std.fmt.allocPrint(alloc, "not {s}", .{fname}) catch @panic("OOM"),
                .child = child_f,
            };
            cases[1] = .{ .cond = "", .child = child_t };
            return allocNode(alloc, .{
                .branch = .{
                    .cases = cases,
                    .else_raise = null,
                },
            });
        },
        .presence => {
            if (kind == .opt_tensor) {
                var args_null = args;
                @field(args_null, fname) = null;
                const child_null = buildTree(op_name, Op, axis_indices, depth + 1, alloc, args_null);

                var args_pres = args;
                @field(args_pres, fname) = PythonLayoutEmitter.TensorDescriptor.init(alloc, fname, 0);
                const child_pres = buildTree(op_name, Op, axis_indices, depth + 1, alloc, args_pres);

                if (nodeEql(child_null, child_pres)) return child_null;

                const cases = alloc.alloc(BranchCase, 2) catch @panic("OOM");
                cases[0] = .{
                    .cond = std.fmt.allocPrint(alloc, "{s} is None", .{fname}) catch @panic("OOM"),
                    .child = child_null,
                };
                cases[1] = .{ .cond = "", .child = child_pres };
                return allocNode(alloc, .{
                    .branch = .{
                        .cases = cases,
                        .else_raise = null,
                    },
                });
            } else {
                // `?MutTensor` presence branch (e.g. `glu_bwd.out_dz_fp8`, `gemm_glu_quantize.z_out`).
                var args_def = args;
                @field(args_def, fname) = .default;
                const child_def = buildTree(op_name, Op, axis_indices, depth + 1, alloc, args_def);

                var args_req = args;
                @field(args_req, fname) = .requested;
                const child_req_probe = buildTree(op_name, Op, axis_indices, depth + 1, alloc, args_req);

                // Detect any paired non-branched `?MutTensor` outputs (such as `out_dz_scale`
                // paired with `out_dz_fp8` in `glu_bwd`) that activate alongside `fname`.
                var cond_buf: std.ArrayList(u8) = .empty;
                cond_buf.appendSlice(
                    alloc,
                    std.fmt.allocPrint(alloc, "return_{s} or {s} is not None", .{ fname, fname }) catch @panic("OOM"),
                ) catch @panic("OOM");

                var args_req_paired = args_req;
                var found_paired = false;
                comptime var out_i: usize = 0;
                inline for (s_info.field_names, s_info.field_types) |gname, gft| {
                    const gk = comptime tl.ParamKind.fromZigType(gft);
                    if (gk == .mut_tensor or gk == .opt_mut_tensor) {
                        if (gk == .opt_mut_tensor and !std.mem.eql(u8, gname, fname)) {
                            const g_branched = comptime blk: {
                                if (fieldBranch(Op, gname)) |glb| {
                                    break :blk glb == .presence;
                                }
                                break :blk false;
                            };
                            if (!g_branched and
                                !outputEverPresent(child_def, out_i) and
                                outputEverPresent(child_req_probe, out_i))
                            {
                                @field(args_req_paired, gname) = .requested;
                                found_paired = true;
                                cond_buf.appendSlice(
                                    alloc,
                                    std.fmt.allocPrint(alloc, " or {s} is not None", .{gname}) catch @panic("OOM"),
                                ) catch @panic("OOM");
                            }
                        }
                        out_i += 1;
                    }
                }

                const child_req = if (found_paired)
                    buildTree(op_name, Op, axis_indices, depth + 1, alloc, args_req_paired)
                else
                    child_req_probe;

                if (nodeEql(child_def, child_req)) return child_def;

                const cases = alloc.alloc(BranchCase, 2) catch @panic("OOM");
                cases[0] = .{ .cond = cond_buf.items, .child = child_req };
                cases[1] = .{ .cond = "", .child = child_def };
                return allocNode(alloc, .{
                    .branch = .{
                        .cases = cases,
                        .else_raise = null,
                    },
                });
            }
        },
        .element_types => |ets| {
            const var_name = std.fmt.allocPrint(alloc, "_{s}_dtype", .{fname}) catch @panic("OOM");
            const prelude = std.fmt.allocPrint(
                alloc,
                "{s} = {s}.dtype if {s} is not None else {s}_dtype",
                .{ var_name, fname, fname, fname },
            ) catch @panic("OOM");

            var cases_list: std.ArrayList(BranchCase) = .empty;
            var all_children: [ets.len]*const Node = undefined;
            inline for (ets, 0..) |et, ei| {
                var next_args = args;
                @field(next_args, fname).presence = .requested;
                @field(next_args, fname).element_type = comptime et.pythonDtypeExpr();
                const child = buildTree(op_name, Op, axis_indices, depth + 1, alloc, next_args);
                all_children[ei] = child;
                if (child.* != .err) {
                    const cond = if (et == .e8m0)
                        std.fmt.allocPrint(alloc, "{s} in (torch.uint8, _E8M0)", .{var_name}) catch @panic("OOM")
                    else
                        std.fmt.allocPrint(alloc, "{s} == {s}", .{ var_name, comptime et.pythonDtypeExpr() }) catch @panic("OOM");
                    cases_list.append(alloc, .{ .cond = cond, .child = child }) catch @panic("OOM");
                }
            }
            return finalizeBranch(alloc, &all_children, cases_list.items, prelude, std.fmt.allocPrint(
                alloc,
                "Unsupported {s}_dtype for {s}: {{{s}}}",
                .{ fname, op_name, var_name },
            ) catch @panic("OOM"));
        },
        .ranks => |ranks| {
            var cases_list: std.ArrayList(BranchCase) = .empty;
            var all_children: [ranks.len]*const Node = undefined;
            inline for (ranks, 0..) |r, ri| {
                var next_args = args;
                @field(next_args, fname) = PythonLayoutEmitter.TensorDescriptor.init(alloc, fname, r);
                const child = buildTree(op_name, Op, axis_indices, depth + 1, alloc, next_args);
                all_children[ri] = child;
                if (child.* != .err) {
                    const cond = std.fmt.allocPrint(alloc, "{s}.ndim == {d}", .{ fname, r }) catch @panic("OOM");
                    cases_list.append(alloc, .{ .cond = cond, .child = child }) catch @panic("OOM");
                }
            }
            return finalizeBranch(alloc, &all_children, cases_list.items, null, std.fmt.allocPrint(
                alloc,
                "Unsupported {s}.ndim for {s}: {{{s}.ndim}}",
                .{ fname, op_name, fname },
            ) catch @panic("OOM"));
        },
        .last_extent_override, .caller_shape_and_element => unreachable,
    }
}

fn finalizeBranch(
    alloc: std.mem.Allocator,
    all_children: []const *const Node,
    valid_cases: []const BranchCase,
    prelude: ?[]const u8,
    else_raise: []const u8,
) *const Node {
    if (all_children.len == 0) return allocNode(alloc, .{ .err = "EmptyBranch" });

    // Collapse irrelevant branch when every variant produces an identical subtree.
    var all_equal = true;
    for (all_children[1..]) |c| {
        if (!nodeEql(all_children[0], c)) {
            all_equal = false;
            break;
        }
    }
    if (all_equal) return all_children[0];

    if (valid_cases.len == 0) return all_children[0];

    return allocNode(alloc, .{
        .branch = .{
            .prelude = prelude,
            .cases = valid_cases,
            .else_raise = else_raise,
        },
    });
}

// ============================================================================
// Python code writer
// ============================================================================

const PyWriter = struct {
    alloc: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,

    fn write(self: *PyWriter, s: []const u8) !void {
        try self.buf.appendSlice(self.alloc, s);
    }

    fn print(self: *PyWriter, comptime fmt_str: []const u8, args: anytype) !void {
        const s = try std.fmt.allocPrint(self.alloc, fmt_str, args);
        try self.buf.appendSlice(self.alloc, s);
    }

    fn indent(self: *PyWriter, depth: usize) !void {
        for (0..depth) |_| try self.write("    ");
    }
};

fn emitSignature(comptime op_name: []const u8, comptime Op: type, w: *PyWriter) !void {
    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";

    var pos_params: std.ArrayList([]const u8) = .empty;
    var kw_params: std.ArrayList([]const u8) = .empty;

    // 1. Positional required params: `shape` (if `.caller_shape_and_element`), then required `Tensor`s.
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        if (k == .mut_tensor or k == .opt_mut_tensor) {
            if (comptime fieldBranch(Op, fname)) |lb| {
                if (lb == .caller_shape_and_element) {
                    try pos_params.append(w.alloc, "shape");
                }
            }
        }
    }
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        if (k == .tensor) {
            try pos_params.append(w.alloc, fname);
        }
    }

    // 2. Keyword-only optional / scalar / output-override params in exact `Params` field order.
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        switch (k) {
            .tensor, .float => {},
            .opt_tensor => try kw_params.append(
                w.alloc,
                try std.fmt.allocPrint(w.alloc, "{s}=None", .{fname}),
            ),
            .int => try kw_params.append(
                w.alloc,
                try std.fmt.allocPrint(w.alloc, "{s}=0", .{fname}),
            ),
            .int_enum => {
                const default_val = comptime @backingInt(std.enums.values(ft)[0]);
                try kw_params.append(
                    w.alloc,
                    try std.fmt.allocPrint(w.alloc, "{s}={d}", .{ fname, default_val }),
                );
            },
            .bool => try kw_params.append(
                w.alloc,
                try std.fmt.allocPrint(w.alloc, "{s}=False", .{fname}),
            ),
            .mut_tensor, .opt_mut_tensor => {
                if (comptime fieldBranch(Op, fname)) |lb| {
                    switch (lb) {
                        .caller_shape_and_element => {
                            try kw_params.append(w.alloc, "dtype=torch.bfloat16");
                            try kw_params.append(w.alloc, "device=\"cuda\"");
                            try kw_params.append(w.alloc, try std.fmt.allocPrint(w.alloc, "{s}=None", .{fname}));
                        },
                        .element_types => |ets| {
                            try kw_params.append(w.alloc, try std.fmt.allocPrint(w.alloc, "{s}=None", .{fname}));
                            try kw_params.append(
                                w.alloc,
                                try std.fmt.allocPrint(w.alloc, "{s}_dtype={s}", .{ fname, comptime ets[0].pythonDtypeExpr() }),
                            );
                        },
                        .last_extent_override => {
                            try kw_params.append(w.alloc, try std.fmt.allocPrint(w.alloc, "{s}=None", .{fname}));
                            try kw_params.append(w.alloc, "n=None");
                        },
                        .presence => {
                            try kw_params.append(w.alloc, try std.fmt.allocPrint(w.alloc, "{s}=None", .{fname}));
                            try kw_params.append(
                                w.alloc,
                                try std.fmt.allocPrint(w.alloc, "return_{s}=False", .{fname}),
                            );
                        },
                        else => try kw_params.append(w.alloc, try std.fmt.allocPrint(w.alloc, "{s}=None", .{fname})),
                    }
                } else {
                    try kw_params.append(w.alloc, try std.fmt.allocPrint(w.alloc, "{s}=None", .{fname}));
                }
            },
        }
    }

    try w.print("def allocate_{s}_outputs(", .{op_name});
    var first = true;
    for (pos_params.items) |p| {
        if (!first) try w.write(", ");
        try w.write(p);
        first = false;
    }
    if (kw_params.items.len > 0) {
        if (!first) try w.write(", ");
        try w.write("*");
        for (kw_params.items) |kp| {
            try w.write(", ");
            try w.write(kp);
        }
    }
    try w.write("):\n");
}

fn emitQueryWsCall(
    comptime op_idx: usize,
    comptime Op: type,
    leaf: LeafData,
    w: *PyWriter,
    depth: usize,
) !void {
    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";

    try w.indent(depth);
    try w.print("_ws_bytes = _ops.query_ws_bytes({d}, _dev_id", .{op_idx});

    comptime var out_idx: usize = 0;
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        switch (k) {
            .tensor => try w.print(", _ops.dtype_id({s}.dtype), {s}.ndim, *{s}.shape", .{ fname, fname, fname }),
            .opt_tensor => try w.print(", *_opt_tensor_flat({s})", .{fname}),
            .mut_tensor, .opt_mut_tensor => {
                const is_ws = (leaf.ws_out_idx != null and leaf.ws_out_idx.? == out_idx);
                if (is_ws) {
                    try w.write(", 0");
                } else {
                    const is_last_ext = (leaf.last_extent_out_name != null and
                        std.mem.eql(u8, leaf.last_extent_out_name.?, fname));
                    const has_et_branch = comptime blk: {
                        if (fieldBranch(Op, fname)) |lb| break :blk lb == .element_types;
                        break :blk false;
                    };
                    if (is_last_ext) {
                        try w.print(", 2, _ops.dtype_id({s}.dtype), 1, _n", .{fname});
                    } else if (has_et_branch and leaf.outputs[out_idx] != null) {
                        try w.print(", 2, _ops.dtype_id({s}.dtype), 0", .{fname});
                    } else if (k == .opt_mut_tensor and leaf.outputs[out_idx] != null) {
                        try w.write(", 2, 0, 0");
                    } else {
                        try w.write(", 0");
                    }
                }
                out_idx += 1;
            },
            .int, .int_enum => try w.print(", int({s})", .{fname}),
            .float => {}, // FlatArgCursor skips float fields (bind.zig: `.float => 0.0`).
            .bool => try w.print(", 1 if {s} else 0", .{fname}),
        }
    }
    try w.write(")\n");
}

fn emitLeaf(
    comptime op_idx: usize,
    comptime Op: type,
    leaf: LeafData,
    w: *PyWriter,
    depth: usize,
) !void {
    const Params = Op.Params;
    const s_info = @typeInfo(Params).@"struct";
    const M = comptime tl.countMutOutputs(Params);

    // 1. Emit `_n = ...` if `.last_extent_override` was active in this branch.
    if (leaf.last_extent_out_name) |out_name| {
        const fb = leaf.last_extent_fallback.?;
        try w.indent(depth);
        try w.print(
            "_n = {s}.shape[-1] if {s} is not None else ({s} if n is None else n)\n",
            .{ out_name, out_name, fb },
        );
    }

    // 2. Scope A CSE over non-workspace output shapes and strides.
    var scope_a_exprs: std.ArrayList([]const u8) = .empty;
    var shape_slot: [M]?usize = @splat(null);
    var stride_slot: [M]?usize = @splat(null);
    for (leaf.outputs, 0..) |opt_buf, i| {
        if (opt_buf) |buf| {
            shape_slot[i] = scope_a_exprs.items.len;
            try scope_a_exprs.append(w.alloc, buf.shape_expr);
            if (buf.strides_expr) |st| {
                stride_slot[i] = scope_a_exprs.items.len;
                try scope_a_exprs.append(w.alloc, st);
            }
        }
    }
    const cse_a = runCse(w.alloc, leaf.cse_candidates, scope_a_exprs.items, "_t");
    for (cse_a.temps) |tmp| {
        try w.indent(depth);
        try w.print("{s} = {s}\n", .{ tmp.name, tmp.expr });
    }

    // 3. Emit allocations for all non-workspace outputs in `Params` order.
    comptime var out_i: usize = 0;
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        if (k == .mut_tensor or k == .opt_mut_tensor) {
            if (leaf.outputs[out_i]) |buf| {
                var patched = buf;
                patched.shape_expr = cse_a.exprs[shape_slot[out_i].?];
                if (stride_slot[out_i]) |ss| patched.strides_expr = cse_a.exprs[ss];
                try w.indent(depth);
                try w.print("if {s} is None:\n", .{fname});
                try w.indent(depth + 1);
                try w.print("{s} = {s}\n", .{ fname, patched.allocExpr(w.alloc) });
            }
            out_i += 1;
        }
    }

    // 4. Emit workspace sizing and allocation (if present in this branch).
    if (leaf.ws_out_idx) |ws_i| {
        if (leaf.ws_buf) |ws_buf| {
            comptime var wi: usize = 0;
            inline for (s_info.field_names, s_info.field_types) |fname, ft| {
                const k = comptime tl.ParamKind.fromZigType(ft);
                if (k == .mut_tensor or k == .opt_mut_tensor) {
                    if (wi == ws_i) {
                        const bytes_expr = ws_buf.workspace_bytes_expr orelse "0";
                        if (std.mem.eql(u8, bytes_expr, "0")) {
                            if (k == .mut_tensor) {
                                try w.indent(depth);
                                try w.print("if {s} is None:\n", .{fname});
                                try w.indent(depth + 1);
                                try w.print(
                                    "{s} = torch.empty((0,), dtype=torch.uint8, device={s})\n",
                                    .{ fname, ws_buf.device_expr },
                                );
                            }
                        } else {
                            try w.indent(depth);
                            try w.print("if {s} is None:\n", .{fname});
                            try w.indent(depth + 1);
                            try w.print(
                                "_dev_id = 0 if {s}.index is None else {s}.index\n",
                                .{ ws_buf.device_expr, ws_buf.device_expr },
                            );
                            try w.indent(depth + 1);
                            try w.write("if not _is_compiling():\n");
                            try emitQueryWsCall(op_idx, Op, leaf, w, depth + 2);
                            try w.indent(depth + 1);
                            try w.write("else:\n");
                            if (std.mem.indexOf(u8, bytes_expr, "_DEV_SM_COUNT") != null or
                                std.mem.indexOf(u8, bytes_expr, "_DEV_CC_MAJOR") != null)
                            {
                                try w.indent(depth + 2);
                                try w.write("_DEV_CC_MAJOR, _DEV_SM_COUNT = _ops.device_cc_and_sm(_dev_id)\n");
                            }
                            const cse_b = runCse(w.alloc, leaf.cse_candidates, &.{bytes_expr}, "_w");
                            for (cse_b.temps) |tmp| {
                                try w.indent(depth + 2);
                                try w.print("{s} = {s}\n", .{ tmp.name, tmp.expr });
                            }
                            try w.indent(depth + 2);
                            try w.print("_ws_bytes = {s}\n", .{cse_b.exprs[0]});
                            try w.indent(depth + 1);
                            if (k == .opt_mut_tensor) {
                                try w.print(
                                    "{s} = None if _ws_bytes == 0 else torch.empty((_ws_bytes,), dtype=torch.uint8, device={s})\n",
                                    .{ fname, ws_buf.device_expr },
                                );
                            } else {
                                try w.print(
                                    "{s} = torch.empty((_ws_bytes,), dtype=torch.uint8, device={s})\n",
                                    .{ fname, ws_buf.device_expr },
                                );
                            }
                        }
                    }
                    wi += 1;
                }
            }
        }
    }

    // 5. Return tuple of ALL `MutTensor`/`?MutTensor` fields in exact `Params` field order.
    try w.indent(depth);
    try w.write("return (");
    comptime var r_idx: usize = 0;
    inline for (s_info.field_names, s_info.field_types) |fname, ft| {
        const k = comptime tl.ParamKind.fromZigType(ft);
        if (k == .mut_tensor or k == .opt_mut_tensor) {
            if (r_idx > 0) try w.write(", ");
            const is_active_ws = blk: {
                if (leaf.ws_out_idx) |wsi| {
                    if (wsi == r_idx and leaf.ws_buf != null) {
                        const be = leaf.ws_buf.?.workspace_bytes_expr orelse "0";
                        break :blk !(k == .opt_mut_tensor and std.mem.eql(u8, be, "0"));
                    }
                }
                break :blk false;
            };
            if (leaf.outputs[r_idx] != null or is_active_ws) {
                try w.write(fname);
            } else {
                try w.write("None");
            }
            r_idx += 1;
        }
    }
    if (M == 1) try w.write(",");
    try w.write(")\n");
}

fn emitNode(
    comptime op_idx: usize,
    comptime op_name: []const u8,
    comptime Op: type,
    node: *const Node,
    w: *PyWriter,
    depth: usize,
) !void {
    switch (node.*) {
        .err => |err_name| {
            try w.indent(depth);
            try w.print("raise ValueError(\"{s}: {s}\")\n", .{ op_name, err_name });
        },
        .leaf => |leaf| {
            try emitLeaf(op_idx, Op, leaf, w, depth);
        },
        .branch => |br| {
            if (br.prelude) |pre| {
                try w.indent(depth);
                try w.print("{s}\n", .{pre});
            }
            for (br.cases, 0..) |c, ci| {
                try w.indent(depth);
                if (ci == 0) {
                    try w.print("if {s}:\n", .{c.cond});
                } else if (c.cond.len == 0) {
                    try w.write("else:\n");
                } else {
                    try w.print("elif {s}:\n", .{c.cond});
                }
                try emitNode(op_idx, op_name, Op, c.child, w, depth + 1);
            }
            if (br.else_raise) |msg| {
                try w.indent(depth);
                try w.print("raise ValueError(f\"{s}\")\n", .{msg});
            }
        },
    }
}

fn emitOp(
    comptime op_idx: usize,
    comptime entry: ops_table.Entry,
    alloc: std.mem.Allocator,
    w: *PyWriter,
) !void {
    const Op = entry.Op;
    const axis_indices = comptime opBranchAxisIndices(Op);
    const base_args = initBaseArgs(Op, alloc);
    const root = buildTree(entry.name, Op, axis_indices, 0, alloc, base_args);

    try emitSignature(entry.name, Op, w);
    try emitNode(op_idx, entry.name, Op, root, w, 1);
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.InvalidArguments;
    const out_path = args[1];

    var w: PyWriter = .{ .alloc = arena };
    try w.write(
        \\# AUTO-GENERATED BY `emit_python_allocators` FROM ZIG `Op.outputLayouts` -- DO NOT EDIT.
        \\# Single source of truth: `zig/host/launch/*.zig` (`outputLayouts`).
        \\
        \\from __future__ import annotations
        \\
        \\import math
        \\
        \\import torch
        \\from torch.compiler import is_compiling as _is_compiling
        \\
        \\from . import _ops
        \\
        \\_E8M0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
        \\
        \\
        \\def _opt_tensor_flat(t):
        \\    if t is None:
        \\        return (0, 0)
        \\    return (_ops.dtype_id(t.dtype), t.ndim, *t.shape)
        \\
        \\
        \\
    );

    inline for (ops_table.all_ops, 0..) |entry, op_idx| {
        if (op_idx > 0) try w.write("\n\n");
        try emitOp(op_idx, entry, arena, &w);
    }

    try std.Io.Dir.cwd().writeFile(init.io, .{
        .sub_path = out_path,
        .data = w.buf.items,
    });
}
