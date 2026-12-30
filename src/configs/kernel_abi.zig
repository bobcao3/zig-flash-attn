//! Physical CUDA parameter types. Field order is the driver argument order.
//! Config structs declare plain Zig pointers (`[*]const T`, `[*]T`, `[*]allowzero const T`,
//! `[*]allowzero T`), scalars, and `TensorMap`. On the host, `HostArgs` projects pointers to
//! `u64`; on NVPTX, `DeviceParams` attaches `.addrspace = .global` via `@Pointer`.
const std = @import("std");
const builtin = @import("builtin");

pub const TensorMap = extern struct { bytes: [128]u8 align(64) = @splat(0) };
pub const max_arguments = 48;

comptime {
    std.debug.assert(@sizeOf(TensorMap) == 128);
    std.debug.assert(@alignOf(TensorMap) == 64);

    // Verify pointer projection, HostArgs unification across element types, and natural vs explicit
    // NVPTX pointer alignment (PTX ISA 9.7.8.7) on synthetic structs.
    const SynthA = struct {
        in: [*]const u16,
        out: [*]align(16) u8,
        opt: [*]allowzero const @Vector(2, u32),
        n: u32,
        map: TensorMap,
    };
    const SynthB = struct {
        in: [*]const f32,
        out: [*]u32,
        opt: [*]allowzero u8,
        n: u32,
        map: TensorMap,
    };
    std.debug.assert(HostArgs(SynthA) == HostArgs(SynthB));
    std.debug.assert(@FieldType(HostArgs(SynthA), "in") == u64);
    std.debug.assert(@FieldType(HostArgs(SynthA), "out") == u64);
    std.debug.assert(@FieldType(HostArgs(SynthA), "opt") == u64);
    std.debug.assert(@FieldType(HostArgs(SynthA), "map") == TensorMap);
    std.debug.assert(@FieldType(BodyArgs(SynthA), "map") == *const TensorMap);

    const dev_in = @typeInfo(@FieldType(DeviceParams(SynthA), "in")).pointer;
    const dev_opt = @typeInfo(@FieldType(DeviceParams(SynthA), "opt")).pointer;
    std.debug.assert(dev_in.attrs.@"const");
    std.debug.assert(!dev_in.attrs.@"allowzero");
    std.debug.assert(dev_opt.attrs.@"const");
    std.debug.assert(dev_opt.attrs.@"allowzero");

    std.debug.assert(pointerAlign(SynthA, "in") == 2);
    std.debug.assert(pointerAlign(SynthA, "out") == 16);
    std.debug.assert(pointerAlign(SynthA, "opt") == 8);
}

const is_nvptx = builtin.cpu.arch.isNvptx();

pub fn validate(comptime P: type) void {
    const info = switch (@typeInfo(P)) {
        .@"struct" => |s| s,
        else => @compileError("kernel ABI must be a struct"),
    };
    if (info.field_names.len > max_arguments) @compileError("too many kernel parameters");
    for (info.field_names, info.field_types) |name, T| {
        for ([_][]const u8{ "activation", "epilogue", "glu_activation", "scale_format", "score_mode", "a_layout", "out_layout", "kernel" }) |bad| {
            if (std.mem.eql(u8, name, bad)) @compileError("runtime specialization field: " ++ name);
        }
        switch (@typeInfo(T)) {
            .int, .float => {},
            .@"struct" => if (T != TensorMap) @compileError("invalid kernel ABI struct: " ++ name),
            .pointer => |p| {
                if (p.size != .many) @compileError("kernel ABI pointer must be many-item ([*]T): " ++ name);
                if (p.attrs.@"volatile") @compileError("volatile kernel ABI pointer: " ++ name);
                if (p.sentinel_ptr != null) @compileError("sentinel kernel ABI pointer: " ++ name);
                if (p.child == anyopaque) @compileError("opaque kernel ABI pointer: " ++ name);
                if (p.attrs.@"addrspace" != null and p.attrs.@"addrspace" != .generic) {
                    @compileError("kernel ABI pointer must use default address space: " ++ name);
                }
            },
            else => @compileError("invalid kernel ABI type: " ++ name),
        }
    }
}

fn CanonicalHost(comptime names: []const []const u8, comptime types: []const type) type {
    return @Struct(.auto, null, names, types, &@splat(.{}));
}

fn deviceFieldType(comptime T: type) type {
    return switch (@typeInfo(T)) {
        .pointer => |p| blk: {
            var attrs = p.attrs;
            if (is_nvptx) attrs.@"addrspace" = .global;
            break :blk @Pointer(p.size, attrs, p.child, null);
        },
        else => T,
    };
}

pub fn HostArgs(comptime P: type) type {
    comptime {
        validate(P);
        const info = @typeInfo(P).@"struct";
        var types: [info.field_names.len]type = undefined;
        for (info.field_types, &types) |T, *out| {
            out.* = if (@typeInfo(T) == .pointer) u64 else T;
        }
        const final_types = types;
        return CanonicalHost(info.field_names, &final_types);
    }
}

/// Physical NVPTX alignment in bytes for a kernel ABI pointer field.
/// Explicit pointer alignments (`[*]align(N) T`) are honored verbatim; otherwise
/// natural NVPTX element/vector alignment is used (PTX ISA 9.7.8.7) so host
/// stage2 x86-64 (`.debug`) and LLVM (`.fast`) agree on 8-byte vectors like `@Vector(2, u32)`.
pub fn pointerAlign(comptime P: type, comptime field_name: []const u8) u64 {
    const ptr = @typeInfo(@FieldType(P, field_name)).pointer;
    if (ptr.attrs.@"align") |explicit| return explicit;
    return switch (@typeInfo(ptr.child)) {
        .vector => |v| std.math.ceilPowerOfTwoAssert(u64, (@as(u64, @bitSizeOf(v.child)) * v.len + 7) / 8),
        .int, .float => std.math.ceilPowerOfTwoAssert(u64, (@as(u64, @bitSizeOf(ptr.child)) + 7) / 8),
        else => @alignOf(ptr.child),
    };
}

pub fn DeviceParams(comptime P: type) type {
    comptime {
        validate(P);
        const info = @typeInfo(P).@"struct";
        var types: [info.field_names.len]type = undefined;
        for (info.field_types, &types) |T, *out| {
            out.* = deviceFieldType(T);
        }
        return @Struct(.auto, null, info.field_names, &types, &@splat(.{}));
    }
}

pub fn BodyArgs(comptime P: type) type {
    comptime {
        validate(P);
        const info = @typeInfo(P).@"struct";
        var types: [info.field_names.len]type = undefined;
        for (info.field_types, &types) |T, *out| {
            out.* = if (T == TensorMap) *const TensorMap else deviceFieldType(T);
        }
        return @Struct(.auto, null, info.field_names, &types, &@splat(.{}));
    }
}

// PTX ISA 5.1.6.1. Take addresses of the original kernel parameters before
// constructing the body so TMA descriptors stay in parameter space.
pub fn Entry(comptime P: type, comptime options: std.lang.CallingConvention.NvptxKernelOptions, comptime Impl: type) type {
    comptime validate(P);
    return struct {
        const fields = @typeInfo(DeviceParams(P)).@"struct";
        fn Argument(comptime i: usize) type {
            return if (i < fields.field_types.len) fields.field_types[i] else void;
        }
        pub fn entry(
            a0: Argument(0),
            a1: Argument(1),
            a2: Argument(2),
            a3: Argument(3),
            a4: Argument(4),
            a5: Argument(5),
            a6: Argument(6),
            a7: Argument(7),
            a8: Argument(8),
            a9: Argument(9),
            a10: Argument(10),
            a11: Argument(11),
            a12: Argument(12),
            a13: Argument(13),
            a14: Argument(14),
            a15: Argument(15),
            a16: Argument(16),
            a17: Argument(17),
            a18: Argument(18),
            a19: Argument(19),
            a20: Argument(20),
            a21: Argument(21),
            a22: Argument(22),
            a23: Argument(23),
            a24: Argument(24),
            a25: Argument(25),
            a26: Argument(26),
            a27: Argument(27),
            a28: Argument(28),
            a29: Argument(29),
            a30: Argument(30),
            a31: Argument(31),
            a32: Argument(32),
            a33: Argument(33),
            a34: Argument(34),
            a35: Argument(35),
            a36: Argument(36),
            a37: Argument(37),
            a38: Argument(38),
            a39: Argument(39),
            a40: Argument(40),
            a41: Argument(41),
            a42: Argument(42),
            a43: Argument(43),
            a44: Argument(44),
            a45: Argument(45),
            a46: Argument(46),
            a47: Argument(47),
        ) callconv(.{ .nvptx_kernel = options }) void {
            @setEvalBranchQuota(100_000);

            const arguments = .{
                if (comptime Argument(0) == TensorMap) &a0 else a0,    if (comptime Argument(1) == TensorMap) &a1 else a1,    if (comptime Argument(2) == TensorMap) &a2 else a2,
                if (comptime Argument(3) == TensorMap) &a3 else a3,    if (comptime Argument(4) == TensorMap) &a4 else a4,    if (comptime Argument(5) == TensorMap) &a5 else a5,
                if (comptime Argument(6) == TensorMap) &a6 else a6,    if (comptime Argument(7) == TensorMap) &a7 else a7,    if (comptime Argument(8) == TensorMap) &a8 else a8,
                if (comptime Argument(9) == TensorMap) &a9 else a9,    if (comptime Argument(10) == TensorMap) &a10 else a10, if (comptime Argument(11) == TensorMap) &a11 else a11,
                if (comptime Argument(12) == TensorMap) &a12 else a12, if (comptime Argument(13) == TensorMap) &a13 else a13, if (comptime Argument(14) == TensorMap) &a14 else a14,
                if (comptime Argument(15) == TensorMap) &a15 else a15, if (comptime Argument(16) == TensorMap) &a16 else a16, if (comptime Argument(17) == TensorMap) &a17 else a17,
                if (comptime Argument(18) == TensorMap) &a18 else a18, if (comptime Argument(19) == TensorMap) &a19 else a19, if (comptime Argument(20) == TensorMap) &a20 else a20,
                if (comptime Argument(21) == TensorMap) &a21 else a21, if (comptime Argument(22) == TensorMap) &a22 else a22, if (comptime Argument(23) == TensorMap) &a23 else a23,
                if (comptime Argument(24) == TensorMap) &a24 else a24, if (comptime Argument(25) == TensorMap) &a25 else a25, if (comptime Argument(26) == TensorMap) &a26 else a26,
                if (comptime Argument(27) == TensorMap) &a27 else a27, if (comptime Argument(28) == TensorMap) &a28 else a28, if (comptime Argument(29) == TensorMap) &a29 else a29,
                if (comptime Argument(30) == TensorMap) &a30 else a30, if (comptime Argument(31) == TensorMap) &a31 else a31, if (comptime Argument(32) == TensorMap) &a32 else a32,
                if (comptime Argument(33) == TensorMap) &a33 else a33, if (comptime Argument(34) == TensorMap) &a34 else a34, if (comptime Argument(35) == TensorMap) &a35 else a35,
                if (comptime Argument(36) == TensorMap) &a36 else a36, if (comptime Argument(37) == TensorMap) &a37 else a37, if (comptime Argument(38) == TensorMap) &a38 else a38,
                if (comptime Argument(39) == TensorMap) &a39 else a39, if (comptime Argument(40) == TensorMap) &a40 else a40, if (comptime Argument(41) == TensorMap) &a41 else a41,
                if (comptime Argument(42) == TensorMap) &a42 else a42, if (comptime Argument(43) == TensorMap) &a43 else a43, if (comptime Argument(44) == TensorMap) &a44 else a44,
                if (comptime Argument(45) == TensorMap) &a45 else a45, if (comptime Argument(46) == TensorMap) &a46 else a46, if (comptime Argument(47) == TensorMap) &a47 else a47,
            };

            var args: BodyArgs(P) = undefined;
            inline for (fields.field_names, 0..) |name, i| @field(args, name) = arguments[i];
            @call(.always_inline, Impl.run, .{args});
        }
    };
}
