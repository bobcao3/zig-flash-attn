//! Physical CUDA parameter types. Field order is the driver argument order.
const std = @import("std");
pub const TensorMap = extern struct { bytes: [128]u8 align(64) = @splat(0) };
pub const max_arguments = 48;

fn Pointer(comptime Child: type, comptime read: bool, comptime optional: bool) type {
    return struct {
        pub fn DevicePointer(comptime key: anytype) type {
            const T = if (Child == void) key.Element else Child;
            return if (optional)
                (if (read) [*]allowzero addrspace(.global) const T else [*]allowzero addrspace(.global) T)
            else if (read) [*]addrspace(.global) const T else [*]addrspace(.global) T;
        }
    };
}
pub fn Read(comptime T: type) type {
    return Pointer(T, true, false);
}
pub fn Write(comptime T: type) type {
    return Pointer(T, false, false);
}
pub fn OptionalRead(comptime T: type) type {
    return Pointer(T, true, true);
}
pub fn OptionalWrite(comptime T: type) type {
    return Pointer(T, false, true);
}
pub const KeyedRead = Read(void);
pub const KeyedWrite = Write(void);
pub const KeyedOptionalWrite = OptionalWrite(void);
pub const KeyedOptionalRead = OptionalRead(void);

pub fn validate(comptime C: type) void {
    const info = @typeInfo(C).@"struct";
    if (info.field_names.len > max_arguments) @compileError("too many kernel parameters");
    for (info.field_names, info.field_types) |name, T| {
        for ([_][]const u8{ "activation", "epilogue", "glu_activation", "scale_format", "score_mode" }) |bad| {
            if (std.mem.eql(u8, name, bad)) @compileError("runtime specialization field: " ++ name);
        }
        switch (@typeInfo(T)) {
            .int, .float => {},
            .@"struct" => if (T != TensorMap and !@hasDecl(T, "DevicePointer")) @compileError("invalid wire marker"),
            else => @compileError("invalid wire type"),
        }
    }
}
const View = enum { host, device, body };
fn project(comptime C: type, comptime key: anytype, comptime view: View) type {
    comptime {
        const fields = @typeInfo(C).@"struct";
        var types: [fields.field_names.len]type = undefined;
        for (fields.field_types, &types) |T, *out| {
            out.* = if (T == TensorMap) (if (view == .body) *const TensorMap else TensorMap) else if (@typeInfo(T) == .@"struct") (if (view == .host) u64 else T.DevicePointer(key)) else T;
        }
        return @Struct(.auto, null, fields.field_names, &types, &@splat(.{}));
    }
}
pub fn Host(comptime C: type) type {
    return project(C, {}, .host);
}
pub fn Device(comptime C: type, comptime key: anytype) type {
    return project(C, key, .device);
}
pub fn Body(comptime C: type, comptime key: anytype) type {
    return project(C, key, .body);
}

// PTX ISA 5.1.6.1. Take addresses of the original kernel parameters before
// constructing the body so TMA descriptors stay in parameter space.
pub fn Entry(comptime C: type, comptime key: anytype, comptime options: std.lang.CallingConvention.NvptxKernelOptions, comptime Impl: type) type {
    comptime validate(C);
    return struct {
        const fields = @typeInfo(Device(C, key)).@"struct";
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

            var args: Body(C, key) = undefined;
            inline for (fields.field_names, 0..) |name, i| @field(args, name) = arguments[i];
            @call(.always_inline, Impl.run, .{args});
        }
    };
}

pub fn withProfile(comptime C: type) type {
    const info = @typeInfo(C).@"struct";
    const names = info.field_names[0..info.field_names.len].* ++ [_][]const u8{"profile"};
    const types = info.field_types[0..info.field_types.len].* ++ [_]type{u64};
    return @Struct(.auto, null, &names, &types, &@splat(.{}));
}
