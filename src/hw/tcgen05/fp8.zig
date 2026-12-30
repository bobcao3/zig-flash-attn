//! Wrappers for the fifth-generation tensor core instructions (`tcgen05`, PTX ISA 9.7.18) that the
//! FP8 GEMMs use. The functions defined here emit inline assembly and leave the target check to
//! ptxas; `fence` and `waitSyncAligned` come from `std.nvptx.tcgen05`.

const std = @import("std");
const nvptx = std.nvptx;
const tmem = @import("tmem.zig");

pub const CtaGroup = tmem.CtaGroup;
pub const Major = tmem.Major;
pub const SharedLayout = tmem.SharedLayout;
pub const sharedDescriptor = tmem.sharedDescriptor;
pub const kMajorDescriptor = tmem.kMajorDescriptor;
pub const kMajorOffsets = tmem.kMajorOffsets;
pub const k_step_bytes = tmem.k_step_bytes;
pub const address = tmem.address;
pub const allocate = tmem.allocate;
pub const relinquishAllocPermit = tmem.relinquishAllocPermit;
pub const deallocate = tmem.deallocate;
pub const load = tmem.load;
pub const fence = tmem.fence;
pub const waitSyncAligned = tmem.waitSyncAligned;

pub const Element = enum(u3) { e4m3 = 0, e5m2 = 1, e2m3 = 3, e3m2 = 4, e2m1 = 5 };

pub const Shape = struct {
    cta_group: CtaGroup,
    m: u32,
    n: u32,
    a: Element = .e4m3,
    b: Element = .e4m3,
    a_major: Major = .k,
    b_major: Major = .k,

    fn check(comptime shape: Shape, comptime block_scaled: bool) void {
        const m_valid = switch (shape.cta_group) {
            .one => shape.m == 128 or (shape.m == 64 and !block_scaled),
            .two => shape.m == 128 or shape.m == 256,
        };
        const narrow = shape.cta_group == .one and (shape.m == 64 or block_scaled);
        const n_step: u32 = if (narrow) 8 else 16;
        if (!m_valid or shape.n < n_step or shape.n > 256 or shape.n % n_step != 0) {
            @compileError(std.fmt.comptimePrint("no tcgen05.mma shape M={d} N={d}", .{
                shape.m,
                shape.n,
            }));
        }
    }
};

/// The fields follow Table 51 of PTX ISA 9.7.18.4.2.
const DenseDescriptor = bitpack struct(u32) {
    sparsity_selector: u2 = 0,
    sparse: bool = false,
    saturate: bool = false,
    d_type: enum(u2) { f16 = 0, f32 = 1 } = .f32,
    reserved_6: u1 = 0,
    a_type: Element,
    b_type: Element,
    negate_a: bool = false,
    negate_b: bool = false,
    a_major: Major,
    b_major: Major,
    n: u6,
    reserved_23: u1 = 0,
    m: u5,
    k_64: bool = false,
    maximum_shift: u2 = 0,
};

/// The fields follow Table 52 of PTX ISA 9.7.18.4.2.
const BlockScaledDescriptor = bitpack struct(u32) {
    reserved_0: u2 = 0,
    sparse: bool = false,
    reserved_3: u1 = 0,
    b_scale_id: u2,
    reserved_6: u1 = 0,
    a_type: Element,
    b_type: Element,
    negate_a: bool = false,
    negate_b: bool = false,
    a_major: Major,
    b_major: Major,
    n: u6,
    ue8m0_scales: bool = true,
    reserved_24: u2 = 0,
    a_scale_128_lanes: bool = false,
    m: u2,
    a_scale_id: u2,
    k_64: bool = false,
};

pub fn f8f6f4Descriptor(comptime shape: Shape) u32 {
    comptime shape.check(false);
    const descriptor: DenseDescriptor = .{
        .a_type = shape.a,
        .b_type = shape.b,
        .a_major = shape.a_major,
        .b_major = shape.b_major,
        .n = shape.n >> 3,
        .m = shape.m >> 4,
    };
    return @bitCast(descriptor);
}

/// The scale ID selects the byte of each 32-bit tensor memory word that holds the scale factors
/// of the step (PTX ISA 9.7.18.10.7.2).
pub fn mxf8f6f4Descriptor(
    comptime shape: Shape,
    comptime a_scale_id: u2,
    comptime b_scale_id: u2,
) u32 {
    comptime shape.check(true);
    const descriptor: BlockScaledDescriptor = .{
        .b_scale_id = b_scale_id,
        .a_type = shape.a,
        .b_type = shape.b,
        .a_major = shape.a_major,
        .b_major = shape.b_major,
        .n = shape.n >> 3,
        .m = shape.m >> 7,
        .a_scale_id = a_scale_id,
    };
    return @bitCast(descriptor);
}

pub fn mxf8f6f4StepDescriptors(comptime shape: Shape, comptime steps: u32) [steps]u32 {
    var descriptors: [steps]u32 = undefined;
    for (&descriptors, 0..) |*descriptor, step| {
        descriptor.* = mxf8f6f4Descriptor(shape, step, step);
    }
    return descriptors;
}

const Scaling = union(enum) { rowwise, mxfp8, block128: u2 };

/// The `.block32` qualifier works on `sm_100f`, while its alias `.scale_vec::1X` needs `sm_100a`
/// (PTX ISA 9.7.18.10.10, target notes).
fn stepsText(
    comptime shape: Shape,
    comptime offsets: []const u32,
    comptime scaling: Scaling,
) []const u8 {
    const block_scaled = scaling != .rowwise;
    const kind = if (block_scaled) ".kind::mxf8f6f4.block_scale.block32" else ".kind::f8f6f4";
    const scales = if (block_scaled) "[%[scale_a]], [%[scale_b]], " else "";
    var text: []const u8 = "{\n.reg .pred accumulate;\nsetp.ne.b32 accumulate, %[accumulate], 0;\n" ++
        ".reg .b32 a_low, a_high, b_low, b_high, a_step, b_step, instruction;\n" ++
        ".reg .b64 a, b;\nmov.b64 {a_low, a_high}, %[a];\nmov.b64 {b_low, b_high}, %[b];\n";
    for (offsets, 0..) |offset, step| {
        const instruction = switch (scaling) {
            .rowwise => f8f6f4Descriptor(shape),
            .mxfp8 => mxf8f6f4Descriptor(shape, step, step),
            .block128 => |byte| mxf8f6f4Descriptor(shape, byte, byte),
        };
        text = text ++ std.fmt.comptimePrint(
            "add.u32 a_step, a_low, {d};\nmov.b64 a, {{a_step, a_high}};\n" ++
                "add.u32 b_step, b_low, {d};\nmov.b64 b, {{b_step, b_high}};\n" ++
                "mov.b32 instruction, {d};\n" ++
                "tcgen05.mma{s}{s} [%[d]], a, b, instruction, {s}{s};\n",
            .{
                offset,
                offset,
                instruction,
                shape.cta_group.text(),
                kind,
                scales,
                if (step == 0) "accumulate" else "1",
            },
        );
    }
    return text ++ "}";
}

/// A and B advance by the same offsets (in 16-byte units). Only the first
/// step reads `accumulate`. The subsequent steps always accumulate.
pub fn mmaSteps(
    comptime shape: Shape,
    comptime offsets: []const u32,
    d: u32,
    a: u64,
    b: u64,
    accumulate: bool,
) void {
    asm volatile (stepsText(shape, offsets, .rowwise)
        :
        : [d] "r" (d),
          [a] "l" (a),
          [b] "l" (b),
          [accumulate] "r" (@as(u32, @intFromBool(accumulate))),
        : .{ .memory = true });
}

pub fn mmaBlockScaledSteps(
    comptime shape: Shape,
    comptime offsets: []const u32,
    comptime scaling: Scaling,
    d: u32,
    a: u64,
    b: u64,
    scale_a: u32,
    scale_b: u32,
    accumulate: bool,
) void {
    comptime std.debug.assert(scaling != .rowwise);
    asm volatile (stepsText(shape, offsets, scaling)
        :
        : [d] "r" (d),
          [a] "l" (a),
          [b] "l" (b),
          [scale_a] "r" (scale_a),
          [scale_b] "r" (scale_b),
          [accumulate] "r" (@as(u32, @intFromBool(accumulate))),
        : .{ .memory = true });
}

/// Block128 takes one E8M0 byte per K block, shared by all four MMA steps.
/// The byte selector is an instruction field, so specialize it at compile time.
pub inline fn mmaBlock128Steps(
    comptime shape: Shape,
    comptime offsets: []const u32,
    block: u32,
    d: u32,
    a: u64,
    b: u64,
    scale_a: u32,
    scale_b: u32,
    accumulate: bool,
) void {
    switch (block % 4) {
        inline 0...3 => |id| {
            const scaling: Scaling = .{ .block128 = @intCast(id) };
            mmaBlockScaledSteps(shape, offsets, scaling, d, a, b, scale_a, scale_b, accumulate);
        },
        else => unreachable,
    }
}

/// Copies 32 rows of 128 bits from shared memory to each of the four 32-lane quarters of tensor
/// memory (PTX ISA 9.7.18.9.2).
pub fn copyWarpx4(comptime cta_group: CtaGroup, tensor_address: u32, source: u64) void {
    asm volatile ("tcgen05.cp" ++ cta_group.text() ++ ".32x128b.warpx4 [%[t]], %[s];"
        :
        : [t] "r" (tensor_address),
          [s] "l" (source),
        : .{ .memory = true });
}

pub fn commit(comptime cta_group: CtaGroup, barrier: *addrspace(.shared) nvptx.Mbarrier) void {
    asm volatile ("tcgen05.commit" ++ cta_group.text() ++
            ".mbarrier::arrive::one.shared::cluster.b64 [%[barrier]];"
        :
        : [barrier] "r" (barrier),
        : .{ .memory = true });
}

/// Bit `i` of `cta_mask` selects the barrier at the same shared memory offset in the CTA whose
/// `%cluster_ctarank` is `i` (PTX ISA 9.7.18.12.1).
pub fn commitMulticast(
    comptime cta_group: CtaGroup,
    barrier: *addrspace(.shared) nvptx.Mbarrier,
    cta_mask: u16,
) void {
    asm volatile ("{\n.reg .b16 mask;\ncvt.u16.u32 mask, %[mask];\ntcgen05.commit" ++
            cta_group.text() ++ ".mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 " ++
            "[%[barrier]], mask;\n}"
        :
        : [barrier] "r" (barrier),
          [mask] "r" (@as(u32, cta_mask)),
        : .{ .memory = true });
}
