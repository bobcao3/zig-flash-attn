//! Shared-memory descriptors and tensor memory operations common to BF16 and FP8.
const std = @import("std");
const nvptx = std.nvptx;

pub const capacity = 512;

pub const CtaGroup = enum(u2) {
    one = 1,
    two = 2,

    pub fn text(comptime group: CtaGroup) []const u8 {
        return std.fmt.comptimePrint(".cta_group::{d}", .{@backingInt(group)});
    }
};

pub const Swizzle = enum(u3) {
    none = 0,
    bytes_128_atom_32 = 1,
    bytes_128 = 2,
    bytes_64 = 4,
    bytes_32 = 6,

    pub fn fromBytes(comptime bytes: u32) Swizzle {
        return switch (bytes) {
            128 => .bytes_128,
            64 => .bytes_64,
            32 => .bytes_32,
            0 => .none,
            else => @compileError("swizzle widths are 0, 32, 64 or 128 bytes"),
        };
    }
};

pub const Major = enum(u1) { k = 0, mn = 1 };

/// The fields follow Table 49 of PTX ISA 9.7.18.4.1.
const SharedDescriptor = bitpack struct(u64) {
    start: u15 = 0,
    reserved_15: u1 = 0,
    leading_byte_offset: u15,
    reserved_31: u1 = 0,
    stride_byte_offset: u14,
    fixed: u3 = 0b001,
    base_offset: u3,
    leading_absolute: bool = false,
    lut_b_offset: u1 = 0,
    reserved_54: u7 = 0,
    swizzle: Swizzle,
};

fn encode(bytes: u32) u64 {
    return (bytes & 0x3ffff) >> 4;
}

pub const SharedLayout = struct {
    leading_byte_offset: u32,
    stride_byte_offset: u32,
    swizzle: Swizzle,
    base_offset: u3 = 0,

    fn bits(comptime layout: SharedLayout) u64 {
        if (layout.leading_byte_offset % 16 != 0 or layout.stride_byte_offset % 16 != 0) {
            @compileError("descriptor byte offsets must be multiples of 16");
        }
        const descriptor: SharedDescriptor = .{
            .leading_byte_offset = @intCast(encode(layout.leading_byte_offset)),
            .stride_byte_offset = @intCast(encode(layout.stride_byte_offset)),
            .base_offset = layout.base_offset,
            .swizzle = layout.swizzle,
        };
        return @bitCast(descriptor);
    }

    pub fn kMajor(comptime swizzle_bytes: u32) SharedLayout {
        return .{
            .leading_byte_offset = 16,
            .stride_byte_offset = 8 * swizzle_bytes,
            .swizzle = .fromBytes(swizzle_bytes),
        };
    }

    /// The layout that ThunderKittens gives `tcgen05.cp` for 32 contiguous rows of 16 bytes.
    pub const scale_atom: SharedLayout = .{
        .leading_byte_offset = 128,
        .stride_byte_offset = 128,
        .swizzle = .none,
    };

    /// Zero offsets make a `32x128b` copy repeat the first 8 rows of 16 bytes over all 32 rows.
    pub const repeated_scale_rows: SharedLayout = .{
        .leading_byte_offset = 0,
        .stride_byte_offset = 0,
        .swizzle = .none,
    };
};

pub fn sharedDescriptor(start: u32, comptime layout: SharedLayout) u64 {
    const fixed = comptime layout.bits();
    return fixed | encode(start);
}

pub fn kMajorDescriptor(start: u32, comptime swizzle_bytes: u32) u64 {
    return sharedDescriptor(start, comptime .kMajor(swizzle_bytes));
}

/// The bytes that one MMA step covers along K in a K-major row: 32 one-byte elements for
/// `.kind::f8f6f4` and `.kind::mxf8f6f4`, or 16 two-byte elements for `.kind::f16`.
pub const k_step_bytes = 32;

pub fn kMajorOffsets(
    comptime steps: u32,
    comptime rows: u32,
    comptime swizzle_bytes: u32,
) [steps]u32 {
    const steps_per_box = swizzle_bytes / k_step_bytes;
    var offsets: [steps]u32 = undefined;
    for (&offsets, 0..) |*offset, step| {
        const box_bytes = step / steps_per_box * rows * swizzle_bytes;
        offset.* = (box_bytes + (step % steps_per_box) * k_step_bytes) >> 4;
    }
    return offsets;
}

pub fn address(lane: u32, column: u32) u32 {
    return (lane << 16) | column;
}

fn checkColumns(comptime columns: u32) void {
    if (columns < 32 or columns > capacity or !std.math.isPowerOfTwo(columns)) {
        @compileError("tcgen05.alloc takes a power of two from 32 to 512 columns");
    }
}

pub fn allocate(
    comptime cta_group: CtaGroup,
    slot: *addrspace(.shared) u32,
    comptime columns: u32,
) void {
    comptime checkColumns(columns);
    asm volatile (std.fmt.comptimePrint(
            "tcgen05.alloc{s}.sync.aligned.shared::cta.b32 [%[slot]], {d};",
            .{ cta_group.text(), columns },
        )
        :
        : [slot] "r" (slot),
        : .{ .memory = true });
}

pub fn relinquishAllocPermit(comptime cta_group: CtaGroup) void {
    const text = comptime "tcgen05.relinquish_alloc_permit" ++ cta_group.text() ++ ".sync.aligned;";
    asm volatile (text ::: .{ .memory = true });
}

pub fn deallocate(comptime cta_group: CtaGroup, base: u32, comptime columns: u32) void {
    comptime checkColumns(columns);
    asm volatile (std.fmt.comptimePrint(
            "tcgen05.dealloc{s}.sync.aligned.b32 %[base], {d};",
            .{ cta_group.text(), columns },
        )
        :
        : [base] "r" (base),
        : .{ .memory = true });
}

pub const LoadShape = enum {
    @"32x32b",
    @"16x256b",

    fn registers(comptime shape: LoadShape, comptime repeat: u32) u32 {
        const per_repeat: u32 = switch (shape) {
            .@"32x32b" => 1,
            .@"16x256b" => 4,
        };
        if (!std.math.isPowerOfTwo(repeat) or repeat * per_repeat > 128) {
            @compileError("tcgen05.ld takes .x1 to .x128 and at most 128 registers");
        }
        return repeat * per_repeat;
    }
};

pub const Pack = enum { none, pack_16b };

/// The backend prints a vector of one element as a bare register, and ptxas expects braces.
fn registerList(comptime operand: []const u8, comptime count: u32) []const u8 {
    return if (count == 1) "{%[" ++ operand ++ "]}" else "%[" ++ operand ++ "]";
}

/// Loads `.shape.x{repeat}` into registers of type `T` (`f32` or `u32`). With `.pack_16b`, each
/// register holds the 16-bit elements of two adjacent columns (PTX ISA 9.7.18.8.2).
pub fn load(
    comptime T: type,
    comptime shape: LoadShape,
    comptime repeat: u32,
    comptime pack: Pack,
    tensor_address: u32,
) @Vector(shape.registers(repeat), T) {
    const text = std.fmt.comptimePrint("tcgen05.ld.sync.aligned.{t}.x{d}{s}.b32 {s}, [%[a]];", .{
        shape,
        repeat,
        if (pack == .pack_16b) ".pack::16b" else "",
        comptime registerList("d", shape.registers(repeat)),
    });
    const Values = @Vector(shape.registers(repeat), T);
    return switch (T) {
        f32 => asm volatile (text
            : [d] "=f" (-> Values),
            : [a] "r" (tensor_address),
            : .{ .memory = true }),
        u32 => asm volatile (text
            : [d] "=r" (-> Values),
            : [a] "r" (tensor_address),
            : .{ .memory = true }),
        else => @compileError("tcgen05.ld fills f32 or u32 registers"),
    };
}

pub fn store(tensor_address: u32, values: anytype) void {
    const count = @typeInfo(@TypeOf(values)).vector.len;
    const text = std.fmt.comptimePrint(
        "tcgen05.st.sync.aligned.32x32b.x{d}.b32 [%[a]], {s};",
        .{ count, comptime registerList("v", count) },
    );
    switch (@typeInfo(@TypeOf(values)).vector.child) {
        f32 => asm volatile (text
            :
            : [a] "r" (tensor_address),
              [v] "f" (values),
            : .{ .memory = true }),
        u32 => asm volatile (text
            :
            : [a] "r" (tensor_address),
              [v] "r" (values),
            : .{ .memory = true }),
        else => @compileError("tcgen05.st takes f32 or u32 vectors"),
    }
}

pub const fence = nvptx.tcgen05.fence;
pub const waitSyncAligned = nvptx.tcgen05.waitSyncAligned;
