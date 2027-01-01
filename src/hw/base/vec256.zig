//! Multi-arch 256-bit (32-byte) global loads and stores.
//! On Blackwell (`arch.has_vec256`, PTX 8.8+, `sm_100+`), emits a single
//! `ld.global.*.v8.b32` / `st.global.*.v8.b32` (`LDG.E.*.256` / `STG.E.*.256`) when
//! 32-byte aligned; on earlier architectures or 16-byte-aligned addresses, falls back
//! to two 128-bit `std.nvptx.cache` operations with the same explicit caching qualifiers.

const std = @import("std");
const nvptx = std.nvptx;
const arch = @import("arch.zig");

pub const Chunk = @Vector(4, u32);
pub const Pair = [2]Chunk;

fn loadQualifier(comptime caching: nvptx.cache.LoadCaching) []const u8 {
    return switch (caching) {
        .operator => |operator| switch (operator) {
            .cache_all_levels => ".ca",
            .cache_global_level => ".cg",
            .cache_streaming => ".cs",
            .last_use => ".lu",
            .cache_volatile => ".cv",
        },
        .l1_eviction_priority => |priority| switch (priority) {
            .evict_normal => ".L1::evict_normal",
            .evict_unchanged => ".L1::evict_unchanged",
            .evict_first => ".L1::evict_first",
            .evict_last => ".L1::evict_last",
            .no_allocate => ".L1::no_allocate",
        },
    };
}

fn storeQualifier(comptime caching: nvptx.cache.StoreCaching) []const u8 {
    return switch (caching) {
        .operator => |operator| switch (operator) {
            .write_back => ".wb",
            .cache_global_level => ".cg",
            .cache_streaming => ".cs",
            .write_through => ".wt",
        },
        .l1_eviction_priority => |priority| switch (priority) {
            .evict_normal => ".L1::evict_normal",
            .evict_unchanged => ".L1::evict_unchanged",
            .evict_first => ".L1::evict_first",
            .evict_last => ".L1::evict_last",
            .no_allocate => ".L1::no_allocate",
        },
    };
}

/// Rejects `.lu` and `.cv` cache operators that are illegal on `ld.global.nc` (PTX ISA 9.7.8.8).
fn validateNonCoherentCaching(comptime caching: nvptx.cache.LoadCaching) void {
    switch (caching) {
        .operator => |operator| switch (operator) {
            .cache_all_levels, .cache_global_level, .cache_streaming => {},
            .last_use, .cache_volatile => @compileError(
                "ld.global.nc does not support cache operator ." ++ @tagName(operator),
            ),
        },
        .l1_eviction_priority => {},
    }
}

inline fn loadV8(
    comptime non_coherent: bool,
    comptime caching: nvptx.cache.LoadCaching,
    ptr: [*]addrspace(.global) const Chunk,
) Pair {
    if (non_coherent) comptime validateNonCoherentCaching(caching);
    const nc = if (non_coherent) ".nc" else "";
    const text = comptime "ld.global" ++ nc ++ loadQualifier(caching) ++
        ".v8.b32 {%[d0], %[d1], %[d2], %[d3], %[d4], %[d5], %[d6], %[d7]}, [%[a]];";
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    var r4: u32 = undefined;
    var r5: u32 = undefined;
    var r6: u32 = undefined;
    var r7: u32 = undefined;
    asm volatile (text
        : [d0] "=r" (r0),
          [d1] "=r" (r1),
          [d2] "=r" (r2),
          [d3] "=r" (r3),
          [d4] "=r" (r4),
          [d5] "=r" (r5),
          [d6] "=r" (r6),
          [d7] "=r" (r7),
        : [a] "l" (@intFromPtr(ptr)),
        : .{ .memory = true });
    return .{ .{ r0, r1, r2, r3 }, .{ r4, r5, r6, r7 } };
}

inline fn loadV8WithPolicy(
    comptime non_coherent: bool,
    comptime caching: nvptx.cache.LoadCaching,
    ptr: [*]addrspace(.global) const Chunk,
    policy: nvptx.cache.CachePolicy,
) Pair {
    if (non_coherent) comptime validateNonCoherentCaching(caching);
    const nc = if (non_coherent) ".nc" else "";
    const text = comptime "ld.global" ++ nc ++ loadQualifier(caching) ++
        ".L2::cache_hint.v8.b32 {%[d0], %[d1], %[d2], %[d3], %[d4], %[d5], %[d6], %[d7]}, [%[a]], %[policy];";
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    var r4: u32 = undefined;
    var r5: u32 = undefined;
    var r6: u32 = undefined;
    var r7: u32 = undefined;
    asm volatile (text
        : [d0] "=r" (r0),
          [d1] "=r" (r1),
          [d2] "=r" (r2),
          [d3] "=r" (r3),
          [d4] "=r" (r4),
          [d5] "=r" (r5),
          [d6] "=r" (r6),
          [d7] "=r" (r7),
        : [a] "l" (@intFromPtr(ptr)),
          [policy] "l" (@backingInt(policy)),
        : .{ .memory = true });
    return .{ .{ r0, r1, r2, r3 }, .{ r4, r5, r6, r7 } };
}

inline fn storeV8(
    comptime caching: nvptx.cache.StoreCaching,
    ptr: [*]addrspace(.global) Chunk,
    value: Pair,
) void {
    const text = comptime "st.global" ++ storeQualifier(caching) ++
        ".v8.b32 [%[a]], {%[v0], %[v1], %[v2], %[v3], %[v4], %[v5], %[v6], %[v7]};";
    asm volatile (text
        :
        : [a] "l" (@intFromPtr(ptr)),
          [v0] "r" (value[0][0]),
          [v1] "r" (value[0][1]),
          [v2] "r" (value[0][2]),
          [v3] "r" (value[0][3]),
          [v4] "r" (value[1][0]),
          [v5] "r" (value[1][1]),
          [v6] "r" (value[1][2]),
          [v7] "r" (value[1][3]),
        : .{ .memory = true });
}

inline fn loadNonCoherentV4WithPolicy(
    comptime caching: nvptx.cache.LoadCaching,
    ptr: *addrspace(.global) const Chunk,
    policy: nvptx.cache.CachePolicy,
) Chunk {
    comptime validateNonCoherentCaching(caching);
    const text = comptime "ld.global.nc" ++ loadQualifier(caching) ++
        ".L2::cache_hint.v4.b32 {%[d0], %[d1], %[d2], %[d3]}, [%[a]], %[policy];";
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    asm volatile (text
        : [d0] "=r" (r0),
          [d1] "=r" (r1),
          [d2] "=r" (r2),
          [d3] "=r" (r3),
        : [a] "l" (@intFromPtr(ptr)),
          [policy] "l" (@backingInt(policy)),
        : .{ .memory = true });
    return .{ r0, r1, r2, r3 };
}

fn nonCoherentQualifier(comptime operator: nvptx.cache.NonCoherentOperator) []const u8 {
    return switch (operator) {
        .cache_all_levels => ".ca",
        .cache_global_level => ".cg",
        .cache_streaming => ".cs",
    };
}

inline fn loadNonCoherentV8(
    comptime operator: nvptx.cache.NonCoherentOperator,
    ptr: [*]addrspace(.global) const Chunk,
) Pair {
    const text = comptime "ld.global.nc" ++ nonCoherentQualifier(operator) ++
        ".v8.b32 {%[d0], %[d1], %[d2], %[d3], %[d4], %[d5], %[d6], %[d7]}, [%[a]];";
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    var r4: u32 = undefined;
    var r5: u32 = undefined;
    var r6: u32 = undefined;
    var r7: u32 = undefined;
    asm volatile (text
        : [d0] "=r" (r0),
          [d1] "=r" (r1),
          [d2] "=r" (r2),
          [d3] "=r" (r3),
          [d4] "=r" (r4),
          [d5] "=r" (r5),
          [d6] "=r" (r6),
          [d7] "=r" (r7),
        : [a] "l" (@intFromPtr(ptr)),
        : .{ .memory = true });
    return .{ .{ r0, r1, r2, r3 }, .{ r4, r5, r6, r7 } };
}

pub inline fn load(
    comptime caching: nvptx.cache.LoadCaching,
    ptr: [*]addrspace(.global) const Chunk,
    aligned32: bool,
) Pair {
    if (comptime arch.has_vec256) {
        if (aligned32) return loadV8(false, caching, ptr);
    }
    return .{
        nvptx.cache.load(caching, &ptr[0]),
        nvptx.cache.load(caching, &ptr[1]),
    };
}

pub inline fn loadWithPolicy(
    comptime caching: nvptx.cache.LoadCaching,
    ptr: [*]addrspace(.global) const Chunk,
    policy: nvptx.cache.CachePolicy,
    aligned32: bool,
) Pair {
    if (comptime arch.has_vec256) {
        if (aligned32) return loadV8WithPolicy(false, caching, ptr, policy);
    }
    return .{
        nvptx.cache.loadWithPolicy(caching, &ptr[0], policy),
        nvptx.cache.loadWithPolicy(caching, &ptr[1], policy),
    };
}

pub inline fn loadNonCoherent(
    comptime operator: nvptx.cache.NonCoherentOperator,
    ptr: [*]addrspace(.global) const Chunk,
    aligned32: bool,
) Pair {
    if (comptime arch.has_vec256) {
        if (aligned32) return loadNonCoherentV8(operator, ptr);
    }
    return .{
        nvptx.cache.loadNonCoherent(operator, &ptr[0]),
        nvptx.cache.loadNonCoherent(operator, &ptr[1]),
    };
}

pub inline fn loadNonCoherentWithPolicy(
    comptime caching: nvptx.cache.LoadCaching,
    ptr: [*]addrspace(.global) const Chunk,
    policy: nvptx.cache.CachePolicy,
    aligned32: bool,
) Pair {
    comptime validateNonCoherentCaching(caching);
    if (comptime arch.has_vec256) {
        if (aligned32) return loadV8WithPolicy(true, caching, ptr, policy);
    }
    return .{
        loadNonCoherentV4WithPolicy(caching, &ptr[0], policy),
        loadNonCoherentV4WithPolicy(caching, &ptr[1], policy),
    };
}

pub inline fn store(
    comptime caching: nvptx.cache.StoreCaching,
    ptr: [*]addrspace(.global) Chunk,
    value: Pair,
    aligned32: bool,
) void {
    if (comptime arch.has_vec256) {
        if (aligned32) {
            storeV8(caching, ptr, value);
            return;
        }
    }
    nvptx.cache.store(caching, &ptr[0], value[0]);
    nvptx.cache.store(caching, &ptr[1], value[1]);
}
