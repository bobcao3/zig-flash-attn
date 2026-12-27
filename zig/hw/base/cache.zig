//! Streaming global accesses use .cs. For explicit L2 priority, create a policy once per loop.
const std = @import("std");
const cache = std.nvptx.cache;

pub const Words = @Vector(4, u32);
pub const Codes = @Vector(2, u32);
pub const Policy = cache.CachePolicy;

pub inline fn evictFirst() Policy {
    return cache.createpolicy(.evict_first, null, 1.0);
}

pub inline fn evictLast() Policy {
    return cache.createpolicy(.evict_last, null, 1.0);
}

pub inline fn loadStreaming(ptr: anytype, index: u64, policy: Policy) std.meta.Elem(@TypeOf(ptr)) {
    return cache.loadWithPolicy(.{ .l1_eviction_priority = .no_allocate }, &ptr[index], policy);
}

pub inline fn loadCached(ptr: anytype, index: u64, policy: Policy) std.meta.Elem(@TypeOf(ptr)) {
    return cache.loadWithPolicy(.{ .l1_eviction_priority = .evict_last }, &ptr[index], policy);
}

pub inline fn loadWordsCs(ptr: [*]addrspace(.global) const Words, index: u64) Words {
    return cache.load(.{ .operator = .cache_streaming }, &ptr[index]);
}

pub inline fn storeWordsCs(ptr: [*]addrspace(.global) Words, index: u64, value: Words) void {
    cache.store(.{ .operator = .cache_streaming }, &ptr[index], value);
}

pub inline fn storeWordsCsAddr(address: u64, value: Words) void {
    const ptr: [*]addrspace(.global) Words = @ptrFromInt(address);
    storeWordsCs(ptr, 0, value);
}

pub inline fn storeCodesCs(ptr: [*]addrspace(.global) Codes, index: u64, value: Codes) void {
    cache.store(.{ .operator = .cache_streaming }, &ptr[index], value);
}

pub inline fn storeCodesCsAddr(address: u64, value: Codes) void {
    const ptr: [*]addrspace(.global) Codes = @ptrFromInt(address);
    storeCodesCs(ptr, 0, value);
}
