//! Streaming global memory load/store helpers (`.cs` L1 evict-first hint, PTX ISA 9.7.10.2).

pub const Words = @Vector(4, u32);
pub const Codes = @Vector(2, u32);

pub inline fn loadWordsCs(ptr: [*]addrspace(.global) const Words, index: u64) Words {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    asm volatile ("ld.global.cs.v4.u32 {%[r0], %[r1], %[r2], %[r3]}, [%[p]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [p] "l" (ptr + index),
        : .{ .memory = true });
    return .{ r0, r1, r2, r3 };
}

pub inline fn storeWordsCs(ptr: [*]addrspace(.global) Words, index: u64, value: Words) void {
    storeWordsCsAddr(@intFromPtr(ptr + index), value);
}

pub inline fn storeWordsCsAddr(address: u64, value: Words) void {
    asm volatile ("st.global.cs.v4.u32 [%[p]], {%[r0], %[r1], %[r2], %[r3]};"
        :
        : [p] "l" (address),
          [r0] "r" (value[0]),
          [r1] "r" (value[1]),
          [r2] "r" (value[2]),
          [r3] "r" (value[3]),
        : .{ .memory = true });
}

pub inline fn storeCodesCs(ptr: [*]addrspace(.global) Codes, index: u64, value: Codes) void {
    storeCodesCsAddr(@intFromPtr(ptr + index), value);
}

pub inline fn storeCodesCsAddr(address: u64, value: Codes) void {
    asm volatile ("st.global.cs.v2.u32 [%[p]], {%[r0], %[r1]};"
        :
        : [p] "l" (address),
          [r0] "r" (value[0]),
          [r1] "r" (value[1]),
        : .{ .memory = true });
}
