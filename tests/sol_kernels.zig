//! Pure-Zig NVPTX Speed-of-Light (SoL) memory bandwidth microbenchmark kernels
//! and L2 cache flush kernel.
//!
//! Compiled to `sol_bw.cubin` targeting `nvptx64-cuda` (`sm_80+ptx90`) so the
//! same binary executes across `sm_80` through `sm_120`.
//!
//! - `sol_read_bw`: streams 128-bit cache-evict loads (`ld.global.cs.v4.u32`,
//!   PTX ISA 9.7.8.8) with 4x grid-stride unrolling and conditional scalar sink
//!   write so loads cannot be dead-code eliminated while write traffic stays ~0.
//! - `sol_write_bw`: streams 128-bit cache-evict stores (`st.global.cs.v4.u32`,
//!   PTX ISA 9.7.8.9) with 4x grid-stride unrolling.
//! - `sol_copy_bw`: streams `ld.global.cs.v4.u32` -> `st.global.cs.v4.u32`
//!   across two buffers (`2 * bytes` total memory traffic).
//! - `sol_l2_flush`: streams 128-bit read-allocate loads (`ld.global.ca.v4.u32`,
//!   PTX ISA 9.7.8.8) over a `>= 2 * L2` buffer to evict prior lines cleanly
//!   without leaving dirty writebacks in L2 before timed benchmark kernels run.

const std = @import("std");
const nvptx = std.nvptx;

const threads: u32 = 256;
const Vec4 = struct { r0: u32, r1: u32, r2: u32, r3: u32 };

inline fn loadGlobalCsV4(addr: u64) Vec4 {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    // PTX ISA 9.7.8.8: `.cs` (cache streaming, evict-first) minimizes L2 pollution
    // so DRAM read bandwidth is measured cleanly.
    asm volatile ("ld.global.cs.v4.u32 {%[r0], %[r1], %[r2], %[r3]}, [%[addr]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [addr] "l" (addr),
        : .{ .memory = true });
    return .{ .r0 = r0, .r1 = r1, .r2 = r2, .r3 = r3 };
}

inline fn storeGlobalV4(addr: u64, v0: u32, v1: u32, v2: u32, v3: u32) void {
    // PTX ISA 9.7.8.9: default write-back coalesced 128-bit store (`.cs` disables
    // write-combining on Ada and under-reports DRAM write bandwidth). Because host
    // buffers are >= max(256 MiB, 4 * L2), stores still stream through DRAM.
    asm volatile ("st.global.v4.u32 [%[addr]], {%[v0], %[v1], %[v2], %[v3]};"
        :
        : [addr] "l" (addr),
          [v0] "r" (v0),
          [v1] "r" (v1),
          [v2] "r" (v2),
          [v3] "r" (v3),
        : .{ .memory = true });
}

inline fn loadGlobalCaV4(addr: u64) Vec4 {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    // PTX ISA 9.7.8.8: `.ca` (cache at all levels) fills L1/L2 with clean lines
    // so reading a `>= 2 * L2` buffer evicts prior benchmark tensors without
    // leaving dirty writebacks in L2.
    asm volatile ("ld.global.ca.v4.u32 {%[r0], %[r1], %[r2], %[r3]}, [%[addr]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [addr] "l" (addr),
        : .{ .memory = true });
    return .{ .r0 = r0, .r1 = r1, .r2 = r2, .r3 = r3 };
}

fn solReadBw(
    src: [*]addrspace(.global) const u8,
    sink: [*]addrspace(.global) u32,
    num_vec4: u64,
) callconv(.{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = threads },
} }) void {
    const base_addr: u64 = @intFromPtr(src);
    const tid: u64 = @workItemId(0);
    const grid_stride: u64 = @as(u64, nvptx.nctaid(0)) * threads * 4;
    var cta_base: u64 = @as(u64, @workGroupId(0)) * threads * 4;
    var acc: u32 = 0;

    while (cta_base + threads * 4 <= num_vec4) : (cta_base += grid_stride) {
        const v_idx = cta_base + tid;
        const v0 = loadGlobalCsV4(base_addr + v_idx * 16);
        const v1 = loadGlobalCsV4(base_addr + (v_idx + threads) * 16);
        const v2 = loadGlobalCsV4(base_addr + (v_idx + threads * 2) * 16);
        const v3 = loadGlobalCsV4(base_addr + (v_idx + threads * 3) * 16);
        acc ^= (v0.r0 +% v0.r1 +% v0.r2 +% v0.r3);
        acc ^= (v1.r0 +% v1.r1 +% v1.r2 +% v1.r3);
        acc ^= (v2.r0 +% v2.r1 +% v2.r2 +% v2.r3);
        acc ^= (v3.r0 +% v3.r1 +% v3.r2 +% v3.r3);
    }
    var idx = cta_base + tid;
    while (idx < num_vec4) : (idx += threads) {
        const v = loadGlobalCsV4(base_addr + idx * 16);
        acc ^= (v.r0 +% v.r1 +% v.r2 +% v.r3);
    }

    if (acc == 0xdeadbeef) {
        sink[@workGroupId(0)] = acc;
    }
}

fn solWriteBw(
    dst: [*]addrspace(.global) u8,
    num_vec4: u64,
    val: u32,
) callconv(.{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = threads },
} }) void {
    const base_addr: u64 = @intFromPtr(dst);
    const tid: u64 = @workItemId(0);
    const grid_stride: u64 = @as(u64, nvptx.nctaid(0)) * threads * 4;
    var cta_base: u64 = @as(u64, @workGroupId(0)) * threads * 4;

    while (cta_base + threads * 4 <= num_vec4) : (cta_base += grid_stride) {
        const v_idx = cta_base + tid;
        storeGlobalV4(base_addr + v_idx * 16, val, val, val, val);
        storeGlobalV4(base_addr + (v_idx + threads) * 16, val, val, val, val);
        storeGlobalV4(base_addr + (v_idx + threads * 2) * 16, val, val, val, val);
        storeGlobalV4(base_addr + (v_idx + threads * 3) * 16, val, val, val, val);
    }
    var idx = cta_base + tid;
    while (idx < num_vec4) : (idx += threads) {
        storeGlobalV4(base_addr + idx * 16, val, val, val, val);
    }
}

fn solCopyBw(
    src: [*]addrspace(.global) const u8,
    dst: [*]addrspace(.global) u8,
    num_vec4: u64,
) callconv(.{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = threads },
} }) void {
    const src_addr: u64 = @intFromPtr(src);
    const dst_addr: u64 = @intFromPtr(dst);
    const tid: u64 = @workItemId(0);
    const grid_stride: u64 = @as(u64, nvptx.nctaid(0)) * threads * 4;
    var cta_base: u64 = @as(u64, @workGroupId(0)) * threads * 4;

    while (cta_base + threads * 4 <= num_vec4) : (cta_base += grid_stride) {
        const v_idx = cta_base + tid;
        const off0 = v_idx * 16;
        const off1 = (v_idx + threads) * 16;
        const off2 = (v_idx + threads * 2) * 16;
        const off3 = (v_idx + threads * 3) * 16;
        const v0 = loadGlobalCsV4(src_addr + off0);
        const v1 = loadGlobalCsV4(src_addr + off1);
        const v2 = loadGlobalCsV4(src_addr + off2);
        const v3 = loadGlobalCsV4(src_addr + off3);
        storeGlobalV4(dst_addr + off0, v0.r0, v0.r1, v0.r2, v0.r3);
        storeGlobalV4(dst_addr + off1, v1.r0, v1.r1, v1.r2, v1.r3);
        storeGlobalV4(dst_addr + off2, v2.r0, v2.r1, v2.r2, v2.r3);
        storeGlobalV4(dst_addr + off3, v3.r0, v3.r1, v3.r2, v3.r3);
    }
    var idx = cta_base + tid;
    while (idx < num_vec4) : (idx += threads) {
        const off = idx * 16;
        const v = loadGlobalCsV4(src_addr + off);
        storeGlobalV4(dst_addr + off, v.r0, v.r1, v.r2, v.r3);
    }
}

fn solL2Flush(
    buf: [*]addrspace(.global) const u8,
    sink: [*]addrspace(.global) u32,
    num_vec4: u64,
) callconv(.{ .nvptx_kernel = .{
    .required_work_group_size = .{ .x = threads },
} }) void {
    const base_addr: u64 = @intFromPtr(buf);
    const tid: u64 = @workItemId(0);
    const grid_stride: u64 = @as(u64, nvptx.nctaid(0)) * threads * 4;
    var cta_base: u64 = @as(u64, @workGroupId(0)) * threads * 4;
    var acc: u32 = 0;

    while (cta_base + threads * 4 <= num_vec4) : (cta_base += grid_stride) {
        const v_idx = cta_base + tid;
        const v0 = loadGlobalCaV4(base_addr + v_idx * 16);
        const v1 = loadGlobalCaV4(base_addr + (v_idx + threads) * 16);
        const v2 = loadGlobalCaV4(base_addr + (v_idx + threads * 2) * 16);
        const v3 = loadGlobalCaV4(base_addr + (v_idx + threads * 3) * 16);
        acc ^= (v0.r0 +% v0.r1 +% v0.r2 +% v0.r3);
        acc ^= (v1.r0 +% v1.r1 +% v1.r2 +% v1.r3);
        acc ^= (v2.r0 +% v2.r1 +% v2.r2 +% v2.r3);
        acc ^= (v3.r0 +% v3.r1 +% v3.r2 +% v3.r3);
    }
    var idx = cta_base + tid;
    while (idx < num_vec4) : (idx += threads) {
        const v = loadGlobalCaV4(base_addr + idx * 16);
        acc ^= (v.r0 +% v.r1 +% v.r2 +% v.r3);
    }

    if (acc == 0xdeadbeef) {
        sink[@workGroupId(0)] = acc;
    }
}

comptime {
    @export(&solReadBw, .{ .name = "sol_read_bw" });
    @export(&solWriteBw, .{ .name = "sol_write_bw" });
    @export(&solCopyBw, .{ .name = "sol_copy_bw" });
    @export(&solL2Flush, .{ .name = "sol_l2_flush" });
}
