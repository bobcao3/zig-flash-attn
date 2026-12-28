//! Root ABI compilation unit for `libzigfa.so`.
//! Exports all 20 ops via Apache TVM FFI (`__tvm_ffi_<op>`), PyTorch Stable C ABI
//! (`boxed_zfa_<op>`), AOTInductor direct C shims (`aoti_torch_cuda_zfa_<op>`),
//! ONE generic `zig_op_workspace_bytes` (backed by `Op.outputLayouts`),
//! ONE generic `zig_op_work_counts` (backed by `Op.workCounts`), `zig_last_error`,
//! and device/RNG helpers.

const std = @import("std");
const bind = @import("bind.zig");
const ops_table = @import("ops_table.zig");
const rng = @import("../rng/randn.zig");
const device = @import("../cuda/device.zig");
const registry = @import("../cuda/registry.zig");
const workspace = @import("../cuda/workspace.zig");

const bound_ops = blk: {
    @setEvalBranchQuota(50_000);
    var tuple_types: [ops_table.all_ops.len]type = undefined;
    for (ops_table.all_ops, 0..) |entry, i| {
        tuple_types[i] = type;
        _ = entry;
    }
    var result: @Tuple(&tuple_types) = undefined;
    for (ops_table.all_ops, 0..) |entry, i| {
        result[i] = bind.BindOp("zfa", entry.name, entry.Op);
    }
    break :blk result;
};

comptime {
    _ = bind.ExportRegistry("zfa", bound_ops);
}

export fn zig_set_cubin_dir(path: [*:0]const u8) callconv(.c) c_int {
    return registry.setCubinDir(path);
}

export fn zig_set_workspace(device_id: i32, ptr: u64, bytes: u64) callconv(.c) c_int {
    workspace.set(device_id, ptr, bytes) catch |err| {
        bind.setLastError(@errorName(err).ptr);
        return -1;
    };
    return 0;
}

export fn zig_set_stream_workspace(device_id: i32, stream: ?*anyopaque, ptr: u64, bytes: u64) callconv(.c) c_int {
    workspace.setForStream(device_id, stream, ptr, bytes) catch |err| {
        bind.setLastError(@errorName(err).ptr);
        return -1;
    };
    return 0;
}

export fn zig_clear_stream_workspace(device_id: i32, stream: ?*anyopaque) callconv(.c) c_int {
    workspace.clearForStream(device_id, stream) catch |err| {
        bind.setLastError(@errorName(err).ptr);
        return -1;
    };
    return 0;
}

export fn zig_get_workspace_bytes(device_id: i32, stream: ?*anyopaque) callconv(.c) u64 {
    return workspace.get(device_id, stream).bytes;
}

export fn zig_randn_cpu(
    out_data: ?*anyopaque,
    dtype_code: u8,
    dtype_bits: u8,
    ndim: u32,
    shape: ?[*]const i64,
    key: u64,
    mean: f32,
    std_dev: f32,
) callconv(.c) c_int {
    const dtype: rng.Dtype = if (dtype_code == bind.kDLFloat and dtype_bits == 32)
        .f32
    else if (dtype_code == bind.kDLBfloat and dtype_bits == 16)
        .bf16
    else if (dtype_code == bind.kDLFloat and dtype_bits == 16)
        .f16
    else if (dtype_code == bind.kDLFloat8_e4m3fn and dtype_bits == 8)
        .fp8_e4m3
    else if (dtype_code == bind.kDLFloat8_e5m2 and dtype_bits == 8)
        .fp8_e5m2
    else
        return -1;

    if (ndim > 0 and shape == null) return -2;
    const dims: []const i64 = if (ndim == 0) &.{} else shape.?[0..ndim];
    var count: u64 = 1;
    for (dims) |d| {
        if (d < 0) return -2;
        count = std.math.mul(u64, count, @intCast(d)) catch return -2;
    }
    if (count == 0) return 0;
    const ptr = out_data orelse return -3;
    rng.fillCpu(dtype, @ptrCast(ptr), dims, key, mean, std_dev);
    return 0;
}

export fn zig_device_props(
    device_id: i32,
    out_sm_arch: *u32,
    out_sm_count: *u32,
    out_l2_bytes: *u32,
    out_max_smem_per_sm: *u32,
) callconv(.c) c_int {
    const info = device.getInfo(device_id) catch return -1;
    out_sm_arch.* = info.sm_arch;
    out_sm_count.* = info.sm_count;
    out_l2_bytes.* = info.l2_cache_bytes;
    out_max_smem_per_sm.* = info.max_shared_mem_per_sm;
    return 0;
}
