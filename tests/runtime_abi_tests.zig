//! Behavioral, ABI/FFI, fixed-capacity table, and oracle boundary tests for `host.runtime`
//! and `ref_compare`. Imported by `tests/host_tests.zig`.

const std = @import("std");
const host = @import("host");
const tl = host.layout;
const bind = host.bind;
const cases = @import("cases_index");
const dump_json = @import("dump_json.zig");
const ref_compare = @import("ref_compare.zig");
const hash_keys = @import("hash_keys.zig");
const DeviceInfo = tl.DeviceInfo;

fn makeDL(
    addr: u64,
    et: tl.ElementType,
    shape: ?[]i64,
    strides: ?[]i64,
    dev_type: i32,
    dev_id: i32,
    byte_offset: u64,
) tl.DLTensor {
    return .{
        .data = if (addr == 0) null else @ptrFromInt(addr),
        .device = .{ .device_type = dev_type, .device_id = dev_id },
        .ndim = if (shape) |s| @intCast(s.len) else 0,
        .dtype = et.toDL(),
        .shape = if (shape) |s| s.ptr else null,
        .strides = if (strides) |st| st.ptr else null,
        .byte_offset = byte_offset,
    };
}

fn makeOutBuf(
    dims: []const u64,
    et: tl.ElementType,
    rule: tl.StrideRule,
    role: tl.BufferRole,
) tl.HostLayoutEvaluator.OutputBuffer {
    var ob: tl.HostLayoutEvaluator.OutputBuffer = .{
        .role = role,
        .stride_rule = rule,
        .element_type = et,
        .ndim = @intCast(dims.len),
    };
    for (dims, 0..) |d, i| ob.shape[i] = d;
    return ob;
}

test "DLTensor arithmetic, contiguity, and OutputBuffer.validateDL cover all six stride rules and overflow edges" {
    // 1. DLTensor.checkedNumel / checkedNbytes / checkedAddr / isContiguous negative & overflow boundaries.
    var neg_dim = [_]i64{ 4, -2 };
    const dl_neg_dim = makeDL(0x10000, .f32, &neg_dim, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidShape, dl_neg_dim.checkedNumel());
    try std.testing.expectError(error.InvalidShape, dl_neg_dim.checkedNbytes());
    try std.testing.expect(!dl_neg_dim.isContiguous());

    var null_shape_dl = makeDL(0x10000, .f32, null, null, tl.kDLCUDA, 0, 0);
    null_shape_dl.ndim = 2;
    try std.testing.expectError(error.InvalidShape, null_shape_dl.checkedNumel());
    try std.testing.expect(!null_shape_dl.isContiguous());

    var neg_ndim_dl = makeDL(0x10000, .f32, null, null, tl.kDLCUDA, 0, 0);
    neg_ndim_dl.ndim = -1;
    try std.testing.expectError(error.InvalidRank, neg_ndim_dl.checkedNumel());
    try std.testing.expect(!neg_ndim_dl.isContiguous());

    var huge_shape = [_]i64{ std.math.maxInt(i64) / 2, 8 };
    const dl_mul_ovf = makeDL(0x10000, .f32, &huge_shape, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.ShapeOverflow, dl_mul_ovf.checkedNumel());

    var byte_ovf_shape = [_]i64{ std.math.maxInt(i64) / 2, 1 };
    const dl_nbytes_ovf = makeDL(0x10000, .i64, &byte_ovf_shape, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.ShapeOverflow, dl_nbytes_ovf.checkedNbytes());

    var sh2 = [_]i64{ 4, 8 };
    var neg_st = [_]i64{ 8, -1 };
    const dl_neg_st = makeDL(0x10000, .bf16, &sh2, &neg_st, tl.kDLCUDA, 0, 0);
    try std.testing.expect(!dl_neg_st.isContiguous());

    var huge_st_shape = [_]i64{ 3, std.math.maxInt(i64) / 2 };
    var huge_st = [_]i64{ std.math.maxInt(i64) / 2, 1 };
    const dl_contig_ovf = makeDL(0x10000, .u8, &huge_st_shape, &huge_st, tl.kDLCUDA, 0, 0);
    try std.testing.expect(!dl_contig_ovf.isContiguous());

    // Negative stride with zero dim must still be rejected by isContiguous().
    var zero_neg_sh = [_]i64{ 0, 4 };
    var zero_neg_st = [_]i64{ -1, 1 };
    const dl_zero_neg_st = makeDL(0x10000, .u8, &zero_neg_sh, &zero_neg_st, tl.kDLCUDA, 0, 0);
    try std.testing.expect(!dl_zero_neg_st.isContiguous());

    const dl_addr_ok = makeDL(0x10000, .f32, &sh2, null, tl.kDLCUDA, 0, 64);
    try std.testing.expectEqual(@as(u64, 0x10040), try dl_addr_ok.checkedAddr());
    const dl_addr_ovf = makeDL(0x10000, .f32, &sh2, null, tl.kDLCUDA, 0, std.math.maxInt(u64) - 0x100);
    try std.testing.expectError(error.AddressOverflow, dl_addr_ovf.checkedAddr());

    // OutputBuffer.allocBytes checked overflow specifically on custom strides (numel == 4 is tiny).
    var custom_ob = makeOutBuf(&.{ 2, 2 }, .f32, .row_major_strided, .output);
    custom_ob.has_custom_strides = true;
    custom_ob.strides[0] = std.math.maxInt(u64) / 2;
    custom_ob.strides[1] = 1;
    try std.testing.expectError(error.ShapeOverflow, custom_ob.allocBytes());

    // 2. .contiguous rule + e8m0 <-> u8 compatibility + device/null/overflow checks.
    const ob_contig = makeOutBuf(&.{ 4, 8 }, .e8m0, .contiguous, .output);
    var st_contig = [_]i64{ 8, 1 };
    var st_gap = [_]i64{ 16, 1 };
    const dl_u8_ok = makeDL(0x20000, .u8, &sh2, &st_contig, tl.kDLCUDA, 0, 0);
    try ob_contig.validateDL(&dl_u8_ok);
    const dl_u8_gap = makeDL(0x20000, .u8, &sh2, &st_gap, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.ExpectedContiguous, ob_contig.validateDL(&dl_u8_gap));
    const dl_wrong_et = makeDL(0x20000, .bf16, &sh2, &st_contig, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidDtype, ob_contig.validateDL(&dl_wrong_et));
    var dl_bad_lanes = dl_u8_ok;
    dl_bad_lanes.dtype.lanes = 2;
    try std.testing.expectError(error.UnsupportedDtype, ob_contig.validateDL(&dl_bad_lanes));
    const dl_cpu = makeDL(0x20000, .u8, &sh2, &st_contig, tl.kDLCPU, 0, 0);
    try std.testing.expectError(error.ExpectedCudaTensor, ob_contig.validateDL(&dl_cpu));
    const dl_dev1 = makeDL(0x20000, .u8, &sh2, &st_contig, tl.kDLCUDA, 1, 0);
    try std.testing.expectError(error.DeviceMismatch, ob_contig.validateDL(&dl_dev1));
    const dl_null = makeDL(0, .u8, &sh2, &st_contig, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.NullPointer, ob_contig.validateDL(&dl_null));
    const dl_ovf_contig = makeDL(0x20000, .u8, &sh2, &st_contig, tl.kDLCUDA, 0, std.math.maxInt(u64) - 0x10);
    try std.testing.expectError(error.AddressOverflow, ob_contig.validateDL(&dl_ovf_contig));
    const dl_neg_st_u8 = makeDL(0x20000, .u8, &sh2, &neg_st, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidStride, ob_contig.validateDL(&dl_neg_st_u8));

    // Zero-element output permits null data pointer for both .contiguous and .row_major_strided.
    const ob_zero = makeOutBuf(&.{ 0, 8 }, .bf16, .contiguous, .output);
    var sh_zero = [_]i64{ 0, 8 };
    const dl_zero_null = makeDL(0, .bf16, &sh_zero, null, tl.kDLCUDA, 0, 0);
    try ob_zero.validateDL(&dl_zero_null);
    const ob_zero_rms = makeOutBuf(&.{ 2, 0, 8 }, .bf16, .row_major_strided, .output);
    var sh_zero_rms = [_]i64{ 2, 0, 8 };
    var st_zero_rms = [_]i64{ 0, 0, 1 };
    const dl_zero_rms = makeDL(0, .bf16, &sh_zero_rms, &st_zero_rms, tl.kDLCUDA, 0, 0);
    try ob_zero_rms.validateDL(&dl_zero_rms);

    // 3. .row_major_strided (3D): allows padded penultimate stride, rejects inner stride != 1, broken outer stride, or span overflow.
    const ob_rms = makeOutBuf(&.{ 2, 4, 8 }, .bf16, .row_major_strided, .output);
    var sh3 = [_]i64{ 2, 4, 8 };
    var st3_padded = [_]i64{ 4 * 16, 16, 1 };
    var st3_bad_inner = [_]i64{ 4 * 16, 16, 2 };
    var st3_bad_outer = [_]i64{ 4 * 16 + 8, 16, 1 };
    var st3_overlap = [_]i64{ 4 * 4, 4, 1 };
    const dl_rms_ok = makeDL(0x20000, .bf16, &sh3, &st3_padded, tl.kDLCUDA, 0, 0);
    try ob_rms.validateDL(&dl_rms_ok);
    const dl_rms_bad_inner = makeDL(0x20000, .bf16, &sh3, &st3_bad_inner, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidStride, ob_rms.validateDL(&dl_rms_bad_inner));
    const dl_rms_bad_outer = makeDL(0x20000, .bf16, &sh3, &st3_bad_outer, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.ExpectedContiguous, ob_rms.validateDL(&dl_rms_bad_outer));
    const dl_rms_overlap = makeDL(0x20000, .bf16, &sh3, &st3_overlap, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidStride, ob_rms.validateDL(&dl_rms_overlap));
    // Strided output whose physical span overflows u64 even though logical nbytes (128B) fits.
    const dl_rms_span_ovf = makeDL(0x20000, .bf16, &sh3, &st3_padded, tl.kDLCUDA, 0, std.math.maxInt(u64) - 0x20000 - 150);
    try std.testing.expectError(error.AddressOverflow, ob_rms.validateDL(&dl_rms_span_ovf));

    // .row_major_strided across singleton middle axis: zero outer stride aliases rows; non-collapsible 4D gap rejected.
    const ob_rms_sing = makeOutBuf(&.{ 2, 1, 8 }, .bf16, .row_major_strided, .output);
    var sh3_sing = [_]i64{ 2, 1, 8 };
    var st3_sing_alias = [_]i64{ 0, 0, 1 };
    var st3_sing_ok = [_]i64{ 16, 0, 1 };
    const dl_rms_sing_alias = makeDL(0x20000, .bf16, &sh3_sing, &st3_sing_alias, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidStride, ob_rms_sing.validateDL(&dl_rms_sing_alias));
    const dl_rms_sing_ok = makeDL(0x20000, .bf16, &sh3_sing, &st3_sing_ok, tl.kDLCUDA, 0, 0);
    try ob_rms_sing.validateDL(&dl_rms_sing_ok);
    const ob_rms_4d = makeOutBuf(&.{ 2, 1, 2, 8 }, .bf16, .row_major_strided, .output);
    var sh4_sing = [_]i64{ 2, 1, 2, 8 };
    var st4_gap = [_]i64{ 48, 0, 16, 1 };
    const dl_rms_4d_gap = makeDL(0x20000, .bf16, &sh4_sing, &st4_gap, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.ExpectedContiguous, ob_rms_4d.validateDL(&dl_rms_4d_gap));

    // 4. .col_major_2d: stride(0) == 1, stride(1) >= rows.
    const ob_col = makeOutBuf(&.{ 4, 8 }, .f32, .col_major_2d, .output);
    var st_col_ok = [_]i64{ 1, 6 };
    var st_col_bad0 = [_]i64{ 2, 8 };
    var st_col_bad1 = [_]i64{ 1, 3 };
    const dl_col_ok = makeDL(0x20000, .f32, &sh2, &st_col_ok, tl.kDLCUDA, 0, 0);
    try ob_col.validateDL(&dl_col_ok);
    const dl_col_bad0 = makeDL(0x20000, .f32, &sh2, &st_col_bad0, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidStride, ob_col.validateDL(&dl_col_bad0));
    const dl_col_bad1 = makeDL(0x20000, .f32, &sh2, &st_col_bad1, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidStride, ob_col.validateDL(&dl_col_bad1));

    // 5. .last_axis_contiguous: accepts non-overlapping outer gaps/transposes, rejects stride(last) != 1 or overlapping writable axes.
    const ob_lac = makeOutBuf(&.{ 2, 4, 8 }, .bf16, .last_axis_contiguous, .output);
    const dl_lac_ok = makeDL(0x20000, .bf16, &sh3, &st3_bad_outer, tl.kDLCUDA, 0, 0);
    try ob_lac.validateDL(&dl_lac_ok);
    const dl_lac_bad = makeDL(0x20000, .bf16, &sh3, &st3_bad_inner, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidStride, ob_lac.validateDL(&dl_lac_bad));
    const ob_lac_4d = makeOutBuf(&.{ 1, 128, 8, 128 }, .bf16, .last_axis_contiguous, .output);
    var sh_attn = [_]i64{ 1, 128, 8, 128 };
    var st_attn_zero_seq = [_]i64{ 0, 0, 128, 1 };
    var st_attn_bhsd = [_]i64{ 128 * 8 * 128, 128, 128 * 128, 1 };
    const dl_lac_zero_seq = makeDL(0x20000, .bf16, &sh_attn, &st_attn_zero_seq, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidStride, ob_lac_4d.validateDL(&dl_lac_zero_seq));
    const dl_lac_bhsd = makeDL(0x20000, .bf16, &sh_attn, &st_attn_bhsd, tl.kDLCUDA, 0, 0);
    try ob_lac_4d.validateDL(&dl_lac_bhsd);

    // 6. .trailing_singleton_or_1d: accepts contiguous [M], [M, 1], [B, S, 1]; rejects strided 1D/2D and negative dims.
    const ob_ts = makeOutBuf(&.{ 2, 8, 1 }, .f32, .trailing_singleton_or_1d, .output);
    var sh1_16 = [_]i64{16};
    var st1_ok = [_]i64{1};
    var st1_strided = [_]i64{2};
    var sh2_16x1 = [_]i64{ 16, 1 };
    var st2_16x1_ok = [_]i64{ 1, 1 };
    var st2_16x1_strided = [_]i64{ 2, 1 };
    var sh3_ts = [_]i64{ 2, 8, 1 };
    var st3_ts_ok = [_]i64{ 8, 1, 1 };
    var sh3_ts_bad = [_]i64{ 2, 4, 2 };
    const dl_ts_1d_ok = makeDL(0x20000, .f32, &sh1_16, &st1_ok, tl.kDLCUDA, 0, 0);
    try ob_ts.validateDL(&dl_ts_1d_ok);
    const dl_ts_1d_strided = makeDL(0x20000, .f32, &sh1_16, &st1_strided, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.ExpectedContiguous, ob_ts.validateDL(&dl_ts_1d_strided));
    const dl_ts_2d_ok = makeDL(0x20000, .f32, &sh2_16x1, &st2_16x1_ok, tl.kDLCUDA, 0, 0);
    try ob_ts.validateDL(&dl_ts_2d_ok);
    const dl_ts_2d_strided = makeDL(0x20000, .f32, &sh2_16x1, &st2_16x1_strided, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.ExpectedContiguous, ob_ts.validateDL(&dl_ts_2d_strided));
    const dl_ts_3d_ok = makeDL(0x20000, .f32, &sh3_ts, &st3_ts_ok, tl.kDLCUDA, 0, 0);
    try ob_ts.validateDL(&dl_ts_3d_ok);
    const dl_ts_3d_bad = makeDL(0x20000, .f32, &sh3_ts_bad, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.ShapeMismatch, ob_ts.validateDL(&dl_ts_3d_bad));
    const dl_ts_neg = makeDL(0x20000, .f32, &neg_dim, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidShape, ob_ts.validateDL(&dl_ts_neg));
    const dl_ts_r0 = makeDL(0x20000, .f32, null, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidRank, ob_ts.validateDL(&dl_ts_r0));
    const dl_ts_ovf = makeDL(0x20000, .f32, &sh1_16, &st1_ok, tl.kDLCUDA, 0, std.math.maxInt(u64) - 4);
    try std.testing.expectError(error.AddressOverflow, ob_ts.validateDL(&dl_ts_ovf));

    // 7. .byte_capacity_at_least / .workspace: capacity, contiguity, zero-byte null, and address overflow.
    const ob_ws = makeOutBuf(&.{1024}, .u8, .byte_capacity_at_least, .workspace);
    var ws_sh_ok = [_]i64{1024};
    var ws_sh_small = [_]i64{1023};
    var ws_sh_2d = [_]i64{ 4, 256 };
    var ws_st_gap = [_]i64{ 512, 1 };
    const dl_ws_ok = makeDL(0x30000, .u8, &ws_sh_ok, null, tl.kDLCUDA, 0, 0);
    try ob_ws.validateDL(&dl_ws_ok);
    const dl_ws_small = makeDL(0x30000, .u8, &ws_sh_small, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.WorkspaceTooSmall, ob_ws.validateDL(&dl_ws_small));
    const dl_ws_gap = makeDL(0x30000, .u8, &ws_sh_2d, &ws_st_gap, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.ExpectedContiguous, ob_ws.validateDL(&dl_ws_gap));
    const dl_ws_null = makeDL(0, .u8, &ws_sh_ok, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.NullPointer, ob_ws.validateDL(&dl_ws_null));
    const dl_ws_ovf = makeDL(0x30000, .u8, &ws_sh_ok, null, tl.kDLCUDA, 0, std.math.maxInt(u64) - 8);
    try std.testing.expectError(error.AddressOverflow, ob_ws.validateDL(&dl_ws_ovf));
    const dl_ws_span_ovf = makeDL(std.math.maxInt(u64) - 512, .u8, &ws_sh_ok, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.AddressOverflow, ob_ws.validateDL(&dl_ws_span_ovf));
    var dl_ws_lanes = dl_ws_ok;
    dl_ws_lanes.dtype.lanes = 2;
    try std.testing.expectError(error.UnsupportedDtype, ob_ws.validateDL(&dl_ws_lanes));
    const ob_ws_zero = makeOutBuf(&.{0}, .u8, .byte_capacity_at_least, .workspace);
    const dl_ws_zero_null = makeDL(0, .u8, &ws_sh_small, null, tl.kDLCUDA, 0, 0);
    try ob_ws_zero.validateDL(&dl_ws_zero_null);
}

test "bind.tvmFfi and abiWorkCounts reject malformed arguments, trailing stream tags, and bad enums" {
    const RandnBind = bind.BindOp("zfa", "randn", host.ops.elementwise.randn);
    const QuantBind = bind.BindOp("zfa", "quantize_fp8", host.ops.quantize.quantize_fp8);
    const GluBind = bind.BindOp("zfa", "glu_quantize", host.ops.activations.glu_quantize);

    const canary: f32 = -777.5;
    var cpu_buf: [8]f32 = @splat(canary);
    var sh = [_]i64{8};
    var dl_cpu = makeDL(@intFromPtr(&cpu_buf), .f32, &sh, null, tl.kDLCPU, 0, 0);
    var res: bind.TVMFFIAny = .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };

    // Int->float coercion and trailing kTVMFFINone / kTVMFFIOpaquePtr stream args are accepted.
    var valid_none_stream = [_]bind.TVMFFIAny{
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &dl_cpu } },
        .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = 99 } },
        .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = 0 } },
        .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = 1 } },
        .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } },
    };
    try std.testing.expectEqual(@as(c_int, 0), RandnBind.tvmFfi(null, &valid_none_stream, 5, &res));
    for (cpu_buf) |v| {
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(v != canary);
    }

    var work: tl.WorkCounts = undefined;
    try std.testing.expectEqual(@as(c_int, 0), RandnBind.abiWorkCounts(&valid_none_stream, 4, &work));
    try std.testing.expectEqual(@as(u64, @sizeOf(@TypeOf(cpu_buf))), work.write_bytes);

    // Malformed trailing stream arg (int instead of opaque ptr or None) -> ExpectedStream on both tvmFfi and abiWorkCounts.
    var bad_stream = valid_none_stream;
    bad_stream[4] = .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = 42 } };
    try std.testing.expectEqual(@as(c_int, -1), RandnBind.tvmFfi(null, &bad_stream, 5, &res));
    try std.testing.expectEqualStrings("ExpectedStream", std.mem.span(bind.lastError()));
    const sentinel_work: tl.WorkCounts = .{ .flop_count = 777, .read_bytes = 888, .write_bytes = 999, .compute_unit = .fp8_tensor_core };
    work = sentinel_work;
    try std.testing.expectEqual(@as(c_int, -1), RandnBind.abiWorkCounts(&bad_stream, 5, &work));
    try std.testing.expectEqualStrings("ExpectedStream", std.mem.span(bind.lastError()));
    try std.testing.expectEqual(sentinel_work, work);

    // Negative tensor ndim rejected before Op.workCounts and leaves out_work untouched.
    var bad_ndim_dl = dl_cpu;
    bad_ndim_dl.ndim = -1;
    var bad_ndim_args = valid_none_stream;
    bad_ndim_args[0].payload.v_ptr = &bad_ndim_dl;
    work = sentinel_work;
    try std.testing.expectEqual(@as(c_int, -1), RandnBind.abiWorkCounts(&bad_ndim_args, 4, &work));
    try std.testing.expectEqualStrings("InvalidRank", std.mem.span(bind.lastError()));
    try std.testing.expectEqual(sentinel_work, work);

    // Operator-specific rank and FLOP-overflow metadata in abiWorkCounts return -1 and preserve out_work canary.
    {
        const ConvBind = bind.BindOp("zfa", "conv2d_varlen", host.ops.conv.conv2d_varlen);
        const MoeCombineBind = bind.BindOp("zfa", "combine_tokens_bf16", host.ops.moe.combine_tokens_bf16);
        const AttnFwdBind = bind.BindOp("zfa", "attn_fwd", host.ops.attn.attn_fwd);
        var r1_sh = [_]i64{8};
        var r2_sh = [_]i64{ 4, 8 };
        var r1_dl = makeDL(0x10000, .bf16, &r1_sh, null, tl.kDLCUDA, 0, 0);
        var r2_dl = makeDL(0x20000, .bf16, &r2_sh, null, tl.kDLCUDA, 0, 0);
        var i32_dl = makeDL(0x30000, .i32, &r1_sh, null, tl.kDLCUDA, 0, 0);
        var f32_dl = makeDL(0x40000, .f32, &r1_sh, null, tl.kDLCUDA, 0, 0);
        const dl_any = struct {
            fn ptr(d: *tl.DLTensor) bind.TVMFFIAny {
                return .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = d } };
            }
            fn none() bind.TVMFFIAny {
                return .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
            }
            fn int(v: i64) bind.TVMFFIAny {
                return .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = v } };
            }
            fn flt(v: f64) bind.TVMFFIAny {
                return .{ .type_index = bind.kTVMFFIFloat, .zero_padding = 0, .payload = .{ .v_float64 = v } };
            }
        };
        // Rank-1 weight on conv2d_varlen -> InvalidRank (no panic on weight.dim(1)).
        const conv_args = [_]bind.TVMFFIAny{
            dl_any.ptr(&r2_dl), dl_any.ptr(&r1_dl), dl_any.none(),      dl_any.ptr(&i32_dl),
            dl_any.int(3),      dl_any.int(0),      dl_any.int(1),      dl_any.int(0),
            dl_any.int(1),      dl_any.int(0),      dl_any.int(4),      dl_any.int(1),
            dl_any.int(0),      dl_any.int(0),      dl_any.ptr(&r2_dl), dl_any.none(),
        };
        work = sentinel_work;
        try std.testing.expectEqual(@as(c_int, -1), ConvBind.abiWorkCounts(&conv_args, conv_args.len, &work));
        try std.testing.expectEqualStrings("InvalidRank", std.mem.span(bind.lastError()));
        try std.testing.expectEqual(sentinel_work, work);

        // Rank-1 y on combine_tokens_bf16 -> InvalidRank (no panic on y.dim(1)).
        const comb_args = [_]bind.TVMFFIAny{
            dl_any.ptr(&r1_dl), dl_any.ptr(&i32_dl), dl_any.ptr(&i32_dl), dl_any.ptr(&f32_dl),
            dl_any.int(2),      dl_any.ptr(&r2_dl),
        };
        work = sentinel_work;
        try std.testing.expectEqual(@as(c_int, -1), MoeCombineBind.abiWorkCounts(&comb_args, comb_args.len, &work));
        try std.testing.expectEqualStrings("InvalidRank", std.mem.span(bind.lastError()));
        try std.testing.expectEqual(sentinel_work, work);

        // Attention shape B=H=1, Sq=Sk=2^28, D=64 has valid tensor nbytes (32 GiB) but overflows 4*B*H*Sq*Sk*D -> ShapeOverflow.
        var big_q_sh = [_]i64{ 1, 1 << 28, 1, 64 };
        var big_lse_sh = [_]i64{ 1, 1, 1 << 28 };
        var big_q_dl = makeDL(0x10000, .bf16, &big_q_sh, null, tl.kDLCUDA, 0, 0);
        var big_lse_dl = makeDL(0x20000, .f32, &big_lse_sh, null, tl.kDLCUDA, 0, 0);
        const attn_args = [_]bind.TVMFFIAny{
            dl_any.ptr(&big_q_dl), dl_any.ptr(&big_q_dl), dl_any.ptr(&big_q_dl), dl_any.none(),
            dl_any.none(),         dl_any.int(1 << 28),   dl_any.int(1 << 28),   dl_any.flt(0.125),
            dl_any.int(-1),        dl_any.int(-1),        dl_any.ptr(&big_q_dl), dl_any.ptr(&big_lse_dl),
            dl_any.none(),
        };
        work = sentinel_work;
        try std.testing.expectEqual(@as(c_int, -1), AttnFwdBind.abiWorkCounts(&attn_args, attn_args.len, &work));
        try std.testing.expectEqualStrings("ShapeOverflow", std.mem.span(bind.lastError()));
        try std.testing.expectEqual(sentinel_work, work);

        // Rank-3 attention with malformed rank-2 cu_seqlens_q -> InvalidRank + canary preserved (fwd & bwd).
        const AttnBwdBind = bind.BindOp("zfa", "attn_bwd", host.ops.attn.attn_bwd);
        const ShuffleBind = bind.BindOp("zfa", "pixel_shuffle_varlen", host.ops.conv.pixel_shuffle_varlen);
        const UnshuffleBind = bind.BindOp("zfa", "pixel_unshuffle_varlen", host.ops.conv.pixel_unshuffle_varlen);
        var r3_sh = [_]i64{ 16, 4, 64 };
        var lse2_sh = [_]i64{ 4, 16 };
        var cu2d_sh = [_]i64{ 2, 2 };
        var r3_dl = makeDL(0x10000, .bf16, &r3_sh, null, tl.kDLCUDA, 0, 0);
        var lse2_dl = makeDL(0x20000, .f32, &lse2_sh, null, tl.kDLCUDA, 0, 0);
        var cu2d_dl = makeDL(0x30000, .i32, &cu2d_sh, null, tl.kDLCUDA, 0, 0);
        const bad_varlen_fwd = [_]bind.TVMFFIAny{
            dl_any.ptr(&r3_dl),   dl_any.ptr(&r3_dl), dl_any.ptr(&r3_dl), dl_any.ptr(&cu2d_dl),
            dl_any.ptr(&cu2d_dl), dl_any.int(16),     dl_any.int(16),     dl_any.flt(0.125),
            dl_any.int(-1),       dl_any.int(-1),     dl_any.ptr(&r3_dl), dl_any.ptr(&lse2_dl),
            dl_any.none(),
        };
        work = sentinel_work;
        try std.testing.expectEqual(@as(c_int, -1), AttnFwdBind.abiWorkCounts(&bad_varlen_fwd, bad_varlen_fwd.len, &work));
        try std.testing.expectEqualStrings("InvalidRank", std.mem.span(bind.lastError()));
        try std.testing.expectEqual(sentinel_work, work);

        const bad_varlen_bwd = [_]bind.TVMFFIAny{
            dl_any.ptr(&r3_dl), dl_any.ptr(&r3_dl),   dl_any.ptr(&r3_dl),   dl_any.ptr(&r3_dl),
            dl_any.ptr(&r3_dl), dl_any.ptr(&lse2_dl), dl_any.ptr(&cu2d_dl), dl_any.ptr(&cu2d_dl),
            dl_any.int(16),     dl_any.int(16),       dl_any.flt(0.125),    dl_any.int(-1),
            dl_any.int(-1),     dl_any.ptr(&r3_dl),   dl_any.ptr(&r3_dl),   dl_any.ptr(&r3_dl),
            dl_any.ptr(&r1_dl),
        };
        work = sentinel_work;
        try std.testing.expectEqual(@as(c_int, -1), AttnBwdBind.abiWorkCounts(&bad_varlen_bwd, bad_varlen_bwd.len, &work));
        try std.testing.expectEqualStrings("InvalidRank", std.mem.span(bind.lastError()));
        try std.testing.expectEqual(sentinel_work, work);

        // Rank-1 input on pixel_shuffle_varlen / pixel_unshuffle_varlen -> InvalidRank + canary preserved.
        const bad_shuf_args = [_]bind.TVMFFIAny{
            dl_any.ptr(&r1_dl), dl_any.ptr(&cu2d_dl), dl_any.int(2), dl_any.int(0), dl_any.ptr(&r2_dl),
        };
        inline for (.{ ShuffleBind, UnshuffleBind }) |SB| {
            work = sentinel_work;
            try std.testing.expectEqual(@as(c_int, -1), SB.abiWorkCounts(&bad_shuf_args, bad_shuf_args.len, &work));
            try std.testing.expectEqualStrings("InvalidRank", std.mem.span(bind.lastError()));
            try std.testing.expectEqual(sentinel_work, work);
        }

        // Inter-sequence operators reject malformed ranks in abiWorkCounts without clobbering out_work.
        const InterSeqMetaBind = bind.BindOp("zfa", "prepare_inter_seq_meta", host.ops.attn.prepare_inter_seq_meta);
        const InterSeqFwdBindWc = bind.BindOp("zfa", "inter_seq_attn_fwd", host.ops.attn.inter_seq_attn_fwd);
        const InterSeqBwdBindWc = bind.BindOp("zfa", "inter_seq_attn_bwd", host.ops.attn.inter_seq_attn_bwd);
        const bad_is_meta = [_]bind.TVMFFIAny{
            dl_any.ptr(&cu2d_dl), dl_any.ptr(&i32_dl), dl_any.ptr(&cu2d_dl),
            dl_any.ptr(&cu2d_dl), dl_any.ptr(&i32_dl), dl_any.ptr(&i32_dl),
        };
        work = sentinel_work;
        try std.testing.expectEqual(@as(c_int, -1), InterSeqMetaBind.abiWorkCounts(&bad_is_meta, bad_is_meta.len, &work));
        try std.testing.expectEqualStrings("InvalidRank", std.mem.span(bind.lastError()));
        try std.testing.expectEqual(sentinel_work, work);

        const bad_is_fwd = [_]bind.TVMFFIAny{
            dl_any.ptr(&r3_dl),   dl_any.ptr(&r3_dl),  dl_any.ptr(&r3_dl),  dl_any.ptr(&i32_dl),
            dl_any.ptr(&i32_dl),  dl_any.ptr(&i32_dl), dl_any.ptr(&i32_dl), dl_any.none(),
            dl_any.flt(0.125),    dl_any.int(-1),      dl_any.int(-1),      dl_any.ptr(&r3_dl),
            dl_any.ptr(&lse2_dl), dl_any.ptr(&r1_dl),
        };
        work = sentinel_work;
        try std.testing.expectEqual(@as(c_int, -1), InterSeqFwdBindWc.abiWorkCounts(&bad_is_fwd, bad_is_fwd.len, &work));
        try std.testing.expectEqualStrings("InvalidRank", std.mem.span(bind.lastError()));
        try std.testing.expectEqual(sentinel_work, work);

        const bad_is_bwd = [_]bind.TVMFFIAny{
            dl_any.ptr(&r3_dl),  dl_any.ptr(&r3_dl),   dl_any.ptr(&r3_dl),  dl_any.ptr(&r3_dl),
            dl_any.ptr(&r3_dl),  dl_any.ptr(&lse2_dl), dl_any.ptr(&i32_dl), dl_any.ptr(&i32_dl),
            dl_any.ptr(&i32_dl), dl_any.ptr(&i32_dl),  dl_any.none(),       dl_any.flt(0.125),
            dl_any.int(-1),      dl_any.int(-1),       dl_any.ptr(&r3_dl),  dl_any.ptr(&r3_dl),
            dl_any.ptr(&r3_dl),  dl_any.ptr(&r1_dl),
        };
        work = sentinel_work;
        try std.testing.expectEqual(@as(c_int, -1), InterSeqBwdBindWc.abiWorkCounts(&bad_is_bwd, bad_is_bwd.len, &work));
        try std.testing.expectEqualStrings("InvalidRank", std.mem.span(bind.lastError()));
        try std.testing.expectEqual(sentinel_work, work);
    }

    // Wrong arg counts (N - 1 and N + 2) -> InvalidArgCount.
    try std.testing.expectEqual(@as(c_int, -1), RandnBind.tvmFfi(null, &valid_none_stream, 3, &res));
    try std.testing.expectEqualStrings("InvalidArgCount", std.mem.span(bind.lastError()));
    try std.testing.expectEqual(@as(c_int, -1), RandnBind.tvmFfi(null, &valid_none_stream, 6, &res));
    try std.testing.expectEqualStrings("InvalidArgCount", std.mem.span(bind.lastError()));

    // Null required tensor pointer and wrong tag -> ExpectedTensor.
    var bad_tensor = valid_none_stream;
    bad_tensor[0].payload.v_ptr = null;
    try std.testing.expectEqual(@as(c_int, -1), RandnBind.tvmFfi(null, &bad_tensor, 4, &res));
    try std.testing.expectEqualStrings("ExpectedTensor", std.mem.span(bind.lastError()));
    bad_tensor[0] = .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = 1 } };
    try std.testing.expectEqual(@as(c_int, -1), RandnBind.tvmFfi(null, &bad_tensor, 4, &res));
    try std.testing.expectEqualStrings("ExpectedTensor", std.mem.span(bind.lastError()));

    // Non-int for int param -> ExpectedInt; non-float/non-int for float param -> ExpectedFloat.
    var bad_int = valid_none_stream;
    bad_int[1] = .{ .type_index = bind.kTVMFFIFloat, .zero_padding = 0, .payload = .{ .v_float64 = 1.0 } };
    try std.testing.expectEqual(@as(c_int, -1), RandnBind.tvmFfi(null, &bad_int, 4, &res));
    try std.testing.expectEqualStrings("ExpectedInt", std.mem.span(bind.lastError()));

    var bad_float = valid_none_stream;
    bad_float[2] = .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
    try std.testing.expectEqual(@as(c_int, -1), RandnBind.tvmFfi(null, &bad_float, 4, &res));
    try std.testing.expectEqualStrings("ExpectedFloat", std.mem.span(bind.lastError()));

    // Enum and optional-tensor validation via QuantBind (x, granularity, scale_layout, static_scale, q_out, scale_out, amax_scratch).
    var q_sh = [_]i64{ 16, 128 };
    var dl_cuda = makeDL(0x10000, .bf16, &q_sh, null, tl.kDLCUDA, 0, 0);
    var q_args = [_]bind.TVMFFIAny{
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &dl_cuda } },
        .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = 99 } }, // bad enum
        .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = 0 } },
        .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } },
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &dl_cuda } },
        .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } },
        .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } },
    };
    try std.testing.expectEqual(@as(c_int, -1), QuantBind.abiWorkCounts(&q_args, 7, &work));
    try std.testing.expectEqualStrings("InvalidEnumValue", std.mem.span(bind.lastError()));

    q_args[1].payload.v_int64 = 0; // valid enum
    q_args[3] = .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = 7 } }; // bad opt_tensor
    try std.testing.expectEqual(@as(c_int, -1), QuantBind.abiWorkCounts(&q_args, 7, &work));
    try std.testing.expectEqualStrings("ExpectedOptionalTensor", std.mem.span(bind.lastError()));

    q_args[3] = .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = null } };
    try std.testing.expectEqual(@as(c_int, -1), QuantBind.abiWorkCounts(&q_args, 7, &work));
    try std.testing.expectEqualStrings("ExpectedOptionalTensor", std.mem.span(bind.lastError()));

    // Bool validation via GluBind (z, format, activation, gate_first, clamp_limit, hidden, h_out, h_scale_out, workspace).
    var glu_args = [_]bind.TVMFFIAny{
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &dl_cuda } },
        .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = 0 } },
        .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = 0 } },
        .{ .type_index = bind.kTVMFFIFloat, .zero_padding = 0, .payload = .{ .v_float64 = 1.0 } }, // bad bool
        .{ .type_index = bind.kTVMFFIFloat, .zero_padding = 0, .payload = .{ .v_float64 = 0.0 } },
        .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = 64 } },
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &dl_cuda } },
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &dl_cuda } },
        .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } },
    };
    try std.testing.expectEqual(@as(c_int, -1), GluBind.abiWorkCounts(&glu_args, 9, &work));
    try std.testing.expectEqualStrings("ExpectedBool", std.mem.span(bind.lastError()));
}

test "bind.Abi.fillDL checks all seven AOTI getters, device tags, CShim borrowed semantics, and boxed ownership cleanup" {
    const saved_abi = bind.Abi.snapshot();
    defer bind.Abi.restore(saved_abi);

    const Mock = struct {
        var data_ptr: ?*anyopaque = null;
        var dim_val: i64 = 1;
        var sizes_val: [2]i64 = .{ 4, 1 };
        var strides_val: [2]i64 = .{ 1, 1 };
        var dtype_val: i32 = 6;
        var dev_type_val: i32 = 0;
        var dev_idx_val: i32 = 0;

        var fail_getter: u8 = 0; // 1..7 for each getter, 8 for get_stream
        var deleted_handles: [8]usize = @splat(0);
        var deleted_count: usize = 0;
        var deleted_sivs: [4]usize = @splat(0);
        var deleted_siv_count: usize = 0;
        var check_failures: usize = 0;
        var deleted_at_check: usize = 0;

        fn reset() void {
            fail_getter = 0;
            deleted_handles = @splat(0);
            deleted_count = 0;
            deleted_sivs = @splat(0);
            deleted_siv_count = 0;
            check_failures = 0;
            deleted_at_check = 0;
        }

        fn getDataPtr(_: bind.AtenTensorHandle, out: *?*anyopaque) callconv(.c) bind.AOTITorchError {
            if (fail_getter == 1) return 1;
            out.* = data_ptr;
            return 0;
        }
        fn getDim(_: bind.AtenTensorHandle, out: *i64) callconv(.c) bind.AOTITorchError {
            if (fail_getter == 2) return 1;
            out.* = dim_val;
            return 0;
        }
        fn getSizes(_: bind.AtenTensorHandle, out: *?[*]i64) callconv(.c) bind.AOTITorchError {
            if (fail_getter == 3) return 1;
            out.* = &sizes_val;
            return 0;
        }
        fn getStrides(_: bind.AtenTensorHandle, out: *?[*]i64) callconv(.c) bind.AOTITorchError {
            if (fail_getter == 4) return 1;
            out.* = &strides_val;
            return 0;
        }
        fn getDtype(_: bind.AtenTensorHandle, out: *i32) callconv(.c) bind.AOTITorchError {
            if (fail_getter == 5) return 1;
            out.* = dtype_val;
            return 0;
        }
        fn getDevType(_: bind.AtenTensorHandle, out: *i32) callconv(.c) bind.AOTITorchError {
            if (fail_getter == 6) return 1;
            out.* = dev_type_val;
            return 0;
        }
        fn getDevIdx(_: bind.AtenTensorHandle, out: *i32) callconv(.c) bind.AOTITorchError {
            if (fail_getter == 7) return 1;
            out.* = dev_idx_val;
            return 0;
        }
        fn getStream(_: i32, out: *?*anyopaque) callconv(.c) bind.AOTITorchError {
            if (fail_getter == 8) return 1;
            out.* = null;
            return 0;
        }
        fn delTensor(h: bind.AtenTensorHandle) callconv(.c) bind.AOTITorchError {
            if (deleted_count < deleted_handles.len) {
                deleted_handles[deleted_count] = @intFromPtr(h);
            }
            deleted_count += 1;
            return 0;
        }
        fn delSiv(siv: *bind.StableIValue) callconv(.c) bind.AOTITorchError {
            if (deleted_siv_count < deleted_sivs.len) {
                deleted_sivs[deleted_siv_count] = @intFromPtr(siv);
            }
            deleted_siv_count += 1;
            return 0;
        }
        fn check(cond: bool, _: [*:0]const u8, _: [*:0]const u8, _: u32, _: [*:0]const u8) callconv(.c) void {
            if (!cond) {
                deleted_at_check = deleted_count;
                check_failures += 1;
            }
        }
    };
    defer Mock.data_ptr = null;

    bind.Abi.get_data_ptr = &Mock.getDataPtr;
    bind.Abi.get_dim = &Mock.getDim;
    bind.Abi.get_sizes = &Mock.getSizes;
    bind.Abi.get_strides = &Mock.getStrides;
    bind.Abi.get_dtype = &Mock.getDtype;
    bind.Abi.get_dev_type = &Mock.getDevType;
    bind.Abi.get_dev_idx = &Mock.getDevIdx;
    bind.Abi.get_stream = &Mock.getStream;
    bind.Abi.del_tensor = &Mock.delTensor;
    bind.Abi.del_siv = &Mock.delSiv;
    bind.Abi.check = &Mock.check;
    bind.Abi.dev_cpu = 0;
    bind.Abi.dev_cuda = 1;
    bind.Abi.dtype_f32 = 6;
    bind.Abi.dtype_bf16 = 15;
    bind.Abi.dtype_f16 = 5;
    bind.Abi.dtype_fp8_e4m3fn = 24;
    bind.Abi.dtype_fp8_e5m2 = 23;
    bind.Abi.dtype_fp8_e8m0fnu = 44;
    bind.Abi.dtype_i32 = 3;
    bind.Abi.dtype_i64 = 4;
    bind.Abi.dtype_u8 = 0;
    bind.Abi.dtype_bool = 11;

    const canary: f32 = -555.25;
    var cpu_buf: [4]f32 = @splat(canary);
    Mock.data_ptr = @ptrCast(&cpu_buf);
    Mock.dim_val = 1;
    Mock.sizes_val = .{ 4, 1 };
    Mock.strides_val = .{ 1, 1 };
    Mock.dtype_val = bind.Abi.dtype_f32;
    Mock.dev_type_val = bind.Abi.dev_cpu;
    Mock.dev_idx_val = 0;
    Mock.reset();

    // Happy path: CPU and CUDA device mapping.
    var dl: tl.DLTensor = undefined;
    try bind.Abi.fillDL(@ptrFromInt(0x1000), &dl);
    try std.testing.expectEqual(tl.kDLCPU, dl.device.device_type);
    try std.testing.expect(dl.isF32());
    try std.testing.expectEqual(@as(i32, 1), dl.ndim);

    Mock.dev_type_val = bind.Abi.dev_cuda;
    Mock.dev_idx_val = 2;
    try bind.Abi.fillDL(@ptrFromInt(0x1000), &dl);
    try std.testing.expectEqual(tl.kDLCUDA, dl.device.device_type);
    try std.testing.expectEqual(@as(i32, 2), dl.device.device_id);

    // Unknown device type (e.g. MPS/XPU) MUST map to -1, never kDLCPU.
    Mock.dev_type_val = 13;
    try bind.Abi.fillDL(@ptrFromInt(0x1000), &dl);
    try std.testing.expectEqual(@as(i32, -1), dl.device.device_type);
    try std.testing.expect(!dl.isCpu());
    try std.testing.expect(!dl.isCuda());

    // Negative and >maxInt(i32) dim rejected with InvalidRank.
    Mock.dev_type_val = bind.Abi.dev_cpu;
    Mock.dim_val = -1;
    try std.testing.expectError(error.InvalidRank, bind.Abi.fillDL(@ptrFromInt(0x1000), &dl));
    Mock.dim_val = @as(i64, std.math.maxInt(i32)) + 1;
    try std.testing.expectError(error.InvalidRank, bind.Abi.fillDL(@ptrFromInt(0x1000), &dl));
    Mock.dim_val = 1;

    // Each of the 7 getters failing returns AotiGetterFailed.
    for (1..8) |which| {
        Mock.fail_getter = @intCast(which);
        try std.testing.expectError(error.AotiGetterFailed, bind.Abi.fillDL(@ptrFromInt(0x1000), &dl));
    }

    // Drive boxed() end-to-end on RandnBind: success path, fillDL failure, and get_stream failure.
    const RandnBind = bind.BindOp("zfa", "randn", host.ops.elementwise.randn);
    var stack = [_]bind.StableIValue{
        0x1000, // fake AtenTensorHandle
        1234, // key
        @bitCast(@as(f64, 0.0)), // mean
        @bitCast(@as(f64, 1.0)), // std_dev
    };

    // 1. CPU success: fills output, releases exact handle 0x1000 once, zero check failures.
    Mock.reset();
    Mock.dev_type_val = bind.Abi.dev_cpu;
    RandnBind.boxed(&stack, 4, 0);
    try std.testing.expectEqual(@as(usize, 1), Mock.deleted_count);
    try std.testing.expectEqual(@as(usize, 0x1000), Mock.deleted_handles[0]);
    try std.testing.expectEqual(@as(usize, 0), Mock.check_failures);
    for (cpu_buf) |v| {
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(v != canary);
    }

    // 2. Getter failure: releases owned handle BEFORE Abi.check fires.
    Mock.reset();
    Mock.fail_getter = 3;
    RandnBind.boxed(&stack, 4, 0);
    try std.testing.expectEqual(@as(usize, 1), Mock.deleted_count);
    try std.testing.expectEqual(@as(usize, 1), Mock.deleted_at_check);
    try std.testing.expectEqual(@as(usize, 0x1000), Mock.deleted_handles[0]);
    try std.testing.expectEqual(@as(usize, 1), Mock.check_failures);
    try std.testing.expectEqualStrings("AotiGetterFailed", std.mem.span(bind.lastError()));

    // 3. CUDA get_stream failure: releases owned handle BEFORE Abi.check fires.
    Mock.reset();
    Mock.dev_type_val = bind.Abi.dev_cuda;
    Mock.fail_getter = 8;
    RandnBind.boxed(&stack, 4, 0);
    try std.testing.expectEqual(@as(usize, 1), Mock.deleted_count);
    try std.testing.expectEqual(@as(usize, 1), Mock.deleted_at_check);
    try std.testing.expectEqual(@as(usize, 1), Mock.check_failures);
    try std.testing.expectEqualStrings("AotiGetStreamFailed", std.mem.span(bind.lastError()));

    // 4. Optional StableIValue tensor cleanup in boxed(): del_siv + del_tensor for all handles before Abi.check.
    const QuantBind = bind.BindOp("zfa", "quantize_fp8", host.ops.quantize.quantize_fp8);
    var opt_scale_siv: bind.StableIValue = 0x3000;
    var q_stack = [_]bind.StableIValue{
        0x1000, // x
        0, // granularity
        0, // scale_layout
        @intFromPtr(&opt_scale_siv), // static_scale (?Tensor)
        0x2000, // q_out
        0, // scale_out (null)
        0, // amax_scratch (null)
    };
    Mock.reset();
    Mock.dev_type_val = bind.Abi.dev_cuda;
    Mock.fail_getter = 8;
    QuantBind.boxed(&q_stack, 7, 0);
    try std.testing.expectEqual(@as(usize, 1), Mock.deleted_siv_count);
    try std.testing.expectEqual(@intFromPtr(&opt_scale_siv), Mock.deleted_sivs[0]);
    try std.testing.expectEqual(@as(usize, 3), Mock.deleted_count);
    try std.testing.expectEqual(@as(usize, 3), Mock.deleted_at_check);
    // Verify the released-handle multiset (exactly once each) without pinning incidental deletion order.
    var seen_h1: usize = 0;
    var seen_h2: usize = 0;
    var seen_h3: usize = 0;
    for (Mock.deleted_handles[0..3]) |h| {
        if (h == 0x1000) seen_h1 += 1 else if (h == 0x2000) seen_h2 += 1 else if (h == 0x3000) seen_h3 += 1 else return error.UnexpectedHandle;
    }
    try std.testing.expectEqual(@as(usize, 1), seen_h1);
    try std.testing.expectEqual(@as(usize, 1), seen_h2);
    try std.testing.expectEqual(@as(usize, 1), seen_h3);
    try std.testing.expectEqual(@as(usize, 1), Mock.check_failures);

    // 5. CShimWrapper uses borrowed handles (must NOT call del_tensor on success or failure).
    Mock.reset();
    Mock.dev_type_val = bind.Abi.dev_cpu;
    cpu_buf = @splat(canary);
    try std.testing.expectEqual(@as(bind.AOTITorchError, 0), RandnBind.cShim(@ptrFromInt(0x1000), 77, 3.5, 0.0, null));
    try std.testing.expectEqual(@as(usize, 0), Mock.deleted_count);
    for (cpu_buf) |v| try std.testing.expectEqual(@as(f32, 3.5), v);
    Mock.fail_getter = 5;
    try std.testing.expectEqual(@as(bind.AOTITorchError, 1), RandnBind.cShim(@ptrFromInt(0x1000), 77, 0.0, 1.0, null));
    try std.testing.expectEqual(@as(usize, 0), Mock.deleted_count);
    try std.testing.expectEqual(@as(usize, 1), Mock.check_failures);
}

test "bind.abiWorkspaceBytes matches host layouts and rejects truncated, trailing, and malformed flat args" {
    const GemmBf16Bind = bind.BindOp("zfa", "gemm_bf16", host.ops.gemm.gemm_bf16);
    const dev = DeviceInfo.synthetic(89, 142);

    // GemmBf16Params: a, b, b_up(?), bias(?), bias_up(?), residual(?), activation(enum), out, workspace(?)
    const et_bf16: i64 = @backingInt(tl.ElementType.bf16);
    const valid = [_]i64{
        et_bf16, 2, 1124, 4096, // a: [1124, 4096] bf16
        et_bf16, 2, 4096, 4096, // b: [4096, 4096] bf16
        0, 0, // b_up: null
        0, 0, // bias: null
        0, 0, // bias_up: null
        0, 0, // residual: null
        0, // activation: .none
        0, // out: .default
        0, // workspace: .default
    };

    const expected_layouts = try GemmBf16Bind.resolveLayouts(dev, .{
        .a = tl.HostLayoutEvaluator.TensorDescriptor.init(&.{ 1124, 4096 }, .bf16),
        .b = tl.HostLayoutEvaluator.TensorDescriptor.init(&.{ 4096, 4096 }, .bf16),
        .activation = .none,
    });
    const expected_ws: u64 = if (expected_layouts.workspace) |w| try w.nbytes() else 0;
    const got_ws = GemmBf16Bind.abiWorkspaceBytes(dev, 0, &valid, valid.len);
    try std.testing.expectEqual(expected_ws, got_ws);

    // Every truncated prefix fails with InvalidArgCount.
    for (0..valid.len) |prefix| {
        try std.testing.expectEqual(std.math.maxInt(u64), GemmBf16Bind.abiWorkspaceBytes(dev, 0, &valid, @intCast(prefix)));
        try std.testing.expectEqualStrings("InvalidArgCount", std.mem.span(bind.lastError()));
    }

    // Trailing garbage word fails with InvalidArgCount.
    var with_extra: [valid.len + 1]i64 = undefined;
    @memcpy(with_extra[0..valid.len], &valid);
    with_extra[valid.len] = 0;
    try std.testing.expectEqual(std.math.maxInt(u64), GemmBf16Bind.abiWorkspaceBytes(dev, 0, &with_extra, with_extra.len));
    try std.testing.expectEqualStrings("InvalidArgCount", std.mem.span(bind.lastError()));

    // Null args_ptr with args_len > 0 -> NullArgs.
    try std.testing.expectEqual(std.math.maxInt(u64), GemmBf16Bind.abiWorkspaceBytes(dev, 0, null, 1));
    try std.testing.expectEqualStrings("NullArgs", std.mem.span(bind.lastError()));

    // Absent optional tensor with non-zero rank -> InvalidRank.
    var bad_opt_nd = valid;
    bad_opt_nd[9] = 2; // b_up: (et=0, nd=2)
    try std.testing.expectEqual(std.math.maxInt(u64), GemmBf16Bind.abiWorkspaceBytes(dev, 0, &bad_opt_nd, bad_opt_nd.len));
    try std.testing.expectEqualStrings("InvalidRank", std.mem.span(bind.lastError()));

    // Unsupported dtype tag -> UnsupportedDtype.
    var bad_et = valid;
    bad_et[0] = 99;
    try std.testing.expectEqual(std.math.maxInt(u64), GemmBf16Bind.abiWorkspaceBytes(dev, 0, &bad_et, bad_et.len));
    try std.testing.expectEqualStrings("UnsupportedDtype", std.mem.span(bind.lastError()));

    // Negative shape dim -> InvalidShape.
    var bad_dim = valid;
    bad_dim[2] = -4;
    try std.testing.expectEqual(std.math.maxInt(u64), GemmBf16Bind.abiWorkspaceBytes(dev, 0, &bad_dim, bad_dim.len));
    try std.testing.expectEqualStrings("InvalidShape", std.mem.span(bind.lastError()));

    // Rank exceeding max_ndim -> InvalidRank.
    var bad_rank = valid;
    bad_rank[1] = @intCast(tl.max_ndim + 1);
    try std.testing.expectEqual(std.math.maxInt(u64), GemmBf16Bind.abiWorkspaceBytes(dev, 0, &bad_rank, bad_rank.len));
    try std.testing.expectEqualStrings("InvalidRank", std.mem.span(bind.lastError()));

    // Invalid enum value -> InvalidEnumValue.
    var bad_enum = valid;
    bad_enum[16] = 999;
    try std.testing.expectEqual(std.math.maxInt(u64), GemmBf16Bind.abiWorkspaceBytes(dev, 0, &bad_enum, bad_enum.len));
    try std.testing.expectEqualStrings("InvalidEnumValue", std.mem.span(bind.lastError()));

    // Invalid OutputPresence hint -> InvalidHint.
    var bad_hint = valid;
    bad_hint[17] = 3;
    try std.testing.expectEqual(std.math.maxInt(u64), GemmBf16Bind.abiWorkspaceBytes(dev, 0, &bad_hint, bad_hint.len));
    try std.testing.expectEqualStrings("InvalidHint", std.mem.span(bind.lastError()));
}

test "workspace stream table saturation, slot reuse, clear idempotency, and validateExplicit edges" {
    const ws = host.runtime.workspace;
    ws.resetDevice(0);
    defer ws.resetDevice(0);

    try ws.set(0, 0x100000, 1024);

    // Fill all 32 per-stream slots.
    for (0..ws.max_stream_slots) |i| {
        const s: ?*anyopaque = @ptrFromInt(0x10000 + i * 0x100);
        try ws.setForStream(0, s, 0x200000 + @as(u64, @intCast(i)) * 0x1000, 4096 + @as(u64, @intCast(i)) * 16);
    }

    // Updating an existing stream succeeds while table is at capacity.
    const first_stream: ?*anyopaque = @ptrFromInt(0x10000);
    try ws.setForStream(0, first_stream, 0x900000, 8192);
    try std.testing.expectEqual(@as(u64, 8192), ws.get(0, first_stream).bytes);

    // 33rd distinct stream fails with WorkspaceStreamTableFull and preserves all 32 live slots.
    const extra_stream: ?*anyopaque = @ptrFromInt(0x99900);
    try std.testing.expectError(error.WorkspaceStreamTableFull, ws.setForStream(0, extra_stream, 0x800000, 4096));
    for (0..ws.max_stream_slots) |i| {
        const s: ?*anyopaque = @ptrFromInt(0x10000 + i * 0x100);
        const got = ws.get(0, s);
        if (i == 0) {
            try std.testing.expectEqual(@as(u64, 0x900000), got.ptr);
            try std.testing.expectEqual(@as(u64, 8192), got.bytes);
        } else {
            try std.testing.expectEqual(@as(u64, 0x200000 + @as(u64, @intCast(i)) * 0x1000), got.ptr);
            try std.testing.expectEqual(@as(u64, 4096 + @as(u64, @intCast(i)) * 16), got.bytes);
        }
    }

    // Address-wrapping workspace slice [maxInt(u64)-15, 32] rejected with AddressOverflow.
    try std.testing.expectError(error.AddressOverflow, ws.set(0, std.math.maxInt(u64) - 15, 32));
    try std.testing.expectEqual(@as(u64, 1024), ws.get(0, null).bytes);

    // Clearing one stream frees a slot and double-clear is idempotent.
    const mid_stream: ?*anyopaque = @ptrFromInt(0x10000 + 15 * 0x100);
    try ws.clearForStream(0, mid_stream);
    try ws.clearForStream(0, mid_stream);
    try std.testing.expectEqual(@as(u64, 1024), ws.get(0, mid_stream).bytes);

    // Now the 33rd stream fits cleanly.
    try ws.setForStream(0, extra_stream, 0x800000, 16384);
    try std.testing.expectEqual(@as(u64, 16384), ws.get(0, extra_stream).bytes);

    // clearForStream(dev, null) clears device default without removing per-stream overrides.
    try ws.clearForStream(0, null);
    try std.testing.expectEqual(@as(u64, 0), ws.get(0, null).bytes);
    try std.testing.expectEqual(@as(u64, 16384), ws.get(0, extra_stream).bytes);

    // validateExplicit boundaries: CPU, wrong device, 0-byte null data, non-zero null, overflow.
    var sh1 = [_]i64{64};
    var sh0 = [_]i64{0};
    var sh_neg = [_]i64{-1};
    const dl_cpu = makeDL(0x40000, .u8, &sh1, null, tl.kDLCPU, 0, 0);
    try std.testing.expectError(error.ExpectedCudaTensor, ws.validateExplicit(0, .{ .dl = &dl_cpu }));
    const dl_dev1 = makeDL(0x40000, .u8, &sh1, null, tl.kDLCUDA, 1, 0);
    try std.testing.expectError(error.DeviceMismatch, ws.validateExplicit(0, .{ .dl = &dl_dev1 }));
    const dl_zero = makeDL(0, .u8, &sh0, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectEqual(@as(u64, 0), (try ws.validateExplicit(0, .{ .dl = &dl_zero })).bytes);
    const dl_null = makeDL(0, .u8, &sh1, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.NullPointer, ws.validateExplicit(0, .{ .dl = &dl_null }));
    const dl_ovf = makeDL(0x40000, .u8, &sh1, null, tl.kDLCUDA, 0, std.math.maxInt(u64) - 8);
    try std.testing.expectError(error.AddressOverflow, ws.validateExplicit(0, .{ .dl = &dl_ovf }));
    const dl_neg = makeDL(0x40000, .u8, &sh_neg, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidShape, ws.validateExplicit(0, .{ .dl = &dl_neg }));
}

test "registry manifest parsers handle empty files, CRLF, whitespace, and exact module boundaries" {
    const reg = host.runtime.registry;
    try std.testing.expect(!reg.opsManifestAllows("", "axpby_sm80"));
    try std.testing.expect(!reg.kernelsManifestAllows("", "flash_fwd_sm80_hd64"));
    try std.testing.expect(!reg.opsManifestAllows("# comment only\r\n  \r\n", "axpby_sm80"));

    const crlf_ops = "# targets foo_sm80\r\n# targets foo_sm80_extra\tsm_89\r\n# targets bar_sm80 sm_89 sm_90\r\n";
    try std.testing.expect(!reg.opsManifestAllows(crlf_ops, "foo_sm80"));
    try std.testing.expect(reg.opsManifestAllows(crlf_ops, "foo_sm80_extra"));
    try std.testing.expect(reg.opsManifestAllows(crlf_ops, "bar_sm80"));
    try std.testing.expect(!reg.opsManifestAllows(crlf_ops, "bar"));

    const crlf_kern = "  # comment\r\n\tflash_fwd_sm80_hd64\t128\r\nflash_fwd_sm80_hd64_varlen 128\r\n";
    try std.testing.expect(reg.kernelsManifestAllows(crlf_kern, "flash_fwd_sm80_hd64"));
    try std.testing.expect(!reg.kernelsManifestAllows(crlf_kern, "flash_fwd_sm80"));
}

test "elementwise.fillCpuCAbi enforces C ABI return codes and fills all five dtypes deterministically" {
    const ew = host.ops.elementwise;
    var sh = [_]i64{ 2, 4 };
    var out_buf: [64]u8 = @splat(0xA5);

    // -1: unsupported dtype code or bit width.
    try std.testing.expectEqual(@as(c_int, -1), ew.fillCpuCAbi(&out_buf, tl.kDLInt, 32, 2, &sh, 1, 0.0, 1.0));
    try std.testing.expectEqual(@as(c_int, -1), ew.fillCpuCAbi(&out_buf, tl.kDLFloat, 64, 2, &sh, 1, 0.0, 1.0));

    // -2: null shape with ndim > 0, negative dim, or product overflow.
    try std.testing.expectEqual(@as(c_int, -2), ew.fillCpuCAbi(&out_buf, tl.kDLFloat, 32, 2, null, 1, 0.0, 1.0));
    var neg_sh = [_]i64{ 4, -1 };
    try std.testing.expectEqual(@as(c_int, -2), ew.fillCpuCAbi(&out_buf, tl.kDLFloat, 32, 2, &neg_sh, 1, 0.0, 1.0));
    var ovf_sh = [_]i64{ std.math.maxInt(i64) / 2, 8 };
    try std.testing.expectEqual(@as(c_int, -2), ew.fillCpuCAbi(&out_buf, tl.kDLFloat, 32, 2, &ovf_sh, 1, 0.0, 1.0));
    var wrap_sh = [_]i64{8};
    try std.testing.expectEqual(@as(c_int, -2), ew.fillCpuCAbi(@ptrFromInt(std.math.maxInt(usize) - 8), tl.kDLFloat, 32, 1, &wrap_sh, 1, 0.0, 1.0));

    // -3: null output buffer for non-empty shape.
    try std.testing.expectEqual(@as(c_int, -3), ew.fillCpuCAbi(null, tl.kDLFloat, 32, 2, &sh, 1, 0.0, 1.0));

    // 0: zero-element shape succeeds even with null output pointer; 0-D scalar fills 1 element.
    var zero_sh = [_]i64{ 0, 4 };
    try std.testing.expectEqual(@as(c_int, 0), ew.fillCpuCAbi(null, tl.kDLFloat, 32, 2, &zero_sh, 1, 0.0, 1.0));
    var scalar: f32 = -999.25;
    try std.testing.expectEqual(@as(c_int, 0), ew.fillCpuCAbi(&scalar, tl.kDLFloat, 32, 0, null, 7, 0.0, 1.0));
    try std.testing.expect(std.math.isFinite(scalar) and scalar != -999.25);

    // CPU randn rejects overflowing byte_offset cleanly.
    var ovf_cpu_dl = makeDL(@intFromPtr(&out_buf), .f32, &wrap_sh, null, tl.kDLCPU, 0, std.math.maxInt(u64) - 8);
    try std.testing.expectError(error.AddressOverflow, ew.randn.runCpu(.{ .out = .{ .dl = &ovf_cpu_dl }, .key = 1, .mean = 0.0, .std_dev = 1.0 }));

    // All 5 supported dtypes: exact value with std_dev=0, non-quad tail (5 elems), and determinism/key-sensitivity.
    const dtypes = [_]struct { code: u8, bits: u8, elem_bytes: usize, expected_3_5: [4]u8 }{
        .{ .code = tl.kDLFloat, .bits = 32, .elem_bytes = 4, .expected_3_5 = std.mem.toBytes(@as(f32, 3.5)) },
        .{ .code = tl.kDLBfloat, .bits = 16, .elem_bytes = 2, .expected_3_5 = .{ 0x60, 0x40, 0, 0 } },
        .{ .code = tl.kDLFloat, .bits = 16, .elem_bytes = 2, .expected_3_5 = .{ 0x00, 0x43, 0, 0 } },
        .{ .code = tl.kDLFloat8_e4m3fn, .bits = 8, .elem_bytes = 1, .expected_3_5 = .{ 0x46, 0, 0, 0 } },
        .{ .code = tl.kDLFloat8_e5m2, .bits = 8, .elem_bytes = 1, .expected_3_5 = .{ 0x43, 0, 0, 0 } },
    };
    var tail_sh = [_]i64{5};
    for (dtypes) |dt_spec| {
        const nbytes = 5 * dt_spec.elem_bytes;
        var exact_buf: [32]u8 = @splat(0xA5);
        try std.testing.expectEqual(@as(c_int, 0), ew.fillCpuCAbi(&exact_buf, dt_spec.code, dt_spec.bits, 1, &tail_sh, 42, 3.5, 0.0));
        for (0..5) |idx| {
            const off = idx * dt_spec.elem_bytes;
            try std.testing.expectEqualSlices(u8, dt_spec.expected_3_5[0..dt_spec.elem_bytes], exact_buf[off .. off + dt_spec.elem_bytes]);
        }
        for (exact_buf[nbytes..]) |b| try std.testing.expectEqual(@as(u8, 0xA5), b);

        var buf1: [32]u8 = @splat(0xA5);
        var buf2: [32]u8 = @splat(0x5A);
        var buf3: [32]u8 = @splat(0xA5);
        try std.testing.expectEqual(@as(c_int, 0), ew.fillCpuCAbi(&buf1, dt_spec.code, dt_spec.bits, 1, &tail_sh, 42, 0.0, 1.0));
        try std.testing.expectEqual(@as(c_int, 0), ew.fillCpuCAbi(&buf2, dt_spec.code, dt_spec.bits, 1, &tail_sh, 42, 0.0, 1.0));
        try std.testing.expectEqual(@as(c_int, 0), ew.fillCpuCAbi(&buf3, dt_spec.code, dt_spec.bits, 1, &tail_sh, 43, 0.0, 1.0));
        try std.testing.expectEqualSlices(u8, buf1[0..nbytes], buf2[0..nbytes]);
        try std.testing.expect(!std.mem.eql(u8, buf1[0..nbytes], buf3[0..nbytes]));
        for (buf1[nbytes..]) |b| try std.testing.expectEqual(@as(u8, 0xA5), b);
    }
}

test "ref_compare edge values, cache fast path, malformed metadata, and allocation failure cleanup" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. atol_rtol exact binary float boundary (1.0 + 0.125 = 1.125 vs +1 ULP) & max_outlier_fraction.
    const shape10 = [_]u64{ 2, 5 };
    var ref10 = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0 };
    var got10 = ref10;
    got10[0] = 1.125; // exact binary float: |1.125 - 1.0| == 0.125 == 0.0625 + 0.0625 * 1.0
    got10[7] = 9.0; // 1 outlier out of 10 (|9.0 - 8.0| = 1.0 > 0.0625 + 0.0625 * 8.0 = 0.5625)
    {
        var r_pass = try ref_compare.compareBuffers(gpa, .f32, &shape10, std.mem.sliceAsBytes(&got10), std.mem.sliceAsBytes(&ref10), .{
            .default = .{ .atol_rtol = .{ .atol = 0.0625, .rtol = 0.0625, .max_outlier_fraction = 0.10 } },
        }, false);
        defer r_pass.deinit(gpa);
        try std.testing.expect(r_pass.passed);
        try std.testing.expectEqual(@as(u64, 1), r_pass.mismatch_count);

        var got_plus_1ulp = got10;
        got_plus_1ulp[0] = @bitCast(@as(u32, @bitCast(got10[0])) + 1);
        var r_boundary_fail = try ref_compare.compareBuffers(gpa, .f32, &shape10, std.mem.sliceAsBytes(&got_plus_1ulp), std.mem.sliceAsBytes(&ref10), .{
            .default = .{ .atol_rtol = .{ .atol = 0.0625, .rtol = 0.0625, .max_outlier_fraction = 0.10 } },
        }, false);
        defer r_boundary_fail.deinit(gpa);
        try std.testing.expect(!r_boundary_fail.passed);
        try std.testing.expectEqual(@as(u64, 2), r_boundary_fail.mismatch_count);
        try std.testing.expectEqual(@as(?u64, 0), r_boundary_fail.first_bad_index);

        var r_fail = try ref_compare.compareBuffers(gpa, .f32, &shape10, std.mem.sliceAsBytes(&got10), std.mem.sliceAsBytes(&ref10), .{
            .default = .{ .atol_rtol = .{ .atol = 0.0625, .rtol = 0.0625, .max_outlier_fraction = 0.05 } },
        }, false);
        defer r_fail.deinit(gpa);
        try std.testing.expect(!r_fail.passed);
        try std.testing.expectEqual(@as(?u64, 7), r_fail.first_bad_index);
        try std.testing.expectEqual(@as(u64, 1), r_fail.first_bad_coords[0]);
        try std.testing.expectEqual(@as(u64, 2), r_fail.first_bad_coords[1]);
        try std.testing.expect(r_fail.heatmap != null);
        try std.testing.expect(r_fail.heatmap.?.max_val > 0.4);
    }

    // 1b. ulp_split normal vs subnormal + flush-subnormal-to-zero.
    {
        const sub_ref = [_]f32{ 1.0, 1e-39 };
        const sub_got = [_]f32{ @bitCast(@as(u32, @bitCast(@as(f32, 1.0))) + 1), 0.0 };
        var r_sub = try ref_compare.compareBuffers(gpa, .f32, &.{2}, std.mem.sliceAsBytes(&sub_got), std.mem.sliceAsBytes(&sub_ref), .{
            .default = .{ .ulp_split = .{ .normal_ulp = 1, .subnormal_ulp = 4, .flush_subnormal_to_zero = true } },
        }, false);
        defer r_sub.deinit(gpa);
        try std.testing.expect(r_sub.passed);
        var r_sub_no_ftz = try ref_compare.compareBuffers(gpa, .f32, &.{2}, std.mem.sliceAsBytes(&sub_got), std.mem.sliceAsBytes(&sub_ref), .{
            .default = .{ .ulp_split = .{ .normal_ulp = 1, .subnormal_ulp = 4, .flush_subnormal_to_zero = false } },
        }, false);
        defer r_sub_no_ftz.deinit(gpa);
        try std.testing.expect(!r_sub_no_ftz.passed);
    }

    // 2. NaN, Inf, and signed zero semantics with require_finite true vs false.
    const shape2 = [_]u64{2};
    const nan_pair = [_]f32{ std.math.nan(f32), 1.0 };
    const fin_pair = [_]f32{ 1.0, 1.0 };
    const inf_pair = [_]f32{ std.math.inf(f32), 1.0 };
    const neg_inf_pair = [_]f32{ -std.math.inf(f32), 1.0 };
    const pos_zero = [_]f32{ 0.0, 1.0 };
    const neg_zero = [_]f32{ -0.0, 1.0 };

    {
        var r_nan_req = try ref_compare.compareBuffers(gpa, .f32, &shape2, std.mem.sliceAsBytes(&nan_pair), std.mem.sliceAsBytes(&nan_pair), .{ .default = .bitwise, .require_finite = true }, false);
        defer r_nan_req.deinit(gpa);
        try std.testing.expect(!r_nan_req.passed);
        try std.testing.expectEqual(@as(u64, 1), r_nan_req.non_finite_count);

        var r_nan_allow = try ref_compare.compareBuffers(gpa, .f32, &shape2, std.mem.sliceAsBytes(&nan_pair), std.mem.sliceAsBytes(&nan_pair), .{ .default = .bitwise, .require_finite = false }, false);
        defer r_nan_allow.deinit(gpa);
        try std.testing.expect(r_nan_allow.passed);

        var r_nan_vs_fin = try ref_compare.compareBuffers(gpa, .f32, &shape2, std.mem.sliceAsBytes(&nan_pair), std.mem.sliceAsBytes(&fin_pair), .{ .default = .{ .ulp = .{ .max_ulp = 10 } }, .require_finite = false }, false);
        defer r_nan_vs_fin.deinit(gpa);
        try std.testing.expect(!r_nan_vs_fin.passed);

        var r_inf_req = try ref_compare.compareBuffers(gpa, .f32, &shape2, std.mem.sliceAsBytes(&inf_pair), std.mem.sliceAsBytes(&inf_pair), .{ .default = .{ .atol_rtol = .{ .atol = 1.0, .rtol = 1.0 } }, .require_finite = true }, false);
        defer r_inf_req.deinit(gpa);
        try std.testing.expect(!r_inf_req.passed);

        var r_inf_sign = try ref_compare.compareBuffers(gpa, .f32, &shape2, std.mem.sliceAsBytes(&inf_pair), std.mem.sliceAsBytes(&neg_inf_pair), .{ .default = .{ .ulp = .{ .max_ulp = 10 } }, .require_finite = false }, false);
        defer r_inf_sign.deinit(gpa);
        try std.testing.expect(!r_inf_sign.passed);

        // +0.0 vs -0.0: fails bitwise, passes 0-ULP and 0-atol.
        var r_z_bit = try ref_compare.compareBuffers(gpa, .f32, &shape2, std.mem.sliceAsBytes(&pos_zero), std.mem.sliceAsBytes(&neg_zero), .{ .default = .bitwise }, false);
        defer r_z_bit.deinit(gpa);
        try std.testing.expect(!r_z_bit.passed);

        var r_z_ulp = try ref_compare.compareBuffers(gpa, .f32, &shape2, std.mem.sliceAsBytes(&pos_zero), std.mem.sliceAsBytes(&neg_zero), .{ .default = .{ .ulp = .{ .max_ulp = 0 } } }, false);
        defer r_z_ulp.deinit(gpa);
        try std.testing.expect(r_z_ulp.passed);
    }

    // 3. Multi-dtype decoding (bf16, f16, fp8_e4m3, fp8_e5m2, e8m0), 0-element buffers, on_split_k, and size mismatches.
    const bf_a = [_]u16{ 0x3f80, 0x4000 }; // 1.0, 2.0
    const bf_b = [_]u16{ 0x3f81, 0x4000 }; // 1 ULP diff
    var r_bf = try ref_compare.compareBuffers(gpa, .bf16, &shape2, std.mem.sliceAsBytes(&bf_a), std.mem.sliceAsBytes(&bf_b), .{
        .default = .bitwise,
        .on_split_k = .{ .ulp = .{ .max_ulp = 1 } },
    }, true);
    defer r_bf.deinit(gpa);
    try std.testing.expect(r_bf.passed);
    try std.testing.expectEqual(@as(u64, 1), r_bf.max_ulp_diff);

    const f16_a = [_]f16{ 1.0, -2.0 };
    const f16_b = [_]f16{ 1.0, -2.0 };
    var r_f16 = try ref_compare.compareBuffers(gpa, .f16, &shape2, std.mem.sliceAsBytes(&f16_a), std.mem.sliceAsBytes(&f16_b), .{ .default = .bitwise }, false);
    defer r_f16.deinit(gpa);
    try std.testing.expect(r_f16.passed);

    const fp8_a = [_]u8{ 0x38, 0x40 }; // 1.0, 2.0 in E4M3
    const fp8_b = [_]u8{ 0x39, 0x40 }; // 1.125, 2.0 (1 ULP)
    var r_e4m3 = try ref_compare.compareBuffers(gpa, .fp8_e4m3, &shape2, &fp8_a, &fp8_b, .{ .default = .{ .ulp = .{ .max_ulp = 1 } } }, false);
    defer r_e4m3.deinit(gpa);
    try std.testing.expect(r_e4m3.passed);

    const e5m2_a = [_]u8{ 0x3c, 0x40 }; // 1.0, 2.0 in E5M2
    const e5m2_b = [_]u8{ 0x3d, 0x40 }; // 1.25, 2.0 (1 ULP)
    var r_e5m2 = try ref_compare.compareBuffers(gpa, .fp8_e5m2, &shape2, &e5m2_a, &e5m2_b, .{ .default = .{ .ulp = .{ .max_ulp = 1 } } }, false);
    defer r_e5m2.deinit(gpa);
    try std.testing.expect(r_e5m2.passed);

    const e8m0_a = [_]u8{ 127, 128 };
    const e8m0_nan = [_]u8{ 127, 255 };
    var r_e8m0 = try ref_compare.compareBuffers(gpa, .e8m0, &shape2, &e8m0_nan, &e8m0_a, .{ .default = .{ .ulp = .{ .max_ulp = 255 } }, .require_finite = true }, false);
    defer r_e8m0.deinit(gpa);
    try std.testing.expect(!r_e8m0.passed);

    const empty_shape = [_]u64{ 0, 4 };
    var r_empty = try ref_compare.compareBuffers(gpa, .f32, &empty_shape, &.{}, &.{}, .{ .default = .{ .atol_rtol = .{ .atol = 0.0, .rtol = 0.0 } } }, false);
    defer r_empty.deinit(gpa);
    try std.testing.expect(r_empty.passed);

    const wrong_shape = [_]u64{ 3, 4 };
    const rank9_shape = [_]u64{ 1, 1, 1, 1, 1, 1, 1, 1, 2 };
    try std.testing.expectError(error.BufferSizeMismatch, ref_compare.compareBuffers(gpa, .f32, &wrong_shape, std.mem.sliceAsBytes(&fin_pair), std.mem.sliceAsBytes(&fin_pair), .{ .default = .bitwise }, false));
    try std.testing.expectError(error.BufferSizeMismatch, ref_compare.compareBuffers(gpa, .f32, &shape2, &.{ 1, 2, 3 }, &.{ 1, 2, 3 }, .{ .default = .bitwise }, false));
    try std.testing.expectError(error.InvalidRank, ref_compare.compareBuffers(gpa, .f32, &rank9_shape, std.mem.sliceAsBytes(&fin_pair), std.mem.sliceAsBytes(&fin_pair), .{ .default = .bitwise }, false));
    try std.testing.expectError(error.BufferSizeMismatch, ref_compare.buildHeatmap(gpa, .f32, std.mem.sliceAsBytes(&fin_pair), std.mem.sliceAsBytes(&fin_pair), &empty_shape));

    // 4. compareAgainstCache & readRefFieldMeta with tmpDir: bitwise hash-only fast path, .bin integrity, malformed JSON.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cache_dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(cache_dir);

    const ref_bytes = std.mem.sliceAsBytes(&ref10);
    const sha_hex = hash_keys.sha256Hex(ref_bytes);
    const two_nan = [_]f32{ std.math.nan(f32), std.math.inf(f32) };
    const nan_sha = hash_keys.sha256Hex(std.mem.sliceAsBytes(&two_nan));
    const non_hex_sha = "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz";
    const meta_json = try std.fmt.allocPrint(gpa,
        \\{{"outputs":{{
        \\  "out_hash_only":{{"sha256":"{s}","nbytes":{d},"element_type":"f32","has_bin":false}},
        \\  "out_with_bin":{{"sha256":"{s}","nbytes":{d},"element_type":"f32","has_bin":true}},
        \\  "out_corrupt_bin":{{"sha256":"{s}","nbytes":{d},"element_type":"f32","has_bin":true}},
        \\  "out_nan":{{"sha256":"{s}","nbytes":{d},"element_type":"f32","has_bin":false}},
        \\  "bad_nbytes":{{"sha256":"{s}","nbytes":-4,"element_type":"f32"}},
        \\  "bad_sha":{{"sha256":"short","nbytes":4,"element_type":"f32"}},
        \\  "bad_sha_hex":{{"sha256":"{s}","nbytes":4,"element_type":"f32"}},
        \\  "bad_type":{{"sha256":123,"nbytes":4,"element_type":"f32"}},
        \\  "bad_has_bin":{{"sha256":"{s}","nbytes":4,"element_type":"f32","has_bin":"yes"}}
        \\}}}}
    , .{ sha_hex, ref_bytes.len, sha_hex, ref_bytes.len, sha_hex, ref_bytes.len, nan_sha, 8, sha_hex, non_hex_sha, sha_hex });
    defer gpa.free(meta_json);
    try tmp.dir.writeFile(io, .{ .sub_path = "meta.json", .data = meta_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "out_with_bin.bin", .data = ref_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = "out_corrupt_bin.bin", .data = std.mem.sliceAsBytes(&got10) });

    // Bitwise SHA-256 fast path succeeds without any .bin file on disk.
    var c_fast = try ref_compare.compareAgainstCache(gpa, io, cache_dir, "out_hash_only", .f32, &shape10, ref_bytes, .{ .default = .bitwise }, false);
    defer c_fast.deinit(gpa);
    try std.testing.expect(c_fast.passed);

    // Bitwise SHA-256 fast path counts ALL non-finite elements (parity with compareBuffers).
    var c_nan = try ref_compare.compareAgainstCache(gpa, io, cache_dir, "out_nan", .f32, &shape2, std.mem.sliceAsBytes(&two_nan), .{ .default = .bitwise, .require_finite = true }, false);
    defer c_nan.deinit(gpa);
    try std.testing.expect(!c_nan.passed);
    try std.testing.expectEqual(@as(u64, 2), c_nan.non_finite_count);
    try std.testing.expectEqual(@as(u64, 2), c_nan.mismatch_count);

    // Hash mismatch with has_bin = false reports hash_only_mismatch with first_bad_index == null.
    var c_hash_miss = try ref_compare.compareAgainstCache(gpa, io, cache_dir, "out_hash_only", .f32, &shape10, std.mem.sliceAsBytes(&got10), .{ .default = .bitwise }, false);
    defer c_hash_miss.deinit(gpa);
    try std.testing.expect(!c_hash_miss.passed);
    try std.testing.expect(c_hash_miss.hash_only_mismatch);
    try std.testing.expectEqual(@as(?u64, null), c_hash_miss.first_bad_index);

    // Corrupt .bin whose digest disagrees with meta.json is rejected with CorruptRefCache.
    try std.testing.expectError(error.CorruptRefCache, ref_compare.compareAgainstCache(gpa, io, cache_dir, "out_corrupt_bin", .f32, &shape10, std.mem.sliceAsBytes(&got10), .{ .default = .bitwise }, false));

    // Mismatched dtype, shape, or >max_ndim rank rejected cleanly.
    try std.testing.expectError(error.InvalidRefMeta, ref_compare.compareAgainstCache(gpa, io, cache_dir, "out_hash_only", .bf16, &shape10, ref_bytes, .{ .default = .bitwise }, false));
    try std.testing.expectError(error.BufferSizeMismatch, ref_compare.compareAgainstCache(gpa, io, cache_dir, "out_hash_only", .f32, &wrong_shape, ref_bytes, .{ .default = .bitwise }, false));
    try std.testing.expectError(error.InvalidRank, ref_compare.compareAgainstCache(gpa, io, cache_dir, "out_nan", .f32, &rank9_shape, std.mem.sliceAsBytes(&two_nan), .{ .default = .bitwise }, false));

    // Malformed metadata fields rejected cleanly without panicking on JSON union tags.
    try std.testing.expectError(error.MissingRefField, ref_compare.readRefFieldMeta(gpa, io, cache_dir, "nonexistent"));
    try std.testing.expectError(error.InvalidRefMeta, ref_compare.readRefFieldMeta(gpa, io, cache_dir, "bad_nbytes"));
    try std.testing.expectError(error.InvalidRefMeta, ref_compare.readRefFieldMeta(gpa, io, cache_dir, "bad_sha"));
    try std.testing.expectError(error.InvalidRefMeta, ref_compare.readRefFieldMeta(gpa, io, cache_dir, "bad_sha_hex"));
    try std.testing.expectError(error.InvalidRefMeta, ref_compare.readRefFieldMeta(gpa, io, cache_dir, "bad_type"));
    try std.testing.expectError(error.InvalidRefMeta, ref_compare.readRefFieldMeta(gpa, io, cache_dir, "bad_has_bin"));

    // 5. Allocation failure injection on readRefFieldMeta, failing compareBuffers (heatmap), and compareAgainstCache (.bin + heatmap).
    const AllocCtx = struct {
        io: std.Io,
        cache_dir: []const u8,
        shape: []const u64,
        got: []const u8,
        ref: []const u8,
    };
    const ctx: AllocCtx = .{
        .io = io,
        .cache_dir = cache_dir,
        .shape = &shape10,
        .got = std.mem.sliceAsBytes(&got10),
        .ref = ref_bytes,
    };
    try std.testing.checkAllAllocationFailures(gpa, struct {
        fn run(a: std.mem.Allocator, c: AllocCtx) !void {
            _ = try ref_compare.readRefFieldMeta(a, c.io, c.cache_dir, "out_with_bin");
            var r_hm = try ref_compare.compareBuffers(a, .f32, c.shape, c.got, c.ref, .{ .default = .bitwise }, false);
            defer r_hm.deinit(a);
            try std.testing.expect(!r_hm.passed);
            var r_cache = try ref_compare.compareAgainstCache(a, c.io, c.cache_dir, "out_with_bin", .f32, c.shape, c.got, .{ .default = .bitwise }, false);
            defer r_cache.deinit(a);
            try std.testing.expect(!r_cache.passed);
        }
    }.run, .{ctx});
}

test "all registered ops validate and plan cleanly on canonical cases and reject invalid tensor boundaries" {
    @setEvalBranchQuota(200_000);
    const kc = cases.kc;

    inline for (host.all_ops) |entry| {
        const Op = entry.Op;
        const Params = Op.Params;
        const s_info = @typeInfo(Params).@"struct";
        const N = s_info.field_names.len;
        const op_cases = cases.casesForOp(entry.name);

        // Pick the first non-empty CUDA-resident case so every op is exercised on non-trivial GPU tensor boundaries.
        const case_idx: usize = blk: {
            for (op_cases, 0..) |c, ci| {
                var ok = true;
                inline for (s_info.field_names, s_info.field_types) |fname, ft| {
                    switch (comptime tl.ParamKind.fromZigType(ft)) {
                        .tensor => {
                            const inp = @field(c.inputs, fname);
                            if (inp.is_cpu) ok = false;
                            for (inp.axes) |ax| if (ax.extent == 0) {
                                ok = false;
                            };
                        },
                        .opt_tensor => if (@field(c.inputs, fname)) |inp| {
                            if (inp.is_cpu) ok = false;
                            for (inp.axes) |ax| if (ax.extent == 0) {
                                ok = false;
                            };
                        },
                        .mut_tensor, .opt_mut_tensor => {
                            const spec = @field(c.outputs, fname);
                            if (spec.is_cpu) ok = false;
                            if (spec.axes) |axes| {
                                for (axes) |ax| if (ax.extent == 0) {
                                    ok = false;
                                };
                            }
                        },
                        else => {},
                    }
                }
                if (ok) break :blk ci;
            }
            return error.NoNonEmptyCudaCase;
        };
        const c = op_cases[case_idx];
        const dev = DeviceInfo.synthetic(c.min_sm_arch, 128);
        const layouts = try dump_json.resolveCaseLayouts(Op, c);

        var dls: [N]tl.DLTensor = undefined;
        var shapes: [N][tl.max_ndim]i64 = @splat(@splat(0));
        var strides: [N][tl.max_ndim]i64 = @splat(@splat(0));
        var has_dl: [N]bool = @splat(false);
        var is_nonempty: [N]bool = @splat(false);
        var base_addr: u64 = 0x1000_0000;
        var ws_bytes: u64 = 0;
        var ws_ptr: u64 = 0x8000_0000;
        var ws_field_idx: ?usize = null;

        var params: Params = undefined;
        inline for (s_info.field_names, s_info.field_types, 0..) |fname, ft, i| {
            const k = comptime tl.ParamKind.fromZigType(ft);
            switch (k) {
                .tensor => {
                    const inp: kc.TensorInput = @field(c.inputs, fname);
                    var numel: u64 = 1;
                    for (inp.axes, 0..) |ax, d| {
                        shapes[i][d] = @intCast(ax.extent);
                        numel *= ax.extent;
                    }
                    const st_ptr: ?[*]i64 = if (inp.stride_override) |so| blk_st: {
                        for (so, 0..) |s_v, d| strides[i][d] = @intCast(s_v);
                        break :blk_st &strides[i];
                    } else null;
                    dls[i] = .{
                        .data = @ptrFromInt(base_addr),
                        .device = .{ .device_type = if (inp.is_cpu) tl.kDLCPU else tl.kDLCUDA, .device_id = 0 },
                        .ndim = @intCast(inp.axes.len),
                        .dtype = inp.element_type.toDL(),
                        .shape = &shapes[i],
                        .strides = st_ptr,
                        .byte_offset = 0,
                    };
                    base_addr += 0x100_0000;
                    has_dl[i] = true;
                    is_nonempty[i] = numel > 0;
                    @field(params, fname) = .{ .dl = &dls[i] };
                },
                .opt_tensor => {
                    if (@field(c.inputs, fname)) |inp| {
                        var numel: u64 = 1;
                        for (inp.axes, 0..) |ax, d| {
                            shapes[i][d] = @intCast(ax.extent);
                            numel *= ax.extent;
                        }
                        const st_ptr: ?[*]i64 = if (inp.stride_override) |so| blk_st: {
                            for (so, 0..) |s_v, d| strides[i][d] = @intCast(s_v);
                            break :blk_st &strides[i];
                        } else null;
                        dls[i] = .{
                            .data = @ptrFromInt(base_addr),
                            .device = .{ .device_type = if (inp.is_cpu) tl.kDLCPU else tl.kDLCUDA, .device_id = 0 },
                            .ndim = @intCast(inp.axes.len),
                            .dtype = inp.element_type.toDL(),
                            .shape = &shapes[i],
                            .strides = st_ptr,
                            .byte_offset = 0,
                        };
                        base_addr += 0x100_0000;
                        has_dl[i] = true;
                        is_nonempty[i] = numel > 0;
                        @field(params, fname) = .{ .dl = &dls[i] };
                    } else {
                        @field(params, fname) = null;
                    }
                },
                .mut_tensor => {
                    const ob: tl.HostLayoutEvaluator.OutputBuffer = @field(layouts, fname);
                    const numel = try ob.numel();
                    for (0..ob.ndim) |d| shapes[i][d] = @intCast(ob.shape[d]);
                    const st_ptr: ?[*]i64 = if (ob.has_custom_strides) blk_st: {
                        for (0..ob.ndim) |d| strides[i][d] = @intCast(ob.strides[d]);
                        break :blk_st &strides[i];
                    } else null;
                    dls[i] = .{
                        .data = @ptrFromInt(base_addr),
                        .device = ob.device,
                        .ndim = ob.ndim,
                        .dtype = ob.element_type.toDL(),
                        .shape = &shapes[i],
                        .strides = st_ptr,
                        .byte_offset = 0,
                    };
                    if (ob.role == .workspace) {
                        ws_ptr = base_addr;
                        ws_bytes = try ob.nbytes();
                        ws_field_idx = i;
                    }
                    base_addr += 0x100_0000;
                    has_dl[i] = true;
                    is_nonempty[i] = numel > 0;
                    @field(params, fname) = .{ .dl = &dls[i] };
                },
                .opt_mut_tensor => {
                    if (@field(layouts, fname)) |ob| {
                        const numel = try ob.numel();
                        for (0..ob.ndim) |d| shapes[i][d] = @intCast(ob.shape[d]);
                        const st_ptr: ?[*]i64 = if (ob.has_custom_strides) blk_st: {
                            for (0..ob.ndim) |d| strides[i][d] = @intCast(ob.strides[d]);
                            break :blk_st &strides[i];
                        } else null;
                        dls[i] = .{
                            .data = @ptrFromInt(base_addr),
                            .device = ob.device,
                            .ndim = ob.ndim,
                            .dtype = ob.element_type.toDL(),
                            .shape = &shapes[i],
                            .strides = st_ptr,
                            .byte_offset = 0,
                        };
                        if (ob.role == .workspace) {
                            ws_ptr = base_addr;
                            ws_bytes = try ob.nbytes();
                            ws_field_idx = i;
                        }
                        base_addr += 0x100_0000;
                        has_dl[i] = true;
                        is_nonempty[i] = numel > 0;
                        @field(params, fname) = .{ .dl = &dls[i] };
                    } else {
                        @field(params, fname) = null;
                    }
                },
                .int => @field(params, fname) = if (comptime ft == tl.Dim) @fromBackingInt(@field(c.inputs, fname)) else @field(c.inputs, fname),
                .int_enum, .float, .bool => @field(params, fname) = @field(c.inputs, fname),
            }
        }

        const env: host.runtime.context.PlanEnv = .{ .dev = dev, .workspace = .{ .ptr = if (ws_bytes > 0) ws_ptr else 0, .bytes = ws_bytes } };

        // 1. Canonical case must pass both output validation and Op.plan cleanly.
        try bind.validateOutputBuffers(Op, dev, params);
        const planned = try Op.plan(env, params);
        try std.testing.expect(planned != null);
        if (ws_field_idx) |wi| {
            if (ws_bytes > 0 and comptime (@hasDecl(Op, "allocate_workspace") and Op.allocate_workspace)) {
                const orig_ws_dim = shapes[wi][0];
                if (orig_ws_dim > 0) {
                    // Independently shrink explicit workspace while PlanEnv workspace remains ample.
                    shapes[wi][0] = orig_ws_dim - 1;
                    try std.testing.expectError(error.WorkspaceTooSmall, Op.plan(env, params));
                    shapes[wi][0] = orig_ws_dim;
                }
            } else if (comptime @hasField(Op.Params, "workspace") and (!@hasDecl(Op, "allocate_workspace") or !Op.allocate_workspace)) {
                if (ws_bytes > 0) {
                    // Independently shrink PlanEnv workspace while explicit tensor metadata remains intact.
                    const reduced_budget = ws_bytes - 1;
                    const reduced = Op.plan(.{
                        .dev = dev,
                        .workspace = .{ .ptr = ws_ptr, .bytes = reduced_budget },
                    }, params);
                    if (reduced) |opt_exec| {
                        const exec = opt_exec orelse return error.TestUnexpectedResult;
                        const ExecT = @TypeOf(exec);
                        const required_ws: u64 = if (comptime @hasField(ExecT, "choice") and @hasField(@FieldType(ExecT, "choice"), "total_workspace_bytes"))
                            exec.choice.total_workspace_bytes
                        else if (comptime @hasField(ExecT, "choice") and @hasField(@FieldType(ExecT, "choice"), "workspace_bytes"))
                            exec.choice.workspace_bytes
                        else if (comptime @hasField(ExecT, "selected") and @hasField(@FieldType(ExecT, "selected"), "ws"))
                            exec.selected.ws.total_bytes
                        else if (comptime @hasField(ExecT, "ws") and @typeInfo(@FieldType(ExecT, "ws")) == .@"struct")
                            exec.ws.total_bytes
                        else
                            @compileError("unhandled Exec workspace extraction for " ++ @typeName(ExecT));
                        try std.testing.expect(required_ws <= reduced_budget);
                    } else |err| {
                        try std.testing.expect(err == error.WorkspaceTooSmall or err == error.WorkspaceRequired);
                    }
                }
            }
        }

        // 2. Mutate every non-empty required MutTensor output: null data, CPU device, wrong device_id, wrong shape/dtype.
        inline for (s_info.field_names, s_info.field_types, 0..) |fname, ft, i| {
            const k = comptime tl.ParamKind.fromZigType(ft);
            if (k == .mut_tensor and has_dl[i] and is_nonempty[i]) {
                const ob: tl.HostLayoutEvaluator.OutputBuffer = @field(layouts, fname);
                if (ob.role != .workspace) {
                    const orig = dls[i];
                    defer dls[i] = orig;

                    // Null data pointer rejected by validateOutputBuffers.
                    dls[i].data = null;
                    try std.testing.expectError(error.NullPointer, bind.validateOutputBuffers(Op, dev, params));
                    dls[i] = orig;

                    // CPU tensor rejected with ExpectedCudaTensor (via Op.plan for randn, validateOutputBuffers for all others).
                    dls[i].device.device_type = tl.kDLCPU;
                    if (comptime std.mem.eql(u8, entry.name, "randn")) {
                        try std.testing.expectError(error.ExpectedCudaTensor, Op.plan(env, params));
                    } else {
                        try std.testing.expectError(error.ExpectedCudaTensor, bind.validateOutputBuffers(Op, dev, params));
                    }
                    dls[i] = orig;

                    // Wrong device ID, dtype, and shape rejected with exact errors.
                    if (!std.mem.eql(u8, entry.name, "randn")) {
                        dls[i].device.device_id = 1;
                        try std.testing.expectError(error.DeviceMismatch, bind.validateOutputBuffers(Op, dev, params));
                        dls[i] = orig;

                        const alt_et: tl.ElementType = if (ob.element_type == .i64) .bf16 else .i64;
                        const spec = @field(c.outputs, fname);
                        if (spec.element_type == null and spec.axes == null) {
                            dls[i].dtype = alt_et.toDL();
                            try std.testing.expectError(error.InvalidDtype, bind.validateOutputBuffers(Op, dev, params));
                            dls[i] = orig;
                        }
                        if (spec.axes == null and ob.ndim > 0) {
                            const orig_dim0 = shapes[i][0];
                            shapes[i][0] = orig_dim0 + 1;
                            defer shapes[i][0] = orig_dim0;
                            try std.testing.expectError(error.ShapeMismatch, bind.validateOutputBuffers(Op, dev, params));
                        }
                    }
                }
            }
        }

        // 3. Mutate every non-empty required Tensor input: CPU device, null pointer, address overflow, and negative stride.
        inline for (s_info.field_names, s_info.field_types, 0..) |_, ft, i| {
            const k = comptime tl.ParamKind.fromZigType(ft);
            if (k == .tensor and has_dl[i] and is_nonempty[i]) {
                const orig = dls[i];
                defer dls[i] = orig;

                dls[i].device.device_type = tl.kDLCPU;
                try std.testing.expectError(error.ExpectedCudaTensor, bind.validateOutputBuffers(Op, dev, params));
                dls[i] = orig;

                dls[i].data = null;
                try std.testing.expectError(error.NullPointer, bind.validateOutputBuffers(Op, dev, params));
                dls[i] = orig;

                // Address overflow on non-empty input tensor rejected centrally.
                dls[i].byte_offset = std.math.maxInt(u64) - 8;
                try std.testing.expectError(error.AddressOverflow, bind.validateOutputBuffers(Op, dev, params));
                dls[i] = orig;

                // Negative stride on non-empty input tensor rejected centrally.
                if (orig.ndim > 0) {
                    var neg_st: [tl.max_ndim]i64 = @splat(1);
                    neg_st[0] = -1;
                    dls[i].strides = &neg_st;
                    try std.testing.expectError(error.InvalidStride, bind.validateOutputBuffers(Op, dev, params));
                    dls[i] = orig;
                }
            }
        }
    }
}

test "gemm_fp8.plan, attn_fwd.plan, and scale validation enforce alignment, TMA, and scalar-scale boundaries" {
    const dev89 = DeviceInfo.synthetic(89, 142);
    const dev90 = DeviceInfo.synthetic(90, 132);
    const dev100 = DeviceInfo.synthetic(100, 148);
    var a_sh = [_]i64{ 128, 512 };
    var b_sh = [_]i64{ 256, 512 };
    var out_sh = [_]i64{ 128, 256 };
    var atom4_sh = [_]i64{ 1, 1, 32, 16 };
    var mxfp8_a_sh = [_]i64{ 1, 4, 32, 16 };
    var mxfp8_b_sh = [_]i64{ 2, 4, 32, 16 };
    var b_2d_sc_sh = [_]i64{ 2, 4 };

    const a_dl = makeDL(0x10000, .fp8_e4m3, &a_sh, null, tl.kDLCUDA, 0, 0);
    const b_dl = makeDL(0x20000, .fp8_e4m3, &b_sh, null, tl.kDLCUDA, 0, 0);
    const out_dl = makeDL(0x30000, .bf16, &out_sh, null, tl.kDLCUDA, 0, 0);

    // 4D E8M0 atom (MXFP8): aligned control [1, 4, 32, 16] / [2, 4, 32, 16] succeeds first, then misaligned fails.
    const ok_a_atom = makeDL(0x40000, .e8m0, &mxfp8_a_sh, null, tl.kDLCUDA, 0, 0);
    const bad_a_atom = makeDL(0x40004, .e8m0, &mxfp8_a_sh, null, tl.kDLCUDA, 0, 0);
    const ok_b_atom = makeDL(0x50000, .e8m0, &mxfp8_b_sh, null, tl.kDLCUDA, 0, 0);
    const mxfp8_base: host.ops.gemm.GemmFp8Params = .{
        .a = .{ .dl = &a_dl },
        .b = .{ .dl = &b_dl },
        .b_up = null,
        .a_scale = .{ .dl = &ok_a_atom },
        .b_scale = .{ .dl = &ok_b_atom },
        .up_scale = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .fast_accum = false,
        .out = .{ .dl = &out_dl },
        .workspace = null,
    };
    try std.testing.expect((try host.ops.gemm.gemm_fp8.plan(.{ .dev = dev89 }, mxfp8_base)) != null);
    var mxfp8_bad = mxfp8_base;
    mxfp8_bad.a_scale = .{ .dl = &bad_a_atom };
    try std.testing.expectError(error.AlignmentRequired, host.ops.gemm.gemm_fp8.plan(.{ .dev = dev89 }, mxfp8_bad));

    // Scalar 0-D rowwise scale rejected cleanly without underflow on ndim - 1.
    const scalar_scale = tl.HostLayoutEvaluator.TensorDescriptor.init(&.{}, .f32);
    const row_scale = tl.HostLayoutEvaluator.TensorDescriptor.init(&.{ 256, 1 }, .f32);
    try std.testing.expectError(error.InvalidScaleShape, host.ops.gemm.validateScaleShapes(.rowwise, scalar_scale, row_scale, null, 1, 256, 512, false));

    // 4D swizzled E8M0 a_scale + 2D E8M0 block128 b_scale: SM89 accepts 1-byte alignment; SM100 requires 4-byte alignment.
    const a_sc_4d = makeDL(0x60000, .e8m0, &atom4_sh, null, tl.kDLCUDA, 0, 0);
    const b_sc_1b = makeDL(0x70001, .e8m0, &b_2d_sc_sh, null, tl.kDLCUDA, 0, 0);
    const b_sc_4b = makeDL(0x70004, .e8m0, &b_2d_sc_sh, null, tl.kDLCUDA, 0, 0);
    const base_2d: host.ops.gemm.GemmFp8Params = .{
        .a = .{ .dl = &a_dl },
        .b = .{ .dl = &b_dl },
        .b_up = null,
        .a_scale = .{ .dl = &a_sc_4d },
        .b_scale = .{ .dl = &b_sc_1b },
        .up_scale = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .fast_accum = false,
        .out = .{ .dl = &out_dl },
        .workspace = null,
    };
    try std.testing.expect((try host.ops.gemm.gemm_fp8.plan(.{ .dev = dev89 }, base_2d)) != null);
    try std.testing.expectError(error.AlignmentRequired, host.ops.gemm.gemm_fp8.plan(.{ .dev = dev100 }, base_2d));
    var ok_100 = base_2d;
    ok_100.b_scale = .{ .dl = &b_sc_4b };
    try std.testing.expect((try host.ops.gemm.gemm_fp8.plan(.{ .dev = dev100 }, ok_100)) != null);

    // SM90 attn_fwd.plan rejects TMA-misaligned Q (byte_offset = 2) and empty varlen cu_seqlens_q ([0]).
    var q_sh = [_]i64{ 1, 128, 8, 128 };
    var lse_sh = [_]i64{ 1, 8, 128 };
    const q_ok = makeDL(0x10000, .bf16, &q_sh, null, tl.kDLCUDA, 0, 0);
    const q_misaligned = makeDL(0x10000, .bf16, &q_sh, null, tl.kDLCUDA, 0, 2);
    const lse_ok = makeDL(0x40000, .f32, &lse_sh, null, tl.kDLCUDA, 0, 0);
    const attn_env: host.runtime.context.PlanEnv = .{ .dev = dev90, .workspace = .{ .ptr = 0x50000, .bytes = 1024 * 1024 } };
    const attn_ok_p: host.ops.attn.AttnFwdParams = .{
        .q = .{ .dl = &q_ok },
        .k = .{ .dl = &q_ok },
        .v = .{ .dl = &q_ok },
        .cu_seqlens_q = null,
        .cu_seqlens_k = null,
        .max_seqlen_q = @fromBackingInt(128),
        .max_seqlen_k = @fromBackingInt(128),
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &q_ok },
        .lse = .{ .dl = &lse_ok },
        .workspace = null,
    };
    try std.testing.expect((try host.ops.attn.attn_fwd.plan(attn_env, attn_ok_p)) != null);
    var attn_bad_tma = attn_ok_p;
    attn_bad_tma.q = .{ .dl = &q_misaligned };
    try std.testing.expectError(error.AlignmentRequired, host.ops.attn.attn_fwd.plan(attn_env, attn_bad_tma));
    // SM80 also enforces 16B base alignment and 8-element vector outer strides; padded 8-element row stride is accepted.
    const dev80 = DeviceInfo.synthetic(80, 108);
    const attn_env80: host.runtime.context.PlanEnv = .{ .dev = dev80, .workspace = .{ .ptr = 0x50000, .bytes = 1024 * 1024 } };
    try std.testing.expectError(error.AlignmentRequired, host.ops.attn.attn_fwd.plan(attn_env80, attn_bad_tma));
    var bad_o_st = [_]i64{ 131200, 1025, 128, 1 };
    var good_pad_o_st = [_]i64{ 132096, 1032, 128, 1 };
    const o_bad_vec = makeDL(0x20000, .bf16, &q_sh, &bad_o_st, tl.kDLCUDA, 0, 0);
    const o_pad_vec = makeDL(0x20000, .bf16, &q_sh, &good_pad_o_st, tl.kDLCUDA, 0, 0);
    var attn_bad_vec = attn_ok_p;
    attn_bad_vec.out = .{ .dl = &o_bad_vec };
    try std.testing.expectError(error.InvalidStride, host.ops.attn.attn_fwd.plan(attn_env, attn_bad_vec));
    try std.testing.expectError(error.InvalidStride, host.ops.attn.attn_fwd.plan(attn_env80, attn_bad_vec));
    var attn_pad_vec = attn_ok_p;
    attn_pad_vec.out = .{ .dl = &o_pad_vec };
    try std.testing.expect((try host.ops.attn.attn_fwd.plan(attn_env, attn_pad_vec)) != null);
    try std.testing.expect((try host.ops.attn.attn_fwd.plan(attn_env80, attn_pad_vec)) != null);

    // Misaligned LSE base address (byte_offset = 2) is rejected; singleton TMA stride normalization never overflows.
    const lse_misaligned = makeDL(0x40000, .f32, &lse_sh, null, tl.kDLCUDA, 0, 2);
    var attn_bad_lse = attn_ok_p;
    attn_bad_lse.lse = .{ .dl = &lse_misaligned };
    try std.testing.expectError(error.AlignmentRequired, host.ops.attn.attn_fwd.plan(attn_env, attn_bad_lse));

    var sgl_sh = [_]i64{ 1, 2, 1, 128 };
    var sgl_ovf_st = [_]i64{ 0, @as(i64, 1) << 62, 128, 1 };
    var sgl_ok_st = [_]i64{ 0, 128, 1, 1 };
    var sgl_lse_sh = [_]i64{ 1, 1, 2 };
    const sgl_ovf_dl = makeDL(0x10000, .bf16, &sgl_sh, &sgl_ovf_st, tl.kDLCUDA, 0, 0);
    const sgl_ok_dl = makeDL(0x10000, .bf16, &sgl_sh, &sgl_ok_st, tl.kDLCUDA, 0, 0);
    const sgl_lse_dl = makeDL(0x40000, .f32, &sgl_lse_sh, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidStride, host.ops.attn.attnTmaStridesBytes(&sgl_ovf_dl, false));
    try std.testing.expectEqual([3]u64{ 256, 256, 256 }, try host.ops.attn.attnTmaStridesBytes(&sgl_ok_dl, false));
    var sgl_ovf_p = attn_ok_p;
    sgl_ovf_p.q = .{ .dl = &sgl_ovf_dl };
    sgl_ovf_p.k = .{ .dl = &sgl_ok_dl };
    sgl_ovf_p.v = .{ .dl = &sgl_ok_dl };
    sgl_ovf_p.out = .{ .dl = &sgl_ok_dl };
    sgl_ovf_p.lse = .{ .dl = &sgl_lse_dl };
    try std.testing.expectError(error.InvalidStride, host.ops.attn.attn_fwd.plan(attn_env, sgl_ovf_p));
    sgl_ovf_p.q = .{ .dl = &sgl_ok_dl };
    try std.testing.expect((try host.ops.attn.attn_fwd.plan(attn_env, sgl_ovf_p)) != null);

    // Near-maxInt(u64) workspace pointer with 1 byte never overflows alignment rounding.
    try std.testing.expectError(
        error.WorkspaceRequired,
        host.ops.attn.attn_fwd.plan(.{ .dev = dev90, .workspace = .{ .ptr = 0xfffffffffffffff0, .bytes = 1 } }, attn_ok_p),
    );

    // SM100 rowwise gemm_fp8 rejects noncontiguous and broadcast 2D scales (no scale stride ABI on SM100).
    var fp8_256_sh = [_]i64{ 256, 512 };
    var fp8_out_sh = [_]i64{ 256, 256 };
    var sc_256_sh = [_]i64{ 256, 1 };
    var sc_gap_st = [_]i64{ 2, 1 };
    var sc_bcast_st = [_]i64{ 0, 1 };
    const fp8_a = makeDL(0x10000, .fp8_e4m3, &fp8_256_sh, null, tl.kDLCUDA, 0, 0);
    const fp8_b = makeDL(0x20000, .fp8_e4m3, &fp8_256_sh, null, tl.kDLCUDA, 0, 0);
    const fp8_o = makeDL(0x30000, .bf16, &fp8_out_sh, null, tl.kDLCUDA, 0, 0);
    const sc_contig = makeDL(0x40000, .f32, &sc_256_sh, null, tl.kDLCUDA, 0, 0);
    const sc_gap = makeDL(0x40000, .f32, &sc_256_sh, &sc_gap_st, tl.kDLCUDA, 0, 0);
    const sc_bcast = makeDL(0x40000, .f32, &sc_256_sh, &sc_bcast_st, tl.kDLCUDA, 0, 0);
    const env100: host.runtime.context.PlanEnv = .{ .dev = dev100, .workspace = .{ .ptr = 0x50000, .bytes = 16 * 1024 * 1024 } };
    const fp8_100_base: host.ops.gemm.GemmFp8Params = .{
        .a = .{ .dl = &fp8_a },
        .b = .{ .dl = &fp8_b },
        .b_up = null,
        .a_scale = .{ .dl = &sc_contig },
        .b_scale = .{ .dl = &sc_contig },
        .up_scale = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .fast_accum = false,
        .out = .{ .dl = &fp8_o },
        .workspace = null,
    };
    try std.testing.expect((try host.ops.gemm.gemm_fp8.plan(env100, fp8_100_base)) != null);
    var fp8_100_gap = fp8_100_base;
    fp8_100_gap.a_scale = .{ .dl = &sc_gap };
    try std.testing.expectError(error.ExpectedContiguous, host.ops.gemm.gemm_fp8.plan(env100, fp8_100_gap));
    var fp8_100_bcast = fp8_100_base;
    fp8_100_bcast.a_scale = .{ .dl = &sc_bcast };
    try std.testing.expectError(error.ExpectedContiguous, host.ops.gemm.gemm_fp8.plan(env100, fp8_100_bcast));

    // Packed block128 FP8 kernels on SM120 (f32) and SM100 (e8m0) require 4-element padded K pitch on b_scale:
    // M=N=K=256 -> k_blocks=2, k_pitch=4 -> [2, 2] must reject while [2, 4] succeeds.
    const dev120 = DeviceInfo.synthetic(120, 128);
    const env120: host.runtime.context.PlanEnv = .{ .dev = dev120, .workspace = .{ .ptr = 0x50000, .bytes = 16 * 1024 * 1024 } };
    var fp8_256x256_sh = [_]i64{ 256, 256 };
    var sa_atom_sh = [_]i64{ 2, 1, 32, 16 };
    var sb_short_sh = [_]i64{ 2, 2 };
    var sb_pad_sh = [_]i64{ 2, 4 };
    const fp8_256_mat = makeDL(0x10000, .fp8_e4m3, &fp8_256x256_sh, null, tl.kDLCUDA, 0, 0);
    const sa_f32_atom = makeDL(0x40000, .f32, &sa_atom_sh, null, tl.kDLCUDA, 0, 0);
    const sb_f32_short = makeDL(0x48000, .f32, &sb_short_sh, null, tl.kDLCUDA, 0, 0);
    const sb_f32_pad = makeDL(0x48000, .f32, &sb_pad_sh, null, tl.kDLCUDA, 0, 0);
    var sm120_b128 = fp8_100_base;
    sm120_b128.a = .{ .dl = &fp8_256_mat };
    sm120_b128.b = .{ .dl = &fp8_256_mat };
    sm120_b128.a_scale = .{ .dl = &sa_f32_atom };
    sm120_b128.b_scale = .{ .dl = &sb_f32_short };
    try std.testing.expectError(error.InvalidScaleShape, host.ops.gemm.gemm_fp8.plan(env120, sm120_b128));
    sm120_b128.b_scale = .{ .dl = &sb_f32_pad };
    try std.testing.expect((try host.ops.gemm.gemm_fp8.plan(env120, sm120_b128)) != null);

    const sa_e8m0_atom = makeDL(0x40000, .e8m0, &sa_atom_sh, null, tl.kDLCUDA, 0, 0);
    const sb_e8m0_short = makeDL(0x48000, .e8m0, &sb_short_sh, null, tl.kDLCUDA, 0, 0);
    const sb_e8m0_pad = makeDL(0x48000, .e8m0, &sb_pad_sh, null, tl.kDLCUDA, 0, 0);
    var sm100_b128 = sm120_b128;
    sm100_b128.a_scale = .{ .dl = &sa_e8m0_atom };
    sm100_b128.b_scale = .{ .dl = &sb_e8m0_short };
    try std.testing.expectError(error.InvalidScaleShape, host.ops.gemm.gemm_fp8.plan(env100, sm100_b128));
    sm100_b128.b_scale = .{ .dl = &sb_e8m0_pad };
    try std.testing.expect((try host.ops.gemm.gemm_fp8.plan(env100, sm100_b128)) != null);

    // SM89 block128 swizzled 4D A-scale enforces exact k_atoms pitch when m_atoms > 1:
    // M=K=256 -> m_atoms=2, k_atoms=1 -> [2, 2, 32, 16] rejects while [2, 1, 32, 16] succeeds.
    var sa_over_sh = [_]i64{ 2, 2, 32, 16 };
    const sa_f32_over = makeDL(0x40000, .f32, &sa_over_sh, null, tl.kDLCUDA, 0, 0);
    const env89_b128: host.runtime.context.PlanEnv = .{ .dev = dev89, .workspace = .{ .ptr = 0x50000, .bytes = 16 * 1024 * 1024 } };
    var sm89_b128 = sm120_b128;
    sm89_b128.a_scale = .{ .dl = &sa_f32_over };
    try std.testing.expectError(error.InvalidScaleShape, host.ops.gemm.gemm_fp8.plan(env89_b128, sm89_b128));
    sm89_b128.a_scale = .{ .dl = &sa_f32_atom };
    try std.testing.expect((try host.ops.gemm.gemm_fp8.plan(env89_b128, sm89_b128)) != null);

    // SM120 tail A-scale byte offset must use physical atom-row stride regardless of overallocated leading atom rows.
    var sm120_a384_sh = [_]i64{ 384, 256 };
    var sm120_b12288_sh = [_]i64{ 12288, 256 };
    var sm120_out384_sh = [_]i64{ 384, 12288 };
    var sm120_sa_exact_sh = [_]i64{ 3, 1, 32, 16 };
    var sm120_sa_over_sh = [_]i64{ 6, 1, 32, 16 };
    var sm120_sb_sh = [_]i64{ 96, 4 };
    const sm120_a384 = makeDL(0x10000, .fp8_e4m3, &sm120_a384_sh, null, tl.kDLCUDA, 0, 0);
    const sm120_b12288 = makeDL(0x20000, .fp8_e4m3, &sm120_b12288_sh, null, tl.kDLCUDA, 0, 0);
    const sm120_out384 = makeDL(0x30000, .bf16, &sm120_out384_sh, null, tl.kDLCUDA, 0, 0);
    const sm120_sa_exact = makeDL(0x40000, .f32, &sm120_sa_exact_sh, null, tl.kDLCUDA, 0, 0);
    const sm120_sa_over = makeDL(0x40000, .f32, &sm120_sa_over_sh, null, tl.kDLCUDA, 0, 0);
    const sm120_sb = makeDL(0x50000, .f32, &sm120_sb_sh, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectEqual(@as(u64, 4096), host.ops.gemm.sm120TailScaleAOffset(.fp8_block128_f32, &sm120_sa_exact, 256));
    try std.testing.expectEqual(@as(u64, 4096), host.ops.gemm.sm120TailScaleAOffset(.fp8_block128_f32, &sm120_sa_over, 256));
    const sm120_sa_e8_exact = makeDL(0x40000, .e8m0, &sm120_sa_exact_sh, null, tl.kDLCUDA, 0, 0);
    const sm120_sa_e8_over = makeDL(0x40000, .e8m0, &sm120_sa_over_sh, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectEqual(@as(u64, 1024), host.ops.gemm.sm120TailScaleAOffset(.fp8_block128_e8m0, &sm120_sa_e8_exact, 256));
    try std.testing.expectEqual(@as(u64, 1024), host.ops.gemm.sm120TailScaleAOffset(.fp8_block128_e8m0, &sm120_sa_e8_over, 256));
    var sm120_mx_exact_sh = [_]i64{ 3, 2, 32, 16 };
    var sm120_mx_over_sh = [_]i64{ 7, 2, 32, 16 };
    const sm120_mx_exact = makeDL(0x40000, .e8m0, &sm120_mx_exact_sh, null, tl.kDLCUDA, 0, 0);
    const sm120_mx_over = makeDL(0x40000, .e8m0, &sm120_mx_over_sh, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectEqual(@as(u64, 2048), host.ops.gemm.sm120TailScaleAOffset(.mxfp8, &sm120_mx_exact, 256));
    try std.testing.expectEqual(@as(u64, 2048), host.ops.gemm.sm120TailScaleAOffset(.mxfp8, &sm120_mx_over, 256));
    var sm120_rw_exact_sh = [_]i64{384};
    var sm120_rw_over_sh = [_]i64{768};
    const sm120_rw_exact = makeDL(0x40000, .f32, &sm120_rw_exact_sh, null, tl.kDLCUDA, 0, 0);
    const sm120_rw_over = makeDL(0x40000, .f32, &sm120_rw_over_sh, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectEqual(@as(u64, 1024), host.ops.gemm.sm120TailScaleAOffset(.fp8_rowwise, &sm120_rw_exact, 256));
    try std.testing.expectEqual(@as(u64, 1024), host.ops.gemm.sm120TailScaleAOffset(.fp8_rowwise, &sm120_rw_over, 256));
    const env120_tail: host.runtime.context.PlanEnv = .{ .dev = dev120, .workspace = .{ .ptr = 0x50000, .bytes = 256 * 1024 * 1024 } };
    const sm120_over_exec = (try host.ops.gemm.gemm_fp8.plan(env120_tail, .{
        .a = .{ .dl = &sm120_a384 },
        .b = .{ .dl = &sm120_b12288 },
        .b_up = null,
        .a_scale = .{ .dl = &sm120_sa_over },
        .b_scale = .{ .dl = &sm120_sb },
        .up_scale = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .fast_accum = false,
        .out = .{ .dl = &sm120_out384 },
        .workspace = null,
    })).?;
    if (sm120_over_exec.choice.tail_kernel != null) {
        const split_row = (sm120_over_exec.choice.bands - sm120_over_exec.choice.tail_bands) * 128;
        try std.testing.expectEqual(
            host.ops.gemm.sm120TailScaleAOffset(sm120_over_exec.choice.recipe, &sm120_sa_exact, split_row),
            host.ops.gemm.sm120TailScaleAOffset(sm120_over_exec.choice.recipe, &sm120_sa_over, split_row),
        );
    }

    // Non-SM89 rowwise GLU paths have no scalar-broadcast stride and must reject undersized [1] scales
    // while SM89 preserves zero-stride broadcast for scalar scales.
    var glu_a_sh = [_]i64{ 384, 128 };
    var glu_w1_sh = [_]i64{ 12288, 128 };
    var glu_h_sh = [_]i64{ 384, 6144 };
    var glu_hs_sh = [_]i64{ 384, 1 };
    var glu_z_sh = [_]i64{ 384, 12288 };
    var glu_sc1_sh = [_]i64{1};
    var glu_sa_sh = [_]i64{384};
    var glu_sw_sh = [_]i64{12288};
    const glu_a = makeDL(0x10000, .fp8_e4m3, &glu_a_sh, null, tl.kDLCUDA, 0, 0);
    const glu_w1 = makeDL(0x20000, .fp8_e4m3, &glu_w1_sh, null, tl.kDLCUDA, 0, 0);
    const glu_h = makeDL(0x30000, .fp8_e4m3, &glu_h_sh, null, tl.kDLCUDA, 0, 0);
    const glu_hs = makeDL(0x40000, .f32, &glu_hs_sh, null, tl.kDLCUDA, 0, 0);
    const glu_z = makeDL(0x50000, .bf16, &glu_z_sh, null, tl.kDLCUDA, 0, 0);
    const glu_sc1 = makeDL(0x60000, .f32, &glu_sc1_sh, null, tl.kDLCUDA, 0, 0);
    const glu_sa = makeDL(0x70000, .f32, &glu_sa_sh, null, tl.kDLCUDA, 0, 0);
    const glu_sw = makeDL(0x80000, .f32, &glu_sw_sh, null, tl.kDLCUDA, 0, 0);
    const glu_rw_base: host.ops.gemm.gemm_glu_quantize.Params = .{
        .a = .{ .dl = &glu_a },
        .w1 = .{ .dl = &glu_w1 },
        .a_scale = .{ .dl = &glu_sa },
        .w1_scale = .{ .dl = &glu_sw },
        .format = .fp8_rowwise,
        .activation = .swiglu,
        .gate_first = true,
        .clamp_limit = 0.0,
        .hidden = @fromBackingInt(6144),
        .fast_accum = false,
        .h_out = .{ .dl = &glu_h },
        .h_scale_out = .{ .dl = &glu_hs },
        .z_out = .{ .dl = &glu_z },
        .workspace = null,
    };
    var glu_rw_scalar_a = glu_rw_base;
    glu_rw_scalar_a.a_scale = .{ .dl = &glu_sc1 };
    var glu_rw_scalar_w = glu_rw_base;
    glu_rw_scalar_w.w1_scale = .{ .dl = &glu_sc1 };
    try std.testing.expectError(error.InvalidScaleShape, host.ops.gemm.gemm_glu_quantize.plan(env120_tail, glu_rw_scalar_a));
    try std.testing.expectError(error.InvalidScaleShape, host.ops.gemm.gemm_glu_quantize.plan(env120_tail, glu_rw_scalar_w));
    try std.testing.expect((try host.ops.gemm.gemm_glu_quantize.plan(env120_tail, glu_rw_base)) != null);
    var glu_rw_fused_scalar_a = glu_rw_scalar_a;
    glu_rw_fused_scalar_a.z_out = null;
    try std.testing.expectError(error.InvalidScaleShape, host.ops.gemm.gemm_glu_quantize.plan(env120_tail, glu_rw_fused_scalar_a));
    var glu_rw_fused_scalar_w = glu_rw_scalar_w;
    glu_rw_fused_scalar_w.z_out = null;
    try std.testing.expectError(error.InvalidScaleShape, host.ops.gemm.gemm_glu_quantize.plan(env120_tail, glu_rw_fused_scalar_w));
    var glu_rw_fused_ok = glu_rw_base;
    glu_rw_fused_ok.z_out = null;
    try std.testing.expect((try host.ops.gemm.gemm_glu_quantize.plan(env120_tail, glu_rw_fused_ok)) != null);
    const env89_glu_composed: host.runtime.context.PlanEnv = .{ .dev = dev89, .workspace = .{ .ptr = 0x90000, .bytes = 256 * 1024 * 1024 } };
    const env89_glu_fused: host.runtime.context.PlanEnv = .{ .dev = dev89, .workspace = .{ .ptr = 0x90000, .bytes = 8 * 1024 * 1024 } };
    var glu_rw_scalar_both = glu_rw_scalar_a;
    glu_rw_scalar_both.w1_scale = .{ .dl = &glu_sc1 };
    try std.testing.expect((try host.ops.gemm.gemm_glu_quantize.plan(env89_glu_composed, glu_rw_scalar_both)) != null);
    glu_rw_scalar_both.z_out = null;
    const sm89_fused_exec = (try host.ops.gemm.gemm_glu_quantize.plan(env89_glu_fused, glu_rw_scalar_both)).?;
    try std.testing.expect(sm89_fused_exec.choice.fused);

    // QKV planning rejects dim > maxInt(u32) / 3 before multiplying 3 * dim, mismatched b.dim(0),
    // and oversized 4D atom K-pitch on b_scale (SM100 K=128, attn_dim=256 -> [6, 2, 32, 16] rejects, [6, 1, 32, 16] accepts).
    var qkv_a_sh = [_]i64{ 16, 128 };
    var qkv_b_sh = [_]i64{ 3 * (@as(i64, 1) << 31), 128 };
    var qkv_q_sh = [_]i64{ 16, @as(i64, 1) << 31 };
    var qkv_kv_sh = [_]i64{ 16, @as(i64, 1) << 32 };
    var qkv_sc_sh = [_]i64{ 1, 1, 32, 16 };
    var qkv_rope_sh = [_]i64{ 16, 64 };
    const qkv_a = makeDL(0x10000, .fp8_e4m3, &qkv_a_sh, null, tl.kDLCUDA, 0, 0);
    const qkv_b = makeDL(0x20000, .fp8_e4m3, &qkv_b_sh, null, tl.kDLCUDA, 0, 0);
    const qkv_q = makeDL(0x30000, .bf16, &qkv_q_sh, null, tl.kDLCUDA, 0, 0);
    const qkv_kv = makeDL(0x40000, .bf16, &qkv_kv_sh, null, tl.kDLCUDA, 0, 0);
    const qkv_sc = makeDL(0x50000, .e8m0, &qkv_sc_sh, null, tl.kDLCUDA, 0, 0);
    const qkv_rope = makeDL(0x60000, .f32, &qkv_rope_sh, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.DimensionOverflow, host.ops.gemm.gemm_mxfp8_qk_rms_norm_rope.plan(env100, .{
        .a = .{ .dl = &qkv_a },
        .b = .{ .dl = &qkv_b },
        .a_scale = .{ .dl = &qkv_sc },
        .b_scale = .{ .dl = &qkv_sc },
        .qk_scales = .{ .dl = &qkv_rope },
        .rope = .{ .dl = &qkv_rope },
        .head_dim = 128,
        .eps = 1e-6,
        .fast_accum = false,
        .q_out = .{ .dl = &qkv_q },
        .kv_out = .{ .dl = &qkv_kv },
        .z_out = null,
        .workspace = null,
    }));
    var qkv_b_bad_sh = [_]i64{ 256, 128 };
    var qkv_q_ok_sh = [_]i64{ 16, 128 };
    var qkv_kv_ok_sh = [_]i64{ 16, 256 };
    const qkv_b_bad = makeDL(0x20000, .fp8_e4m3, &qkv_b_bad_sh, null, tl.kDLCUDA, 0, 0);
    const qkv_q_ok = makeDL(0x30000, .bf16, &qkv_q_ok_sh, null, tl.kDLCUDA, 0, 0);
    const qkv_kv_ok = makeDL(0x40000, .bf16, &qkv_kv_ok_sh, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.ShapeMismatch, host.ops.gemm.gemm_mxfp8_qk_rms_norm_rope.plan(env100, .{
        .a = .{ .dl = &qkv_a },
        .b = .{ .dl = &qkv_b_bad },
        .a_scale = .{ .dl = &qkv_sc },
        .b_scale = .{ .dl = &qkv_sc },
        .qk_scales = .{ .dl = &qkv_rope },
        .rope = .{ .dl = &qkv_rope },
        .head_dim = 128,
        .eps = 1e-6,
        .fast_accum = false,
        .q_out = .{ .dl = &qkv_q_ok },
        .kv_out = .{ .dl = &qkv_kv_ok },
        .z_out = null,
        .workspace = null,
    }));
    var qkv_b256_sh = [_]i64{ 768, 128 };
    var qkv_q256_sh = [_]i64{ 16, 256 };
    var qkv_kv256_sh = [_]i64{ 16, 512 };
    var qkv_qksc2_sh = [_]i64{2};
    var qkv_sb_over_sh = [_]i64{ 6, 2, 32, 16 };
    var qkv_sb_exact_sh = [_]i64{ 6, 1, 32, 16 };
    const qkv_b256 = makeDL(0x20000, .fp8_e4m3, &qkv_b256_sh, null, tl.kDLCUDA, 0, 0);
    const qkv_q256 = makeDL(0x30000, .bf16, &qkv_q256_sh, null, tl.kDLCUDA, 0, 0);
    const qkv_kv256 = makeDL(0x40000, .bf16, &qkv_kv256_sh, null, tl.kDLCUDA, 0, 0);
    const qkv_qksc2 = makeDL(0x58000, .f32, &qkv_qksc2_sh, null, tl.kDLCUDA, 0, 0);
    const qkv_sb_over = makeDL(0x70000, .e8m0, &qkv_sb_over_sh, null, tl.kDLCUDA, 0, 0);
    const qkv_sb_exact = makeDL(0x70000, .e8m0, &qkv_sb_exact_sh, null, tl.kDLCUDA, 0, 0);
    const qkv_pitch_base: host.ops.gemm.gemm_mxfp8_qk_rms_norm_rope.Params = .{
        .a = .{ .dl = &qkv_a },
        .b = .{ .dl = &qkv_b256 },
        .a_scale = .{ .dl = &qkv_sc },
        .b_scale = .{ .dl = &qkv_sb_over },
        .qk_scales = .{ .dl = &qkv_qksc2 },
        .rope = .{ .dl = &qkv_rope },
        .head_dim = 128,
        .eps = 1e-6,
        .fast_accum = false,
        .q_out = .{ .dl = &qkv_q256 },
        .kv_out = .{ .dl = &qkv_kv256 },
        .z_out = null,
        .workspace = null,
    };
    try std.testing.expectError(error.InvalidScaleShape, host.ops.gemm.gemm_mxfp8_qk_rms_norm_rope.plan(env100, qkv_pitch_base));
    var qkv_pitch_ok = qkv_pitch_base;
    qkv_pitch_ok.b_scale = .{ .dl = &qkv_sb_exact };
    try std.testing.expect((try host.ops.gemm.gemm_mxfp8_qk_rms_norm_rope.plan(env100, qkv_pitch_ok)) != null);

    var q3_sh = [_]i64{ 128, 8, 128 };
    var lse2_sh = [_]i64{ 8, 128 };
    var cu0_sh = [_]i64{0};
    const q3_dl = makeDL(0x10000, .bf16, &q3_sh, null, tl.kDLCUDA, 0, 0);
    const lse2_dl = makeDL(0x40000, .f32, &lse2_sh, null, tl.kDLCUDA, 0, 0);
    const cu0_dl = makeDL(0x60000, .i32, &cu0_sh, null, tl.kDLCUDA, 0, 0);
    const attn_empty_cu: host.ops.attn.AttnFwdParams = .{
        .q = .{ .dl = &q3_dl },
        .k = .{ .dl = &q3_dl },
        .v = .{ .dl = &q3_dl },
        .cu_seqlens_q = .{ .dl = &cu0_dl },
        .cu_seqlens_k = .{ .dl = &cu0_dl },
        .max_seqlen_q = @fromBackingInt(128),
        .max_seqlen_k = @fromBackingInt(128),
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &q3_dl },
        .lse = .{ .dl = &lse2_dl },
        .workspace = null,
    };
    try std.testing.expectError(error.InvalidBatch, bind.validateOutputBuffers(host.ops.attn.attn_fwd, dev90, attn_empty_cu));
    try std.testing.expectError(error.InvalidBatch, host.ops.attn.attn_fwd.plan(attn_env, attn_empty_cu));

    // Negative strides on direct Op.plan calls return error.InvalidStride (never assert-panic).
    var neg_a_st = [_]i64{ -512, 1 };
    var neg_a_dl = makeDL(0x10000, .fp8_e4m3, &a_sh, &neg_a_st, tl.kDLCUDA, 0, 0);
    var mxfp8_neg = mxfp8_base;
    mxfp8_neg.a = .{ .dl = &neg_a_dl };
    try std.testing.expectError(error.InvalidStride, host.ops.gemm.gemm_fp8.plan(.{ .dev = dev89 }, mxfp8_neg));

    var neg_q_st = [_]i64{ 128 * 8 * 128, 8 * 128, 128, -1 };
    var neg_q_dl = makeDL(0x10000, .bf16, &q_sh, &neg_q_st, tl.kDLCUDA, 0, 0);
    var attn_neg = attn_ok_p;
    attn_neg.q = .{ .dl = &neg_q_dl };
    try std.testing.expectError(error.InvalidStride, host.ops.attn.attn_fwd.plan(attn_env, attn_neg));

    // FP8/MXFP8 padded input pitches: aligned K+16 accepted; unaligned K+8 rejected; oversized 2D scale stride rejected; SM89 unaligned out_stride rejected.
    var pad16_st = [_]i64{ 528, 1 };
    var pad8_st = [_]i64{ 520, 1 };
    var bad_out_st = [_]i64{ 260, 1 };
    const a_pad16 = makeDL(0x10000, .fp8_e4m3, &a_sh, &pad16_st, tl.kDLCUDA, 0, 0);
    const a_pad8 = makeDL(0x10000, .fp8_e4m3, &a_sh, &pad8_st, tl.kDLCUDA, 0, 0);
    const out_pad4 = makeDL(0x30000, .bf16, &out_sh, &bad_out_st, tl.kDLCUDA, 0, 0);
    var mxfp8_pad16 = mxfp8_base;
    mxfp8_pad16.a = .{ .dl = &a_pad16 };
    try std.testing.expect((try host.ops.gemm.gemm_fp8.plan(.{ .dev = dev89 }, mxfp8_pad16)) != null);
    var mxfp8_pad8 = mxfp8_base;
    mxfp8_pad8.a = .{ .dl = &a_pad8 };
    try std.testing.expectError(error.InvalidStride, host.ops.gemm.gemm_fp8.plan(.{ .dev = dev89 }, mxfp8_pad8));
    var mxfp8_bad_out = mxfp8_base;
    mxfp8_bad_out.out = .{ .dl = &out_pad4 };
    try std.testing.expectError(error.InvalidStride, host.ops.gemm.gemm_fp8.plan(.{ .dev = dev89 }, mxfp8_bad_out));
    var huge_sc_st = [_]i64{ @as(i64, 1) << 33, 1 };
    const huge_b_sc = makeDL(0x70004, .e8m0, &b_2d_sc_sh, &huge_sc_st, tl.kDLCUDA, 0, 0);
    var bad_sc_stride = base_2d;
    bad_sc_stride.b_scale = .{ .dl = &huge_b_sc };
    try std.testing.expectError(error.InvalidStride, host.ops.gemm.gemm_fp8.plan(.{ .dev = dev89 }, bad_sc_stride));

    // Attention dtype, paired cu_seqlens, empty K/V, row_q==0 metadata, and inter-sequence metadata/window checks.
    const q_f16 = makeDL(0x10000, .f16, &q_sh, null, tl.kDLCUDA, 0, 0);
    var attn_f16 = attn_ok_p;
    attn_f16.q = .{ .dl = &q_f16 };
    attn_f16.k = .{ .dl = &q_f16 };
    attn_f16.v = .{ .dl = &q_f16 };
    attn_f16.out = .{ .dl = &q_f16 };
    try std.testing.expectError(error.InvalidDtype, bind.validateOutputBuffers(host.ops.attn.attn_fwd, dev90, attn_f16));
    try std.testing.expectError(error.InvalidDtype, host.ops.attn.attn_fwd.plan(attn_env, attn_f16));
    var attn_mixed = attn_ok_p;
    attn_mixed.k = .{ .dl = &q_f16 };
    try std.testing.expectError(error.InvalidDtype, host.ops.attn.attn_fwd.plan(attn_env, attn_mixed));

    // One-sided cu_seqlens_k without cu_seqlens_q is rejected; bad cu_seqlens with row_q == 0 is still rejected.
    var cu2_sh = [_]i64{2};
    var cu3_sh = [_]i64{3};
    const cu2_dl = makeDL(0x60000, .i32, &cu2_sh, null, tl.kDLCUDA, 0, 0);
    const cu3_dl = makeDL(0x61000, .i32, &cu3_sh, null, tl.kDLCUDA, 0, 0);
    var attn_one_sided = attn_ok_p;
    attn_one_sided.cu_seqlens_k = .{ .dl = &cu2_dl };
    try std.testing.expectError(error.InvalidBatch, bind.validateOutputBuffers(host.ops.attn.attn_fwd, dev90, attn_one_sided));
    try std.testing.expectError(error.InvalidBatch, host.ops.attn.attn_fwd.plan(attn_env, attn_one_sided));
    var q3_zero_sh = [_]i64{ 0, 8, 128 };
    var lse2_zero_sh = [_]i64{ 8, 0 };
    const q3_zero_dl = makeDL(0, .bf16, &q3_zero_sh, null, tl.kDLCUDA, 0, 0);
    const lse2_zero_dl = makeDL(0, .f32, &lse2_zero_sh, null, tl.kDLCUDA, 0, 0);
    var attn_zero_bad_cu = attn_empty_cu;
    attn_zero_bad_cu.q = .{ .dl = &q3_zero_dl };
    attn_zero_bad_cu.out = .{ .dl = &q3_zero_dl };
    attn_zero_bad_cu.lse = .{ .dl = &lse2_zero_dl };
    attn_zero_bad_cu.cu_seqlens_q = .{ .dl = &cu2_dl };
    attn_zero_bad_cu.cu_seqlens_k = .{ .dl = &cu3_dl };
    try std.testing.expectError(error.ShapeMismatch, host.ops.attn.attn_fwd.plan(attn_env, attn_zero_bad_cu));

    // Empty K/V (row_k == 0, null data) passes validation and plan cleanly without unchecked addr() panic.
    var kv_empty_sh = [_]i64{ 1, 0, 8, 128 };
    const kv_empty_dl = makeDL(0, .bf16, &kv_empty_sh, null, tl.kDLCUDA, 0, 0);
    var attn_empty_kv = attn_ok_p;
    attn_empty_kv.k = .{ .dl = &kv_empty_dl };
    attn_empty_kv.v = .{ .dl = &kv_empty_dl };
    try bind.validateOutputBuffers(host.ops.attn.attn_fwd, dev90, attn_empty_kv);
    try std.testing.expect((try host.ops.attn.attn_fwd.plan(attn_env, attn_empty_kv)) != null);

    // Backward attention rejects non-unit innermost LSE stride.
    var lse_bad_st = [_]i64{ 8 * 256, 256, 2 };
    const lse_bad_dl = makeDL(0x40000, .f32, &lse_sh, &lse_bad_st, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.InvalidStride, host.ops.attn.attn_bwd.plan(attn_env, .{
        .q = .{ .dl = &q_ok },
        .k = .{ .dl = &q_ok },
        .v = .{ .dl = &q_ok },
        .out = .{ .dl = &q_ok },
        .dout = .{ .dl = &q_ok },
        .lse = .{ .dl = &lse_bad_dl },
        .cu_seqlens_q = null,
        .cu_seqlens_k = null,
        .max_seqlen_q = @fromBackingInt(128),
        .max_seqlen_k = @fromBackingInt(128),
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .dq = .{ .dl = &q_ok },
        .dk = .{ .dl = &q_ok },
        .dv = .{ .dl = &q_ok },
        .workspace = .{ .dl = &lse_ok },
    }));

    // prepare_inter_seq_meta validates visibility_bits shape and returns non-null Exec for num_seq == 0 to zero prefix[0].
    var cu1_sh = [_]i64{1};
    var vis0_sh = [_]i64{ 0, 0 };
    var vis_bad_sh = [_]i64{ 2, 1 };
    const cu1_dl = makeDL(0x62000, .i32, &cu1_sh, null, tl.kDLCUDA, 0, 0);
    const vis0_dl = makeDL(0, .i32, &vis0_sh, null, tl.kDLCUDA, 0, 0);
    const vis_bad_dl = makeDL(0x63000, .i32, &vis_bad_sh, null, tl.kDLCUDA, 0, 0);
    const meta0_exec = (try host.ops.attn.prepare_inter_seq_meta.plan(.{ .dev = dev89 }, .{
        .cu_seqlens_q = .{ .dl = &cu1_dl },
        .cu_seqlens_k = .{ .dl = &cu1_dl },
        .visibility_bits = .{ .dl = &vis0_dl },
        .visibility_bits_t = .{ .dl = &vis0_dl },
        .cu_visible_k = .{ .dl = &cu1_dl },
        .cu_visible_q = .{ .dl = &cu1_dl },
    })).?;
    try std.testing.expectEqual(@as(u32, 0), meta0_exec.num_seq);
    try std.testing.expectError(error.ShapeMismatch, host.ops.attn.prepare_inter_seq_meta.plan(.{ .dev = dev89 }, .{
        .cu_seqlens_q = .{ .dl = &cu1_dl },
        .cu_seqlens_k = .{ .dl = &cu1_dl },
        .visibility_bits = .{ .dl = &vis_bad_dl },
        .visibility_bits_t = .{ .dl = &vis0_dl },
        .cu_visible_k = .{ .dl = &cu1_dl },
        .cu_visible_q = .{ .dl = &cu1_dl },
    }));

    // inter_seq_attn_fwd validates window_sizes length and rejects short or transposed [num_seq, 2] window tensors.
    var vis1_sh = [_]i64{ 1, 1 };
    var win_ok_sh = [_]i64{ 2, 1 };
    var win_short_sh = [_]i64{1};
    var cu4_sh = [_]i64{4};
    var vis3_sh = [_]i64{ 3, 1 };
    var win_2x3_sh = [_]i64{ 2, 3 };
    var win_3x2_sh = [_]i64{ 3, 2 };
    const vis1_dl = makeDL(0x64000, .i32, &vis1_sh, null, tl.kDLCUDA, 0, 0);
    const win_ok_dl = makeDL(0x65000, .i32, &win_ok_sh, null, tl.kDLCUDA, 0, 0);
    const win_short_dl = makeDL(0x66000, .i32, &win_short_sh, null, tl.kDLCUDA, 0, 0);
    const cu4_dl = makeDL(0x67000, .i32, &cu4_sh, null, tl.kDLCUDA, 0, 0);
    const vis3_dl = makeDL(0x68000, .i32, &vis3_sh, null, tl.kDLCUDA, 0, 0);
    const win_2x3_dl = makeDL(0x69000, .i32, &win_2x3_sh, null, tl.kDLCUDA, 0, 0);
    const win_3x2_dl = makeDL(0x6a000, .i32, &win_3x2_sh, null, tl.kDLCUDA, 0, 0);
    var is_ws_sh = [_]i64{16 * 1024 * 1024};
    const is_ws_dl = makeDL(0x100000, .u8, &is_ws_sh, null, tl.kDLCUDA, 0, 0);
    const is_env: host.runtime.context.PlanEnv = .{ .dev = dev89, .workspace = .{ .ptr = 0x100000, .bytes = 16 * 1024 * 1024 } };
    try std.testing.expect((try host.ops.attn.inter_seq_attn_fwd.plan(is_env, .{
        .q = .{ .dl = &q3_dl },
        .k = .{ .dl = &q3_dl },
        .v = .{ .dl = &q3_dl },
        .cu_seqlens_q = .{ .dl = &cu2_dl },
        .cu_seqlens_k = .{ .dl = &cu2_dl },
        .visibility_bits = .{ .dl = &vis1_dl },
        .cu_visible_k = .{ .dl = &cu2_dl },
        .window_sizes = .{ .dl = &win_ok_dl },
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &q3_dl },
        .lse = .{ .dl = &lse2_dl },
        .workspace = .{ .dl = &is_ws_dl },
    })) != null);
    try std.testing.expectError(error.ShapeMismatch, host.ops.attn.inter_seq_attn_fwd.plan(is_env, .{
        .q = .{ .dl = &q3_dl },
        .k = .{ .dl = &q3_dl },
        .v = .{ .dl = &q3_dl },
        .cu_seqlens_q = .{ .dl = &cu2_dl },
        .cu_seqlens_k = .{ .dl = &cu2_dl },
        .visibility_bits = .{ .dl = &vis1_dl },
        .cu_visible_k = .{ .dl = &cu2_dl },
        .window_sizes = .{ .dl = &win_short_dl },
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &q3_dl },
        .lse = .{ .dl = &lse2_dl },
        .workspace = .{ .dl = &is_ws_dl },
    }));
    try std.testing.expect((try host.ops.attn.inter_seq_attn_fwd.plan(is_env, .{
        .q = .{ .dl = &q3_dl },
        .k = .{ .dl = &q3_dl },
        .v = .{ .dl = &q3_dl },
        .cu_seqlens_q = .{ .dl = &cu4_dl },
        .cu_seqlens_k = .{ .dl = &cu4_dl },
        .visibility_bits = .{ .dl = &vis3_dl },
        .cu_visible_k = .{ .dl = &cu4_dl },
        .window_sizes = .{ .dl = &win_2x3_dl },
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &q3_dl },
        .lse = .{ .dl = &lse2_dl },
        .workspace = .{ .dl = &is_ws_dl },
    })) != null);
    try std.testing.expectError(error.ShapeMismatch, host.ops.attn.inter_seq_attn_fwd.plan(is_env, .{
        .q = .{ .dl = &q3_dl },
        .k = .{ .dl = &q3_dl },
        .v = .{ .dl = &q3_dl },
        .cu_seqlens_q = .{ .dl = &cu4_dl },
        .cu_seqlens_k = .{ .dl = &cu4_dl },
        .visibility_bits = .{ .dl = &vis3_dl },
        .cu_visible_k = .{ .dl = &cu4_dl },
        .window_sizes = .{ .dl = &win_3x2_dl },
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &q3_dl },
        .lse = .{ .dl = &lse2_dl },
        .workspace = .{ .dl = &is_ws_dl },
    }));

    // Zero sequences (cu_seqlens len 1, [0, 0] null visibility_bits) with non-empty Q/K must reject (never pass null vis_bits);
    // zero sequences with empty Q/K cleanly return null.
    try std.testing.expectError(error.InvalidBatch, host.ops.attn.inter_seq_attn_fwd.plan(is_env, .{
        .q = .{ .dl = &q3_dl },
        .k = .{ .dl = &q3_dl },
        .v = .{ .dl = &q3_dl },
        .cu_seqlens_q = .{ .dl = &cu1_dl },
        .cu_seqlens_k = .{ .dl = &cu1_dl },
        .visibility_bits = .{ .dl = &vis0_dl },
        .cu_visible_k = .{ .dl = &cu1_dl },
        .window_sizes = null,
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &q3_dl },
        .lse = .{ .dl = &lse2_dl },
        .workspace = .{ .dl = &is_ws_dl },
    }));
    try std.testing.expectError(error.InvalidBatch, host.ops.attn.inter_seq_attn_bwd.plan(is_env, .{
        .q = .{ .dl = &q3_dl },
        .k = .{ .dl = &q3_dl },
        .v = .{ .dl = &q3_dl },
        .out = .{ .dl = &q3_dl },
        .dout = .{ .dl = &q3_dl },
        .lse = .{ .dl = &lse2_dl },
        .cu_seqlens_q = .{ .dl = &cu1_dl },
        .cu_seqlens_k = .{ .dl = &cu1_dl },
        .visibility_bits_t = .{ .dl = &vis0_dl },
        .cu_visible_q = .{ .dl = &cu1_dl },
        .window_sizes = null,
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .dq = .{ .dl = &q3_dl },
        .dk = .{ .dl = &q3_dl },
        .dv = .{ .dl = &q3_dl },
        .workspace = .{ .dl = &is_ws_dl },
    }));
    var q3_empty_sh = [_]i64{ 0, 8, 128 };
    var lse2_empty_sh = [_]i64{ 8, 0 };
    const q3_empty_dl = makeDL(0, .bf16, &q3_empty_sh, null, tl.kDLCUDA, 0, 0);
    const lse2_empty_dl = makeDL(0, .f32, &lse2_empty_sh, null, tl.kDLCUDA, 0, 0);
    try std.testing.expect((try host.ops.attn.inter_seq_attn_fwd.plan(is_env, .{
        .q = .{ .dl = &q3_empty_dl },
        .k = .{ .dl = &q3_empty_dl },
        .v = .{ .dl = &q3_empty_dl },
        .cu_seqlens_q = .{ .dl = &cu1_dl },
        .cu_seqlens_k = .{ .dl = &cu1_dl },
        .visibility_bits = .{ .dl = &vis0_dl },
        .cu_visible_k = .{ .dl = &cu1_dl },
        .window_sizes = null,
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &q3_empty_dl },
        .lse = .{ .dl = &lse2_empty_dl },
        .workspace = .{ .dl = &is_ws_dl },
    })) == null);
    // One-sided empty inter-sequence: num_seq == 0 with empty Q but non-empty K rejects; empty bwd returns null.
    try std.testing.expectError(error.InvalidBatch, host.ops.attn.inter_seq_attn_fwd.plan(is_env, .{
        .q = .{ .dl = &q3_empty_dl },
        .k = .{ .dl = &q3_dl },
        .v = .{ .dl = &q3_dl },
        .cu_seqlens_q = .{ .dl = &cu1_dl },
        .cu_seqlens_k = .{ .dl = &cu1_dl },
        .visibility_bits = .{ .dl = &vis0_dl },
        .cu_visible_k = .{ .dl = &cu1_dl },
        .window_sizes = null,
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .out = .{ .dl = &q3_empty_dl },
        .lse = .{ .dl = &lse2_empty_dl },
        .workspace = .{ .dl = &is_ws_dl },
    }));
    try std.testing.expect((try host.ops.attn.inter_seq_attn_bwd.plan(is_env, .{
        .q = .{ .dl = &q3_empty_dl },
        .k = .{ .dl = &q3_empty_dl },
        .v = .{ .dl = &q3_empty_dl },
        .out = .{ .dl = &q3_empty_dl },
        .dout = .{ .dl = &q3_empty_dl },
        .lse = .{ .dl = &lse2_empty_dl },
        .cu_seqlens_q = .{ .dl = &cu1_dl },
        .cu_seqlens_k = .{ .dl = &cu1_dl },
        .visibility_bits_t = .{ .dl = &vis0_dl },
        .cu_visible_q = .{ .dl = &cu1_dl },
        .window_sizes = null,
        .softmax_scale = 0.088388,
        .window_left = -1,
        .window_right = -1,
        .dq = .{ .dl = &q3_empty_dl },
        .dk = .{ .dl = &q3_empty_dl },
        .dv = .{ .dl = &q3_empty_dl },
        .workspace = .{ .dl = &is_ws_dl },
    })) == null);
    // Inter-sequence backward with total_k=2^27, hkv=8, d=128 exceeds u32 dk_state_chunks -> rejected during plan & workspace query.
    var is_bwd_q1_sh = [_]i64{ 1, 8, 128 };
    var is_bwd_kbig_sh = [_]i64{ 1 << 27, 8, 128 };
    var is_bwd_lse1_sh = [_]i64{ 8, 1 };
    const is_bwd_q1 = makeDL(0x10000, .bf16, &is_bwd_q1_sh, null, tl.kDLCUDA, 0, 0);
    const is_bwd_kbig = makeDL(0x20000, .bf16, &is_bwd_kbig_sh, null, tl.kDLCUDA, 0, 0);
    const is_bwd_lse1 = makeDL(0x40000, .f32, &is_bwd_lse1_sh, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.ShapeOverflow, host.ops.attn.inter_seq_attn_bwd.plan(
        .{ .dev = dev89, .workspace = .{ .ptr = 0x100000, .bytes = std.math.maxInt(u64) } },
        .{
            .q = .{ .dl = &is_bwd_q1 },
            .k = .{ .dl = &is_bwd_kbig },
            .v = .{ .dl = &is_bwd_kbig },
            .out = .{ .dl = &is_bwd_q1 },
            .dout = .{ .dl = &is_bwd_q1 },
            .lse = .{ .dl = &is_bwd_lse1 },
            .cu_seqlens_q = .{ .dl = &cu2_dl },
            .cu_seqlens_k = .{ .dl = &cu2_dl },
            .visibility_bits_t = .{ .dl = &vis1_dl },
            .cu_visible_q = .{ .dl = &cu2_dl },
            .window_sizes = null,
            .softmax_scale = 0.088388,
            .window_left = -1,
            .window_right = -1,
            .dq = .{ .dl = &is_bwd_q1 },
            .dk = .{ .dl = &is_bwd_kbig },
            .dv = .{ .dl = &is_bwd_kbig },
            .workspace = .{ .dl = &is_ws_dl },
        },
    ));
    const InterSeqBwdBind = bind.BindOp("zfa", "inter_seq_attn_bwd", host.ops.attn.inter_seq_attn_bwd);
    const ovf_is_bwd_flat = [_]i64{
        @backingInt(tl.ElementType.bf16), 3, 1, 8, 128, // q
        @backingInt(tl.ElementType.bf16), 3, 1 << 27, 8, 128, // k
        @backingInt(tl.ElementType.bf16), 3, 1 << 27, 8, 128, // v
        @backingInt(tl.ElementType.bf16), 3, 1, 8, 128, // out
        @backingInt(tl.ElementType.bf16), 3, 1, 8, 128, // dout
        @backingInt(tl.ElementType.f32), 2, 8, 1, // lse
        @backingInt(tl.ElementType.i32), 1, 2, // cu_seqlens_q
        @backingInt(tl.ElementType.i32), 1, 2, // cu_seqlens_k
        @backingInt(tl.ElementType.i32), 2, 1, 1, // visibility_bits_t
        @backingInt(tl.ElementType.i32), 1, 2, // cu_visible_q
        0, 0, // window_sizes
        -1, -1, // window_left, window_right
        0, 0, 0, 0, // dq, dk, dv, workspace
    };
    bind.setLastError("overflow_error_canary");
    try std.testing.expectEqual(std.math.maxInt(u64), InterSeqBwdBind.abiWorkspaceBytes(dev89, 0, &ovf_is_bwd_flat, ovf_is_bwd_flat.len));
    try std.testing.expectEqualStrings("ShapeOverflow", std.mem.span(bind.lastError()));

    // Final backward grid dimensions validate doubled dQ grid.x (SM100 HD256 varlen) and CUDA Y/Z 16-bit limits.
    var bwd_dq_q_sh = [_]i64{ 1, 1, 256 };
    var bwd_dq_lse_sh = [_]i64{ 1, 1 };
    var bwd_dq_cu_sh = [_]i64{1_080_000_001};
    const bwd_dq_q = makeDL(0x10000, .bf16, &bwd_dq_q_sh, null, tl.kDLCUDA, 0, 0);
    const bwd_dq_lse = makeDL(0x20000, .f32, &bwd_dq_lse_sh, null, tl.kDLCUDA, 0, 0);
    const bwd_dq_cu = makeDL(0x30000, .i32, &bwd_dq_cu_sh, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.GridDimOverflow, host.ops.attn.attn_bwd.plan(
        .{ .dev = dev100, .workspace = .{ .ptr = 0x100000, .bytes = 1 << 40 } },
        .{
            .q = .{ .dl = &bwd_dq_q },
            .k = .{ .dl = &bwd_dq_q },
            .v = .{ .dl = &bwd_dq_q },
            .out = .{ .dl = &bwd_dq_q },
            .dout = .{ .dl = &bwd_dq_q },
            .lse = .{ .dl = &bwd_dq_lse },
            .cu_seqlens_q = .{ .dl = &bwd_dq_cu },
            .cu_seqlens_k = .{ .dl = &bwd_dq_cu },
            .max_seqlen_q = @fromBackingInt(1),
            .max_seqlen_k = @fromBackingInt(1),
            .softmax_scale = 0.0625,
            .window_left = -1,
            .window_right = -1,
            .dq = .{ .dl = &bwd_dq_q },
            .dk = .{ .dl = &bwd_dq_q },
            .dv = .{ .dl = &bwd_dq_q },
            .workspace = .{ .dl = &is_ws_dl },
        },
    ));
    var bwd_bigz_q_sh = [_]i64{ 65536, 1, 1, 64 };
    var bwd_bigz_lse_sh = [_]i64{ 65536, 1, 1 };
    const bwd_bigz_q = makeDL(0x10000, .bf16, &bwd_bigz_q_sh, null, tl.kDLCUDA, 0, 0);
    const bwd_bigz_lse = makeDL(0x20000, .f32, &bwd_bigz_lse_sh, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.GridDimOverflow, host.ops.attn.attn_bwd.plan(
        .{ .dev = dev89, .workspace = .{ .ptr = 0x100000, .bytes = 1 << 40 } },
        .{
            .q = .{ .dl = &bwd_bigz_q },
            .k = .{ .dl = &bwd_bigz_q },
            .v = .{ .dl = &bwd_bigz_q },
            .out = .{ .dl = &bwd_bigz_q },
            .dout = .{ .dl = &bwd_bigz_q },
            .lse = .{ .dl = &bwd_bigz_lse },
            .cu_seqlens_q = null,
            .cu_seqlens_k = null,
            .max_seqlen_q = @fromBackingInt(1),
            .max_seqlen_k = @fromBackingInt(1),
            .softmax_scale = 0.125,
            .window_left = -1,
            .window_right = -1,
            .dq = .{ .dl = &bwd_bigz_q },
            .dk = .{ .dl = &bwd_bigz_q },
            .dv = .{ .dl = &bwd_bigz_q },
            .workspace = .{ .dl = &is_ws_dl },
        },
    ));
    var is_bigy_q_sh = [_]i64{ 1, 65536, 64 };
    var is_bigy_lse_sh = [_]i64{ 65536, 1 };
    const is_bigy_q = makeDL(0x10000, .bf16, &is_bigy_q_sh, null, tl.kDLCUDA, 0, 0);
    const is_bigy_lse = makeDL(0x20000, .f32, &is_bigy_lse_sh, null, tl.kDLCUDA, 0, 0);
    try std.testing.expectError(error.GridDimOverflow, host.ops.attn.inter_seq_attn_bwd.plan(
        .{ .dev = dev89, .workspace = .{ .ptr = 0x100000, .bytes = 1 << 40 } },
        .{
            .q = .{ .dl = &is_bigy_q },
            .k = .{ .dl = &is_bigy_q },
            .v = .{ .dl = &is_bigy_q },
            .out = .{ .dl = &is_bigy_q },
            .dout = .{ .dl = &is_bigy_q },
            .lse = .{ .dl = &is_bigy_lse },
            .cu_seqlens_q = .{ .dl = &cu2_dl },
            .cu_seqlens_k = .{ .dl = &cu2_dl },
            .visibility_bits_t = .{ .dl = &vis1_dl },
            .cu_visible_q = .{ .dl = &cu2_dl },
            .window_sizes = null,
            .softmax_scale = 0.125,
            .window_left = -1,
            .window_right = -1,
            .dq = .{ .dl = &is_bigy_q },
            .dk = .{ .dl = &is_bigy_q },
            .dv = .{ .dl = &is_bigy_q },
            .workspace = .{ .dl = &is_ws_dl },
        },
    ));
    // Dense SM89 backward with B=4096, Hq=4096, Hkv=1, Sq=Sk=1, D=64 (2^24 blocks -> 2^32 threads)
    // plans cleanly now that clearGridChunks uses widened u64 grid-stride arithmetic.
    var bwd_2p24_q_sh = [_]i64{ 4096, 1, 4096, 64 };
    var bwd_2p24_k_sh = [_]i64{ 4096, 1, 1, 64 };
    var bwd_2p24_lse_sh = [_]i64{ 4096, 4096, 1 };
    const bwd_2p24_q = makeDL(0x10000, .bf16, &bwd_2p24_q_sh, null, tl.kDLCUDA, 0, 0);
    const bwd_2p24_k = makeDL(0x20000, .bf16, &bwd_2p24_k_sh, null, tl.kDLCUDA, 0, 0);
    const bwd_2p24_lse = makeDL(0x30000, .f32, &bwd_2p24_lse_sh, null, tl.kDLCUDA, 0, 0);
    try std.testing.expect((try host.ops.attn.attn_bwd.plan(
        .{ .dev = dev89, .workspace = .{ .ptr = 0x100000, .bytes = 1 << 40 } },
        .{
            .q = .{ .dl = &bwd_2p24_q },
            .k = .{ .dl = &bwd_2p24_k },
            .v = .{ .dl = &bwd_2p24_k },
            .out = .{ .dl = &bwd_2p24_q },
            .dout = .{ .dl = &bwd_2p24_q },
            .lse = .{ .dl = &bwd_2p24_lse },
            .cu_seqlens_q = null,
            .cu_seqlens_k = null,
            .max_seqlen_q = @fromBackingInt(1),
            .max_seqlen_k = @fromBackingInt(1),
            .softmax_scale = 0.125,
            .window_left = -1,
            .window_right = -1,
            .dq = .{ .dl = &bwd_2p24_q },
            .dk = .{ .dl = &bwd_2p24_k },
            .dv = .{ .dl = &bwd_2p24_k },
            .workspace = .{ .dl = &is_ws_dl },
        },
    )) != null);

    // Flat workspace queries reject u32-overflowing attention dims, i32-overflowing windows, exact-workspace u64/u32 overflows, and overflowing leading products.
    const AttnFwdBind = bind.BindOp("zfa", "attn_fwd", host.ops.attn.attn_fwd);
    const AttnBwdBind = bind.BindOp("zfa", "attn_bwd", host.ops.attn.attn_bwd);
    const InterSeqFwdBind = bind.BindOp("zfa", "inter_seq_attn_fwd", host.ops.attn.inter_seq_attn_fwd);
    const GemmBf16Bind = bind.BindOp("zfa", "gemm_bf16", host.ops.gemm.gemm_bf16);
    const et_bf16: i64 = @backingInt(tl.ElementType.bf16);
    const et_f32: i64 = @backingInt(tl.ElementType.f32);
    const et_i32: i64 = @backingInt(tl.ElementType.i32);
    const big_attn_flat = [_]i64{
        et_bf16, 4, 1, @as(i64, 1) << 32, 8, 128, // q: Sq = 2^32
        et_bf16, 4, 1, 128, 8, 128, // k
        et_bf16, 4, 1, 128, 8, 128, // v
        0, 0, // cu_seqlens_q
        0, 0, // cu_seqlens_k
        128, 128, // max_seqlen_q, max_seqlen_k
        -1, -1, // window_left, window_right
        0, 0, 0, // out, lse, workspace
    };
    try std.testing.expectEqual(std.math.maxInt(u64), AttnFwdBind.abiWorkspaceBytes(dev90, 0, &big_attn_flat, big_attn_flat.len));
    // Dense attn_bwd exact workspace u64 overflow (B=2^20, Sq=Sk=2^20, Hq=Hkv=32768, D=128) returns sentinel without panic.
    const ovf_bwd_flat = [_]i64{
        et_bf16, 4, 1 << 20, 1 << 20, 32768, 128, // q
        et_bf16, 4, 1 << 20, 1 << 20, 32768, 128, // k
        et_bf16, 4, 1 << 20, 1 << 20, 32768, 128, // v
        et_bf16, 4, 1 << 20, 1 << 20, 32768, 128, // out
        et_bf16, 4, 1 << 20, 1 << 20, 32768, 128, // dout
        et_f32, 3, 1 << 20, 32768, 1 << 20, // lse
        0, 0, // cu_seqlens_q
        0, 0, // cu_seqlens_k
        1 << 20, 1 << 20, // max_seqlen_q, max_seqlen_k
        -1, -1, // window_left, window_right
        0, 0, 0, 0, // dq, dk, dv, workspace
    };
    bind.setLastError("overflow_error_canary");
    try std.testing.expectEqual(std.math.maxInt(u64), AttnBwdBind.abiWorkspaceBytes(dev89, 0, &ovf_bwd_flat, ovf_bwd_flat.len));
    try std.testing.expectEqualStrings("ShapeOverflow", std.mem.span(bind.lastError()));
    // Packed inter_seq_attn_fwd exact workspace u32 overflow (total_q=2^30, packing=4) returns sentinel without panic.
    const ovf_inter_seq_flat = [_]i64{
        et_bf16, 3, 1 << 30, 8, 128, // q
        et_bf16, 3, 128, 2, 128, // k
        et_bf16, 3, 128, 2, 128, // v
        et_i32, 1, 2, // cu_seqlens_q (1 seq)
        et_i32, 1, 2, // cu_seqlens_k
        et_i32, 2, 1, 1, // visibility_bits
        et_i32, 1, 2, // cu_visible_k
        0, 0, // window_sizes
        -1, -1, // window_left, window_right
        0, 0, 0, // out, lse, workspace
    };
    bind.setLastError("overflow_error_canary");
    try std.testing.expectEqual(std.math.maxInt(u64), InterSeqFwdBind.abiWorkspaceBytes(dev89, 0, &ovf_inter_seq_flat, ovf_inter_seq_flat.len));
    try std.testing.expectEqualStrings("ShapeOverflow", std.mem.span(bind.lastError()));
    var big_win_flat = big_attn_flat;
    big_win_flat[3] = 128;
    big_win_flat[24] = std.math.maxInt(i64);
    try std.testing.expectEqual(std.math.maxInt(u64), AttnFwdBind.abiWorkspaceBytes(dev90, 0, &big_win_flat, big_win_flat.len));
    const ovf_gemm_flat = [_]i64{
        et_bf16, 3, @as(i64, 1) << 32, @as(i64, 1) << 32, 128, // a: leading product overflows u64
        et_bf16, 2, 128, 128, // b
        0,       0, 0,   0,
        0,       0, 0,   0,
        0,       0, 0,
    };
    try std.testing.expectEqual(std.math.maxInt(u64), GemmBf16Bind.abiWorkspaceBytes(dev89, 0, &ovf_gemm_flat, ovf_gemm_flat.len));

    // Uppercase SHA-256 hex in ref meta normalizes to lowercase for bitwise parity with sha256Hex.
    const raw_bytes = [_]u8{ 1, 2, 3, 4 };
    const lower_hex = hash_keys.sha256Hex(&raw_bytes);
    var upper_hex: [64]u8 = undefined;
    for (lower_hex, 0..) |c, i| upper_hex[i] = std.ascii.toUpper(c);
    var json_buf: [256]u8 = undefined;
    const upper_meta_json = try std.fmt.bufPrint(
        &json_buf,
        "{{\"outputs\":{{\"out\":{{\"sha256\":\"{s}\",\"nbytes\":4,\"element_type\":\"u8\"}}}}}}",
        .{upper_hex},
    );
    const parsed_upper = try ref_compare.parseRefFieldMetaJson(std.testing.allocator, upper_meta_json, "out");
    try std.testing.expectEqualSlices(u8, &lower_hex, &parsed_upper.sha256);
}

fn smithValues(comptime vals: []const u64) []const u8 {
    const out = comptime blk: {
        var bytes: [vals.len * 8]u8 = undefined;
        for (vals, 0..) |v, i| {
            std.mem.writeInt(u64, bytes[i * 8 ..][0..8], v, .little);
        }
        break :blk bytes;
    };
    return &out;
}

fn smithModeSlice(comptime mode: u64, comptime payload: []const u8) []const u8 {
    const out = comptime blk: {
        var bytes: [8 + 4 + payload.len]u8 = undefined;
        std.mem.writeInt(u64, bytes[0..8], mode, .little);
        std.mem.writeInt(u32, bytes[8..12], @intCast(payload.len), .little);
        @memcpy(bytes[12..], payload);
        break :blk bytes;
    };
    return &out;
}

fn smithModeWords(comptime mode: u64, comptime words: []const i64) []const u8 {
    const out = comptime blk: {
        var bytes: [8 + 4 + words.len * 8]u8 = undefined;
        std.mem.writeInt(u64, bytes[0..8], mode, .little);
        std.mem.writeInt(u32, bytes[8..12], @intCast(words.len * 8), .little);
        for (words, 0..) |w, i| {
            std.mem.writeInt(i64, bytes[12 + i * 8 ..][0..8], w, .little);
        }
        break :blk bytes;
    };
    return &out;
}

fn fuzzFlatWorkspaceArgs(_: void, smith: *std.testing.Smith) !void {
    const GemmBf16Bind = bind.BindOp("zfa", "gemm_bf16", host.ops.gemm.gemm_bf16);
    const AttnFwdBind = bind.BindOp("zfa", "attn_fwd", host.ops.attn.attn_fwd);
    const SortBind = bind.BindOp("zfa", "sort_routing", host.ops.moe.sort_routing);
    const dev = DeviceInfo.synthetic(89, 142);
    const mode = smith.value(u8) % 4;
    if (mode == 0) {
        // Structured gemm_bf16 valid + controlled mutation checked against resolveHostOutputLayouts oracle.
        const m: u64 = 1 + @as(u64, smith.value(u16) % 512);
        const n: u64 = 16 * (1 + @as(u64, smith.value(u8) % 16));
        const k: u64 = 16 * (1 + @as(u64, smith.value(u8) % 16));
        const et_bf16: i64 = @backingInt(tl.ElementType.bf16);
        var flat = [_]i64{
            et_bf16,                       2, @intCast(m), @intCast(k),
            et_bf16,                       2, @intCast(n), @intCast(k),
            0,                             0, 0,           0,
            0,                             0, 0,           0,
            @intCast(smith.value(u8) % 4), 0, 0,
        };
        const expected_layouts = try bind.resolveHostOutputLayouts(host.ops.gemm.gemm_bf16, dev, .{
            .a = tl.HostLayoutEvaluator.TensorDescriptor.init(&.{ m, k }, .bf16),
            .b = tl.HostLayoutEvaluator.TensorDescriptor.init(&.{ n, k }, .bf16),
            .activation = @fromBackingInt(@intCast(flat[16])),
        });
        const expected_ws: u64 = if (expected_layouts.workspace) |w| try w.nbytes() else 0;
        try std.testing.expectEqual(expected_ws, GemmBf16Bind.abiWorkspaceBytes(dev, 0, &flat, flat.len));
        // Mutating activation out of enum range or truncating args must return failure sentinel and replace error canary.
        const err_canary: [*:0]const u8 = "fuzz_error_canary";
        flat[16] = 99;
        bind.setLastError(err_canary);
        try std.testing.expectEqual(std.math.maxInt(u64), GemmBf16Bind.abiWorkspaceBytes(dev, 0, &flat, flat.len));
        try std.testing.expect(!std.mem.eql(u8, std.mem.span(bind.lastError()), std.mem.span(err_canary)));
        try std.testing.expect(std.mem.span(bind.lastError()).len > 0);
        flat[16] = 0;
        bind.setLastError(err_canary);
        try std.testing.expectEqual(std.math.maxInt(u64), GemmBf16Bind.abiWorkspaceBytes(dev, 0, &flat, flat.len - 1));
        try std.testing.expect(!std.mem.eql(u8, std.mem.span(bind.lastError()), std.mem.span(err_canary)));
        try std.testing.expect(std.mem.span(bind.lastError()).len > 0);
    } else if (mode == 1) {
        // Structured attn_fwd valid + controlled window/rank mutation checked against resolveHostOutputLayouts.
        const b: u64 = 1 + @as(u64, smith.value(u8) % 4);
        const sq: u64 = 16 * (1 + @as(u64, smith.value(u8) % 16));
        const sk: u64 = 16 * (1 + @as(u64, smith.value(u8) % 16));
        const et_bf16: i64 = @backingInt(tl.ElementType.bf16);
        var flat = [_]i64{
            et_bf16, 4,  @intCast(b), @intCast(sq), 8,            128,
            et_bf16, 4,  @intCast(b), @intCast(sk), 4,            128,
            et_bf16, 4,  @intCast(b), @intCast(sk), 4,            128,
            0,       0,  0,           0,            @intCast(sq), @intCast(sk),
            -1,      -1, 0,           0,            0,
        };
        const expected_layouts = try bind.resolveHostOutputLayouts(host.ops.attn.attn_fwd, dev, .{
            .q = tl.HostLayoutEvaluator.TensorDescriptor.init(&.{ b, sq, 8, 128 }, .bf16),
            .k = tl.HostLayoutEvaluator.TensorDescriptor.init(&.{ b, sk, 4, 128 }, .bf16),
            .v = tl.HostLayoutEvaluator.TensorDescriptor.init(&.{ b, sk, 4, 128 }, .bf16),
            .max_seqlen_q = sq,
            .max_seqlen_k = sk,
            .softmax_scale = 0.088388,
            .window_left = -1,
            .window_right = -1,
        });
        const expected_ws: u64 = if (expected_layouts.workspace) |w| try w.nbytes() else 0;
        try std.testing.expectEqual(expected_ws, AttnFwdBind.abiWorkspaceBytes(dev, 0, &flat, flat.len));
        // Out-of-i32 window rejected cleanly and replaces error canary.
        const err_canary: [*:0]const u8 = "fuzz_error_canary";
        flat[24] = std.math.maxInt(i64);
        bind.setLastError(err_canary);
        try std.testing.expectEqual(std.math.maxInt(u64), AttnFwdBind.abiWorkspaceBytes(dev, 0, &flat, flat.len));
        try std.testing.expect(!std.mem.eql(u8, std.mem.span(bind.lastError()), std.mem.span(err_canary)));
        try std.testing.expect(std.mem.span(bind.lastError()).len > 0);
    } else if (mode == 2) {
        // Structured sort_routing valid (both PadAlign enum variants) + bad pad_align mutation checked against resolveHostOutputLayouts.
        const t: u64 = 1 + @as(u64, smith.value(u16) % 256);
        const e: u64 = 1 + @as(u64, smith.value(u8) % 16);
        const pad_align: @import("configs").moe.router.PadAlign = if (smith.value(bool)) .align128 else .unaligned;
        const et_i32: i64 = @backingInt(tl.ElementType.i32);
        const et_f32: i64 = @backingInt(tl.ElementType.f32);
        var flat = [_]i64{
            et_i32, 2, @intCast(t), 4,
            et_f32, 2, @intCast(t), 4,
            0,      0, @intCast(e), @backingInt(pad_align),
            -1,     0, 0,           0,
            0,      0, 0,           0,
            0,      0,
        };
        const expected_layouts = try bind.resolveHostOutputLayouts(host.ops.moe.sort_routing, dev, .{
            .expert_ids = tl.HostLayoutEvaluator.TensorDescriptor.init(&.{ t, 4 }, .i32),
            .combine_weights = tl.HostLayoutEvaluator.TensorDescriptor.init(&.{ t, 4 }, .f32),
            .num_experts = e,
            .pad_align = pad_align,
            .expert_start = -1,
            .num_bias_rows = 0,
        });
        const expected_ws: u64 = if (expected_layouts.workspace) |w| try w.nbytes() else 0;
        try std.testing.expectEqual(expected_ws, SortBind.abiWorkspaceBytes(dev, 0, &flat, flat.len));
        const err_canary: [*:0]const u8 = "fuzz_error_canary";
        flat[11] = 77; // invalid PadAlign enum
        bind.setLastError(err_canary);
        try std.testing.expectEqual(std.math.maxInt(u64), SortBind.abiWorkspaceBytes(dev, 0, &flat, flat.len));
        try std.testing.expect(!std.mem.eql(u8, std.mem.span(bind.lastError()), std.mem.span(err_canary)));
        try std.testing.expect(std.mem.span(bind.lastError()).len > 0);
    } else {
        // Raw unstructured words across all 3 decoders: sentinel errors populate lastError; accepted words are deterministic and reject 1-word truncation.
        var raw: [256]u8 = undefined;
        const len = smith.slice(&raw);
        const count = len / @sizeOf(i64);
        var words: [32]i64 = undefined;
        for (0..count) |i| {
            words[i] = std.mem.readInt(i64, raw[i * 8 ..][0..8], .little);
        }
        const ptr: ?[*]const i64 = if (count > 0) &words else null;
        const err_canary: [*:0]const u8 = "fuzz_error_canary";
        inline for (.{ GemmBf16Bind, AttnFwdBind, SortBind }) |B| {
            bind.setLastError(err_canary);
            const first = B.abiWorkspaceBytes(dev, 0, ptr, @intCast(count));
            if (first == std.math.maxInt(u64)) {
                const msg = std.mem.span(bind.lastError());
                try std.testing.expect(msg.len > 0);
                try std.testing.expect(!std.mem.eql(u8, msg, std.mem.span(err_canary)));
            } else {
                try std.testing.expectEqual(first, B.abiWorkspaceBytes(dev, 0, ptr, @intCast(count)));
                if (count > 0) {
                    bind.setLastError(err_canary);
                    try std.testing.expectEqual(std.math.maxInt(u64), B.abiWorkspaceBytes(dev, 0, ptr, @intCast(count - 1)));
                    const trunc_msg = std.mem.span(bind.lastError());
                    try std.testing.expect(trunc_msg.len > 0);
                    try std.testing.expect(!std.mem.eql(u8, trunc_msg, std.mem.span(err_canary)));
                }
            }
        }
    }
}

test "fuzz bind.abiWorkspaceBytes flat-arg decoders against layout oracle" {
    // Encode Smith scalars as 8-byte LE u64s and slices with 4-byte LE lengths so routine non-fuzz runs hit every mode and branch.
    const et_bf16: i64 = @backingInt(tl.ElementType.bf16);
    try std.testing.fuzz({}, fuzzFlatWorkspaceArgs, .{
        .corpus = &.{
            smithValues(&.{ 0, 15, 2, 3, 1 }),
            smithValues(&.{ 1, 1, 3, 5 }),
            smithValues(&.{ 2, 7, 3, 0 }),
            smithValues(&.{ 2, 7, 3, 1 }),
            smithModeWords(3, &.{ -1, 99 }),
            smithModeWords(3, &.{
                et_bf16, 2, 16, 16,
                et_bf16, 2, 16, 16,
                0,       0, 0,  0,
                0,       0, 0,  0,
                0,       0, 0,
            }),
        },
    });
}

fn fuzzRefFieldMetaJson(_: void, smith: *std.testing.Smith) !void {
    const mode = smith.value(u8) % 3;
    if (mode == 0) {
        // Structured valid JSON with arbitrary hex case, nbytes, element_type, and has_bin must parse identically.
        var digest: [32]u8 = undefined;
        for (&digest) |*b| b.* = smith.value(u8);
        const lower = std.fmt.bytesToHex(digest, .lower);
        var mixed: [64]u8 = undefined;
        for (lower, 0..) |c, i| mixed[i] = if ((smith.value(u8) & 1) != 0) std.ascii.toUpper(c) else c;
        const nbytes: u64 = smith.value(u32);
        const ets = [_]tl.ElementType{ .f32, .bf16, .f16, .fp8_e4m3, .u8, .i32 };
        const et = ets[smith.value(u8) % ets.len];
        const has_bin = smith.value(bool);
        var buf: [256]u8 = undefined;
        const json_txt = try std.fmt.bufPrint(
            &buf,
            "{{\"outputs\":{{\"out\":{{\"sha256\":\"{s}\",\"nbytes\":{d},\"element_type\":\"{s}\",\"has_bin\":{s}}}}}}}",
            .{ mixed, nbytes, et.jsonName(), if (has_bin) "true" else "false" },
        );
        const parsed = try ref_compare.parseRefFieldMetaJson(std.testing.allocator, json_txt, "out");
        try std.testing.expectEqualSlices(u8, &lower, &parsed.sha256);
        try std.testing.expectEqual(nbytes, parsed.nbytes);
        try std.testing.expectEqual(et, parsed.element_type);
        try std.testing.expectEqual(has_bin, parsed.has_bin);
    } else if (mode == 1) {
        // Controlled invalid mutations (bad hex char or negative nbytes) must always be rejected.
        var bad_hex: [64]u8 = @splat('a');
        bad_hex[smith.value(u8) % 64] = 'g';
        var buf: [256]u8 = undefined;
        const bad_json = if (smith.value(bool))
            try std.fmt.bufPrint(&buf, "{{\"outputs\":{{\"out\":{{\"sha256\":\"{s}\",\"nbytes\":16,\"element_type\":\"f32\"}}}}}}", .{bad_hex})
        else
            try std.fmt.bufPrint(&buf, "{{\"outputs\":{{\"out\":{{\"sha256\":\"{s}\",\"nbytes\":-1,\"element_type\":\"f32\"}}}}}}", .{@as([64]u8, @splat('0'))});
        try std.testing.expectError(error.InvalidRefMeta, ref_compare.parseRefFieldMetaJson(std.testing.allocator, bad_json, "out"));
    } else {
        // Arbitrary bytes: any accepted payload must yield valid lowercase hex and round-trip canonically.
        var raw: [512]u8 = undefined;
        const len = smith.slice(&raw);
        const parsed = ref_compare.parseRefFieldMetaJson(std.testing.allocator, raw[0..len], "out") catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return,
        };
        for (parsed.sha256) |c| {
            try std.testing.expect((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'));
        }
        var canon_buf: [256]u8 = undefined;
        const canon = try std.fmt.bufPrint(
            &canon_buf,
            "{{\"outputs\":{{\"out\":{{\"sha256\":\"{s}\",\"nbytes\":{d},\"element_type\":\"{s}\",\"has_bin\":{s}}}}}}}",
            .{ parsed.sha256, parsed.nbytes, parsed.element_type.jsonName(), if (parsed.has_bin) "true" else "false" },
        );
        const reparsed = try ref_compare.parseRefFieldMetaJson(std.testing.allocator, canon, "out");
        try std.testing.expectEqual(parsed, reparsed);
    }
}

test "fuzz ref_compare.parseRefFieldMetaJson against structured oracle" {
    try std.testing.fuzz({}, fuzzRefFieldMetaJson, .{
        .corpus = &.{
            smithValues(&.{0}),
            smithValues(&.{ 1, 5, 1 }),
            smithValues(&.{ 1, 0, 0 }),
            smithModeSlice(2, "{\"outputs\":{\"out\":{\"sha256\":\"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\",\"nbytes\":16,\"element_type\":\"f32\"}}}"),
            smithModeSlice(2, "{\"outputs\":{\"out\":{\"sha256\":\"not-hex\",\"nbytes\":-1}}}"),
        },
    });
}

fn fuzzRegistryManifestParsers(_: void, smith: *std.testing.Smith) !void {
    const reg = host.runtime.registry;
    const mode = smith.value(u8) % 2;
    if (mode == 0) {
        // Differential oracle over generated ops & kernels manifests.
        const names = [_][]const u8{ "axpby_sm80", "gemm_fp8_sm89", "gemm_fp8_sm100", "flash_fwd_sm80_hd64", "flash_fwd_sm120_hd128" };
        var ops_buf: [512]u8 = undefined;
        var ops_len: usize = 0;
        var ops_seen: [names.len]bool = @splat(false);
        var ops_active: [names.len]bool = @splat(false);

        var kern_buf: [512]u8 = undefined;
        var kern_len: usize = 0;
        var kern_active: [names.len]bool = @splat(false);

        const n_lines: usize = smith.value(u8) % 6;
        for (0..n_lines) |_| {
            const idx = smith.value(u8) % names.len;
            const has_target = smith.value(bool);
            if (!ops_seen[idx]) {
                ops_seen[idx] = true;
                ops_active[idx] = has_target;
                const line = if (has_target)
                    std.fmt.bufPrint(ops_buf[ops_len..], "# targets {s} sm_89\n", .{names[idx]}) catch break
                else
                    std.fmt.bufPrint(ops_buf[ops_len..], "# targets {s}\n", .{names[idx]}) catch break;
                ops_len += line.len;
            }
            if (smith.value(bool)) {
                kern_active[idx] = true;
                const kline = std.fmt.bufPrint(kern_buf[kern_len..], "{s} 128\n", .{names[idx]}) catch break;
                kern_len += kline.len;
            }
        }
        for (names, 0..) |name, i| {
            try std.testing.expectEqual(ops_active[i], reg.opsManifestAllows(ops_buf[0..ops_len], name));
            try std.testing.expectEqual(kern_active[i], reg.kernelsManifestAllows(kern_buf[0..kern_len], name));
        }
    } else {
        // Arbitrary manifest bytes: absent module names are never allowed, and CRLF matches LF parsing.
        var raw: [512]u8 = undefined;
        const len = smith.slice(&raw);
        const slice = raw[0..len];
        const absent = "__unregistered_module_sentinel__";
        if (std.mem.indexOf(u8, slice, absent) == null) {
            try std.testing.expect(!reg.opsManifestAllows(slice, absent));
            try std.testing.expect(!reg.kernelsManifestAllows(slice, absent));
        }
        var crlf_buf: [1024]u8 = undefined;
        var crlf_len: usize = 0;
        for (slice) |b| {
            if (b == '\n') {
                if (crlf_len + 2 > crlf_buf.len) break;
                crlf_buf[crlf_len] = '\r';
                crlf_buf[crlf_len + 1] = '\n';
                crlf_len += 2;
            } else {
                if (crlf_len + 1 > crlf_buf.len) break;
                crlf_buf[crlf_len] = b;
                crlf_len += 1;
            }
        }
        if (crlf_len < crlf_buf.len and std.mem.indexOfScalar(u8, slice, '\r') == null) {
            try std.testing.expectEqual(
                reg.opsManifestAllows(slice, "axpby_sm80"),
                reg.opsManifestAllows(crlf_buf[0..crlf_len], "axpby_sm80"),
            );
            try std.testing.expectEqual(
                reg.kernelsManifestAllows(slice, "flash_fwd_sm80_hd64"),
                reg.kernelsManifestAllows(crlf_buf[0..crlf_len], "flash_fwd_sm80_hd64"),
            );
        }
    }
}

test "fuzz registry manifest parsers against differential oracle" {
    try std.testing.fuzz({}, fuzzRegistryManifestParsers, .{
        .corpus = &.{
            smithValues(&.{ 0, 3, 0, 1, 1, 1, 0, 1, 2, 1, 0 }),
            smithModeSlice(1, "# targets axpby_sm80 sm_89\nflash_fwd_sm80_hd64 128\n"),
            smithModeSlice(1, "# targets axpby_sm80 sm_89\r\n"),
        },
    });
}
