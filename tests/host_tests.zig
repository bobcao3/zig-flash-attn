//! Pure-CPU host test suite (`zig build test-host`):
//! - Verifies `HostLayoutEvaluator`, `BindOp` resolution/validation, `hash_keys`, `ref_compare`.
//! - Exhaustively verifies `Workspace.exactBytes <= Workspace.boundBytes` across ALL 10
//!   workspace-bearing ops over `sm_80, sm_86, sm_89, sm_90, sm_100, sm_120` and SM counts
//!   up to 256 SMs.

const std = @import("std");
const configs = @import("configs");
const host = @import("host");
const tl = host.tensor_layout;
const bind = host.bind;
const DeviceInfo = tl.DeviceInfo;
const HostEval = tl.HostLayoutEvaluator;

const hash_keys = @import("hash_keys.zig");
const ref_compare = @import("ref_compare.zig");
const cases = @import("cases/root.zig");

const test_arches = [_]u32{ 80, 86, 89, 90, 100, 120 };
const test_sm_counts = [_]u32{ 16, 48, 84, 108, 132, 142, 170, 256 };
const unlimited_ws: u64 = std.math.maxInt(u64);

fn decodeE4m3Fn(byte: u8) f64 {
    const sign: f64 = if ((byte & 0x80) != 0) -1.0 else 1.0;
    const exp: u4 = @truncate((byte >> 3) & 0xF);
    const man: u3 = @truncate(byte & 0x7);
    if (exp == 15 and man == 7) return std.math.nan(f64);
    if (exp == 0) return sign * @as(f64, @floatFromInt(man)) * std.math.pow(f64, 2.0, -9.0);
    const frac = 1.0 + @as(f64, @floatFromInt(man)) / 8.0;
    return sign * frac * std.math.pow(f64, 2.0, @as(f64, @floatFromInt(@as(i32, exp) - 7)));
}

test "preshiftE4m3x4 exhaustive bit-exactness across all 256 byte values, 4 lanes, and d=0..8" {
    const fp8_cfg = configs.ops.gemm_fp8_sm89;
    const neighbor_bytes = [_]u8{ 0x00, 0x01, 0x07, 0x17, 0x18, 0x1F, 0x7E, 0x7F, 0x80, 0x81, 0x98, 0xFE, 0xFF };
    inline for (.{ 0, 1, 2, 3, 4, 5, 6, 7, 8 }) |d| {
        const shift: u4 = @intCast(d);
        const scale = std.math.pow(f64, 2.0, @as(f64, @floatFromInt(d)));
        for (0..256) |b_usize| {
            const b: u8 = @intCast(b_usize);
            const sign: u8 = b & 0x80;
            const exp: u8 = (b >> 3) & 0x0F;
            const man: u8 = b & 0x07;
            const expected_byte: u8 = if (d == 0)
                b
            else if (exp < d)
                0x00
            else
                sign | ((exp - d) << 3) | man;

            // Verify zero cross-lane borrow/carry across all 4 byte positions and extreme neighbors.
            for (neighbor_bytes) |nb| {
                const fill: u32 = @as(u32, nb) * 0x0101_0101;
                for (0..4) |lane| {
                    const bit_off: u5 = @intCast(lane * 8);
                    const word: u32 = (fill & ~(@as(u32, 0xFF) << bit_off)) | (@as(u32, b) << bit_off);
                    const out_word = fp8_cfg.preshiftE4m3x4(word, shift);
                    const got_byte: u8 = @truncate(out_word >> bit_off);
                    try std.testing.expectEqual(expected_byte, got_byte);
                }
            }

            // Numerical invariants for all finite E4M3 values (everything except 0x7F, 0xFF).
            if ((b & 0x7F) != 0x7F and d > 0) {
                const orig_val = decodeE4m3Fn(b);
                const got_val = decodeE4m3Fn(expected_byte);
                if (exp > d) {
                    // Normal -> normal: bit-exact division by 2^d.
                    try std.testing.expectEqual(orig_val / scale, got_val);
                } else if (exp == d) {
                    // Normal -> subnormal: sign preserved, bounded subnormal error <= 0.5 * 2^-6.
                    try std.testing.expect(@abs(got_val - orig_val / scale) <= std.math.pow(f64, 2.0, -7.0));
                } else {
                    // exp < d (including 0 and subnormals): cleanly zeroed.
                    try std.testing.expectEqual(@as(u8, 0x00), expected_byte);
                    try std.testing.expectEqual(@as(f64, 0.0), got_val);
                }
            }
        }
    }
}

test "all registered ops have cases and valid BindOp contracts" {
    @setEvalBranchQuota(100_000);
    const alloc = std.testing.allocator;
    var seen_ids: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_ids.deinit(alloc);

    const forbidden_substrings = [_][]const u8{
        "bench",
        "qkv_prep",
        "qwen",
        "glu_quant_",
        "qk_rope_",
        "_fp32_",
        "_b128_",
        "_dyn_",
    };

    inline for (host.ops_table.all_ops) |entry| {
        const op_cases = cases.casesForOp(entry.name);
        try std.testing.expect(op_cases.len > 0);
        var bench_count: usize = 0;
        try std.testing.expect(!std.mem.endsWith(u8, entry.name, "_grouped"));
        for (op_cases) |c| {
            if (c.benchmark) bench_count += 1;
            const outputs = try @import("dump_json.zig").resolveCaseLayouts(entry.Op, c);
            inline for (@typeInfo(@TypeOf(c.tolerances)).@"struct".field_names) |name| {
                const buf: ?HostEval.OutputBuffer = @field(outputs, name);
                if (buf) |ob| {
                    if (@import("dump_json.zig").isReferenceOutput(name, ob) and @field(c.tolerances, name) == null) {
                        std.debug.print("Missing tolerance in {s} for {s}\n", .{ c.id, name });
                        return error.MissingTolerance;
                    }
                }
            }
            const gop = try seen_ids.getOrPut(alloc, c.id);
            try std.testing.expect(!gop.found_existing);
            // Canonical <canonical_op>[_<variant>...][_<shape>] prefix.
            try std.testing.expectEqualStrings(entry.name, cases.catalog.owner(c.id) orelse "");
            if (c.dynamic_group) |dg| {
                try std.testing.expectEqualStrings(entry.name, cases.catalog.owner(dg) orelse "");
            }
            for (forbidden_substrings) |bad| {
                try std.testing.expect(std.mem.indexOf(u8, c.id, bad) == null);
                if (c.dynamic_group) |dg| {
                    try std.testing.expect(std.mem.indexOf(u8, dg, bad) == null);
                }
            }
        }
        try std.testing.expect(bench_count > 0);
        comptime {
            if (!@hasDecl(entry.Op, "Params")) @compileError("missing Params");
            if (!@hasDecl(entry.Op, "outputLayouts")) @compileError("missing outputLayouts");
            if (!@hasDecl(entry.Op, "workCounts")) @compileError("missing workCounts");
            if (!@hasDecl(entry.Op, "launch")) @compileError("missing launch");
        }
    }
}

test "hash_keys deterministic length-prefixed SHA-256" {
    const k1 = hash_keys.randnKey("gemm_fp8", "case_a", "a", 0);
    const k2 = hash_keys.randnKey("gemm_fp8", "case_a", "a", 0);
    const k3 = hash_keys.randnKey("gemm_fp8", "case_a", "b", 0);
    const k4 = hash_keys.randnKey("gemm_fp", "8case_a", "a", 0);
    try std.testing.expectEqual(k1, k2);
    try std.testing.expect(k1 != k3);
    try std.testing.expect(k1 != k4);
}

test "ref_compare bitwise, ulp, ulp_split, and atol_rtol" {
    const alloc = std.testing.allocator;
    const shape = [_]u64{ 2, 4 };
    var a_vals = [_]f32{ 1.0, 2.0, -3.5, 0.25, 0.0, 1e-39, 100.0, -0.125 };
    var b_vals = a_vals;

    var r0 = try ref_compare.compareBuffers(
        alloc,
        .f32,
        &shape,
        std.mem.sliceAsBytes(&a_vals),
        std.mem.sliceAsBytes(&b_vals),
        .{ .default = .bitwise },
        false,
    );
    defer r0.deinit(alloc);
    try std.testing.expect(r0.passed);
    try std.testing.expectEqual(@as(u64, 0), r0.mismatch_count);

    // Bump one element by 1 ULP
    const bits: u32 = @bitCast(b_vals[0]);
    b_vals[0] = @bitCast(bits + 1);

    var r_bit = try ref_compare.compareBuffers(
        alloc,
        .f32,
        &shape,
        std.mem.sliceAsBytes(&a_vals),
        std.mem.sliceAsBytes(&b_vals),
        .{ .default = .bitwise },
        false,
    );
    defer r_bit.deinit(alloc);
    try std.testing.expect(!r_bit.passed);
    try std.testing.expect(r_bit.heatmap != null);

    var r_ulp = try ref_compare.compareBuffers(
        alloc,
        .f32,
        &shape,
        std.mem.sliceAsBytes(&a_vals),
        std.mem.sliceAsBytes(&b_vals),
        .{ .default = .{ .ulp = .{ .max_ulp = 1 } } },
        false,
    );
    defer r_ulp.deinit(alloc);
    try std.testing.expect(r_ulp.passed);
    try std.testing.expectEqual(@as(u64, 1), r_ulp.max_ulp_diff);

    // Flush subnormal to zero check
    b_vals[5] = 0.0;
    var r_sub = try ref_compare.compareBuffers(
        alloc,
        .f32,
        &shape,
        std.mem.sliceAsBytes(&b_vals),
        std.mem.sliceAsBytes(&a_vals),
        .{ .default = .{ .ulp_split = .{ .normal_ulp = 1, .subnormal_ulp = 4, .flush_subnormal_to_zero = true } } },
        false,
    );
    defer r_sub.deinit(alloc);
    try std.testing.expect(r_sub.passed);
}

test "multi-arch workspace exact <= bound for gemm_bf16" {
    const Op = host.launch.gemm.gemm_bf16;
    const ms = [_]u64{ 1, 8, 32, 64, 256, 1024, 4196, 8392 };
    const ns = [_]u64{ 256, 1024, 6144, 12288 };
    const ks = [_]u64{ 256, 2048, 6144 };
    for (test_arches) |arch| {
        for (test_sm_counts) |sms| {
            const dev = DeviceInfo.synthetic(arch, sms);
            const eval: HostEval = .{ .device = dev };
            for (ms) |m| for (ns) |n| for (ks) |k| {
                for ([_]bool{ false, true }) |gated| {
                    for ([_]tl.ElementType{ .bf16, .f32 }) |out_et| {
                        if (gated and out_et == .f32) continue;
                        const layouts = try bind.resolveHostOutputLayouts(Op, dev, .{
                            .a = HostEval.TensorDescriptor.init(&.{ m, k }, .bf16),
                            .b = HostEval.TensorDescriptor.init(&.{ n, k }, .bf16),
                            .b_up = if (gated) HostEval.TensorDescriptor.init(&.{ n, k }, .bf16) else null,
                            .activation = if (gated) .silu else .none,
                            .out = HostEval.CallerOutput.withElementType(out_et),
                        });
                        const exact = if (layouts.workspace) |w| try w.nbytes() else 0;
                        const bound = Op.Workspace.boundBytes(&eval, .{
                            .gated = gated,
                            .m = m,
                            .n = n,
                            .k = k,
                        });
                        try std.testing.expect(exact <= bound);
                    }
                }
            };
        }
    }
}

test "multi-arch workspace exact <= bound for gemm_fp8 and gemm_mxfp8" {
    const Fp8Op = host.launch.gemm.gemm_fp8;
    const MxOp = host.launch.gemm.gemm_mxfp8;
    const ms = [_]u64{ 1, 4, 16, 65, 128, 256, 1024, 4136, 8232 };
    const ns = [_]u64{ 256, 1024, 4096, 12288 };
    const ks = [_]u64{ 512, 4096 };
    for (test_arches) |arch| {
        if (arch < 89) continue;
        for (test_sm_counts) |sms| {
            const dev = DeviceInfo.synthetic(arch, sms);
            const eval: HostEval = .{ .device = dev };
            for (ms) |m| for (ns) |padded_n| for (ks) |k| {
                const bound = tl.gemmFp8WorkspaceBoundBytes(&eval, m, padded_n);
                // Rowwise & swizzled block128 FP8 (default and fast_accum)
                for ([_]bool{ false, true }) |fast| {
                    const rw = try bind.resolveHostOutputLayouts(Fp8Op, dev, .{
                        .a = HostEval.TensorDescriptor.init(&.{ m, k }, .fp8_e4m3),
                        .b = HostEval.TensorDescriptor.init(&.{ padded_n, k }, .fp8_e4m3),
                        .a_scale = HostEval.TensorDescriptor.init(&.{ m, 1 }, .f32),
                        .b_scale = HostEval.TensorDescriptor.init(&.{ padded_n, 1 }, .f32),
                        .activation = .none,
                        .fast_accum = fast,
                    });
                    try std.testing.expect((if (rw.workspace) |w| try w.nbytes() else 0) <= bound);

                    const b128 = try bind.resolveHostOutputLayouts(Fp8Op, dev, .{
                        .a = HostEval.TensorDescriptor.init(&.{ m, k }, .fp8_e4m3),
                        .b = HostEval.TensorDescriptor.init(&.{ padded_n, k }, .fp8_e4m3),
                        .a_scale = HostEval.TensorDescriptor.init(&.{ (m + 127) / 128, (k + 511) / 512, 32, 16 }, .e8m0),
                        .b_scale = HostEval.TensorDescriptor.init(&.{ padded_n / 128, 4 * ((k + 511) / 512) }, .e8m0),
                        .activation = .none,
                        .fast_accum = fast,
                    });
                    try std.testing.expect((if (b128.workspace) |w| try w.nbytes() else 0) <= bound);

                    // MXFP8 AB^T
                    const mx = try bind.resolveHostOutputLayouts(MxOp, dev, .{
                        .a = HostEval.TensorDescriptor.init(&.{ m, k }, .fp8_e4m3),
                        .b = HostEval.TensorDescriptor.init(&.{ padded_n, k }, .fp8_e4m3),
                        .a_scale = HostEval.TensorDescriptor.init(&.{ (m + 127) / 128, k / 128, 32, 16 }, .e8m0),
                        .b_scale = HostEval.TensorDescriptor.init(&.{ padded_n / 128, k / 128, 32, 16 }, .e8m0),
                        .transpose_a = false,
                        .fast_accum = fast,
                    });
                    try std.testing.expect((if (mx.workspace) |w| try w.nbytes() else 0) <= bound);
                }
            };
        }
    }
}

test "multi-arch workspace exact <= bound for glu_quantize, gemm_glu_quantize, gemm_mxfp8_qk_rms_norm_rope" {
    const GluOp = host.launch.activations.glu_quantize;
    const GemmGluOp = host.launch.gemm.gemm_glu_quantize;
    const GemmGluViewsOp = host.launch.gemm.gemm_glu_quantize_views;
    const QkvOp = host.launch.gemm.gemm_mxfp8_qk_rms_norm_rope;
    const ms = [_]u64{ 16, 128, 1124, 4196 };

    for (test_arches) |arch| {
        if (arch < 89) continue;
        for (test_sm_counts) |sms| {
            const dev = DeviceInfo.synthetic(arch, sms);
            const eval: HostEval = .{ .device = dev };
            for (ms) |m| {
                // glu_quantize
                for (std.enums.values(host.select.activations.GluFormat)) |fmt| {
                    for (std.enums.values(host.select.activations.GluAct)) |act| {
                        const l = try bind.resolveHostOutputLayouts(GluOp, dev, .{
                            .z = HostEval.TensorDescriptor.init(&.{ m, 2048 }, .bf16),
                            .format = fmt,
                            .activation = act,
                            .gate_first = true,
                            .clamp_limit = std.math.inf(f64),
                            .hidden = 1024,
                        });
                        const exact = if (l.workspace) |w| try w.nbytes() else 0;
                        const bound = GluOp.Workspace.boundBytes(&eval, .{
                            .format = fmt,
                            .activation = act,
                            .rows = m,
                            .hidden = 1024,
                        });
                        try std.testing.expect(exact <= bound);
                    }
                }
                // gemm_glu_quantize
                for (std.enums.values(host.select.gemm.Recipe)) |rec| {
                    for ([_]bool{ false, true }) |has_z| {
                        for ([_]bool{ false, true }) |fast| {
                            const l = try bind.resolveHostOutputLayouts(GemmGluOp, dev, .{
                                .a = HostEval.TensorDescriptor.init(&.{ m, 1024 }, .fp8_e4m3),
                                .w1 = HostEval.TensorDescriptor.init(&.{ 2048, 1024 }, .fp8_e4m3),
                                .a_scale = HostEval.TensorDescriptor.init(&.{ (m + 127) / 128, 8, 32, 16 }, .e8m0),
                                .w1_scale = HostEval.TensorDescriptor.init(&.{ 16, 8, 32, 16 }, .e8m0),
                                .format = rec,
                                .activation = .swiglu,
                                .gate_first = true,
                                .clamp_limit = std.math.inf(f64),
                                .hidden = 1024,
                                .fast_accum = fast,
                                .z_out = if (has_z) .requested else .default,
                            });
                            const exact = if (l.workspace) |w| try w.nbytes() else 0;
                            const bound = GemmGluOp.Workspace.boundBytes(&eval, .{
                                .format = rec,
                                .activation = host.select.gemm.GluAct.swiglu,
                                .m = m,
                                .half = 1024,
                                .hidden = 1024,
                                .k = 1024,
                                .has_z = has_z,
                                .fast_accum = fast,
                            });
                            try std.testing.expect(exact <= bound);
                            if (!has_z) {
                                const vl = try bind.resolveHostOutputLayouts(GemmGluViewsOp, dev, .{
                                    .a = HostEval.TensorDescriptor.init(&.{ m, 1024 }, .fp8_e4m3),
                                    .w1 = HostEval.TensorDescriptor.init(&.{ 1024, 1024 }, .fp8_e4m3),
                                    .w_up = HostEval.TensorDescriptor.init(&.{ 1024, 1024 }, .fp8_e4m3),
                                    .a_scale = HostEval.TensorDescriptor.init(&.{ (m + 127) / 128, 8, 32, 16 }, .e8m0),
                                    .w1_scale = HostEval.TensorDescriptor.init(&.{ 8, 8, 32, 16 }, .e8m0),
                                    .up_scale = HostEval.TensorDescriptor.init(&.{ 8, 8, 32, 16 }, .e8m0),
                                    .format = rec,
                                    .activation = .swiglu,
                                    .gate_first = true,
                                    .clamp_limit = std.math.inf(f64),
                                    .hidden = 1024,
                                    .fast_accum = fast,
                                    .z_out = .default,
                                });
                                const v_exact = if (vl.workspace) |w| try w.nbytes() else 0;
                                const v_bound = GemmGluViewsOp.Workspace.boundBytes(&eval, .{
                                    .format = rec,
                                    .activation = host.select.gemm.GluAct.swiglu,
                                    .m = m,
                                    .half = 1024,
                                    .hidden = 1024,
                                    .k = 1024,
                                    .has_z = false,
                                    .fast_accum = fast,
                                });
                                try std.testing.expect(v_exact <= v_bound);
                            }
                        }
                    }
                }
                // gemm_mxfp8_qk_rms_norm_rope
                for ([_]bool{ false, true }) |has_z| {
                    for ([_]bool{ false, true }) |fast| {
                        const l = try bind.resolveHostOutputLayouts(QkvOp, dev, .{
                            .a = HostEval.TensorDescriptor.init(&.{ m, 1024 }, .fp8_e4m3),
                            .b = HostEval.TensorDescriptor.init(&.{ 3072, 1024 }, .fp8_e4m3),
                            .a_scale = HostEval.TensorDescriptor.init(&.{ (m + 127) / 128, 8, 32, 16 }, .e8m0),
                            .b_scale = HostEval.TensorDescriptor.init(&.{ 24, 8, 32, 16 }, .e8m0),
                            .qk_scales = HostEval.TensorDescriptor.init(&.{8}, .f32),
                            .rope = HostEval.TensorDescriptor.init(&.{ m, 128 }, .f32),
                            .eps = 1e-6,
                            .head_dim = 128,
                            .fast_accum = fast,
                            .z_out = if (has_z) .requested else .default,
                        });
                        const exact = if (l.workspace) |w| try w.nbytes() else 0;
                        const bound = QkvOp.Workspace.boundBytes(&eval, .{
                            .m = m,
                            .attn_dim = 1024,
                            .k = 1024,
                            .head_dim = 128,
                            .has_z = has_z,
                            .fast_accum = fast,
                        });
                        try std.testing.expect(exact <= bound);
                    }
                }
            }
        }
    }
}

test "multi-arch workspace exact <= bound for all attention ops" {
    const FwdOp = host.launch.attn.attn_fwd;
    const BwdOp = host.launch.attn.attn_bwd;
    const IsFwdOp = host.launch.attn.inter_seq_attn_fwd;
    const IsBwdOp = host.launch.attn.inter_seq_attn_bwd;
    const seqs = [_]u64{ 16, 128, 1024, 4096 };
    const hds = [_]u64{ 64, 128 };

    for (test_arches) |arch| {
        for (test_sm_counts) |sms| {
            const dev = DeviceInfo.synthetic(arch, sms);
            const eval: HostEval = .{ .device = dev };
            for (seqs) |sq| for (hds) |hd| {
                // Dense fwd & bwd (incl. split-KV decode sq=16, sk=4096)
                for ([_]u64{ sq, 4096 }) |sk| {
                    const f_l = try bind.resolveHostOutputLayouts(FwdOp, dev, .{
                        .q = HostEval.TensorDescriptor.init(&.{ 2, sq, 16, hd }, .bf16),
                        .k = HostEval.TensorDescriptor.init(&.{ 2, sk, 4, hd }, .bf16),
                        .v = HostEval.TensorDescriptor.init(&.{ 2, sk, 4, hd }, .bf16),
                        .max_seqlen_q = sq,
                        .max_seqlen_k = sk,
                        .softmax_scale = 0.1,
                        .window_left = -1,
                        .window_right = -1,
                    });
                    const f_exact = if (f_l.workspace) |w| try w.nbytes() else 0;
                    const f_bound = FwdOp.Workspace.boundBytes(&eval, .{
                        .varlen = false,
                        .b = 2,
                        .sq = sq,
                        .sk = sk,
                        .hq = 16,
                        .hkv = 4,
                        .d = hd,
                        .max_sq = sq,
                        .max_sk = sk,
                        .wl = -1,
                        .wr = -1,
                    });
                    try std.testing.expect(f_exact <= f_bound);

                    const b_l = try bind.resolveHostOutputLayouts(BwdOp, dev, .{
                        .q = HostEval.TensorDescriptor.init(&.{ 2, sq, 16, hd }, .bf16),
                        .k = HostEval.TensorDescriptor.init(&.{ 2, sk, 4, hd }, .bf16),
                        .v = HostEval.TensorDescriptor.init(&.{ 2, sk, 4, hd }, .bf16),
                        .out = HostEval.TensorDescriptor.init(&.{ 2, sq, 16, hd }, .bf16),
                        .dout = HostEval.TensorDescriptor.init(&.{ 2, sq, 16, hd }, .bf16),
                        .lse = HostEval.TensorDescriptor.init(&.{ 2, 16, sq }, .f32),
                        .max_seqlen_q = sq,
                        .max_seqlen_k = sk,
                        .softmax_scale = 0.1,
                        .window_left = -1,
                        .window_right = 0,
                    });
                    const b_exact = try b_l.workspace.nbytes();
                    const b_bound = BwdOp.Workspace.boundBytes(&eval, .{
                        .varlen = false,
                        .b = 2,
                        .sq = sq,
                        .sk = sk,
                        .hq = 16,
                        .hkv = 4,
                        .d = hd,
                        .max_sq = sq,
                        .max_sk = sk,
                        .wl = -1,
                        .wr = 0,
                    });
                    try std.testing.expect(b_exact <= b_bound);
                }

                // Varlen fwd & bwd
                const vf_l = try bind.resolveHostOutputLayouts(FwdOp, dev, .{
                    .q = HostEval.TensorDescriptor.init(&.{ sq, 8, hd }, .bf16),
                    .k = HostEval.TensorDescriptor.init(&.{ sq, 4, hd }, .bf16),
                    .v = HostEval.TensorDescriptor.init(&.{ sq, 4, hd }, .bf16),
                    .cu_seqlens_q = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .cu_seqlens_k = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .max_seqlen_q = sq,
                    .max_seqlen_k = sq,
                    .softmax_scale = 0.1,
                    .window_left = -1,
                    .window_right = -1,
                });
                const vf_exact = if (vf_l.workspace) |w| try w.nbytes() else 0;
                const vf_bound = FwdOp.Workspace.boundBytes(&eval, .{
                    .varlen = true,
                    .b = 4,
                    .sq = sq,
                    .sk = sq,
                    .hq = 8,
                    .hkv = 4,
                    .d = hd,
                    .max_sq = sq,
                    .max_sk = sq,
                    .wl = -1,
                    .wr = -1,
                });
                try std.testing.expect(vf_exact <= vf_bound);

                // Inter-seq fwd & bwd
                const isf_l = try bind.resolveHostOutputLayouts(IsFwdOp, dev, .{
                    .q = HostEval.TensorDescriptor.init(&.{ sq, 8, hd }, .bf16),
                    .k = HostEval.TensorDescriptor.init(&.{ sq, 2, hd }, .bf16),
                    .v = HostEval.TensorDescriptor.init(&.{ sq, 2, hd }, .bf16),
                    .cu_seqlens_q = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .cu_seqlens_k = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .visibility_bits = HostEval.TensorDescriptor.init(&.{ 4, 1 }, .i32),
                    .cu_visible_k = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .softmax_scale = 0.1,
                    .window_left = -1,
                    .window_right = -1,
                });
                const isf_exact = try isf_l.workspace.nbytes();
                const isf_bound = IsFwdOp.Workspace.boundBytes(&eval, .{
                    .num_seq = 4,
                    .tq = sq,
                    .tk = sq,
                    .hq = 8,
                    .hkv = 2,
                    .d = hd,
                });
                try std.testing.expect(isf_exact <= isf_bound);

                const isb_l = try bind.resolveHostOutputLayouts(IsBwdOp, dev, .{
                    .q = HostEval.TensorDescriptor.init(&.{ sq, 8, hd }, .bf16),
                    .k = HostEval.TensorDescriptor.init(&.{ sq, 2, hd }, .bf16),
                    .v = HostEval.TensorDescriptor.init(&.{ sq, 2, hd }, .bf16),
                    .out = HostEval.TensorDescriptor.init(&.{ sq, 8, hd }, .bf16),
                    .dout = HostEval.TensorDescriptor.init(&.{ sq, 8, hd }, .bf16),
                    .lse = HostEval.TensorDescriptor.init(&.{ 8, sq }, .f32),
                    .cu_seqlens_q = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .cu_seqlens_k = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .visibility_bits_t = HostEval.TensorDescriptor.init(&.{ 4, 1 }, .i32),
                    .cu_visible_q = HostEval.TensorDescriptor.init(&.{5}, .i32),
                    .softmax_scale = 0.1,
                    .window_left = -1,
                    .window_right = -1,
                });
                const isb_exact = try isb_l.workspace.nbytes();
                const isb_bound = IsBwdOp.Workspace.boundBytes(&eval, .{
                    .num_seq = 4,
                    .tq = sq,
                    .tk = sq,
                    .hq = 8,
                    .hkv = 2,
                    .d = hd,
                });
                try std.testing.expect(isb_exact <= isb_bound);
            };
        }
    }
}

test "FlashAttention L2 swizzle: dynamic l2_bytes, swizzleFactor, section bijection, and multi-arch policy coverage" {
    const Rule = configs.L2SwizzleRule;
    const Mask = configs.Mask;
    const alloc = std.testing.allocator;

    // 1. Dynamic device L2 sizing (3/4 of device L2, 16 MiB fallback, explicit & unlimited preserved)
    try std.testing.expectEqual(Rule.default_l2_bytes, Rule.effectiveL2Bytes(Rule.device_l2, 0));
    try std.testing.expectEqual(@as(u32, 30 << 20), Rule.effectiveL2Bytes(Rule.device_l2, 40 << 20)); // A100 40 MiB
    try std.testing.expectEqual(@as(u32, 37_500_000), Rule.effectiveL2Bytes(Rule.device_l2, 50_000_000)); // H100 50 MB
    try std.testing.expectEqual(@as(u32, 72 << 20), Rule.effectiveL2Bytes(Rule.device_l2, 96 << 20)); // Ada 96 MiB
    try std.testing.expectEqual(@as(u32, 96 << 20), Rule.effectiveL2Bytes(Rule.device_l2, 128 << 20)); // Blackwell 128 MiB
    try std.testing.expectEqual(@as(u32, 32 << 20), Rule.effectiveL2Bytes(32 << 20, 96 << 20));
    try std.testing.expectEqual(Rule.unlimited, Rule.effectiveL2Bytes(Rule.unlimited, 96 << 20));

    // 2. swizzleFactor scaling across GPU L2 sizes, head dims, and GQA pack scaling
    // hd=128 fwd: row_bytes=512, seq=4096 -> 2 MiB per KV head
    const kv_row_bytes: u32 = 4 * 128;
    try std.testing.expectEqual(@as(u32, 8), Rule.swizzleFactor(Rule.effectiveL2Bytes(Rule.device_l2, 0), kv_row_bytes, 4096));
    try std.testing.expectEqual(@as(u32, 8), Rule.swizzleFactor(Rule.effectiveL2Bytes(Rule.device_l2, 40 << 20), kv_row_bytes, 4096));
    try std.testing.expectEqual(@as(u32, 32), Rule.swizzleFactor(Rule.effectiveL2Bytes(Rule.device_l2, 96 << 20), kv_row_bytes, 4096));
    try std.testing.expectEqual(@as(u32, 32), Rule.swizzleFactor(Rule.effectiveL2Bytes(Rule.device_l2, 128 << 20), kv_row_bytes, 4096));
    // Underflow when 1 head exceeds L2 budget -> returns 1
    try std.testing.expectEqual(@as(u32, 1), Rule.swizzleFactor(1 << 20, kv_row_bytes, 4096));
    // GQA bwd (qpk=4): row_bytes = 8 * 128 * 4 = 4096, seq=4096 -> 16 MiB per KV head
    const gqa_bwd_row_bytes: u32 = 8 * 128 * 4;
    try std.testing.expectEqual(@as(u32, 1), Rule.swizzleFactor(Rule.effectiveL2Bytes(Rule.device_l2, 0), gqa_bwd_row_bytes, 4096));
    try std.testing.expectEqual(@as(u32, 4), Rule.swizzleFactor(Rule.effectiveL2Bytes(Rule.device_l2, 96 << 20), gqa_bwd_row_bytes, 4096));

    // 3. Section bijection across dense, causal, local, varlen, GQA (including non-divisible remainder sections)
    const section_cases = [_]struct { num_block: u32, num_hb: u32, l2_minor: u32 }{
        .{ .num_block = 1, .num_hb = 1, .l2_minor = 1 },
        .{ .num_block = 16, .num_hb = 16, .l2_minor = 16 },
        .{ .num_block = 32, .num_hb = 16, .l2_minor = 8 },
        .{ .num_block = 17, .num_hb = 13, .l2_minor = 4 }, // prime blocks & heads, remainder section of 1
        .{ .num_block = 9, .num_hb = 23, .l2_minor = 8 }, // remainder section of 7
        .{ .num_block = 64, .num_hb = 12, .l2_minor = 12 }, // clamped to num_hb
        .{ .num_block = 5, .num_hb = 37, .l2_minor = 16 }, // 2 full sections + remainder of 5
    };
    for (section_cases) |sc| {
        const total = sc.num_block * sc.num_hb;
        const seen = try alloc.alloc(bool, total);
        defer alloc.free(seen);
        @memset(seen, false);
        for (0..total) |ti| {
            const coord = Rule.sectionOf(@intCast(ti), sc.num_block, sc.num_hb, sc.l2_minor);
            try std.testing.expect(coord.block < sc.num_block);
            try std.testing.expect(coord.bidhb < sc.num_hb);
            const flat = coord.block * sc.num_hb + coord.bidhb;
            try std.testing.expect(!seen[flat]);
            seen[flat] = true;
            // Verify L2 section locality: tile falls inside its expected head section
            const sec_idx = @as(u32, @intCast(ti)) / (sc.l2_minor * sc.num_block);
            try std.testing.expectEqual(sec_idx, coord.bidhb / sc.l2_minor);
        }
        for (seen) |was_seen| try std.testing.expect(was_seen);
    }

    // 4. Multi-arch policy audit: every arch (sm80, sm90, sm100, sm120) fwd & bwd covers all 5 masks
    // and obeys `!rule.varlen or rule.block_order == null`.
    const attn_sources = [_]configs.Source{
        .flash_fwd_sm80,  .flash_bwd_sm80,
        .flash_fwd_sm90,  .flash_bwd_sm90,
        .flash_fwd_sm100, .flash_bwd_sm100,
        .flash_fwd_sm120, .flash_bwd_sm120,
    };
    inline for (attn_sources) |src| {
        inline for (comptime src.headDims()) |hd| {
            const variants = comptime configs.variants(src, hd);
            inline for (variants) |v| {
                // Every rule with varlen=true must have block_order == null.
                for (v.tiling.l2_swizzle) |rule| {
                    try std.testing.expect(!rule.varlen or rule.block_order == null);
                }
                // Check non-split_kv, non-batch_major-varlen, non-inter_seq-fwd variants have full mask coverage
                const skip = v.specialization.split_kv or
                    (v.specialization.inter_sequence and (src == .flash_fwd_sm80)) or
                    (v.tiling.batch_major and v.specialization.inputs == .varlen);
                if (!skip) {
                    try std.testing.expect(v.tiling.l2_swizzle.len > 0);
                    inline for (std.enums.values(Mask)) |m| {
                        var covered = false;
                        for (v.tiling.l2_swizzle) |rule| {
                            if (rule.masks.contains(m)) {
                                if (v.specialization.inputs != .varlen or rule.varlen) {
                                    covered = true;
                                }
                            }
                        }
                        try std.testing.expect(covered);
                    }
                }
            }
        }
    }
}

test "configs.ops.raster.serpentineTile is a bijection across odd/non-divisible grids" {
    const alloc = std.testing.allocator;
    const raster = configs.ops.raster;
    const grids = [_][2]u32{
        .{ 1, 1 },
        .{ 1, 7 },
        .{ 7, 1 },
        .{ 2, 3 },
        .{ 3, 5 },
        .{ 5, 7 },
        .{ 8, 13 },
        .{ 9, 15 },
        .{ 17, 19 },
        .{ 33, 47 },
        .{ 65, 48 },
    };

    for (grids) |g| {
        const tm = g[0];
        const tn = g[1];
        const total = tm * tn;
        const seen = try alloc.alloc(bool, total);
        defer alloc.free(seen);

        for ([_]bool{ false, true }) |by_col| {
            var panel: u32 = 0;
            while (panel <= 32) : (panel += 1) {
                @memset(seen, false);
                var idx: u32 = 0;
                while (idx < total) : (idx += 1) {
                    const pos = raster.serpentineTile(idx, tm, tn, panel, by_col);
                    try std.testing.expect(pos.m < tm);
                    try std.testing.expect(pos.n < tn);
                    const flat = pos.m * tn + pos.n;
                    try std.testing.expect(!seen[flat]);
                    seen[flat] = true;
                }
                for (seen) |v| try std.testing.expect(v);
            }
        }
    }
}

test "SM80/SM89 GEMM selectors return valid bounded raster parameters across all shapes and kinds" {
    const sel = host.select.gemm;
    const sm80_arches = [_]u32{ 80, 86, 89 };
    const sm_counts = [_]u32{ 48, 108, 142 };
    const ms = [_]u32{ 1, 4, 8, 13, 16, 32, 33, 65, 128, 1024, 1124, 4096, 4136, 4196, 8192, 8232, 8392 };

    // 1. selectGemmSm80 (store_bf16, store_f32, gated, including split-tail)
    for (sm80_arches) |arch| {
        for (sm_counts) |sms| {
            const dev = DeviceInfo.synthetic(arch, sms);
            for (ms) |m| {
                for ([_]u32{ 256, 512, 6144, 8192 }) |n| {
                    for ([_]u32{ 512, 6144 }) |k| {
                        for (std.enums.values(sel.GemmKind)) |kind| {
                            const p = sel.selectGemmSm80(dev, kind, .none, m, n, k, unlimited_ws);
                            try std.testing.expect(p.panel >= 1);
                            try std.testing.expect(p.by_columns <= 1);
                            const major = if (p.by_columns == 1) p.tiles_n else p.tiles_m;
                            try std.testing.expect(p.panel <= @max(@as(u32, 1), major));
                            if (p.tail_n > 0) {
                                try std.testing.expect(p.tail_panel >= 1);
                                try std.testing.expect(p.tail_by_columns <= 1);
                                const t_major = if (p.tail_by_columns == 1) p.tail_tiles_n else p.tail_tiles_m;
                                try std.testing.expect(p.tail_panel <= @max(@as(u32, 1), t_major));
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. selectGemmFp8Sm89 (rowwise, block128, mxfp8; store, gated, glu; std & fast_accum)
    for (sm_counts) |sms| {
        const dev = DeviceInfo.synthetic(89, sms);
        for (ms) |m| {
            for ([_]u32{ 256, 4096, 8192, 12288 }) |n| {
                for ([_]u32{ 512, 4096, 6144 }) |k| {
                    for ([_]sel.GemmFp8Scaling{ .rowwise, .block128, .mxfp8 }) |scaling| {
                        for ([_]sel.GemmFp8Kind{ .store, .gated }) |kind| {
                            if (scaling == .mxfp8 and kind == .gated) continue;
                            for ([_]bool{ false, true }) |fast| {
                                const p = try sel.selectGemmFp8Sm89(dev, scaling, kind, .none, fast, true, m, n, k, unlimited_ws);
                                try std.testing.expect(p.panel >= 1);
                                try std.testing.expect(p.along_m <= 1);
                                const major = if (p.along_m == 1) p.tiles_n else p.tiles_m;
                                try std.testing.expect(p.panel <= @max(@as(u32, 1), major));
                                if (p.tail_n > 0) {
                                    try std.testing.expect(p.tail_panel >= 1);
                                    try std.testing.expect(p.tail_along_m <= 1);
                                    const t_major = if (p.tail_along_m == 1) p.tail_tiles_n else p.tail_tiles_m;
                                    try std.testing.expect(p.tail_panel <= @max(@as(u32, 1), t_major));
                                }
                            }
                        }
                    }
                    for (std.enums.values(sel.Recipe)) |recipe| {
                        for (std.enums.values(sel.GluAct)) |glu_act| {
                            for ([_]bool{ false, true }) |fast| {
                                const p = try sel.selectGemmFp8GluSm89(dev, recipe, glu_act, fast, true, m, n, k, unlimited_ws);
                                try std.testing.expect(p.panel >= 1);
                                try std.testing.expect(p.along_m <= 1);
                                const major = if (p.along_m == 1) p.tiles_n else p.tiles_m;
                                try std.testing.expect(p.panel <= @max(@as(u32, 1), major));
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. selectGemmMxfp8QkRmsNormRope (SM89 fused & unfused, std & fast_accum)
    for (sm_counts) |sms| {
        const dev = DeviceInfo.synthetic(89, sms);
        for (ms) |m| {
            for ([_]u32{ 1024, 4096 }) |attn_dim| {
                for ([_]u32{ 512, 4096 }) |k| {
                    for ([_]u32{ 64, 128 }) |head_dim| {
                        for ([_]bool{ false, true }) |fast| {
                            const qp = try sel.selectGemmMxfp8QkRmsNormRope(dev, m, attn_dim, k, head_dim, false, fast, unlimited_ws);
                            const sp = if (qp.sm89_plan) |s| s else qp.mm_plan.?.sm89_plan.?;
                            try std.testing.expect(sp.panel >= 1);
                            try std.testing.expect(sp.along_m <= 1);
                            const major = if (sp.along_m == 1) sp.tiles_n else sp.tiles_m;
                            try std.testing.expect(sp.panel <= @max(@as(u32, 1), major));
                        }
                    }
                }
            }
        }
    }
}

test "sm120 gemm rasterPosition bijection, serpentine order, PDL, and split-K coverage" {
    const alloc = std.testing.allocator;
    const raster = configs.ops.raster;
    const max_tiles = 33 * 48;
    const seen = try alloc.alloc(bool, max_tiles);
    defer alloc.free(seen);

    const tile_ms = [_]u32{ 1, 2, 3, 4, 5, 7, 8, 13, 16, 17, 32, 33 };
    const tile_ns = [_]u32{ 1, 2, 3, 4, 5, 7, 8, 15, 16, 24, 31, 32, 47, 48 };
    const panels = [_]u32{ 0, 1, 2, 3, 4, 5, 7, 8, 12, 16 };

    for (tile_ms) |tm| {
        for (tile_ns) |tn| {
            const total = tm * tn;
            for (panels) |panel| {
                for ([_]bool{ false, true }) |by_col| {
                    @memset(seen[0..total], false);
                    for (0..total) |cta_usize| {
                        const cta: u32 = @intCast(cta_usize);
                        const pos = raster.serpentineTile(cta, tm, tn, panel, by_col);
                        try std.testing.expect(pos.m < tm);
                        try std.testing.expect(pos.n < tn);
                        const idx = pos.m * tn + pos.n;
                        try std.testing.expect(!seen[idx]);
                        seen[idx] = true;
                    }
                    for (seen[0..total]) |visited| try std.testing.expect(visited);

                    // Serpentine direction check on first two panels when both exist.
                    const eff_p = @max(@as(u32, 1), @min(panel, if (by_col) tn else tm));
                    if (!by_col and eff_p < tm and tn >= 2) {
                        const p0_start = raster.serpentineTile(0, tm, tn, panel, false);
                        const p1_start = raster.serpentineTile(eff_p * tn, tm, tn, panel, false);
                        try std.testing.expectEqual(@as(u32, 0), p0_start.n);
                        try std.testing.expectEqual(tn - 1, p1_start.n);
                    }
                    if (by_col and eff_p < tn and tm >= 2) {
                        const p0_start = raster.serpentineTile(0, tm, tn, panel, true);
                        const p1_start = raster.serpentineTile(eff_p * tm, tm, tn, panel, true);
                        try std.testing.expectEqual(@as(u32, 0), p0_start.m);
                        try std.testing.expectEqual(tm - 1, p1_start.m);
                    }
                }
            }
        }
    }

    // Split-K mapping bijection: DP bands [0..whole_bands) x [0..tiles_n) + tail {split_band} x [0..tiles_n) x [0..splits)
    const whole_bands_list = [_]u32{ 0, 1, 2, 3, 5, 11, 17 };
    const split_tns = [_]u32{ 1, 2, 3, 7, 16, 32 };
    const splits_list = [_]u32{ 2, 3, 4, 8 };
    const split_panels = [_]u32{ 0, 1, 2, 4, 8, 16 };
    const tail_seen = try alloc.alloc(bool, 32 * 8);
    defer alloc.free(tail_seen);

    for (whole_bands_list) |wb| {
        for (split_tns) |tn| {
            const dp_ctas = wb * tn;
            for (splits_list) |sp| {
                const tail_ctas = sp * tn;
                const total_ctas = dp_ctas + tail_ctas;
                for (split_panels) |panel| {
                    for ([_]bool{ false, true }) |by_col| {
                        @memset(seen[0..dp_ctas], false);
                        @memset(tail_seen[0..tail_ctas], false);
                        for (0..total_ctas) |cta_usize| {
                            const cta: u32 = @intCast(cta_usize);
                            if (cta < dp_ctas) {
                                const pos = raster.serpentineTile(cta, wb, tn, panel, by_col);
                                try std.testing.expect(pos.m < wb);
                                try std.testing.expect(pos.n < tn);
                                const idx = pos.m * tn + pos.n;
                                try std.testing.expect(!seen[idx]);
                                seen[idx] = true;
                            } else {
                                const tail_idx = cta - dp_ctas;
                                const col_tile = tail_idx % tn;
                                const split = tail_idx / tn;
                                try std.testing.expect(col_tile < tn);
                                try std.testing.expect(split < sp);
                                const idx = col_tile * sp + split;
                                try std.testing.expect(!tail_seen[idx]);
                                tail_seen[idx] = true;
                            }
                        }
                        for (seen[0..dp_ctas]) |visited| try std.testing.expect(visited);
                        for (tail_seen[0..tail_ctas]) |visited| try std.testing.expect(visited);
                    }
                }
            }
        }
    }

    // Verify SM120 selector populates valid L2-aware raster params and 1D grids across all entry points.
    const sel_gemm = host.select.gemm;
    var dev_l2_96 = DeviceInfo.synthetic(120, 170);
    dev_l2_96.l2_cache_bytes = 96 * 1024 * 1024;
    var dev_l2_0 = dev_l2_96;
    dev_l2_0.l2_cache_bytes = 0;

    for ([_]DeviceInfo{ dev_l2_96, dev_l2_0 }) |dev| {
        // Wide tiled (no tail), low-rank, tail-band split, and split-K
        const p_tiled = try sel_gemm.selectGemmFp8(dev, .mxfp8, 2048, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
        try std.testing.expect(p_tiled.panel >= 1);
        try std.testing.expect(p_tiled.by_columns <= 1);
        try std.testing.expect(p_tiled.tail_panel >= 1);
        try std.testing.expect(p_tiled.tail_by_columns <= 1);
        try std.testing.expectEqual(@as(u32, 1), p_tiled.launch.grid[1]);
        try std.testing.expectEqual(@as(u32, 1), p_tiled.launch.grid[2]);

        const p_lr = try sel_gemm.selectGemmFp8(dev, .mxfp8, 4096, 4096, 4096, 4096, false, false, true, false, false, unlimited_ws);
        try std.testing.expectEqual(sel_gemm.ArchPath.sm120_tiled, p_lr.path);
        try std.testing.expect(p_lr.panel >= 1);
        try std.testing.expect(p_lr.by_columns <= 1);
        try std.testing.expectEqual(@as(u32, 32 * 16), p_lr.launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 1), p_lr.launch.grid[1]);

        const p_glu = try sel_gemm.selectGemmGluQuantize(dev, .mxfp8, .swiglu, 4096, 4096, 4096, 4096, false, false, unlimited_ws);
        try std.testing.expect(p_glu.fused);
        try std.testing.expect(p_glu.panel >= 1);
        try std.testing.expect(p_glu.by_columns <= 1);
        try std.testing.expectEqual(@as(u32, 32 * 32), p_glu.launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 1), p_glu.launch.grid[1]);

        const p_qkv = try sel_gemm.selectGemmMxfp8QkRmsNormRope(dev, 4096, 2048, 4096, 128, false, false, unlimited_ws);
        try std.testing.expect(p_qkv.fused);
        try std.testing.expect(p_qkv.panel >= 1);
        try std.testing.expect(p_qkv.by_columns <= 1);
        try std.testing.expectEqual(@as(u32, 32 * 24), p_qkv.launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 1), p_qkv.launch.grid[1]);

        if (dev.l2_cache_bytes == 0) {
            try std.testing.expectEqual(@as(u32, 1), p_lr.panel);
            try std.testing.expectEqual(@as(u32, 1), p_glu.panel);
            try std.testing.expectEqual(@as(u32, 1), p_qkv.panel);
        } else {
            try std.testing.expect(p_lr.panel > 1);
            try std.testing.expect(p_glu.panel > 1);
            try std.testing.expect(p_qkv.panel > 1);
        }
    }

    // Verify SM120 split-K and tail_bands paths specifically.
    const p_split = try sel_gemm.selectGemmFp8(dev_l2_96, .mxfp8, 128 * 11, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
    if (p_split.path == .sm120_split) {
        try std.testing.expect(p_split.splits >= 2);
        try std.testing.expect(p_split.panel >= 1);
        try std.testing.expectEqual((p_split.bands - 1 + p_split.splits) * 16, p_split.launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 1), p_split.launch.grid[1]);
    }
    const p_block128_tail = try sel_gemm.selectGemmFp8(dev_l2_96, .fp8_block128_e8m0, 128 * 11, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(sel_gemm.ArchPath.sm120_tiled, p_block128_tail.path);
    try std.testing.expect(p_block128_tail.panel >= 1);
    try std.testing.expect(p_block128_tail.tail_panel >= 1);
    try std.testing.expectEqual((p_block128_tail.bands - p_block128_tail.tail_bands) * 16, p_block128_tail.launch.grid[0]);
    try std.testing.expectEqual(@as(u32, 1), p_block128_tail.launch.grid[1]);

    // Verify SM120 decode enables PDL.
    const p_dec = try sel_gemm.selectGemmFp8(dev_l2_96, .mxfp8, 16, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(sel_gemm.ArchPath.sm120_decode, p_dec.path);
    try std.testing.expect(p_dec.launch.pdl);

    // Verify SM100 fused gemm_mxfp8_qk_rms_norm_rope selects 2-CTA cluster with 0 workspace (including odd head counts).
    var dev_sm100 = DeviceInfo.synthetic(100, 148);
    dev_sm100.l2_cache_bytes = 96 * 1024 * 1024;
    for ([_]u32{ 384, 2048 }) |attn_dim| {
        const p_qkv_100 = try sel_gemm.selectGemmMxfp8QkRmsNormRope(dev_sm100, 4096, attn_dim, 4096, 128, false, false, unlimited_ws);
        try std.testing.expect(p_qkv_100.fused);
        try std.testing.expectEqual(@as(u64, 0), p_qkv_100.total_workspace_bytes);
        try std.testing.expectEqual(@as(u32, 2), p_qkv_100.launch.cluster[0]);
        try std.testing.expect(p_qkv_100.panel >= 1);
        try std.testing.expect(p_qkv_100.by_columns <= 1);
    }
}

test "gemm_fp8_sm90 cluster-pair and gemm_fp8_sm100 serpentine rasterization bijections and L2 host plans" {
    const alloc = std.testing.allocator;
    const sm90_cfg = configs.ops.gemm_fp8_sm90;
    const sm100_cfg = configs.ops.gemm_fp8_sm100;

    // Cover odd, prime, non-divisible, single-row, single-col, and wide/tall grids.
    const dims = [_]u32{ 1, 2, 3, 5, 7, 8, 11, 13, 17, 25 };
    const panels = [_]u32{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 32 };

    for (dims) |dm| {
        for (dims) |dn| {
            const total = dm * dn;
            const seen_sm90 = try alloc.alloc(bool, total * 2);
            defer alloc.free(seen_sm90);
            const seen_sm100 = try alloc.alloc(bool, total);
            defer alloc.free(seen_sm100);

            for (panels) |panel| {
                for ([_]bool{ false, true }) |by_columns| {
                    @memset(seen_sm90, false);
                    @memset(seen_sm100, false);

                    for (0..total) |idx_usize| {
                        const idx: u32 = @intCast(idx_usize);

                        // SM90 2-CTA cluster lockstep: rank 0 and rank 1 must share pair_row and n.
                        const t0 = sm90_cfg.rasterTile(idx, dm, dn, panel, by_columns, 0);
                        const t1 = sm90_cfg.rasterTile(idx, dm, dn, panel, by_columns, 1);
                        try std.testing.expectEqual(t0.n, t1.n);
                        try std.testing.expectEqual(@as(u32, 0), t0.m & 1);
                        try std.testing.expectEqual(t0.m + 1, t1.m);
                        try std.testing.expect(t0.m / 2 < dm);
                        try std.testing.expect(t0.n < dn);
                        const flat0 = t0.m * dn + t0.n;
                        const flat1 = t1.m * dn + t1.n;
                        try std.testing.expect(!seen_sm90[flat0]);
                        try std.testing.expect(!seen_sm90[flat1]);
                        seen_sm90[flat0] = true;
                        seen_sm90[flat1] = true;

                        // SM100 2-CTA cluster tile bijection.
                        const s = sm100_cfg.rasterTile(idx, dm, dn, panel, by_columns);
                        try std.testing.expect(s.m < dm);
                        try std.testing.expect(s.n < dn);
                        try std.testing.expectEqual(t0.m / 2, s.m);
                        try std.testing.expectEqual(t0.n, s.n);
                        const flat_s = s.m * dn + s.n;
                        try std.testing.expect(!seen_sm100[flat_s]);
                        seen_sm100[flat_s] = true;
                    }

                    for (seen_sm90) |visited| try std.testing.expect(visited);
                    for (seen_sm100) |visited| try std.testing.expect(visited);
                }
            }
        }
    }

    // Verify serpentine reversal at panel boundary (panel 0 sweeps forward, panel 1 reverses).
    {
        // by_columns = false, dm = 5, dn = 4, panel = 2 -> panel 0 covers rows 0..1, panel 1 covers rows 2..3.
        const end_p0 = sm100_cfg.rasterTile(2 * 4 - 1, 5, 4, 2, false);
        const start_p1 = sm100_cfg.rasterTile(2 * 4, 5, 4, 2, false);
        try std.testing.expectEqual(@as(u32, 3), end_p0.n);
        try std.testing.expectEqual(@as(u32, 3), start_p1.n);
        try std.testing.expectEqual(@as(u32, 1), end_p0.m);
        try std.testing.expectEqual(@as(u32, 2), start_p1.m);

        // by_columns = true, dm = 5, dn = 4, panel = 2 -> panel 0 covers cols 0..1, panel 1 covers cols 2..3.
        const end_c0 = sm100_cfg.rasterTile(2 * 5 - 1, 5, 4, 2, true);
        const start_c1 = sm100_cfg.rasterTile(2 * 5, 5, 4, 2, true);
        try std.testing.expectEqual(@as(u32, 4), end_c0.m);
        try std.testing.expectEqual(@as(u32, 4), start_c1.m);
        try std.testing.expectEqual(@as(u32, 1), end_c0.n);
        try std.testing.expectEqual(@as(u32, 2), start_c1.n);
    }

    // Verify SM90 and SM100 host selection computes valid L2-aware panel and by_columns plans.
    const sel = host.select.gemm;
    const sm90_dev = DeviceInfo.synthetic(90, 132);
    const sm100_dev = DeviceInfo.synthetic(100, 148);

    // Tall-A vs Wide-B flips by_columns when B < A vs A < B.
    const sm90_wide_b = try sel.selectGemmFp8(sm90_dev, .fp8_block128_e8m0, 1024, 16384, 16384, 4096, false, false, false, false, false, unlimited_ws);
    const sm90_tall_a = try sel.selectGemmFp8(sm90_dev, .fp8_block128_e8m0, 16384, 1024, 1024, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expect(sm90_wide_b.panel >= 1);
    try std.testing.expect(sm90_tall_a.panel >= 1);
    try std.testing.expectEqual(@as(u32, 0), sm90_wide_b.by_columns);
    try std.testing.expectEqual(@as(u32, 1), sm90_tall_a.by_columns);

    const sm90_glu = try sel.selectGemmGluQuantize(sm90_dev, .fp8_block128_e8m0, .swiglu, 4096, 4096, 4096, 4096, false, false, unlimited_ws);
    try std.testing.expect(sm90_glu.fused);
    try std.testing.expect(sm90_glu.panel >= 1);
    try std.testing.expect(sm90_glu.by_columns <= 1);

    const sm100_wide_b = try sel.selectGemmFp8(sm100_dev, .mxfp8, 1024, 16384, 16384, 4096, false, false, false, false, false, unlimited_ws);
    const sm100_tall_a = try sel.selectGemmFp8(sm100_dev, .mxfp8, 16384, 1024, 1024, 4096, false, false, false, false, false, unlimited_ws);
    const sm100_tn = try sel.selectGemmFp8(sm100_dev, .mxfp8, 16384, 1024, 1024, 4096, false, false, false, true, false, unlimited_ws);
    const sm100_lr = try sel.selectGemmFp8(sm100_dev, .mxfp8, 4096, 4096, 4096, 4096, false, false, true, false, false, unlimited_ws);
    try std.testing.expect(sm100_wide_b.panel >= 1);
    try std.testing.expect(sm100_tall_a.panel >= 1);
    try std.testing.expectEqual(@as(u32, 0), sm100_wide_b.by_columns);
    try std.testing.expectEqual(@as(u32, 1), sm100_tall_a.by_columns);
    try std.testing.expectEqual(sm100_tall_a.panel, sm100_tn.panel);
    try std.testing.expectEqual(sm100_tall_a.by_columns, sm100_tn.by_columns);
    try std.testing.expect(sm100_lr.panel >= 1);

    const sm100_glu = try sel.selectGemmGluQuantize(sm100_dev, .mxfp8, .swiglu, 4096, 4096, 4096, 4096, false, false, unlimited_ws);
    try std.testing.expect(sm100_glu.fused);
    try std.testing.expect(sm100_glu.panel >= 1);
    try std.testing.expect(sm100_glu.by_columns <= 1);

    // SM100 plain fp8_block128_f32 falls back to the SM89 tiled kernel compiled for sm_100.
    const sm100_block128_f32 = try sel.selectGemmFp8(sm100_dev, .fp8_block128_f32, 1024, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(sel.ArchPath.sm89_tiled, sm100_block128_f32.path);
    try std.testing.expect(sm100_block128_f32.sm89_plan != null);
}

test "rms_norm has norm modules only and default op targets cover sm_80/89/90/100f/120f + ptx_80" {
    const ops = configs.ops;
    const expected_80 = [_][]const u8{ "sm_80", "sm_89", "sm_90", "sm_100f", "sm_120f", "ptx_80" };
    const expected_89 = [_][]const u8{ "sm_89", "sm_90", "sm_100f", "sm_120f" };

    try std.testing.expectEqual(ops.rms_norm.instances.len, ops.rms_norm.modules.len);
    for (ops.rms_norm.modules) |m| {
        try std.testing.expectEqual(ops.Family.norm, m.family);
        try std.testing.expect(std.mem.indexOf(u8, m.name, "_bulk") == null);
    }

    inline for (ops.modules) |m| {
        if (m.targets == null) {
            const defaults = comptime ops.defaultTargets(m);
            const expected: []const []const u8 = if (m.arch == 80) &expected_80 else &expected_89;
            try std.testing.expectEqual(expected.len, defaults.len);
            for (expected, defaults) |exp, got| {
                try std.testing.expectEqualStrings(exp, got);
            }
            if (m.arch == 80) {
                try std.testing.expectEqualStrings("sm_80", ops.ptxCpu(m, "ptx_80"));
                try std.testing.expect(ops.isPtxTarget("ptx_80"));
                try std.testing.expectEqualStrings("80", ops.targetSmSuffix("ptx_80"));
            }
            try std.testing.expectEqualStrings("sm_90", ops.ptxCpu(m, "sm_90"));
            try std.testing.expectEqualStrings("sm_100f", ops.ptxCpu(m, "sm_100f"));
            try std.testing.expectEqualStrings("sm_120f", ops.ptxCpu(m, "sm_120f"));
        }
    }
}

test "all configs.ops modules and kernel symbols obey canonical naming (zero legacy tokens)" {
    const ops = configs.ops;
    const forbidden = [_][]const u8{
        "_pack",
        "fp8_pack",
        "glu_quant_",
        "_quant_",
        "_mm_",
        "mm_sm",
        "_abt",
        "_atb",
        "_b128",
        "_fp32",
        "fp8_gemm",
        "fp8_quantize",
        "mxfp8_glu_backward",
        "qkv_prep",
        "/quant/",
    };

    for (ops.modules) |m| {
        for (forbidden) |bad| {
            if (std.mem.indexOf(u8, m.name, bad) != null) {
                std.debug.print("Forbidden token '{s}' in module name '{s}'\n", .{ bad, m.name });
                return error.TestUnexpectedResult;
            }
            if (std.mem.indexOf(u8, m.source, bad) != null) {
                std.debug.print("Forbidden token '{s}' in module source '{s}'\n", .{ bad, m.source });
                return error.TestUnexpectedResult;
            }
            if (std.mem.indexOf(u8, m.export_path, bad) != null) {
                std.debug.print("Forbidden token '{s}' in export_path '{s}'\n", .{ bad, m.export_path });
                return error.TestUnexpectedResult;
            }
        }
        for (m.kernels) |k| {
            for (forbidden) |bad| {
                if (std.mem.indexOf(u8, k.name, bad) != null) {
                    std.debug.print("Forbidden token '{s}' in kernel symbol '{s}'\n", .{ bad, k.name });
                    return error.TestUnexpectedResult;
                }
            }
        }
    }
}

test "E8M0 scale decoding preserves both exceptional encodings in FP32 and BF16" {
    const fp8 = @import("hw_base").fp8;
    for (0..256) |i| {
        const byte: u8 = @intCast(i);
        const bits: u32 = switch (byte) {
            0 => 0x0040_0000,
            255 => 0x7fc0_0000,
            else => @as(u32, byte) << 23,
        };
        try std.testing.expectEqual(bits, @as(u32, @bitCast(fp8.e8m0ToF32Fast(byte))));
        try std.testing.expectEqual(bits >> 16, fp8.e8m0ToBf16Fast(byte));
    }
    try std.testing.expectEqual(127, fp8.swizzled.paddingScale(.e8m0));
    try std.testing.expectEqual(@as(u32, 0x0da2_4260), @as(u32, @bitCast(fp8.swizzled.paddingScale(.f32))));
}

test "GLU only fuses complete halves and preserves the padded projection in fallback" {
    const gemm = host.select.gemm;
    for ([_]u32{ 89, 90, 100, 120 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 96);
        const recipe: gemm.Recipe = if (arch == 90) .fp8_block128_e8m0 else .mxfp8;
        for ([_]bool{ false, true }) |saved| {
            const p = try gemm.selectGemmGluQuantize(dev, recipe, .swiglu, 128, 512, 400, 1024, saved, false, unlimited_ws);
            try std.testing.expect(!p.fused);
            try std.testing.expect(p.mm_plan != null);
            try std.testing.expectEqual(@as(u64, if (saved) 0 else 128 * 1024 * 2), p.z_bytes);
        }
        try std.testing.expectError(error.InvalidHiddenAlignment, gemm.selectGemmGluQuantize(dev, recipe, .swiglu, 128, 512, 511, 1024, false, false, unlimited_ws));
        try std.testing.expectError(error.HiddenExceedsPadded, gemm.selectGemmGluQuantize(dev, recipe, .swiglu, 128, 512, 528, 1024, false, false, unlimited_ws));
    }
}

test "decode split tiles preserve residual and bias and require compact output" {
    const gemm = host.select.gemm;
    try std.testing.expect(gemm.ReduceEpilogue.residual.addsBias(16));
    try std.testing.expect(!gemm.ReduceEpilogue.residual.addsBias(0));
    for ([_]u32{ 90, 100, 120 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 96);
        try std.testing.expectError(error.UnsupportedShape, gemm.selectGemmFp8(dev, .fp8_rowwise, 4, 127, 128, 4096, false, false, false, false, false, unlimited_ws));
        const p = try gemm.selectGemmFp8(dev, .fp8_rowwise, 4, 120, 128, 4096, true, arch != 90, false, false, false, unlimited_ws);
        try std.testing.expectEqual(gemm.decodeReduceKernel(.fp8_rowwise, if (arch == 90) .bias else .residual), p.reduce_kernel.?);
        try std.testing.expectError(error.InvalidStride, gemm.validateStrides(p, 120, 128, 0));
        try std.testing.expectError(error.InvalidStride, gemm.validateStrides(p, 120, 120, 128));
    }
}

test "Blackwell decode assigns whole tiles without allocating partials when possible" {
    const gemm = host.select.gemm;
    for ([_]u32{ 100, 120 }) |arch| {
        const p = try gemm.selectGemmFp8(DeviceInfo.synthetic(arch, 104), .mxfp8, 16, 12288, 12288, 4096, false, false, false, false, false, unlimited_ws);
        try std.testing.expectEqual(96, p.ctas);
        try std.testing.expect(p.reduce_kernel == null);
        try std.testing.expectEqual(0, p.total_workspace_bytes);
    }
    for (1..17) |tiles| for (1..9) |blocks| for (1..tiles * blocks + 1) |ctas| {
        var split = false;
        for (1..ctas) |c| {
            const boundary = c * tiles * blocks / ctas;
            if (boundary % blocks != 0) split = true;
        }
        try std.testing.expectEqual(split, gemm.hasSharedTiles(@intCast(tiles), @intCast(blocks), @intCast(ctas)));
    };
}

test "RoPE width follows the flattened row count for partial and batched angles" {
    const dev = DeviceInfo.synthetic(89, 96);
    const plan = try host.select.gemm.selectGemmMxfp8QkRmsNormRope(dev, 128, 384, 1024, 128, false, false, unlimited_ws);
    try std.testing.expect(!plan.fused);
    try std.testing.expectError(error.InvalidAttnDimAlignment, host.select.norm.selectQkRmsNormRope(dev, 128, 128, 320));
    const width = host.select.norm.ropeWidth;
    try std.testing.expectEqual(64, try width(10 * 32 * 2, 10, 128));
    try std.testing.expectEqual(128, try width(2 * 5 * 64 * 2, 2 * 5, 128));
    try std.testing.expectError(error.InvalidRopeShape, width(99, 10, 128));
    try std.testing.expectError(error.InvalidRopeWidth, width(630, 10, 128));
    try std.testing.expectError(error.InvalidRopeWidth, width(1300, 10, 128));
}

test "SM80 few-row gated CTA covers eight output columns" {
    const gemm = host.select.gemm;
    for ([_]u32{ 1, 8, 16, 32 }) |m| {
        const plan = gemm.selectGemmSm80(DeviceInfo.synthetic(80, 108), .gated, .silu, m, 264, 512, unlimited_ws);
        try std.testing.expectEqual(33, plan.launch.grid[0]);
        try std.testing.expectEqual(33, plan.tiles_n);
    }
}

test "SM89 Stream-K uses logical N for native and SM100 fallback tiling" {
    const gemm = host.select.gemm;
    for ([_]u32{ 89, 100 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 84);
        const p = try gemm.selectGemmFp8(dev, .fp8_block128_f32, 128, 960, 4096, 4096, false, false, false, false, false, unlimited_ws);
        const expected = try gemm.selectGemmFp8Sm89(dev, .block128, .store, .none, false, arch == 89, 128, 960, 4096, unlimited_ws);
        try std.testing.expectEqual(expected.tiles_n, p.sm89_plan.?.tiles_n);
        try std.testing.expectEqual(expected.data_parallel_tiles, p.sm89_plan.?.data_parallel_tiles);
        try std.testing.expectEqual(expected.total_workspace_bytes, p.total_workspace_bytes);
    }
}

test "SM100 low rank handles three-step tails and rejects misaligned residual rows" {
    const gemm = host.select.gemm;
    const cfg = configs.ops.gemm_fp8_sm100;
    for ([_]u32{ 16, 32, 48, 64, 112, 176 }) |rank| {
        const steps = rank / cfg.rank_step;
        var consumed: u32 = 0;
        while (consumed < steps) consumed += cfg.rankBlockSteps(steps, consumed);
        try std.testing.expectEqual(rank, consumed * cfg.rank_step);
        try std.testing.expectEqual(((rank - 1) % 64) / 16 + 1, cfg.rankBlockSteps(steps, (rank - 1) / 64 * 4));
    }
    const p = try gemm.selectGemmFp8(DeviceInfo.synthetic(100, 132), .fp8_rowwise, 512, 256, 256, 512, false, true, false, false, false, unlimited_ws);
    try gemm.validateStrides(p, 256, 256, 264);
    try std.testing.expectError(error.InvalidStride, gemm.validateStrides(p, 256, 256, 260));
}

test "barrier parity masks wrapped producer and consumer phases" {
    const parity = @import("mbarrier").phaseParity;
    for ([_]u32{ 0, 1, 2, 3, 0x8000_0000, 0xffff_ffff }) |phase| {
        try std.testing.expectEqual(phase % 2, parity(phase));
        try std.testing.expectEqual(1 - phase % 2, parity(~phase));
    }
}

test "FP8 architecture and entry guards reject unsupported ABIs" {
    const gemm = host.select.gemm;
    for ([_]u32{ 80, 86 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 108);
        try std.testing.expectError(error.UnsupportedOnArch, gemm.selectGemmFp8(dev, .mxfp8, 8, 128, 128, 512, false, false, false, false, false, unlimited_ws));
        try std.testing.expectError(error.UnsupportedOnArch, gemm.selectGemmFp8Sm89(dev, .rowwise, .store, .none, false, true, 8, 128, 512, unlimited_ws));
        try std.testing.expectError(error.UnsupportedOnArch, gemm.selectGemmGluQuantize(dev, .mxfp8, .swiglu, 8, 128, 128, 512, false, false, unlimited_ws));
        try std.testing.expectError(error.UnsupportedOnArch, gemm.selectGemmMxfp8QkRmsNormRope(dev, 8, 256, 512, 128, false, false, unlimited_ws));
    }
    try std.testing.expectError(error.UnsupportedScaling, gemm.selectGemmFp8Sm89(DeviceInfo.synthetic(89, 128), .mxfp8, .gated, .silu, false, true, 8, 128, 512, unlimited_ws));
    const scale = HostEval.TensorDescriptor.init(&.{ 1, 4, 32, 16 }, .e8m0);
    const b = HostEval.TensorDescriptor.init(&.{ 128, 512 }, .fp8_e4m3);
    try std.testing.expectError(error.UnsupportedScaling, bind.resolveHostOutputLayouts(host.launch.gemm.gemm_fp8, DeviceInfo.synthetic(89, 128), .{
        .a = HostEval.TensorDescriptor.init(&.{ 8, 512 }, .fp8_e4m3),
        .b = b,
        .b_up = b,
        .a_scale = scale,
        .b_scale = scale,
        .up_scale = scale,
        .activation = .silu,
        .fast_accum = false,
    }));
    const driver = host.cuda.driver;
    try std.testing.expectEqual(8, @alignOf(driver.CUlaunchAttribute));
    try std.testing.expectEqual(8, @offsetOf(driver.CUlaunchAttribute, "value"));
    try std.testing.expectEqual(128, @sizeOf(driver.CUtensorMap));
    try std.testing.expectEqual(64, @alignOf(driver.CUtensorMap));
}

test "linear chunk counts validate in u64 before grid narrowing" {
    const dev = DeviceInfo.synthetic(89, 128);
    const quant = host.select.quantize;
    try std.testing.expectEqual(1 << 24, try quant.chunkGrid(std.math.maxInt(u32), 256));
    try std.testing.expectError(error.GridDimOverflow, quant.chunkGrid(1 << 32, 256));
    try std.testing.expectError(error.GridDimOverflow, quant.selectQuantizeMxfp8(dev, .row, .bf16, 1, 1 << 20, 1 << 16));
    try std.testing.expectError(error.GridDimOverflow, host.select.gemm.selectGemmGluQuantize(dev, .mxfp8, .swiglu, 1 << 21, 65536, 32768, 128, false, false, unlimited_ws));
    for ([_]u32{ 89, 100, 120 }) |arch| {
        try std.testing.expectError(error.GridDimOverflow, host.select.gemm.selectGemmGluQuantize(DeviceInfo.synthetic(arch, 96), .mxfp8, .swiglu, 1 << 24, 1 << 24, 1 << 24, 128, false, false, unlimited_ws));
    }
    try std.testing.expectError(error.GridDimOverflow, host.launch.gemm.gemm_glu_quantize.Workspace.exactBytes(dev, .{
        .format = host.select.gemm.Recipe.mxfp8,
        .activation = host.select.gemm.GluAct.swiglu,
        .m = 1 << 21,
        .half = 65536,
        .hidden = 32768,
        .k = 128,
        .has_z = false,
        .fast_accum = false,
    }));
    try std.testing.expectError(error.GridDimOverflow, host.select.norm.selectQkRmsNormRope(dev, 128, 1 << 24, 4096));
}

test "unaligned N%8!=0 falls back to tiled on SM89/SM90/SM120, SM120 split enables PDL, and SM89 Stream-K uses 1 slot" {
    const gemm = host.select.gemm;
    const quant = host.select.quantize;

    // Even N not divisible by 8 (e.g. N=4092, padded_n=4096) succeeds via tiled on SM89/SM90/SM120,
    // and skips decode when M<=128 rather than mis-writing 8-column chunks in gemm_decode_reduce.
    const dev89 = DeviceInfo.synthetic(89, 142);
    const p89 = try gemm.selectGemmFp8(dev89, .fp8_rowwise, 4, 4092, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(gemm.ArchPath.sm89_tiled, p89.path);

    const dev90 = DeviceInfo.synthetic(90, 132);
    const p90 = try gemm.selectGemmFp8(dev90, .fp8_rowwise, 4, 4092, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(gemm.ArchPath.sm90_tiled, p90.path);

    const dev120 = DeviceInfo.synthetic(120, 170);
    const p120 = try gemm.selectGemmFp8(dev120, .mxfp8, 4, 4092, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(gemm.ArchPath.sm120_tiled, p120.path);

    // SM100 tiled rejects N%8!=0 when fp8_rowwise / bias / residual require 16-byte Chunk loads.
    const dev100 = DeviceInfo.synthetic(100, 148);
    try std.testing.expectError(error.UnsupportedShape, gemm.selectGemmFp8(dev100, .fp8_rowwise, 256, 4092, 4096, 4096, false, false, false, false, false, unlimited_ws));
    try std.testing.expectError(error.UnsupportedShape, gemm.selectGemmFp8(dev100, .mxfp8, 256, 4092, 4096, 4096, true, false, false, false, false, unlimited_ws));
    try std.testing.expectError(error.UnsupportedShape, gemm.selectGemmFp8(dev100, .mxfp8, 256, 4092, 4096, 4096, false, true, false, false, false, unlimited_ws));

    // SM120 split-K sets PDL so gemm_decode_reduce can overlap epilogue tail.
    const p_split = try gemm.selectGemmFp8(dev120, .mxfp8, 128 * 11, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
    if (p_split.path == .sm120_split) {
        try std.testing.expect(p_split.launch.pdl);
    }

    // SM89 Stream-K uses non-blocking 2-slot workspace per CTA.
    const p_sk = try gemm.selectGemmFp8Sm89(dev89, .mxfp8, .store, .none, false, true, 128, 1024, 4096, unlimited_ws);
    try std.testing.expect(p_sk.data_parallel_tiles < p_sk.tiles_m * p_sk.tiles_n);
    try std.testing.expectEqual(
        2 * @as(u64, p_sk.work_groups) * p_sk.tile_m * p_sk.tile_n * 4,
        p_sk.partials_bytes,
    );

    // Dynamic tensorwise quantize enables PDL on SM90+ and keeps it off on SM89.
    const q89 = try quant.selectQuantizeFp8(dev89, .tensorwise, .linear, .bf16, false, true, 1024, 4096);
    try std.testing.expect(!q89.launch.pdl);
    try std.testing.expect(!q89.amax_launch.?.pdl);
    const q90 = try quant.selectQuantizeFp8(dev90, .tensorwise, .linear, .bf16, false, true, 1024, 4096);
    try std.testing.expect(q90.launch.pdl);
    try std.testing.expect(q90.amax_launch.?.pdl);
}

test "SmGen resource table models SM80-SM121 generations distinctly and accurately" {
    const types = host.select.types;
    try std.testing.expectEqual(@as(?types.SmGen, null), types.SmGen.fromSmArch(75));
    try std.testing.expectEqual(@as(?types.SmGen, .sm80), types.SmGen.fromSmArch(80));
    try std.testing.expectEqual(@as(?types.SmGen, .sm86), types.SmGen.fromSmArch(86));
    try std.testing.expectEqual(@as(?types.SmGen, .sm86), types.SmGen.fromSmArch(87));
    try std.testing.expectEqual(@as(?types.SmGen, .sm89), types.SmGen.fromSmArch(89));
    try std.testing.expectEqual(@as(?types.SmGen, .sm90), types.SmGen.fromSmArch(90));
    try std.testing.expectEqual(@as(?types.SmGen, .sm100), types.SmGen.fromSmArch(100));
    try std.testing.expectEqual(@as(?types.SmGen, .sm100), types.SmGen.fromSmArch(103));
    try std.testing.expectEqual(@as(?types.SmGen, .sm120), types.SmGen.fromSmArch(120));
    try std.testing.expectEqual(@as(?types.SmGen, .sm120), types.SmGen.fromSmArch(121));

    for (std.enums.values(types.SmGen)) |gen| {
        const res = gen.resources();
        try std.testing.expect(res.smem_per_sm > res.smem_optin);
        try std.testing.expectEqual(res.max_warps_per_sm * 32, res.max_threads_per_sm);
    }

    // Datacenter Blackwell (SM100/103) vs workstation Blackwell (SM120/121) must stay distinct.
    const r100 = types.SmGen.sm100.resources();
    const r120 = types.SmGen.sm120.resources();
    try std.testing.expectEqual(@as(u32, 64), r100.max_warps_per_sm);
    try std.testing.expectEqual(@as(u32, 48), r120.max_warps_per_sm);
    try std.testing.expect(r100.has_tcgen05 and r100.has_f32x2);
    try std.testing.expect(!r120.has_tcgen05 and !r120.has_f32x2);
    try std.testing.expectEqual(types.MemClass.hbm, r100.mem_class);
    try std.testing.expectEqual(types.MemClass.gddr, r120.mem_class);
    try std.testing.expectEqual(@as(u32, 8), r100.maxCtasForThreads(256));
    try std.testing.expectEqual(@as(u32, 6), r120.maxCtasForThreads(256));
    try std.testing.expectEqual(@as(u32, 6), types.SmGen.sm89.resources().maxCtasForThreads(256));
    try std.testing.expectEqual(@as(u32, 8), types.SmGen.sm90.resources().maxCtasForThreads(256));

    // DeviceInfo.synthetic derives distinct smem_per_sm / optin / L2 / TMA from SmGen.
    const d86 = DeviceInfo.synthetic(86, 82);
    try std.testing.expectEqual(@as(u32, 6 * 1024 * 1024), d86.l2_cache_bytes);
    try std.testing.expect(!d86.has_tma);
    const d100 = DeviceInfo.synthetic(100, 148);
    try std.testing.expectEqual(@as(u32, 126 * 1024 * 1024), d100.l2_cache_bytes);
    try std.testing.expect(d100.max_shared_mem_per_sm > d100.max_shared_mem_optin);
    try std.testing.expect(d100.has_tma);
}

test "SM-generation elementwise, norm, quantize, and activations selectors avoid occupancy footguns" {
    const elem = host.select.elementwise;
    const norm = host.select.norm;
    const quant = host.select.quantize;
    const act = host.select.activations;
    const all_arches = [_]u32{ 80, 86, 89, 90, 100, 103, 120, 121 };

    // 1. selectAxpby and selectRandn: HBM/Hopper/Blackwell (sm80/90/100/120) never throttle via dummy SMEM;
    // GDDR6 (sm86/89) uses 1 KiB-aligned 2-CTA cap (34 KiB <= 48 KiB default) past L2/2; i32 grid validation.
    for (all_arches) |arch| {
        const dev = DeviceInfo.synthetic(arch, 132);
        const gen = dev.smGen().?;
        for ([_]u64{ 1 << 20, 1 << 24, 1 << 26 }) |count| {
            const p = try elem.selectAxpby(dev, .bf16, count, true, true, false, false, false);
            try std.testing.expect(p.launch.grid[0] > 0);
            const total_bytes = 3 * count * 2;
            switch (gen) {
                .sm80, .sm90, .sm100, .sm120 => try std.testing.expectEqual(@as(u32, 0), p.launch.shared_bytes),
                .sm86, .sm89 => {
                    const expected: u32 = if (total_bytes >= dev.l2_cache_bytes / 2) gen.resources().smemCapForCtas(2) else 0;
                    try std.testing.expectEqual(expected, p.launch.shared_bytes);
                    try std.testing.expect(p.launch.shared_bytes <= 49152);
                    try std.testing.expectEqual(@as(u32, 0), p.launch.shared_bytes % 1024);
                },
            }
        }
        const r = try elem.selectRandn(dev, .bf16, 4096 * 4096);
        try std.testing.expectEqual(@as(u32, 0), r.launch.shared_bytes);
        try std.testing.expectError(error.GridDimOverflow, elem.selectRandn(dev, .f32, @as(u64, std.math.maxInt(i32)) * 256 * 8 + 1));
        try std.testing.expectError(error.GridDimOverflow, elem.selectAxpby(dev, .f32, @as(u64, std.math.maxInt(i32)) * 64 * 4 * 4 + 16, true, true, false, false, false));
    }
    try std.testing.expectError(error.UnsupportedArch, elem.selectRandn(DeviceInfo.synthetic(75, 68), .bf16, 1024));
    try std.testing.expectError(error.UnsupportedArch, elem.selectAxpby(DeviceInfo.synthetic(75, 68), .bf16, 1024, true, true, false, false, false));

    // 2. selectRmsNorm: explicit SM100 vs SM120 vs SM89 chunk dispatch and per-generation SMEM policy.
    const opts_bf16: norm.Options = .{ .x = .bf16, .weight = .bf16, .residual = .none, .output = .bf16 };
    const opts_bf16_res: norm.Options = .{ .x = .bf16, .weight = .bf16, .residual = .bf16, .output = .bf16 };
    const opts_fp8_tw: norm.Options = .{ .x = .bf16, .weight = .bf16, .residual = .none, .output = .fp8_tensorwise };
    const opts_fp8_b128: norm.Options = .{ .x = .bf16, .weight = .bf16, .residual = .none, .output = .fp8_blockwise_e8m0 };

    // Non-FP8 width=128: SM100 picks c2; SM120 stays on default c1 (not conflated with SM100).
    try std.testing.expectEqual(@as(u32, 2), (try norm.selectRmsNorm(DeviceInfo.synthetic(100, 148), opts_bf16, 1024, 128)).chunks_per_thread);
    try std.testing.expectEqual(@as(u32, 1), (try norm.selectRmsNorm(DeviceInfo.synthetic(120, 170), opts_bf16, 1024, 128)).chunks_per_thread);

    // FP8 width=4096: SM100 picks c8 (.maxnreg 96 + 64 warps/SM); SM89/SM90/SM120 pick c4 (avoiding 128-reg c8 on Ada and 48-warp pressure on SM120).
    try std.testing.expectEqual(@as(u32, 8), (try norm.selectRmsNorm(DeviceInfo.synthetic(100, 148), opts_fp8_tw, 4096, 4096)).chunks_per_thread);
    try std.testing.expectEqual(@as(u32, 4), (try norm.selectRmsNorm(DeviceInfo.synthetic(89, 142), opts_fp8_tw, 4096, 4096)).chunks_per_thread);
    try std.testing.expectEqual(@as(u32, 4), (try norm.selectRmsNorm(DeviceInfo.synthetic(120, 170), opts_fp8_tw, 4096, 4096)).chunks_per_thread);
    try std.testing.expectEqual(@as(u32, 8), (try norm.selectRmsNorm(DeviceInfo.synthetic(103, 148), opts_fp8_b128, 4096, 4096)).chunks_per_thread);
    try std.testing.expectEqual(@as(u32, 4), (try norm.selectRmsNorm(DeviceInfo.synthetic(121, 170), opts_fp8_b128, 4096, 4096)).chunks_per_thread);
    for (all_arches) |arch| {
        const dev = DeviceInfo.synthetic(arch, 142);
        const gen = dev.smGen().?;
        const p = try norm.selectRmsNorm(dev, opts_bf16, 8392, 4096);
        const p_res = try norm.selectRmsNorm(dev, opts_bf16_res, 8392, 4096);
        switch (gen) {
            .sm80, .sm90, .sm100, .sm120 => {
                try std.testing.expectEqual(@as(u32, 0), p.launch.shared_bytes);
                try std.testing.expectEqual(@as(u32, 0), p_res.launch.shared_bytes);
            },
            .sm86, .sm89 => {
                try std.testing.expectEqual(gen.resources().smemCapForCtas(2), p.launch.shared_bytes);
                try std.testing.expectEqual(gen.resources().smemCapForCtas(1), p_res.launch.shared_bytes);
                try std.testing.expectEqual(@as(u32, 0), p.launch.shared_bytes % 1024);
                try std.testing.expectEqual(@as(u32, 0), p_res.launch.shared_bytes % 1024);
            },
        }
        if (arch < 89) {
            try std.testing.expectError(error.UnsupportedArch, norm.selectRmsNorm(dev, opts_fp8_b128, 1024, 4096));
            try std.testing.expectError(error.UnsupportedArch, norm.selectQkRmsNormRope(dev, 128, 1024, 4096));
        } else {
            _ = try norm.selectQkRmsNormRope(dev, 128, 1024, 4096);
        }
    }

    // 3. selectQuantizeFp8: Amax wave cap matches SM-generation maxCtasForThreads(256) (6 on 48-warp SM89/120, 8 on 64-warp SM90/100).
    const q89_tw = try quant.selectQuantizeFp8(DeviceInfo.synthetic(89, 142), .tensorwise, .linear, .bf16, false, true, 4096, 4096);
    try std.testing.expectEqual(@as(u32, 6 * 142), q89_tw.amax_launch.?.grid[0]);
    try std.testing.expect(!q89_tw.launch.pdl);
    const q90_tw = try quant.selectQuantizeFp8(DeviceInfo.synthetic(90, 132), .tensorwise, .linear, .bf16, false, true, 4096, 4096);
    try std.testing.expectEqual(@as(u32, 8 * 132), q90_tw.amax_launch.?.grid[0]);
    try std.testing.expect(q90_tw.launch.pdl);
    const q100_tw = try quant.selectQuantizeFp8(DeviceInfo.synthetic(100, 148), .tensorwise, .linear, .bf16, false, true, 4096, 4096);
    try std.testing.expectEqual(@as(u32, 8 * 148), q100_tw.amax_launch.?.grid[0]);
    try std.testing.expect(q100_tw.launch.pdl);
    const q120_tw = try quant.selectQuantizeFp8(DeviceInfo.synthetic(120, 170), .tensorwise, .linear, .bf16, false, true, 4096, 4096);
    try std.testing.expectEqual(@as(u32, 6 * 170), q120_tw.amax_launch.?.grid[0]);
    try std.testing.expect(q120_tw.launch.pdl);
    try std.testing.expectError(error.InvalidShapeAlignment, quant.selectQuantizeFp8(DeviceInfo.synthetic(89, 142), .tile128, .swizzled_128x4, .bf16, true, false, 130, 512));

    // 4. selectGluQuantize & selectGluBwd reject SM80/SM86 and accept SM89-SM121.
    for ([_]u32{ 80, 86 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 108);
        try std.testing.expectError(error.UnsupportedArch, act.selectGluQuantize(dev, .mxfp8, .swiglu, 128, 1024, 1024, unlimited_ws));
        try std.testing.expectError(error.UnsupportedArch, act.selectGluBwd(dev, .mxfp8_operands, .swiglu, 128, 1024));
    }
    for ([_]u32{ 89, 90, 100, 103, 120, 121 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 132);
        const g1 = try act.selectGluQuantize(dev, .fp8_rowwise, .swiglu, 128, 2048, 2048, unlimited_ws);
        try std.testing.expect(g1.second == null);
        try std.testing.expectEqual(@as(u32, 128), g1.launch.block[0]);
        const g_mid = try act.selectGluQuantize(dev, .fp8_rowwise, .geglu_tanh, 128, 4096, 4096, unlimited_ws);
        try std.testing.expect(g_mid.second == null);
        try std.testing.expectEqual(@as(u32, 256), g_mid.launch.block[0]);
        const g_wide_swi = try act.selectGluQuantize(dev, .fp8_rowwise, .swiglu, 128, 8192, 8192, unlimited_ws);
        try std.testing.expect(g_wide_swi.second == null);
        const g_wide_ge = try act.selectGluQuantize(dev, .fp8_rowwise, .geglu_tanh, 128, 8192, 8192, unlimited_ws);
        try std.testing.expect(g_wide_ge.second != null);
        _ = try act.selectGluBwd(dev, .mxfp8_operands, .swiglu, 128, 2048);
    }
}

test "Attention and QKV selector edge cases: SM120 QKV k-alignment, twoCtaHeadSplits, and scheduleEfficiency" {
    const attn = host.select.attn;
    const gemm = host.select.gemm;

    // SM120 QKV fused kernel requires k % 128 == 0; misaligned k falls back cleanly to composed path.
    const dev120 = DeviceInfo.synthetic(120, 170);
    const qkv_aligned = try gemm.selectGemmMxfp8QkRmsNormRope(dev120, 1024, 2048, 4096, 128, false, false, unlimited_ws);
    try std.testing.expect(qkv_aligned.fused);
    const qkv_unaligned = try gemm.selectGemmMxfp8QkRmsNormRope(dev120, 1024, 2048, 192, 128, false, false, unlimited_ws);
    try std.testing.expect(!qkv_unaligned.fused);

    // scheduleEfficiency uses rational causal step (b * block_n) / block_m rather than clamping 128/256 to 1.
    const eff_rect = attn.scheduleEfficiency(148, 2, 8, 1024, 1024, 256, 128, 1);
    const eff_sq = attn.scheduleEfficiency(148, 2, 8, 1024, 1024, 128, 128, 1);
    try std.testing.expect(eff_rect > 0.0 and eff_rect <= 1.0);
    try std.testing.expect(eff_sq > 0.0 and eff_sq <= 1.0);
    // With block_m=256, block_n=128, num_n_blocks=8 and num_m_blocks=4: b=4..7 still have non-zero work (4 - b/2 > 0),
    // whereas clamping step=1 dropped b=4..7 entirely. Check total assigned blocks via small 1-SM sanity test:
    const eff_1sm = attn.scheduleEfficiency(1, 1, 1, 512, 512, 256, 128, 1);
    try std.testing.expectEqual(@as(f64, 1.0), eff_1sm);

    // twoCtaHeadSplits tracks best_eff and does not blindly overshoot to max splits when efficiency worsens.
    const dev100 = DeviceInfo.synthetic(100, 148); // slots = 74
    const facts = attn.ShapeFacts.init(false, 1, 4096, 4096, 32, 4, 128, 4096, 4096);
    const bwd_idx = try attn.selectAttnBwd(dev100, facts, attn.Window.unbounded, unlimited_ws);
    const bwd_info = host.select.types.attn_modules[bwd_idx].launch;
    const splits = attn.twoCtaHeadSplits(dev100, bwd_info, facts, attn.Window.unbounded);
    try std.testing.expect(splits >= 1 and splits <= facts.qhead_per_kvhead);

    // Direct selectAttnFwd / selectAttnBwd coverage across all SM generations including 103 and 121.
    for ([_]u32{ 80, 86, 89, 90, 100, 103, 120, 121 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 132);
        const f = attn.ShapeFacts.init(false, 2, 1024, 1024, 16, 4, 128, 1024, 1024);
        const fwd_i = try attn.selectAttnFwd(dev, f, .{ .left = -1, .right = 0 }, null, unlimited_ws);
        const bwd_i = try attn.selectAttnBwd(dev, f, .{ .left = -1, .right = 0 }, unlimited_ws);
        try std.testing.expectEqual(dev.resources().?.attn_std_arch, host.select.types.attn_modules[fwd_i].launch.arch);
        try std.testing.expectEqual(dev.resources().?.attn_std_arch, host.select.types.attn_modules[bwd_i].launch.arch);
    }
}

test "pdl host parity across all op selectors" {
    const elem = host.select.elementwise;
    const norm = host.select.norm;
    const quant = host.select.quantize;
    const act = host.select.activations;
    const gemm = host.select.gemm;

    const opts_bf16: norm.Options = .{ .x = .bf16, .weight = .bf16, .residual = .none, .output = .bf16 };
    const opts_fp8_b128: norm.Options = .{ .x = .bf16, .weight = .bf16, .residual = .none, .output = .fp8_blockwise_e8m0 };

    const all_arches = [_]u32{ 80, 86, 89, 90, 100, 120 };
    for (all_arches) |arch| {
        const dev = DeviceInfo.synthetic(arch, 132);
        const expect_pdl = arch >= 90;

        // Elementwise: randn and axpby
        const r = try elem.selectRandn(dev, .bf16, 4096 * 4096);
        try std.testing.expectEqual(expect_pdl, r.launch.pdl);

        const a = try elem.selectAxpby(dev, .bf16, 1 << 20, true, true, false, false, false);
        try std.testing.expectEqual(expect_pdl, a.launch.pdl);

        // RMSNorm BF16
        const n_bf16 = try norm.selectRmsNorm(dev, opts_bf16, 1024, 4096);
        try std.testing.expectEqual(expect_pdl, n_bf16.launch.pdl);

        // BF16 GEMM (few-rows, tiled, and optional tail launch)
        const g_few = gemm.selectGemmSm80(dev, .store_bf16, .none, 16, 4096, 4096, unlimited_ws);
        try std.testing.expectEqual(expect_pdl, g_few.launch.pdl);
        if (g_few.tail_n != 0) try std.testing.expectEqual(expect_pdl, g_few.tail_launch.pdl);

        const g_tiled = gemm.selectGemmSm80(dev, .store_bf16, .none, 1024, 4096, 4096, unlimited_ws);
        try std.testing.expectEqual(expect_pdl, g_tiled.launch.pdl);
        if (g_tiled.tail_n != 0) try std.testing.expectEqual(expect_pdl, g_tiled.tail_launch.pdl);

        if (arch < 89) continue;

        // RMSNorm FP8 blockwise + QK RMSNorm RoPE
        const n_fp8 = try norm.selectRmsNorm(dev, opts_fp8_b128, 1024, 4096);
        try std.testing.expectEqual(expect_pdl, n_fp8.launch.pdl);

        const qk = try norm.selectQkRmsNormRope(dev, 128, 1024, 4096);
        try std.testing.expectEqual(expect_pdl, qk.launch.pdl);

        // Quantize MXFP8 (row, col, dual)
        for ([_]quant.Mxfp8Axis{ .row, .col, .dual }) |axis| {
            const qm = try quant.selectQuantizeMxfp8(dev, axis, .bf16, 1, 1024, 4096);
            try std.testing.expectEqual(expect_pdl, qm.launch.pdl);
        }

        // Quantize FP8 (rowwise, static/dynamic tensorwise + amax_launch, linear & swizzled block128 & tile128)
        const q_row = try quant.selectQuantizeFp8(dev, .rowwise, .linear, .bf16, false, false, 1024, 4096);
        try std.testing.expectEqual(expect_pdl, q_row.launch.pdl);

        const q_tw_stat = try quant.selectQuantizeFp8(dev, .tensorwise, .linear, .bf16, false, false, 1024, 4096);
        try std.testing.expectEqual(expect_pdl, q_tw_stat.launch.pdl);
        try std.testing.expect(q_tw_stat.amax_launch == null);

        const q_tw_dyn = try quant.selectQuantizeFp8(dev, .tensorwise, .linear, .bf16, false, true, 1024, 4096);
        try std.testing.expectEqual(expect_pdl, q_tw_dyn.launch.pdl);
        try std.testing.expectEqual(expect_pdl, q_tw_dyn.amax_launch.?.pdl);

        for ([_]quant.ScaleLayout{ .linear, .swizzled_128x4 }) |layout| {
            const qb = try quant.selectQuantizeFp8(dev, .block128, layout, .bf16, true, false, 1024, 4096);
            try std.testing.expectEqual(expect_pdl, qb.launch.pdl);
            const qt = try quant.selectQuantizeFp8(dev, .tile128, layout, .bf16, true, false, 1024, 4096);
            try std.testing.expectEqual(expect_pdl, qt.launch.pdl);
        }

        // GLU quantize (mxfp8, block128, rowwise 1-pass and 2-pass)
        const glu_mx = try act.selectGluQuantize(dev, .mxfp8, .swiglu, 128, 1024, 1024, unlimited_ws);
        try std.testing.expectEqual(expect_pdl, glu_mx.launch.pdl);

        const glu_b128 = try act.selectGluQuantize(dev, .fp8_block128_e8m0, .swiglu, 128, 1024, 1024, unlimited_ws);
        try std.testing.expectEqual(expect_pdl, glu_b128.launch.pdl);

        const glu_r1 = try act.selectGluQuantize(dev, .fp8_rowwise, .swiglu, 128, 2048, 2048, unlimited_ws);
        try std.testing.expect(glu_r1.second == null);
        try std.testing.expectEqual(expect_pdl, glu_r1.launch.pdl);

        const glu_r2 = try act.selectGluQuantize(dev, .fp8_rowwise, .geglu_tanh, 128, 8192, 8192, unlimited_ws);
        try std.testing.expectEqual(expect_pdl, glu_r2.launch.pdl);
        try std.testing.expectEqual(expect_pdl, glu_r2.second.?.launch.pdl);

        // GLU backward (mxfp8_operands and bf16)
        const gb_mx = try act.selectGluBwd(dev, .mxfp8_operands, .swiglu, 128, 1024);
        try std.testing.expectEqual(expect_pdl, gb_mx.launch.pdl);

        const gb_bf16 = try act.selectGluBwd(dev, .bf16, .swiglu, 128, 1024);
        try std.testing.expectEqual(expect_pdl, gb_bf16.launch.pdl);

        // FP8 GEMM (tiled, decode, split, and SM89 direct/fallback)
        const recipe: gemm.Recipe = if (arch == 90) .fp8_block128_e8m0 else .mxfp8;
        const p_tiled = try gemm.selectGemmFp8(dev, recipe, 1024, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
        try std.testing.expectEqual(expect_pdl, p_tiled.launch.pdl);
        if (p_tiled.sm89_plan) |sp| {
            try std.testing.expectEqual(expect_pdl, sp.launch.pdl);
            if (sp.tail_n != 0) try std.testing.expectEqual(expect_pdl, sp.tail_launch.pdl);
        }

        const p_decode = try gemm.selectGemmFp8(dev, recipe, 16, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
        try std.testing.expectEqual(expect_pdl, p_decode.launch.pdl);
        if (p_decode.sm89_plan) |sp| {
            try std.testing.expectEqual(expect_pdl, sp.launch.pdl);
            if (sp.tail_n != 0) try std.testing.expectEqual(expect_pdl, sp.tail_launch.pdl);
        }

        const p_split = try gemm.selectGemmFp8(dev, recipe, 128 * 11, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
        try std.testing.expectEqual(expect_pdl, p_split.launch.pdl);
        if (p_split.sm89_plan) |sp| {
            try std.testing.expectEqual(expect_pdl, sp.launch.pdl);
            if (sp.tail_n != 0) try std.testing.expectEqual(expect_pdl, sp.tail_launch.pdl);
        }

        // Direct SM89-family GEMM selector (compiled for SM89/SM90/SM100/SM120)
        const s89 = try gemm.selectGemmFp8Sm89(dev, .block128, .store, .none, false, true, 1024, 4096, 4096, unlimited_ws);
        try std.testing.expectEqual(expect_pdl, s89.launch.pdl);
        if (s89.tail_n != 0) try std.testing.expectEqual(expect_pdl, s89.tail_launch.pdl);

        // Fused and composed GEMM + GLU quantize
        const glu_fused = try gemm.selectGemmGluQuantize(dev, recipe, .swiglu, 1024, 4096, 4096, 4096, false, false, unlimited_ws);
        try std.testing.expectEqual(expect_pdl, glu_fused.launch.pdl);
        if (glu_fused.sm89_plan) |sp| {
            try std.testing.expectEqual(expect_pdl, sp.launch.pdl);
            if (sp.tail_n != 0) try std.testing.expectEqual(expect_pdl, sp.tail_launch.pdl);
        }

        const glu_comp = try gemm.selectGemmGluQuantize(dev, recipe, .swiglu, 1024, 512, 400, 1024, false, false, unlimited_ws);
        try std.testing.expect(!glu_comp.fused);
        try std.testing.expectEqual(expect_pdl, glu_comp.launch.pdl);
        try std.testing.expectEqual(expect_pdl, glu_comp.mm_plan.?.launch.pdl);

        // Fused and composed GEMM MXFP8 + QK RMSNorm RoPE
        if (arch != 90) {
            const qkv_fused = try gemm.selectGemmMxfp8QkRmsNormRope(dev, 1024, 2048, 4096, 128, false, false, unlimited_ws);
            try std.testing.expect(qkv_fused.fused);
            try std.testing.expectEqual(expect_pdl, qkv_fused.launch.pdl);
            if (qkv_fused.sm89_plan) |sp| {
                try std.testing.expectEqual(expect_pdl, sp.launch.pdl);
                if (sp.tail_n != 0) try std.testing.expectEqual(expect_pdl, sp.tail_launch.pdl);
            }
            const qkv_comp = try gemm.selectGemmMxfp8QkRmsNormRope(dev, 1024, 384, 192, 128, false, false, unlimited_ws);
            try std.testing.expect(!qkv_comp.fused);
            try std.testing.expectEqual(expect_pdl, qkv_comp.launch.pdl);
            try std.testing.expectEqual(expect_pdl, qkv_comp.mm_plan.?.launch.pdl);
        }
    }

    // SM100 plain fp8_block128_f32 fallback uses the SM89 tiled kernel compiled for sm_100 with PDL.
    const dev100 = DeviceInfo.synthetic(100, 148);
    const sm100_b128_f32 = try gemm.selectGemmFp8(dev100, .fp8_block128_f32, 1024, 4096, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(gemm.ArchPath.sm89_tiled, sm100_b128_f32.path);
    try std.testing.expect(sm100_b128_f32.launch.pdl);
    try std.testing.expect(sm100_b128_f32.sm89_plan.?.launch.pdl);
    if (sm100_b128_f32.sm89_plan.?.tail_n != 0) {
        try std.testing.expect(sm100_b128_f32.sm89_plan.?.tail_launch.pdl);
    }

    // CUDA Driver ABI constants (cuda.h CUlaunchAttributeID): prevent silent attribute mis-encoding.
    try std.testing.expectEqual(@as(i32, 4), host.cuda.driver.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION);
    try std.testing.expectEqual(@as(i32, 6), host.cuda.driver.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION);

    // FlashAttention manifest PDL parity: dense & varlen SM90/SM100 fwd enabled; SM80 fwd/bwd & SM120 fwd disabled.
    for (host.select.types.attn_modules) |m| {
        switch (m.source) {
            .flash_fwd_sm90, .flash_fwd_sm100, .flash_bwd_sm90 => try std.testing.expectEqual(@as(u32, 1), m.launch.pdl),
            .flash_fwd_sm80, .flash_bwd_sm80, .flash_fwd_sm120 => try std.testing.expectEqual(@as(u32, 0), m.launch.pdl),
            else => {},
        }
    }
}

const Ast = std.zig.Ast;

const AstScope = struct {
    first: u32,
    last: u32,
    is_comptime: bool,

    fn outerFirst(_: void, a: AstScope, b: AstScope) bool {
        const span_a = a.last - a.first;
        const span_b = b.last - b.first;
        if (span_a != span_b) return span_a > span_b;
        if (a.first != b.first) return a.first < b.first;
        return !a.is_comptime and b.is_comptime;
    }
};

fn isTypeIdent(tree: Ast, opt_node: Ast.Node.OptionalIndex) bool {
    const node = opt_node.unwrap() orelse return false;
    return tree.nodeTag(node) == .identifier and
        std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(node)), "type");
}

/// Computes exact per-token comptime-ness from Zig's AST by painting scope-changing intervals
/// from outermost to innermost: container decls, `comptime` expressions/blocks, `type`-returning
/// functions, `comptime var`s, `inline for` inputs, and type annotations are comptime; runtime
/// function/test bodies are non-comptime.
fn buildComptimeTokenMask(alloc: std.mem.Allocator, tree: Ast) ![]bool {
    const mask = try alloc.alloc(bool, tree.tokens.len);
    @memset(mask, true);

    var scopes: std.ArrayList(AstScope) = .empty;
    defer scopes.deinit(alloc);

    var fn_buf: [1]Ast.Node.Index = undefined;
    var decl_buf: [2]Ast.Node.Index = undefined;
    for (0..tree.nodes.len) |raw| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(raw));
        switch (tree.nodeTag(node)) {
            .fn_decl => {
                const proto = tree.fullFnProto(&fn_buf, node) orelse continue;
                if (isTypeIdent(tree, proto.ast.return_type)) continue;
                const body = tree.nodeData(node).node_and_node[1];
                try scopes.append(alloc, .{
                    .first = tree.firstToken(body),
                    .last = tree.lastToken(body),
                    .is_comptime = false,
                });
            },
            .test_decl => {
                const body = tree.nodeData(node).opt_token_and_node[1];
                try scopes.append(alloc, .{
                    .first = tree.firstToken(body),
                    .last = tree.lastToken(body),
                    .is_comptime = false,
                });
            },
            .@"comptime" => {
                try scopes.append(alloc, .{
                    .first = tree.firstToken(node),
                    .last = tree.lastToken(node),
                    .is_comptime = true,
                });
            },
            else => {
                if (node != .root and tree.fullContainerDecl(&decl_buf, node) != null) {
                    try scopes.append(alloc, .{
                        .first = tree.firstToken(node),
                        .last = tree.lastToken(node),
                        .is_comptime = true,
                    });
                } else if (tree.fullVarDecl(node)) |vd| {
                    if (vd.comptime_token != null) {
                        try scopes.append(alloc, .{
                            .first = tree.firstToken(node),
                            .last = tree.lastToken(node),
                            .is_comptime = true,
                        });
                    } else if (vd.ast.type_node.unwrap()) |ty| {
                        try scopes.append(alloc, .{
                            .first = tree.firstToken(ty),
                            .last = tree.lastToken(ty),
                            .is_comptime = true,
                        });
                    }
                } else if (tree.fullFor(node)) |f| {
                    if (f.inline_token != null) {
                        for (f.ast.inputs) |inp| {
                            try scopes.append(alloc, .{
                                .first = tree.firstToken(inp),
                                .last = tree.lastToken(inp),
                                .is_comptime = true,
                            });
                        }
                    }
                }
            },
        }
    }

    std.mem.sort(AstScope, scopes.items, {}, AstScope.outerFirst);
    for (scopes.items) |s| {
        const end = @min(s.last + 1, @as(u32, @intCast(mask.len)));
        @memset(mask[s.first..end], s.is_comptime);
    }
    return mask;
}

fn callMethodName(tree: Ast, fn_expr: Ast.Node.Index) ?[]const u8 {
    return switch (tree.nodeTag(fn_expr)) {
        .field_access => tree.tokenSlice(tree.nodeData(fn_expr).node_and_token[1]),
        .enum_literal => tree.tokenSlice(tree.nodeMainToken(fn_expr)),
        else => null,
    };
}

test "GPU AST lint: no runtime `inline else` and no un-comptimed comptime-only calls" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const gpu_dirs = [_][]const u8{ "zig/kernels", "zig/hw", "zig/attn" };
    const comptime_required_methods = [_][]const u8{ "runtimeSafety", "fromWidth", "toByteUnits" };

    var violations: usize = 0;
    for (gpu_dirs) |dir_path| {
        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(alloc);
        defer walker.deinit(io);
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.path, ".zig")) continue;
            const raw_bytes = try dir.readFileAlloc(io, entry.path, alloc, .limited(8 * 1024 * 1024));
            defer alloc.free(raw_bytes);
            const src = try alloc.dupeSentinel(u8, raw_bytes, 0);
            defer alloc.free(src);

            var tree = try Ast.parse(alloc, src, .{ .mode = .zig });
            defer tree.deinit(alloc);
            try std.testing.expectEqual(@as(usize, 0), tree.errors.len);

            const is_comptime = try buildComptimeTokenMask(alloc, tree);
            defer alloc.free(is_comptime);

            var call_buf: [1]Ast.Node.Index = undefined;
            for (0..tree.nodes.len) |raw| {
                const node: Ast.Node.Index = @fromBackingInt(@intCast(raw));
                const tok = tree.firstToken(node);
                if (is_comptime[tok]) continue;

                switch (tree.nodeTag(node)) {
                    .switch_case_inline, .switch_case_inline_one => {
                        const sc = tree.fullSwitchCase(node).?;
                        if (sc.ast.values.len == 0) {
                            const loc = tree.tokenLocation(0, sc.inline_token.?);
                            std.debug.print(
                                "LINT FAIL {s}/{s}:{d}: runtime `inline else` in GPU code thrashes L1I; specialize at comptime in zig/configs/ops/ and dispatch in zig/host/select/\n",
                                .{ dir_path, entry.path, loc.line + 1 },
                            );
                            violations += 1;
                        }
                    },
                    else => if (tree.fullCall(&call_buf, node)) |call| {
                        const method = callMethodName(tree, call.ast.fn_expr) orelse continue;
                        for (comptime_required_methods) |req| {
                            if (std.mem.eql(u8, method, req)) {
                                const loc = tree.tokenLocation(0, call.ast.lparen);
                                std.debug.print(
                                    "LINT FAIL {s}/{s}:{d}: `.{s}(...)` in runtime GPU code must be inside a `comptime` scope so stage2 NVPTX (-fno-llvm) folds it\n",
                                    .{ dir_path, entry.path, loc.line + 1, method },
                                );
                                violations += 1;
                            }
                        }
                    },
                }
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), violations);
}

fn containsString(list: []const []const u8, needle: []const u8) bool {
    for (list) |item| if (std.mem.eql(u8, item, needle)) return true;
    return false;
}

test "build.zig AST lint: allowlist b.option flags (no kernel-slicing options)" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const allowed_build_options = [_][]const u8{
        "kernel-optimize",
        "host-optimize",
        "ptxas",
        "profile",
        "sm",
        "filter",
        "force",
        "python",
        "bundle-bitwise-hashes-only",
        "runs",
        "baseline",
        "cubins",
        "out-json",
        "out-html",
    };

    var violations: usize = 0;
    const raw_bytes = try std.Io.Dir.cwd().readFileAlloc(io, "build.zig", alloc, .limited(4 * 1024 * 1024));
    defer alloc.free(raw_bytes);
    const src = try alloc.dupeSentinel(u8, raw_bytes, 0);
    defer alloc.free(src);
    var tree = try Ast.parse(alloc, src, .{ .mode = .zig });
    defer tree.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 0), tree.errors.len);

    var call_buf: [1]Ast.Node.Index = undefined;
    for (0..tree.nodes.len) |raw| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(raw));
        const call = tree.fullCall(&call_buf, node) orelse continue;
        const method = callMethodName(tree, call.ast.fn_expr) orelse continue;
        if (!std.mem.eql(u8, method, "option") or call.ast.params.len < 2) continue;
        const name_node = call.ast.params[1];
        if (tree.nodeTag(name_node) != .string_literal) {
            const loc = tree.tokenLocation(0, tree.firstToken(name_node));
            std.debug.print("LINT FAIL build.zig:{d}: `b.option` name must be a string literal\n", .{loc.line + 1});
            violations += 1;
            continue;
        }
        const raw_lit = tree.tokenSlice(tree.nodeMainToken(name_node));
        const opt_name = raw_lit[1 .. raw_lit.len - 1];
        if (!containsString(&allowed_build_options, opt_name)) {
            const loc = tree.tokenLocation(0, tree.nodeMainToken(name_node));
            std.debug.print(
                "LINT FAIL build.zig:{d}: disallowed build option `-D{s}`; never add kernel-slicing build flags (allowed: ABI/toolchain/test options only)\n",
                .{ loc.line + 1, opt_name },
            );
            violations += 1;
        }
    }

    try std.testing.expectEqual(@as(usize, 0), violations);
}

test "specialized GEMM epilogue dispatch selects distinct kernels for every activation, GLU, and scale format" {
    const gemm = host.select.gemm;
    const acts = [_]gemm.Activation{ .none, .silu, .gelu_tanh, .gelu };
    const dev80 = DeviceInfo.synthetic(80, 108);
    const dev89 = DeviceInfo.synthetic(89, 142);

    // 1. SM80 BF16 store_bf16 & gated: few-rows (m=4, m=16) and tiled (m=1024, plus N-tail)
    for ([_]gemm.GemmKind{ .store_bf16, .gated }) |kind| {
        for ([_]u32{ 4, 16, 1024 }) |m| {
            var ids: [acts.len]u16 = undefined;
            for (acts, 0..) |act, i| {
                const p = gemm.selectGemmSm80(dev80, kind, act, m, 4096, 4096, unlimited_ws);
                ids[i] = p.kernel.id();
                const kname = p.kernel.name();
                if (act != .none) {
                    try std.testing.expect(std.mem.indexOf(u8, kname, @tagName(act)) != null);
                }
            }
            for (0..acts.len) |i| {
                for (i + 1..acts.len) |j| {
                    try std.testing.expect(ids[i] != ids[j]);
                }
            }
        }
    }

    // 2. SM89 FP8/MXFP8 store (m=4 decode, m=8 decode, m=16 decode, m=1024 tiled) and gated (m=1024)
    const dev89_consumer = DeviceInfo.syntheticWithRate(89, 142, false);
    for ([_]gemm.GemmFp8Scaling{ .rowwise, .block128, .mxfp8 }) |scaling| {
        for ([_]u32{ 4, 8, 16, 1024 }) |m| {
            var ids: [acts.len]u16 = undefined;
            for (acts, 0..) |act, i| {
                const p = try gemm.selectGemmFp8Sm89(dev89, scaling, .store, act, false, true, m, 4096, 4096, unlimited_ws);
                ids[i] = p.kernel.id();
                const kname = p.kernel.name();
                if (act != .none) {
                    try std.testing.expect(std.mem.indexOf(u8, kname, @tagName(act)) != null);
                }
            }
            for (0..acts.len) |i| {
                for (i + 1..acts.len) |j| {
                    try std.testing.expect(ids[i] != ids[j]);
                }
            }
        }
        if (scaling != .mxfp8) {
            var gated_ids: [acts.len]u16 = undefined;
            for (acts, 0..) |act, i| {
                const p = try gemm.selectGemmFp8Sm89(dev89, scaling, .gated, act, true, true, 1024, 4096, 4096, unlimited_ws);
                gated_ids[i] = p.kernel.id();
                const kname = p.kernel.name();
                if (scaling == .rowwise) {
                    try std.testing.expect(std.mem.endsWith(u8, kname, "_fast_accum"));
                    try std.testing.expect(!std.mem.endsWith(u8, kname, "_f16_fast_accum"));
                } else {
                    try std.testing.expect(!std.mem.endsWith(u8, kname, "_fast_accum"));
                }
                if (act != .none) {
                    try std.testing.expect(std.mem.indexOf(u8, kname, @tagName(act)) != null);
                }

                const p_cons = try gemm.selectGemmFp8Sm89(dev89_consumer, scaling, .gated, act, true, true, 1024, 4096, 4096, unlimited_ws);
                const kname_cons = p_cons.kernel.name();
                try std.testing.expect(std.mem.endsWith(u8, kname_cons, "_f16_fast_accum"));
            }
            for (0..acts.len) |i| {
                for (i + 1..acts.len) |j| {
                    try std.testing.expect(gated_ids[i] != gated_ids[j]);
                }
            }
        }
    }

    // 3. SM89 fused GLU quantize: all 4 recipes x 2 GLU activations x consumer accum modes are
    //    distinct, plus distinct full-rate rowwise `.fast_f32` kernels, following canonical
    //    dataflow order (`_glu_silu_quantize` / `_glu_gelu_tanh_quantize`).
    var glu_ids: [18]u16 = undefined;
    var idx: usize = 0;
    for (std.enums.values(gemm.Recipe)) |recipe| {
        for (std.enums.values(gemm.GluAct)) |glu_act| {
            const expected_glu = if (glu_act == .swiglu) "_glu_silu_quantize_" else "_glu_gelu_tanh_quantize_";
            for ([_]bool{ false, true }) |fast| {
                const p = try gemm.selectGemmGluQuantize(dev89_consumer, recipe, glu_act, 1024, 4096, 4096, 4096, false, fast, unlimited_ws);
                try std.testing.expect(p.fused);
                const kname = p.kernel.name();
                try std.testing.expect(std.mem.indexOf(u8, kname, expected_glu) != null);
                try std.testing.expectEqual(fast, std.mem.endsWith(u8, kname, "_f16_fast_accum"));
                if (recipe == .fp8_block128_e8m0) {
                    try std.testing.expect(std.mem.indexOf(u8, kname, "_e8m0_") != null);
                } else if (recipe == .fp8_block128_f32) {
                    try std.testing.expect(std.mem.indexOf(u8, kname, "_f32_") != null);
                }
                glu_ids[idx] = p.kernel.id();
                idx += 1;
            }
            if (recipe == .fp8_rowwise) {
                const p_f32 = try gemm.selectGemmGluQuantize(dev89, recipe, glu_act, 1024, 4096, 4096, 4096, false, true, unlimited_ws);
                try std.testing.expect(p_f32.fused);
                const kname_f32 = p_f32.kernel.name();
                try std.testing.expect(std.mem.indexOf(u8, kname_f32, expected_glu) != null);
                try std.testing.expect(std.mem.endsWith(u8, kname_f32, "_fast_accum"));
                try std.testing.expect(!std.mem.endsWith(u8, kname_f32, "_f16_fast_accum"));
                glu_ids[idx] = p_f32.kernel.id();
                idx += 1;
            }
        }
    }
    for (0..idx) |i| {
        for (i + 1..idx) |j| {
            try std.testing.expect(glu_ids[i] != glu_ids[j]);
        }
    }
}

test "cuda.workspace explicit cuBLAS-style registry: default 0 B, per-device & per-stream precedence, validation" {
    const ws = host.cuda.workspace;
    ws.resetDevice(0);
    ws.resetDevice(1);
    defer ws.resetDevice(0);
    defer ws.resetDevice(1);

    const stream_a: ?*anyopaque = @ptrFromInt(0x1000);
    const stream_b: ?*anyopaque = @ptrFromInt(0x2000);

    // Default is 0 bytes on all devices and streams.
    try std.testing.expectEqual(@as(u64, 0), ws.get(0, null).bytes);
    try std.testing.expectEqual(@as(u64, 0), ws.get(0, stream_a).bytes);
    try std.testing.expectEqual(@as(u64, 0), ws.get(1, null).bytes);

    // Validation at boundary.
    try std.testing.expectError(error.InvalidDevice, ws.set(-1, 0x10000, 1024));
    try std.testing.expectError(error.InvalidDevice, ws.set(100, 0x10000, 1024));
    try std.testing.expectError(error.NullPointer, ws.set(0, 0, 1024));
    try std.testing.expectError(error.AlignmentRequired, ws.set(0, 0x10008, 1024));

    // Per-device default workspace applies to null stream and unbound streams.
    try ws.set(0, 0x100000, 32 * 1024 * 1024);
    try std.testing.expectEqual(@as(u64, 0x100000), ws.get(0, null).ptr);
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024), ws.get(0, null).bytes);
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024), ws.get(0, stream_a).bytes);
    try std.testing.expectEqual(@as(u64, 0), ws.get(1, null).bytes);

    // Per-stream override takes precedence (including an explicit 0-byte cap).
    try ws.setForStream(0, stream_a, 0x200000, 4 * 1024 * 1024);
    try ws.setForStream(0, stream_b, 0, 0);
    try std.testing.expectEqual(@as(u64, 4 * 1024 * 1024), ws.get(0, stream_a).bytes);
    try std.testing.expectEqual(@as(u64, 0x200000), ws.get(0, stream_a).ptr);
    try std.testing.expectEqual(@as(u64, 0), ws.get(0, stream_b).bytes);
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024), ws.get(0, null).bytes);

    // Clearing stream override reverts to device default.
    try ws.clearForStream(0, stream_a);
    try ws.clearForStream(0, stream_b);
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024), ws.get(0, stream_a).bytes);
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024), ws.get(0, stream_b).bytes);

    // Explicit MutTensor in resolve overrides host-configured workspace.
    var shape = [_]i64{8192};
    const dl: tl.DLTensor = .{
        .data = @ptrFromInt(0x300000),
        .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 },
        .ndim = 1,
        .dtype = tl.ElementType.u8.toDL(),
        .shape = &shape,
        .strides = null,
        .byte_offset = 0,
    };
    const resolved_explicit = try ws.resolve(0, null, .{ .dl = &dl });
    try std.testing.expectEqual(@as(u64, 0x300000), resolved_explicit.ptr);
    try std.testing.expectEqual(@as(u64, 8192), resolved_explicit.bytes);
    const resolved_host = try ws.resolve(0, null, null);
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024), resolved_host.bytes);

    // Setting device default to 0 bytes clears it cleanly.
    try ws.set(0, 0, 0);
    try std.testing.expectEqual(@as(u64, 0), ws.get(0, null).bytes);
}

test "strict workspace-budget enforcement across SM80/SM89/SM90/SM100/SM120 GEMM, GLU, QKV, and Attn" {
    const gemm = host.select.gemm;
    const act = host.select.activations;
    const attn = host.select.attn;

    const budgets = [_]u64{ 0, 256 * 1024, 1 << 20, 4 << 20, 8 << 20, 32 << 20 };

    // 1. SM80 BF16 GEMM: 0 B strictly pure-DP; partial budgets strictly respected; 32 MiB unlocks Split-K / Stream-K.
    var sm80_unlocked_split_or_sk = false;
    for ([_]u32{ 80, 86, 89 }) |arch| {
        for ([_]u32{ 48, 108, 142 }) |sms| {
            const dev = DeviceInfo.synthetic(arch, sms);
            for ([_]u32{ 16, 128, 256, 1124, 4196, 8392, 16384 }) |m| {
                for ([_]u32{ 512, 6144, 12288 }) |n| {
                    for ([_]gemm.GemmKind{ .store_bf16, .store_f32, .gated }) |kind| {
                        for (budgets) |budget| {
                            const p = gemm.selectGemmSm80(dev, kind, .none, m, n, 6144, budget);
                            try std.testing.expect(p.total_workspace_bytes <= budget);
                            if (budget == 0) {
                                try std.testing.expectEqual(@as(u64, 0), p.total_workspace_bytes);
                                try std.testing.expectEqual(@as(u32, 1), p.splits);
                                try std.testing.expectEqual(p.tiles_m * p.tiles_n, p.dp_tiles);
                            } else if (budget >= 32 << 20 and p.total_workspace_bytes > 0) {
                                sm80_unlocked_split_or_sk = true;
                            }
                        }
                    }
                }
            }
        }
    }
    try std.testing.expect(sm80_unlocked_split_or_sk);

    // 2. SM89 FP8/MXFP8 GEMM: 0 B strictly pure-DP; partial budgets strictly respected; 32 MiB unlocks Stream-K.
    var sm89_unlocked_sk = false;
    const dev89 = DeviceInfo.synthetic(89, 142);
    for ([_]u32{ 4, 16, 65, 128, 256, 1024, 4136, 8232 }) |m| {
        for ([_]u32{ 512, 1024, 4096, 12288 }) |n| {
            for ([_]gemm.GemmFp8Scaling{ .rowwise, .block128, .mxfp8 }) |scaling| {
                for (budgets) |budget| {
                    const p = try gemm.selectGemmFp8Sm89(dev89, scaling, .store, .none, false, true, m, n, 4096, budget);
                    try std.testing.expect(p.total_workspace_bytes <= budget);
                    if (budget == 0) {
                        try std.testing.expectEqual(@as(u64, 0), p.total_workspace_bytes);
                        try std.testing.expectEqual(p.tiles_m * p.tiles_n, p.data_parallel_tiles);
                    } else if (budget >= 32 << 20 and p.total_workspace_bytes > 0) {
                        sm89_unlocked_sk = true;
                    }
                }
            }
        }
    }
    try std.testing.expect(sm89_unlocked_sk);

    // 3. SM89/SM90/SM100/SM120 FP8/MXFP8 selectGemmFp8 (decode, split, tiled):
    //    0 B ALWAYS succeeds with 0 workspace; partial budgets strictly respected; 32 MiB unlocks decode-reduce / split-K.
    var sm90_unlocked_decode_reduce = false;
    var sm90_unlocked_split = false;
    var sm100_unlocked_decode_reduce = false;
    var sm120_unlocked_decode_reduce = false;
    var sm120_unlocked_split = false;

    for ([_]u32{ 89, 90, 100, 120 }) |arch| {
        const sms: u32 = switch (arch) {
            89 => 142,
            90 => 132,
            100 => 148,
            120 => 170,
            else => unreachable,
        };
        const dev = DeviceInfo.synthetic(arch, sms);
        const recipe: gemm.Recipe = if (arch == 90) .fp8_block128_e8m0 else .mxfp8;
        for ([_]u32{ 1, 4, 16, 64, 128, 128 * 11, 1024, 4096 }) |m| {
            for ([_]u32{ 128, 1024, 4096, 12288 }) |n| {
                for (budgets) |budget| {
                    const p = try gemm.selectGemmFp8(dev, recipe, m, n, n, 4096, false, false, false, false, false, budget);
                    try std.testing.expect(p.total_workspace_bytes <= budget);
                    if (budget == 0) {
                        try std.testing.expectEqual(@as(u64, 0), p.total_workspace_bytes);
                        try std.testing.expect(p.reduce_kernel == null);
                        try std.testing.expect(p.path != .sm90_split and p.path != .sm120_split);
                    }
                    if (budget >= 32 << 20 and p.total_workspace_bytes > 0) {
                        if (p.path == .sm90_decode and p.reduce_kernel != null) sm90_unlocked_decode_reduce = true;
                        if (p.path == .sm90_split) sm90_unlocked_split = true;
                        if (p.path == .sm100_decode and p.reduce_kernel != null) sm100_unlocked_decode_reduce = true;
                        if (p.path == .sm120_decode and p.reduce_kernel != null) sm120_unlocked_decode_reduce = true;
                        if (p.path == .sm120_split) sm120_unlocked_split = true;
                    }
                }
            }
        }
    }
    try std.testing.expect(sm90_unlocked_decode_reduce);
    try std.testing.expect(sm90_unlocked_split);
    try std.testing.expect(sm100_unlocked_decode_reduce);
    try std.testing.expect(sm120_unlocked_decode_reduce);
    try std.testing.expect(sm120_unlocked_split);

    // 4. GLU quantize: 1-pass modes succeed at 0 B; 2-pass rowwise returns WorkspaceRequired at 0 B and succeeds with budget.
    for ([_]u32{ 89, 90, 100, 120 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 132);
        const p_1pass = try act.selectGluQuantize(dev, .fp8_rowwise, .swiglu, 128, 8192, 8192, 0);
        try std.testing.expectEqual(@as(u64, 0), p_1pass.workspace_bytes);
        try std.testing.expectError(error.WorkspaceRequired, act.selectGluQuantize(dev, .fp8_rowwise, .geglu_tanh, 128, 8192, 8192, 0));
        try std.testing.expectError(error.WorkspaceTooSmall, act.selectGluQuantize(dev, .fp8_rowwise, .geglu_tanh, 128, 8192, 8192, 1024));
        const p_2pass = try act.selectGluQuantize(dev, .fp8_rowwise, .geglu_tanh, 128, 8192, 8192, 32 << 20);
        try std.testing.expect(p_2pass.workspace_bytes > 0 and p_2pass.workspace_bytes <= (32 << 20));
    }

    // 5. Fused GEMM+GLU and GEMM+QKV: 0 B works on fused non-rowwise paths (and composed when z_out provided);
    //    rowwise without z_out or composed without z_out returns explicit WorkspaceRequired at 0 B.
    const g_mx_0 = try gemm.selectGemmGluQuantize(dev89, .mxfp8, .swiglu, 1124, 8192, 8192, 6144, false, false, 0);
    try std.testing.expect(g_mx_0.fused);
    try std.testing.expectEqual(@as(u64, 0), g_mx_0.total_workspace_bytes);
    const g_b128_0 = try gemm.selectGemmGluQuantize(dev89, .fp8_block128_e8m0, .swiglu, 64, 512, 512, 512, false, false, 0);
    try std.testing.expect(g_b128_0.fused);
    try std.testing.expectEqual(@as(u64, 0), g_b128_0.total_workspace_bytes);
    try std.testing.expectError(error.WorkspaceRequired, gemm.selectGemmGluQuantize(dev89, .fp8_rowwise, .swiglu, 256, 512, 512, 512, false, false, 0));
    const g_rw_ws = try gemm.selectGemmGluQuantize(dev89, .fp8_rowwise, .swiglu, 256, 512, 512, 512, false, false, 32 << 20);
    try std.testing.expect(g_rw_ws.total_workspace_bytes <= (32 << 20));
    const g_rw_z_0 = try gemm.selectGemmGluQuantize(dev89, .fp8_rowwise, .geglu_tanh, 130, 512, 512, 512, true, false, 0);
    try std.testing.expectEqual(@as(u64, 0), g_rw_z_0.total_workspace_bytes);

    const qkv_fused_0 = try gemm.selectGemmMxfp8QkRmsNormRope(dev89, 1024, 4096, 4096, 128, false, false, 0);
    try std.testing.expect(qkv_fused_0.fused);
    try std.testing.expectEqual(@as(u64, 0), qkv_fused_0.total_workspace_bytes);
    try std.testing.expectError(error.WorkspaceRequired, gemm.selectGemmMxfp8QkRmsNormRope(dev89, 128, 384, 1024, 128, false, false, 0));
    const qkv_comp_z_0 = try gemm.selectGemmMxfp8QkRmsNormRope(dev89, 128, 384, 1024, 128, true, false, 0);
    try std.testing.expect(!qkv_comp_z_0.fused);
    try std.testing.expectEqual(@as(u64, 0), qkv_comp_z_0.total_workspace_bytes);

    // 6. FlashAttention forward: 0 B disables split-KV & varlen scheduler metadata on SM80/89/100/120;
    //    32 MiB unlocks split-KV decode on SM80/89; SM90 requires >= 256 B dynamic semaphore.
    var attn_unlocked_split_kv = false;
    for ([_]u32{ 80, 89, 100, 120 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 132);
        // Decode shape: sq=1, sk=8192 triggers split-KV on SM80/SM89 when workspace permits.
        const dec_facts = attn.ShapeFacts.init(false, 2, 1, 8192, 16, 4, 128, 1, 8192);
        for (budgets) |budget| {
            const mod_idx = try attn.selectAttnFwd(dev, dec_facts, attn.Window.unbounded, null, budget);
            const info = host.select.types.attn_modules[mod_idx].launch;
            const bps = if (info.split_kv != 0) attn.conservativeBlocksPerSm(dev, info) else 1;
            const ws = attn.computeFwdWorkspace(dev, info, dec_facts, attn.Window.unbounded, bps, budget);
            try std.testing.expect(ws.total_bytes <= budget);
            if (budget == 0) {
                try std.testing.expectEqual(@as(u64, 0), ws.total_bytes);
                try std.testing.expect(!ws.has_split_kv);
            } else if (budget >= 32 << 20 and ws.has_split_kv) {
                attn_unlocked_split_kv = true;
            }
        }
        // Varlen shape with batch >= 4: 0 B skips scheduler_metadata variant cleanly.
        const vl_facts = attn.ShapeFacts.init(true, 4, 512, 512, 8, 8, 128, 128, 128);
        const vl_mod0 = try attn.selectAttnFwd(dev, vl_facts, attn.Window.unbounded, null, 0);
        const vl_ws0 = attn.computeFwdWorkspace(dev, host.select.types.attn_modules[vl_mod0].launch, vl_facts, attn.Window.unbounded, 1, 0);
        try std.testing.expectEqual(@as(u64, 0), vl_ws0.total_bytes);
        try std.testing.expect(!vl_ws0.has_sched_meta);
    }
    try std.testing.expect(attn_unlocked_split_kv);

    // SM90 attn_fwd dynamic scheduler requires >= 256 B semaphore.
    const dev90 = DeviceInfo.synthetic(90, 132);
    const sm90_facts = attn.ShapeFacts.init(false, 2, 1024, 1024, 16, 4, 128, 1024, 1024);
    try std.testing.expectError(error.WorkspaceRequired, attn.selectAttnFwd(dev90, sm90_facts, attn.Window.unbounded, null, 0));
    const sm90_mod = try attn.selectAttnFwd(dev90, sm90_facts, attn.Window.unbounded, null, 256);
    const sm90_ws = attn.computeFwdWorkspace(dev90, host.select.types.attn_modules[sm90_mod].launch, sm90_facts, attn.Window.unbounded, 1, 256);
    try std.testing.expectEqual(@as(u64, 256), sm90_ws.total_bytes);
}

test "SM89 FP8/MXFP8 accumulation dispatch by fp8_f32_full_rate across store, gated, GLU, and QKV" {
    const gemm = host.select.gemm;
    const full_rate = DeviceInfo.syntheticWithRate(89, 142, true);
    const consumer = DeviceInfo.syntheticWithRate(89, 142, false);

    // 1. Full-rate sm_89 (`fp8_f32_full_rate = true`):
    //    - `fast_accum = false`: always `.promoted` (no `_fast_accum` suffix).
    //    - `fast_accum = true` + `rowwise`/`tensorwise`: `.fast_f32` (`_fast_accum`, not `_f16_fast_accum`).
    //    - `fast_accum = true` + `block128`/`mxfp8`: stays `.promoted` (never regresses to `_f16_fast_accum`).
    for ([_]gemm.GemmFp8Scaling{ .tensorwise, .rowwise, .block128, .mxfp8 }) |scaling| {
        const p_prom = try gemm.selectGemmFp8Sm89(full_rate, scaling, .store, .none, false, true, 4096, 4096, 4096, unlimited_ws);
        const name_prom = p_prom.kernel.name();
        try std.testing.expect(!std.mem.endsWith(u8, name_prom, "_fast_accum"));
        try std.testing.expect(!p_prom.fast_accum);

        const p_fast = try gemm.selectGemmFp8Sm89(full_rate, scaling, .store, .none, true, true, 4096, 4096, 4096, unlimited_ws);
        const name_fast = p_fast.kernel.name();
        if (scaling == .rowwise or scaling == .tensorwise) {
            try std.testing.expect(std.mem.endsWith(u8, name_fast, "_fast_accum"));
            try std.testing.expect(!std.mem.endsWith(u8, name_fast, "_f16_fast_accum"));
            try std.testing.expect(p_fast.fast_accum);
        } else {
            try std.testing.expect(!std.mem.endsWith(u8, name_fast, "_fast_accum"));
            try std.testing.expect(!std.mem.endsWith(u8, name_fast, "_f16_fast_accum"));
            try std.testing.expect(!p_fast.fast_accum);
        }
    }

    // Gated on full-rate sm_89
    const rw_gated_fast = try gemm.selectGemmFp8Sm89(full_rate, .rowwise, .gated, .silu, true, true, 4096, 4096, 4096, unlimited_ws);
    try std.testing.expect(std.mem.endsWith(u8, rw_gated_fast.kernel.name(), "_fast_accum"));
    try std.testing.expect(!std.mem.endsWith(u8, rw_gated_fast.kernel.name(), "_f16_fast_accum"));

    const b128_gated_fast = try gemm.selectGemmFp8Sm89(full_rate, .block128, .gated, .silu, true, true, 4096, 4096, 4096, unlimited_ws);
    try std.testing.expect(!std.mem.endsWith(u8, b128_gated_fast.kernel.name(), "_fast_accum"));

    // GLU on full-rate sm_89
    for (std.enums.values(gemm.Recipe)) |recipe| {
        const g_prom = try gemm.selectGemmGluQuantize(full_rate, recipe, .swiglu, 4096, 4096, 4096, 4096, false, false, unlimited_ws);
        try std.testing.expect(g_prom.fused);
        try std.testing.expect(!std.mem.endsWith(u8, g_prom.kernel.name(), "_fast_accum"));

        const g_fast = try gemm.selectGemmGluQuantize(full_rate, recipe, .swiglu, 4096, 4096, 4096, 4096, false, true, unlimited_ws);
        try std.testing.expect(g_fast.fused);
        const gname = g_fast.kernel.name();
        if (recipe == .fp8_rowwise) {
            try std.testing.expect(std.mem.endsWith(u8, gname, "_fast_accum"));
            try std.testing.expect(!std.mem.endsWith(u8, gname, "_f16_fast_accum"));
        } else {
            try std.testing.expect(!std.mem.endsWith(u8, gname, "_fast_accum"));
            try std.testing.expect(!std.mem.endsWith(u8, gname, "_f16_fast_accum"));
        }
    }

    // QKV on full-rate sm_89 (`mxfp8`): stays `.promoted` even when `fast_accum = true`
    const qkv_full_prom = try gemm.selectGemmMxfp8QkRmsNormRope(full_rate, 4096, 2048, 4096, 128, false, false, unlimited_ws);
    const qkv_full_fast = try gemm.selectGemmMxfp8QkRmsNormRope(full_rate, 4096, 2048, 4096, 128, false, true, unlimited_ws);
    try std.testing.expect(qkv_full_prom.fused and qkv_full_fast.fused);
    try std.testing.expectEqual(qkv_full_prom.kernel, qkv_full_fast.kernel);
    try std.testing.expect(!std.mem.endsWith(u8, qkv_full_fast.kernel.name(), "_fast_accum"));

    // 2. Consumer sm_89 (`fp8_f32_full_rate = false`):
    //    - `fast_accum = false`: `.promoted`
    //    - `fast_accum = true`: `.fast_f16` (`_f16_fast_accum`) across rowwise, tensorwise, block128, mxfp8, GLU, and QKV
    for ([_]gemm.GemmFp8Scaling{ .tensorwise, .rowwise, .block128, .mxfp8 }) |scaling| {
        const p_prom = try gemm.selectGemmFp8Sm89(consumer, scaling, .store, .none, false, true, 4096, 4096, 4096, unlimited_ws);
        try std.testing.expect(!std.mem.endsWith(u8, p_prom.kernel.name(), "_fast_accum"));

        const p_f16 = try gemm.selectGemmFp8Sm89(consumer, scaling, .store, .none, true, true, 4096, 4096, 4096, unlimited_ws);
        try std.testing.expect(std.mem.endsWith(u8, p_f16.kernel.name(), "_f16_fast_accum"));
        try std.testing.expect(p_f16.fast_accum);
    }

    for (std.enums.values(gemm.Recipe)) |recipe| {
        const g_f16 = try gemm.selectGemmGluQuantize(consumer, recipe, .swiglu, 4096, 4096, 4096, 4096, false, true, unlimited_ws);
        try std.testing.expect(g_f16.fused);
        try std.testing.expect(std.mem.endsWith(u8, g_f16.kernel.name(), "_f16_fast_accum"));
    }

    const qkv_cons_prom = try gemm.selectGemmMxfp8QkRmsNormRope(consumer, 4096, 2048, 4096, 128, false, false, unlimited_ws);
    const qkv_cons_f16 = try gemm.selectGemmMxfp8QkRmsNormRope(consumer, 4096, 2048, 4096, 128, false, true, unlimited_ws);
    try std.testing.expect(qkv_cons_prom.fused and qkv_cons_f16.fused);
    try std.testing.expect(!std.mem.endsWith(u8, qkv_cons_prom.kernel.name(), "_fast_accum"));
    try std.testing.expect(std.mem.endsWith(u8, qkv_cons_f16.kernel.name(), "_f16_fast_accum"));
}

test "SM89 analytical K-tile cost model and strict workspace budget across K=64, 128, 256 shapes" {
    const gemm = host.select.gemm;
    const dev89 = DeviceInfo.syntheticWithRate(89, 142, true);
    const dev89_cons = DeviceInfo.syntheticWithRate(89, 142, false);
    const ws_32m: u64 = 32 << 20;

    // 1. Short-K shapes pick `128x256x64` (`tile_k == 64`) to eliminate K-padding waste.
    const p_k64 = try gemm.selectGemmFp8Sm89(dev89, .rowwise, .store, .none, false, true, 16384, 4096, 64, ws_32m);
    try std.testing.expectEqual(@as(u32, 128), p_k64.tile_m);
    try std.testing.expectEqual(@as(u32, 256), p_k64.tile_n);
    try std.testing.expectEqual(@as(u32, 64), p_k64.tile_k);

    const p_k192 = try gemm.selectGemmFp8Sm89(dev89, .rowwise, .store, .none, false, true, 4096, 4096, 192, ws_32m);
    try std.testing.expectEqual(@as(u32, 128), p_k192.tile_m);
    try std.testing.expectEqual(@as(u32, 256), p_k192.tile_n);
    try std.testing.expectEqual(@as(u32, 64), p_k192.tile_k);

    // 2. Large compute-bound K=4096 picks `128x256x128` (`tile_k == 128`) over `128x256x64`.
    const p_large = try gemm.selectGemmFp8Sm89(dev89, .rowwise, .store, .none, false, true, 16384, 12288, 4096, ws_32m);
    try std.testing.expectEqual(@as(u32, 128), p_large.tile_m);
    try std.testing.expectEqual(@as(u32, 256), p_large.tile_n);
    try std.testing.expectEqual(@as(u32, 128), p_large.tile_k);

    // 3. Skinny-M long-K (`64 x 4096 x 4096`) picks `64x128x256` (`tile_k == 256`).
    const p_skinny = try gemm.selectGemmFp8Sm89(dev89, .rowwise, .store, .none, false, true, 64, 4096, 4096, ws_32m);
    try std.testing.expectEqual(@as(u32, 64), p_skinny.tile_m);
    try std.testing.expectEqual(@as(u32, 128), p_skinny.tile_n);
    try std.testing.expectEqual(@as(u32, 256), p_skinny.tile_k);

    // 4. Small-MN short-K (`64 x 128 x 256`) with 32 MiB workspace picks `tile_k == 64` Stream-K.
    const p_small_sk = try gemm.selectGemmFp8Sm89(dev89, .rowwise, .store, .none, false, true, 64, 128, 256, ws_32m);
    try std.testing.expectEqual(@as(u32, 64), p_small_sk.tile_k);
    try std.testing.expectEqual(@as(u32, 0), p_small_sk.data_parallel_tiles);
    try std.testing.expect(p_small_sk.total_workspace_bytes > 0 and p_small_sk.total_workspace_bytes <= ws_32m);

    // 5. Rowwise `gemm_glu_quantize` selects `tile_k == 64` at K=64/192 and `tile_k == 128` at K=4096.
    for ([_]DeviceInfo{ dev89, dev89_cons }) |dev| {
        for ([_]bool{ false, true }) |fast| {
            const g_k64 = try gemm.selectGemmGluQuantize(dev, .fp8_rowwise, .swiglu, 4096, 4096, 4096, 64, false, fast, unlimited_ws);
            try std.testing.expect(g_k64.fused);
            try std.testing.expectEqual(@as(u32, 64), g_k64.sm89_plan.?.tile_k);
            try std.testing.expect(std.mem.indexOf(u8, g_k64.kernel.name(), "_128x256x64") != null);

            const g_k192 = try gemm.selectGemmGluQuantize(dev, .fp8_rowwise, .geglu_tanh, 4096, 4096, 4096, 192, false, fast, unlimited_ws);
            try std.testing.expect(g_k192.fused);
            try std.testing.expectEqual(@as(u32, 64), g_k192.sm89_plan.?.tile_k);

            const g_k4096 = try gemm.selectGemmGluQuantize(dev, .fp8_rowwise, .swiglu, 4096, 4096, 4096, 4096, false, fast, unlimited_ws);
            try std.testing.expect(g_k4096.fused);
            try std.testing.expectEqual(@as(u32, 128), g_k4096.sm89_plan.?.tile_k);
            try std.testing.expect(std.mem.indexOf(u8, g_k4096.kernel.name(), "_128x256x128") != null);
        }
    }

    // 6. Strict workspace budget enforcement at 0 B and 32 MiB across all K-tile shapes and device rates.
    const k_shapes = [_][3]u32{
        .{ 16384, 4096, 64 },
        .{ 4096, 4096, 192 },
        .{ 16384, 12288, 4096 },
        .{ 64, 4096, 4096 },
        .{ 64, 128, 256 },
        .{ 128, 64, 64 },
        .{ 32, 64, 256 },
    };
    for ([_]DeviceInfo{ dev89, dev89_cons }) |dev| {
        for (k_shapes) |s| {
            for ([_]bool{ false, true }) |fast| {
                const p0 = try gemm.selectGemmFp8Sm89(dev, .rowwise, .store, .none, fast, true, s[0], s[1], s[2], 0);
                try std.testing.expectEqual(@as(u64, 0), p0.total_workspace_bytes);
                try std.testing.expectEqual(p0.tiles_m * p0.tiles_n, p0.data_parallel_tiles);

                const p32 = try gemm.selectGemmFp8Sm89(dev, .rowwise, .store, .none, fast, true, s[0], s[1], s[2], ws_32m);
                try std.testing.expect(p32.total_workspace_bytes <= ws_32m);
            }
        }
    }
}
test "typed ops kernel handles enforce ABI parity and Source completeness" {
    const ops = configs.ops;
    const abi = ops.abi;
    const types = host.select.types;

    var source_modules: usize = 0;
    var source_kernels: usize = 0;
    inline for (std.enums.values(ops.Source)) |src| {
        const mods = ops.Source.modulesOf(src);
        try std.testing.expect(mods.len > 0);
        source_modules += mods.len;
        for (mods) |m| source_kernels += m.kernels.len;
    }
    try std.testing.expectEqual(types.ops_module_count, source_modules);
    try std.testing.expectEqual(types.ops_kernel_count, source_kernels);

    for (types.ops_modules, 0..) |m, mi| {
        const cfg_mod = ops.modules[mi];
        try std.testing.expectEqual(cfg_mod.kernels.len, m.kernel_len);
        for (0..m.kernel_len) |local_idx| {
            const entry = types.ops_kernels[m.kernel_start + local_idx];
            try std.testing.expectEqual(cfg_mod.kernels[local_idx].abi, entry.abi);
            try std.testing.expectEqualStrings(cfg_mod.kernels[local_idx].name, entry.name);
        }
    }

    const randn_k = types.kernel(.randn, ops.randn.kernelName(.f32));
    const axpby_k = types.kernel(.axpby, ops.axpby.kernelName(.bf16));
    const reduce_k = types.kernel(.gemm_decode_reduce, ops.gemm_decode_reduce.kernelName(.mxfp8, .store));
    try std.testing.expect(@TypeOf(randn_k) == types.Kernel(abi.Randn));
    try std.testing.expect(@TypeOf(axpby_k) == types.Kernel(abi.Axpby));
    try std.testing.expect(@TypeOf(reduce_k) == types.Kernel(abi.Reduce));
    try std.testing.expect(@TypeOf(randn_k) != @TypeOf(axpby_k));
    try std.testing.expectEqual(abi.Kind.randn, randn_k.entry().abi);
    try std.testing.expectEqual(abi.Kind.axpby, axpby_k.entry().abi);
    try std.testing.expectEqual(abi.Kind.reduce, reduce_k.entry().abi);
}

test "ops registration AST lint: no raw @export, no raw driver.launch in ops launchers, no string-literal selector lookups or legacy APIs" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const banned_identifiers = [_][]const u8{
        "opsKernelId",
        "findOpsKernelByName",
        "launchArgs",
        "getOpsFunction",
        "getOpsFunctionWithSmem",
    };

    var violations: usize = 0;

    // 1. Non-flash device exports must use `abi.Exporter`, never raw `@export`.
    {
        var dir = try std.Io.Dir.cwd().openDir(io, "zig/kernels/exports", .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(alloc);
        defer walker.deinit(io);
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
            if (std.mem.startsWith(u8, std.fs.path.basename(entry.path), "flash_")) continue;
            const raw_bytes = try dir.readFileAlloc(io, entry.path, alloc, .limited(4 * 1024 * 1024));
            defer alloc.free(raw_bytes);
            const src = try alloc.dupeSentinel(u8, raw_bytes, 0);
            defer alloc.free(src);
            var tree = try Ast.parse(alloc, src, .{ .mode = .zig });
            defer tree.deinit(alloc);
            try std.testing.expectEqual(@as(usize, 0), tree.errors.len);

            for (0..tree.nodes.len) |raw| {
                const node: Ast.Node.Index = @fromBackingInt(@intCast(raw));
                switch (tree.nodeTag(node)) {
                    .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                        const tok = tree.nodeMainToken(node);
                        if (std.mem.eql(u8, tree.tokenSlice(tok), "@export")) {
                            const loc = tree.tokenLocation(0, tok);
                            std.debug.print(
                                "LINT FAIL zig/kernels/exports/{s}:{d}: raw `@export` in ops export; use `abi.Exporter(module).exportKernel`\n",
                                .{ entry.path, loc.line + 1 },
                            );
                            violations += 1;
                        }
                    },
                    else => {},
                }
            }
        }
    }

    // 2. Non-attention host launchers must use typed `registry.launch`, never raw `driver.launch`.
    {
        var dir = try std.Io.Dir.cwd().openDir(io, "zig/host/launch", .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(alloc);
        defer walker.deinit(io);
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
            if (std.mem.eql(u8, entry.path, "attn.zig")) continue;
            const raw_bytes = try dir.readFileAlloc(io, entry.path, alloc, .limited(4 * 1024 * 1024));
            defer alloc.free(raw_bytes);
            const src = try alloc.dupeSentinel(u8, raw_bytes, 0);
            defer alloc.free(src);
            var tree = try Ast.parse(alloc, src, .{ .mode = .zig });
            defer tree.deinit(alloc);
            try std.testing.expectEqual(@as(usize, 0), tree.errors.len);

            var call_buf: [1]Ast.Node.Index = undefined;
            for (0..tree.nodes.len) |raw| {
                const node: Ast.Node.Index = @fromBackingInt(@intCast(raw));
                const call = tree.fullCall(&call_buf, node) orelse continue;
                if (tree.nodeTag(call.ast.fn_expr) != .field_access) continue;
                const fa = tree.nodeData(call.ast.fn_expr).node_and_token;
                const method = tree.tokenSlice(fa[1]);
                if (!std.mem.eql(u8, method, "launch") and !std.mem.eql(u8, method, "launchArgs")) continue;
                if (tree.nodeTag(fa[0]) == .identifier and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(fa[0])), "driver")) {
                    const loc = tree.tokenLocation(0, fa[1]);
                    std.debug.print(
                        "LINT FAIL zig/host/launch/{s}:{d}: raw `driver.{s}` in ops launcher; use typed `registry.launch`\n",
                        .{ entry.path, loc.line + 1, method },
                    );
                    violations += 1;
                }
            }
        }
    }

    // 3. Selectors must derive symbol names from `configs.ops` builders, never raw string literals in `types.kernel`.
    {
        var dir = try std.Io.Dir.cwd().openDir(io, "zig/host/select", .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(alloc);
        defer walker.deinit(io);
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
            const raw_bytes = try dir.readFileAlloc(io, entry.path, alloc, .limited(4 * 1024 * 1024));
            defer alloc.free(raw_bytes);
            const src = try alloc.dupeSentinel(u8, raw_bytes, 0);
            defer alloc.free(src);
            var tree = try Ast.parse(alloc, src, .{ .mode = .zig });
            defer tree.deinit(alloc);
            try std.testing.expectEqual(@as(usize, 0), tree.errors.len);

            var call_buf: [1]Ast.Node.Index = undefined;
            for (0..tree.nodes.len) |raw| {
                const node: Ast.Node.Index = @fromBackingInt(@intCast(raw));
                const call = tree.fullCall(&call_buf, node) orelse continue;
                const method = callMethodName(tree, call.ast.fn_expr) orelse continue;
                if (!std.mem.eql(u8, method, "kernel") or call.ast.params.len < 2) continue;
                if (tree.nodeTag(call.ast.params[1]) == .string_literal) {
                    const loc = tree.tokenLocation(0, tree.firstToken(call.ast.params[1]));
                    std.debug.print(
                        "LINT FAIL zig/host/select/{s}:{d}: raw string literal passed to `types.kernel`; derive from `configs.ops` name builder\n",
                        .{ entry.path, loc.line + 1 },
                    );
                    violations += 1;
                }
            }
        }
    }

    // 4. Legacy untyped lookup and launch identifiers must not reappear anywhere under `zig/`.
    {
        var dir = try std.Io.Dir.cwd().openDir(io, "zig", .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(alloc);
        defer walker.deinit(io);
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
            const raw_bytes = try dir.readFileAlloc(io, entry.path, alloc, .limited(4 * 1024 * 1024));
            defer alloc.free(raw_bytes);
            const src = try alloc.dupeSentinel(u8, raw_bytes, 0);
            defer alloc.free(src);
            var tree = try Ast.parse(alloc, src, .{ .mode = .zig });
            defer tree.deinit(alloc);
            try std.testing.expectEqual(@as(usize, 0), tree.errors.len);

            const tags = tree.tokens.items(.tag);
            for (tags, 0..) |tag, ti| {
                if (tag != .identifier) continue;
                const tok: Ast.TokenIndex = @intCast(ti);
                const slice = tree.tokenSlice(tok);
                if (containsString(&banned_identifiers, slice)) {
                    const loc = tree.tokenLocation(0, tok);
                    std.debug.print(
                        "LINT FAIL zig/{s}:{d}: banned legacy identifier `{s}`\n",
                        .{ entry.path, loc.line + 1, slice },
                    );
                    violations += 1;
                }
            }
        }
    }

    try std.testing.expectEqual(@as(usize, 0), violations);
}

test "dense reference keys remain stable" {
    const dump_json = @import("dump_json.zig");
    const glu_first = try dump_json.computeCaseRefCacheKey(
        host.launch.gemm.gemm_glu_quantize,
        "gemm_glu_quantize",
        cases.gemm.gemm_glu_quantize_cases[0],
        std.testing.allocator,
    );
    try std.testing.expect(std.mem.startsWith(u8, &glu_first, "e020f8427dde"));
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    inline for (host.ops_table.all_ops[0..20]) |entry| {
        for (if (comptime std.mem.eql(u8, entry.name, "rms_norm")) cases.norm.original_rms_norm_cases else cases.casesForOp(entry.name)) |c| {
            hash.update(&try dump_json.computeCaseRefCacheKey(entry.Op, entry.name, c, std.testing.allocator));
        }
    }
    const digest = std.fmt.bytesToHex(hash.finalResult(), .lower);
    try std.testing.expectEqualStrings("194cd8a7dcebb9be8a9298c597be3479b36a7e2f62fc727c1e2ec118353a0d35", &digest);
}

test "routing inverse, padding, repeated offsets and sorted weights" {
    const r: @import("kernel_case.zig").Routing = .{ .tokens = 2, .experts = 3, .top_k = 2, .pattern = .tagged, .weights = .powers };
    var order: [388]u32 = undefined;
    var gather: [4]u32 = undefined;
    var src: [388]u32 = undefined;
    var weights: [4]f32 = undefined;
    var boundaries: [4]u32 = undefined;
    inline for (.{ .padded_order, .gather_index, .padded_to_src, .combine_sorted, .padded_offsets }, .{ &order, &gather, &src, &weights, &boundaries }) |field, buf|
        try std.testing.expectEqual(256, r.fill(field, std.mem.asBytes(buf)));
    try std.testing.expectEqualSlices(u32, &.{ 0, 128, 128, 256 }, &boundaries);
    try std.testing.expectEqualSlices(u32, &.{ 128, 0, 1, 129 }, &gather);
    for (gather, 0..) |row, slot| {
        try std.testing.expectEqual(slot, order[row]);
        try std.testing.expectEqual(@as(f32, @floatFromInt(@as(u32, 1) << @intCast(slot))), weights[src[row]]);
    }
    try std.testing.expectEqual(std.math.maxInt(u32), order[2]);
}

test "expert tile ownership covers each live row once" {
    const segments = @import("segments");
    inline for (.{ false, true }) |ragged| {
        const offsets = if (ragged) [_]u32{ 0, 1, 130, 130, 257, 388 } else [_]u32{ 0, 0, 128, 128, 256, 384 };
        const used = offsets[5];
        var seen: [512]u8 = @splat(0);
        for (0..used / 128 + (if (ragged) @as(u32, 5) else 0)) |ordinal| {
            const t: u32 = @intCast(ordinal);
            const e = if (ragged)
                segments.ownerForRaggedTile(&offsets, 5, t)
            else
                segments.ownerForRow(&offsets, 5, t * 128);
            const start = if (ragged) offsets[e] + 128 * (t - segments.firstTileOrdinal(&offsets, e)) else t * 128;
            try std.testing.expect(start >= offsets[e]);
            if (start >= offsets[e + 1]) continue;
            for (seen[start..@min(start + 128, offsets[e + 1])]) |*count| count.* += 1;
        }
        for (seen, 0..) |v, i| try std.testing.expectEqual(@intFromBool(i < used), v);
    }
}

test "expert contracts and dynamic comparison extents" {
    const moe = host.launch.moe;
    const sel = host.select.moe;
    const dev = DeviceInfo.synthetic(89, 128);
    const tensor = HostEval.TensorDescriptor.init;
    const Op = moe.combine_tokens_bf16;
    var args: tl.OpOutputLayoutArgs(HostEval, Op) = .{
        .y = tensor(&.{ 384, 128 }, .bf16),
        .gather_index = tensor(&.{6}, .i32),
        .padded_to_src = tensor(&.{384}, .i32),
        .combine_sorted = tensor(&.{6}, .f32),
        .top_k = 2,
    };
    const layouts = try bind.resolveHostOutputLayouts(Op, dev, args);
    try std.testing.expectEqualSlices(u64, &.{ 3, 128 }, layouts.out.dims());
    for ([_]u64{ 0, 4 }) |k| {
        args.top_k = k;
        try std.testing.expectError(error.InvalidTopK, bind.resolveHostOutputLayouts(Op, dev, args));
    }
    try std.testing.expectError(error.InvalidClamp, sel.validateClamp(true, 1.0));
    try std.testing.expectError(error.InvalidClamp, sel.validateClamp(false, std.math.nan(f64)));
    try std.testing.expectError(error.UnsupportedArch, sel.select(.synthetic(80, 128), .grouped_gemm_mxfp8, .swiglu, 128, 128, 1));
    try std.testing.expectError(error.UnsupportedArch, sel.select(.synthetic(80, 128), .dispatch_tokens_mxfp8, .swiglu, 0, 0, 1));
    _ = try sel.select(dev, .dispatch_tokens_mxfp8, .swiglu, 128, 0, 1);
    const empty_d_layouts = try bind.resolveHostOutputLayouts(moe.dispatch_tokens_mxfp8, dev, .{
        .x = tensor(&.{ 4, 0 }, .fp8_e4m3),
        .x_scale = tensor(&.{ 1, 0, 32, 16 }, .e8m0),
        .padded_order = tensor(&.{128}, .i32),
        .padded_offsets = tensor(&.{2}, .i32),
        .top_k = 2,
    });
    try std.testing.expectEqual(@as(u64, 0), try empty_d_layouts.out.nbytes());
    const pad_half = try bind.resolveHostOutputLayouts(moe.grouped_gemm_mxfp8_glu_quantize, dev, .{
        .a = tensor(&.{ 256, 128 }, .fp8_e4m3),
        .w_gate = tensor(&.{ 2, 256, 128 }, .fp8_e4m3),
        .w_up = tensor(&.{ 2, 256, 128 }, .fp8_e4m3),
        .a_scale = tensor(&.{ 2, 1, 32, 16 }, .e8m0),
        .gate_scale = tensor(&.{ 2, 2, 1, 32, 16 }, .e8m0),
        .up_scale = tensor(&.{ 2, 2, 1, 32, 16 }, .e8m0),
        .offsets = tensor(&.{3}, .i32),
        .activation = .swiglu,
        .clamp_limit = 16.0,
        .hidden = 128,
    });
    try std.testing.expectEqualSlices(u64, &.{ 256, 128 }, pad_half.out.dims());
    try std.testing.expectError(error.ShapeOverflow, sel.select(dev, .grouped_gemm_bf16, .swiglu, 1 << 32, 128, 3));
    try std.testing.expectError(error.ShapeMismatch, bind.resolveHostOutputLayouts(moe.dispatch_tokens_mxfp8, dev, .{
        .x = tensor(&.{ 31, 128 }, .fp8_e4m3),
        .x_scale = tensor(&.{ 1, 2, 32, 16 }, .e8m0),
        .padded_order = tensor(&.{4344}, .i32),
        .padded_offsets = tensor(&.{33}, .i32),
        .top_k = 8,
    }));
    const case = cases.moe.grouped_gemm_bf16_gated_cases[4];
    try std.testing.expectEqual(3 * 136 * 128, case.inputs.w_gate.view.?.strides[0]);
    const key = @import("dump_json.zig").computeCaseRefCacheKey;
    var change = case;
    change.outputs.out.compare_rows = 1;
    const name = "grouped_gemm_bf16_gated";
    const prior = try key(moe.grouped_gemm_bf16_gated, name, case, std.testing.allocator);
    const after = try key(moe.grouped_gemm_bf16_gated, name, change, std.testing.allocator);
    try std.testing.expect(!std.mem.eql(u8, &prior, &after));
}

test "packed normalization validation and residual format domain" {
    const Op = host.launch.norm.rms_norm_varlen;
    const dev = DeviceInfo.synthetic(89, 128);
    const tensor = HostEval.TensorDescriptor.init;
    var args: tl.OpOutputLayoutArgs(HostEval, Op) = .{
        .x = tensor(&.{ 0, 128 }, .bf16),
        .weight = tensor(&.{ 3, 128 }, .f32),
        .cu_seqlens = tensor(&.{4}, .i32),
        .fp8_scaling = .mxfp8,
        .a = 1,
        .eps = 1e-6,
    };
    const layouts = try bind.resolveHostOutputLayouts(Op, dev, args);
    try std.testing.expectEqual(0, try layouts.out.nbytes());
    args.weight = tensor(&.{ 0, 128 }, .bf16);
    try std.testing.expectError(error.InvalidBatch, bind.resolveHostOutputLayouts(Op, dev, args));
    args.weight = tensor(&.{ 4, 128 }, .bf16);
    try std.testing.expectError(error.ShapeMismatch, bind.resolveHostOutputLayouts(Op, dev, args));
    args.x = tensor(&.{ 31, 136 }, .bf16);
    args.weight = tensor(&.{ 3, 136 }, .bf16);
    try std.testing.expectError(error.InvalidWidth, bind.resolveHostOutputLayouts(Op, dev, args));
    args.fp8_scaling = .block128_f32;
    try std.testing.expectError(error.InvalidWidth, bind.resolveHostOutputLayouts(Op, dev, args));
    args.fp8_scaling = .rowwise_e8m0;
    const row = try bind.resolveHostOutputLayouts(Op, dev, args);
    try std.testing.expectEqual(31, try row.scales_out.?.nbytes());
    try std.testing.expect(!@hasField(host.select.norm.ResidualFp8Scaling, "mxfp8"));
    try std.testing.expect(!@hasField(host.select.norm.ResidualFp8Scaling, "rowwise_e8m0"));
}

test "K=128 scale disambiguation, rowwise E8M0 rejection, and two-view GLU fallback" {
    const Op = host.launch.gemm.gemm_fp8;
    const gemm = host.select.gemm;
    const launch_gemm = host.launch.gemm;
    const dev89 = DeviceInfo.synthetic(89, 128);
    const tensor = HostEval.TensorDescriptor.init;

    try std.testing.expectEqual(
        gemm.GemmFp8Scaling.rowwise,
        try launch_gemm.inferScaling(tensor(&.{ 16, 1 }, .f32), tensor(&.{ 256, 1 }, .f32), 256, 128),
    );
    try std.testing.expectEqual(
        gemm.GemmFp8Scaling.block128,
        try launch_gemm.inferScaling(tensor(&.{ 16, 1 }, .f32), tensor(&.{ 2, 1 }, .f32), 256, 128),
    );
    try std.testing.expectEqual(
        gemm.GemmFp8Scaling.block128,
        try launch_gemm.inferScaling(tensor(&.{ 16, 1 }, .e8m0), tensor(&.{ 1, 1 }, .e8m0), 1, 128),
    );
    try std.testing.expectError(
        error.InvalidScaleShape,
        launch_gemm.inferScaling(tensor(&.{ 16, 1 }, .f32), tensor(&.{ 2, 2 }, .f32), 256, 128),
    );

    var args: tl.OpOutputLayoutArgs(HostEval, Op) = .{
        .a = tensor(&.{ 16, 128 }, .fp8_e4m3),
        .b = tensor(&.{ 256, 128 }, .fp8_e4m3),
        .a_scale = tensor(&.{ 16, 1 }, .f32),
        .b_scale = tensor(&.{ 256, 1 }, .f32),
        .activation = .none,
        .fast_accum = false,
    };
    _ = try bind.resolveHostOutputLayouts(Op, dev89, args);
    args.a_scale = tensor(&.{ 16, 1 }, .e8m0);
    try std.testing.expectError(error.InvalidScaleDtype, bind.resolveHostOutputLayouts(Op, dev89, args));
    args.b_scale = tensor(&.{ 2, 1 }, .e8m0);
    _ = try bind.resolveHostOutputLayouts(Op, dev89, args);
    args.a_scale = tensor(&.{1}, .e8m0);
    args.b_scale = tensor(&.{1}, .e8m0);
    try std.testing.expectError(error.InvalidScaleDtype, bind.resolveHostOutputLayouts(Op, dev89, args));

    const p89 = try gemm.selectGemmGluQuantizeEx(dev89, .mxfp8, .swiglu, 256, 512, 512, 512, false, false, true, unlimited_ws);
    try std.testing.expect(p89.fused and p89.sm89_plan != null);
    const p89_tail = try gemm.selectGemmGluQuantizeEx(dev89, .mxfp8, .swiglu, 256, 512, 384, 512, false, false, true, unlimited_ws);
    try std.testing.expect(!p89_tail.fused and p89_tail.z_bytes == 256 * 1024 * 2);
    for ([_]u32{ 90, 100, 120 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 132);
        const rec: gemm.Recipe = if (arch == 90) .fp8_block128_e8m0 else .mxfp8;
        const p_tv = try gemm.selectGemmGluQuantizeEx(dev, rec, .swiglu, 256, 512, 512, 512, false, false, true, unlimited_ws);
        try std.testing.expect(!p_tv.fused);
        try std.testing.expectEqual(@as(u64, 256 * 1024 * 2), p_tv.z_bytes);
        try std.testing.expectError(error.UnsupportedOptions, gemm.selectGemmGluQuantizeEx(dev, rec, .swiglu, 256, 512, 512, 512, true, false, true, 0));
    }
}

test "router dynamic expert bounds, workspace and PDL" {
    @setEvalBranchQuota(100_000);
    const moe = host.launch.moe;
    const sel = host.select.moe;
    const tensor = HostEval.TensorDescriptor.init;
    const S = moe.select_experts;
    const R = moe.sort_routing;
    const dev = DeviceInfo.synthetic(89, 128);
    var args: tl.OpOutputLayoutArgs(HostEval, S) = .{
        .logits = tensor(&.{ 5, 384 }, .f32),
        .bias = tensor(&.{ 2, 384 }, .f32),
        .bias_rows = tensor(&.{5}, .i32),
        .expert_scale = tensor(&.{384}, .f32),
        .score_mode = .sigmoid_renorm,
        .top_k = 6,
        .n_group = 8,
        .topk_group = 4,
        .route_scale = 1,
        .eps = 1e-20,
    };
    const outputs = try bind.resolveHostOutputLayouts(S, dev, args);
    try std.testing.expectEqualSlices(u64, &.{ 5, 6 }, outputs.expert_ids.dims());
    args.top_k = 33;
    try std.testing.expectError(error.InvalidTopK, bind.resolveHostOutputLayouts(S, dev, args));
    args.top_k = 6;
    args.n_group = 7;
    try std.testing.expectError(error.InvalidGroups, bind.resolveHostOutputLayouts(S, dev, args));
    args.n_group = 8;
    args.score_mode = .softmax;
    try std.testing.expectError(error.InvalidScoreMode, bind.resolveHostOutputLayouts(S, dev, args));
    args.logits = tensor(&.{ 5, 1025 }, .f32);
    try std.testing.expectError(error.InvalidExperts, bind.resolveHostOutputLayouts(S, dev, args));
    try std.testing.expectEqual(@as(u32, 28), host.ops_table.findIndex("select_experts"));
    try std.testing.expectEqual(@as(u32, 29), host.ops_table.findIndex("sort_routing"));
    const wide_sort = try bind.resolveHostOutputLayouts(R, dev, .{
        .expert_ids = tensor(&.{ 16, 40 }, .i32),
        .combine_weights = tensor(&.{ 16, 40 }, .f32),
        .num_experts = 64,
        .pad_align = .align128,
        .expert_start = -1,
        .num_bias_rows = 0,
    });
    try std.testing.expectEqual(@as(u64, 16 * 40 + 128 * 64), try wide_sort.padded_order.numel());
    try std.testing.expectError(error.InvalidExpertStart, bind.resolveHostOutputLayouts(R, dev, .{
        .expert_ids = tensor(&.{ 4, 4 }, .i32),
        .combine_weights = tensor(&.{ 4, 4 }, .f32),
        .num_experts = 8,
        .pad_align = .align128,
        .expert_start = @as(i64, std.math.maxInt(i32)) + 1,
        .num_bias_rows = 0,
    }));
    for (test_arches) |sm| {
        const device = DeviceInfo.synthetic(sm, 128);
        inline for (configs.ops.router.policies) |policy| {
            const plan = try sel.selectExperts(device, 31, 32, policy.mode, policy.grouped);
            try std.testing.expectEqualStrings(policy.name(), plan.kernel.name());
            try std.testing.expectEqual(sm >= 90, plan.launch.pdl);
            try std.testing.expectEqual(@as(u32, if (policy.grouped) 31 else 8), plan.launch.grid[0]);
        }
        for ([_]u64{ 0, 1, 64, 65, 2052, 4096 }) |t| {
            for ([_]u64{ 1, 32, 384, 512, 896, 1024 }) |e| {
                for ([_]u64{ 0, 2, 8 }) |r| {
                    const m = t * 8;
                    const a: tl.OpOutputLayoutArgs(HostEval, R) = .{
                        .expert_ids = tensor(&.{ t, 8 }, .i32),
                        .combine_weights = tensor(&.{ t, 8 }, .f32),
                        .num_experts = e,
                        .pad_align = .align128,
                        .expert_start = -1,
                        .num_bias_rows = r,
                        .bias_rows = if (r != 0) tensor(&.{t}, .i32) else null,
                    };
                    const maps = try bind.resolveHostOutputLayouts(R, device, a);
                    try std.testing.expectEqual(m + 128 * e, try maps.padded_order.numel());
                    try std.testing.expectEqual(m, try maps.gather_index.numel());
                    try std.testing.expectEqual(r != 0, maps.row_counts != null);
                    try std.testing.expectEqual(m > 512, maps.workspace != null);
                    if (maps.workspace) |w| try std.testing.expectEqual(((2 + r) * e * ((m + 255) / 256) + e + 1) * 4, try w.nbytes());
                    const plan = try sel.sortRouting(device, m, e, m + 128 * e, 128);
                    try std.testing.expectEqual(@as(usize, if (m <= 512) 1 else 3), plan.len);
                    for (plan.steps[0..plan.len]) |step| try std.testing.expectEqual(sm >= 90, step.launch.pdl);
                }
            }
        }
    }
}
