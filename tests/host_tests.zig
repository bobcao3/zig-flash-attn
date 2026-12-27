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

fn canonicalCasePrefixes(comptime op_name: []const u8) []const []const u8 {
    if (std.mem.eql(u8, op_name, "gemm_glu_quantize")) {
        return &.{ "gemm_fp8_glu_quantize_", "gemm_mxfp8_glu_quantize_" };
    }
    if (std.mem.eql(u8, op_name, "glu_quantize")) {
        return &.{ "glu_quantize_fp8_", "glu_quantize_mxfp8_" };
    }
    return &.{op_name ++ "_"};
}

fn hasAllowedPrefix(id: []const u8, prefixes: []const []const u8) bool {
    for (prefixes) |prefix| {
        if (std.mem.startsWith(u8, id, prefix)) return true;
    }
    return false;
}

test "all 20 ops have cases and valid BindOp contracts" {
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
        const prefixes = comptime canonicalCasePrefixes(entry.name);
        for (op_cases) |c| {
            if (c.benchmark) bench_count += 1;
            // Globally unique across all 20 ops (prevents JSONL / table key collisions).
            const gop = try seen_ids.getOrPut(alloc, c.id);
            try std.testing.expect(!gop.found_existing);
            // Canonical <canonical_op>[_<variant>...][_<shape>] prefix.
            try std.testing.expect(hasAllowedPrefix(c.id, prefixes));
            if (c.dynamic_group) |dg| {
                try std.testing.expect(hasAllowedPrefix(dg, prefixes));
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
                            const p = sel.selectGemmSm80(dev, kind, m, n, k);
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
                        for (std.enums.values(sel.GemmFp8Kind)) |kind| {
                            if (scaling == .mxfp8 and kind == .gated) continue;
                            for ([_]bool{ false, true }) |fast| {
                                const p = try sel.selectGemmFp8Sm89(dev, scaling, kind, fast, true, m, n, k);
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
                            const qp = try sel.selectGemmMxfp8QkRmsNormRope(dev, m, attn_dim, k, head_dim, false, fast);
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
        const p_tiled = try sel_gemm.selectGemmFp8(dev, .mxfp8, 2048, 4096, 4096, 4096, false, false, false, false, false);
        try std.testing.expect(p_tiled.panel >= 1);
        try std.testing.expect(p_tiled.by_columns <= 1);
        try std.testing.expect(p_tiled.tail_panel >= 1);
        try std.testing.expect(p_tiled.tail_by_columns <= 1);
        try std.testing.expectEqual(@as(u32, 1), p_tiled.launch.grid[1]);
        try std.testing.expectEqual(@as(u32, 1), p_tiled.launch.grid[2]);

        const p_lr = try sel_gemm.selectGemmFp8(dev, .mxfp8, 4096, 4096, 4096, 4096, false, false, true, false, false);
        try std.testing.expectEqual(sel_gemm.ArchPath.sm120_tiled, p_lr.path);
        try std.testing.expect(p_lr.panel >= 1);
        try std.testing.expect(p_lr.by_columns <= 1);
        try std.testing.expectEqual(@as(u32, 32 * 16), p_lr.launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 1), p_lr.launch.grid[1]);

        const p_glu = try sel_gemm.selectGemmGluQuantize(dev, .mxfp8, .swiglu, 4096, 4096, 4096, 4096, false, false);
        try std.testing.expect(p_glu.fused);
        try std.testing.expect(p_glu.panel >= 1);
        try std.testing.expect(p_glu.by_columns <= 1);
        try std.testing.expectEqual(@as(u32, 32 * 32), p_glu.launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 1), p_glu.launch.grid[1]);

        const p_qkv = try sel_gemm.selectGemmMxfp8QkRmsNormRope(dev, 4096, 2048, 4096, 128, false, false);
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
    const p_split = try sel_gemm.selectGemmFp8(dev_l2_96, .mxfp8, 128 * 11, 4096, 4096, 4096, false, false, false, false, false);
    if (p_split.path == .sm120_split) {
        try std.testing.expect(p_split.splits >= 2);
        try std.testing.expect(p_split.panel >= 1);
        try std.testing.expectEqual((p_split.bands - 1 + p_split.splits) * 16, p_split.launch.grid[0]);
        try std.testing.expectEqual(@as(u32, 1), p_split.launch.grid[1]);
    }
    const p_block128_tail = try sel_gemm.selectGemmFp8(dev_l2_96, .fp8_block128_e8m0, 128 * 11, 4096, 4096, 4096, false, false, false, false, false);
    try std.testing.expectEqual(sel_gemm.ArchPath.sm120_tiled, p_block128_tail.path);
    try std.testing.expect(p_block128_tail.panel >= 1);
    try std.testing.expect(p_block128_tail.tail_panel >= 1);
    try std.testing.expectEqual((p_block128_tail.bands - p_block128_tail.tail_bands) * 16, p_block128_tail.launch.grid[0]);
    try std.testing.expectEqual(@as(u32, 1), p_block128_tail.launch.grid[1]);

    // Verify SM120 decode enables PDL.
    const p_dec = try sel_gemm.selectGemmFp8(dev_l2_96, .mxfp8, 16, 4096, 4096, 4096, false, false, false, false, false);
    try std.testing.expectEqual(sel_gemm.ArchPath.sm120_decode, p_dec.path);
    try std.testing.expect(p_dec.launch.pdl);

    // Verify SM100 fused gemm_mxfp8_qk_rms_norm_rope selects 2-CTA cluster with 0 workspace (including odd head counts).
    var dev_sm100 = DeviceInfo.synthetic(100, 148);
    dev_sm100.l2_cache_bytes = 96 * 1024 * 1024;
    for ([_]u32{ 384, 2048 }) |attn_dim| {
        const p_qkv_100 = try sel_gemm.selectGemmMxfp8QkRmsNormRope(dev_sm100, 4096, attn_dim, 4096, 128, false, false);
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
    const sm90_wide_b = try sel.selectGemmFp8(sm90_dev, .fp8_block128_e8m0, 1024, 16384, 16384, 4096, false, false, false, false, false);
    const sm90_tall_a = try sel.selectGemmFp8(sm90_dev, .fp8_block128_e8m0, 16384, 1024, 1024, 4096, false, false, false, false, false);
    try std.testing.expect(sm90_wide_b.panel >= 1);
    try std.testing.expect(sm90_tall_a.panel >= 1);
    try std.testing.expectEqual(@as(u32, 0), sm90_wide_b.by_columns);
    try std.testing.expectEqual(@as(u32, 1), sm90_tall_a.by_columns);

    const sm90_glu = try sel.selectGemmGluQuantize(sm90_dev, .fp8_block128_e8m0, .swiglu, 4096, 4096, 4096, 4096, false, false);
    try std.testing.expect(sm90_glu.fused);
    try std.testing.expect(sm90_glu.panel >= 1);
    try std.testing.expect(sm90_glu.by_columns <= 1);

    const sm100_wide_b = try sel.selectGemmFp8(sm100_dev, .mxfp8, 1024, 16384, 16384, 4096, false, false, false, false, false);
    const sm100_tall_a = try sel.selectGemmFp8(sm100_dev, .mxfp8, 16384, 1024, 1024, 4096, false, false, false, false, false);
    const sm100_tn = try sel.selectGemmFp8(sm100_dev, .mxfp8, 16384, 1024, 1024, 4096, false, false, false, true, false);
    const sm100_lr = try sel.selectGemmFp8(sm100_dev, .mxfp8, 4096, 4096, 4096, 4096, false, false, true, false, false);
    try std.testing.expect(sm100_wide_b.panel >= 1);
    try std.testing.expect(sm100_tall_a.panel >= 1);
    try std.testing.expectEqual(@as(u32, 0), sm100_wide_b.by_columns);
    try std.testing.expectEqual(@as(u32, 1), sm100_tall_a.by_columns);
    try std.testing.expectEqual(sm100_tall_a.panel, sm100_tn.panel);
    try std.testing.expectEqual(sm100_tall_a.by_columns, sm100_tn.by_columns);
    try std.testing.expect(sm100_lr.panel >= 1);

    const sm100_glu = try sel.selectGemmGluQuantize(sm100_dev, .mxfp8, .swiglu, 4096, 4096, 4096, 4096, false, false);
    try std.testing.expect(sm100_glu.fused);
    try std.testing.expect(sm100_glu.panel >= 1);
    try std.testing.expect(sm100_glu.by_columns <= 1);

    // SM100 plain fp8_block128_f32 falls back to the SM89 tiled kernel compiled for sm_100.
    const sm100_block128_f32 = try sel.selectGemmFp8(sm100_dev, .fp8_block128_f32, 1024, 4096, 4096, 4096, false, false, false, false, false);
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
            const p = try gemm.selectGemmGluQuantize(dev, recipe, .swiglu, 128, 512, 400, 1024, saved, false);
            try std.testing.expect(!p.fused);
            try std.testing.expect(p.mm_plan != null);
            try std.testing.expectEqual(@as(u64, if (saved) 0 else 128 * 1024 * 2), p.z_bytes);
        }
        try std.testing.expectError(error.InvalidHiddenAlignment, gemm.selectGemmGluQuantize(dev, recipe, .swiglu, 128, 512, 511, 1024, false, false));
        try std.testing.expectError(error.HiddenExceedsPadded, gemm.selectGemmGluQuantize(dev, recipe, .swiglu, 128, 512, 528, 1024, false, false));
    }
}

test "decode split tiles preserve residual and bias and require compact output" {
    const gemm = host.select.gemm;
    try std.testing.expect(gemm.ReduceEpilogue.residual.addsBias(16));
    try std.testing.expect(!gemm.ReduceEpilogue.residual.addsBias(0));
    for ([_]u32{ 90, 100, 120 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 96);
        try std.testing.expectError(error.UnsupportedShape, gemm.selectGemmFp8(dev, .fp8_rowwise, 4, 127, 128, 4096, false, false, false, false, false));
        const p = try gemm.selectGemmFp8(dev, .fp8_rowwise, 4, 120, 128, 4096, true, arch != 90, false, false, false);
        try std.testing.expect(p.has_reduce);
        try std.testing.expectEqual(gemm.decodeReduceKernelId(.fp8_rowwise, if (arch == 90) .bias else .residual), p.reduce_kernel_id);
        try std.testing.expectError(error.InvalidStride, gemm.validateStrides(p, 120, 128, 0));
        try std.testing.expectError(error.InvalidStride, gemm.validateStrides(p, 120, 120, 128));
    }
}

test "Blackwell decode assigns whole tiles without allocating partials when possible" {
    const gemm = host.select.gemm;
    for ([_]u32{ 100, 120 }) |arch| {
        const p = try gemm.selectGemmFp8(DeviceInfo.synthetic(arch, 104), .mxfp8, 16, 12288, 12288, 4096, false, false, false, false, false);
        try std.testing.expectEqual(96, p.ctas);
        try std.testing.expect(!p.has_reduce);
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
    const plan = try host.select.gemm.selectGemmMxfp8QkRmsNormRope(dev, 128, 384, 1024, 128, false, false);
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
        const plan = gemm.selectGemmSm80(DeviceInfo.synthetic(80, 108), .gated, m, 264, 512);
        try std.testing.expectEqual(33, plan.launch.grid[0]);
        try std.testing.expectEqual(33, plan.tiles_n);
    }
}

test "SM89 Stream-K uses logical N for native and SM100 fallback tiling" {
    const gemm = host.select.gemm;
    for ([_]u32{ 89, 100 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 84);
        const p = try gemm.selectGemmFp8(dev, .fp8_block128_f32, 128, 960, 4096, 4096, false, false, false, false, false);
        const expected = try gemm.selectGemmFp8Sm89(dev, .block128, .store, false, arch == 89, 128, 960, 4096);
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
    const p = try gemm.selectGemmFp8(DeviceInfo.synthetic(100, 132), .fp8_rowwise, 512, 256, 256, 512, false, true, false, false, false);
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
        try std.testing.expectError(error.UnsupportedOnArch, gemm.selectGemmFp8(dev, .mxfp8, 8, 128, 128, 512, false, false, false, false, false));
        try std.testing.expectError(error.UnsupportedOnArch, gemm.selectGemmFp8Sm89(dev, .rowwise, .store, false, true, 8, 128, 512));
        try std.testing.expectError(error.UnsupportedOnArch, gemm.selectGemmGluQuantize(dev, .mxfp8, .swiglu, 8, 128, 128, 512, false, false));
        try std.testing.expectError(error.UnsupportedOnArch, gemm.selectGemmMxfp8QkRmsNormRope(dev, 8, 256, 512, 128, false, false));
    }
    try std.testing.expectError(error.UnsupportedScaling, gemm.selectGemmFp8Sm89(DeviceInfo.synthetic(89, 128), .mxfp8, .gated, false, true, 8, 128, 512));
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
    try std.testing.expectError(error.GridDimOverflow, host.select.gemm.selectGemmGluQuantize(dev, .mxfp8, .swiglu, 1 << 21, 65536, 32768, 128, false, false));
    for ([_]u32{ 89, 100, 120 }) |arch| {
        try std.testing.expectError(error.GridDimOverflow, host.select.gemm.selectGemmGluQuantize(DeviceInfo.synthetic(arch, 96), .mxfp8, .swiglu, 1 << 24, 1 << 24, 1 << 24, 128, false, false));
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
    const p89 = try gemm.selectGemmFp8(dev89, .fp8_rowwise, 4, 4092, 4096, 4096, false, false, false, false, false);
    try std.testing.expectEqual(gemm.ArchPath.sm89_tiled, p89.path);

    const dev90 = DeviceInfo.synthetic(90, 132);
    const p90 = try gemm.selectGemmFp8(dev90, .fp8_rowwise, 4, 4092, 4096, 4096, false, false, false, false, false);
    try std.testing.expectEqual(gemm.ArchPath.sm90_tiled, p90.path);

    const dev120 = DeviceInfo.synthetic(120, 170);
    const p120 = try gemm.selectGemmFp8(dev120, .mxfp8, 4, 4092, 4096, 4096, false, false, false, false, false);
    try std.testing.expectEqual(gemm.ArchPath.sm120_tiled, p120.path);

    // SM100 tiled rejects N%8!=0 when fp8_rowwise / bias / residual require 16-byte Chunk loads.
    const dev100 = DeviceInfo.synthetic(100, 148);
    try std.testing.expectError(error.UnsupportedShape, gemm.selectGemmFp8(dev100, .fp8_rowwise, 256, 4092, 4096, 4096, false, false, false, false, false));
    try std.testing.expectError(error.UnsupportedShape, gemm.selectGemmFp8(dev100, .mxfp8, 256, 4092, 4096, 4096, true, false, false, false, false));
    try std.testing.expectError(error.UnsupportedShape, gemm.selectGemmFp8(dev100, .mxfp8, 256, 4092, 4096, 4096, false, true, false, false, false));

    // SM120 split-K sets PDL so gemm_decode_reduce can overlap epilogue tail.
    const p_split = try gemm.selectGemmFp8(dev120, .mxfp8, 128 * 11, 4096, 4096, 4096, false, false, false, false, false);
    if (p_split.path == .sm120_split) {
        try std.testing.expect(p_split.launch.pdl);
    }

    // SM89 Stream-K uses non-blocking 2-slot workspace per CTA.
    const p_sk = try gemm.selectGemmFp8Sm89(dev89, .mxfp8, .store, false, true, 128, 1024, 4096);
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
        try std.testing.expectError(error.UnsupportedArch, act.selectGluQuantize(dev, .mxfp8, .swiglu, 128, 1024, 1024));
        try std.testing.expectError(error.UnsupportedArch, act.selectGluBwd(dev, .mxfp8_operands, .swiglu, 128, 1024));
    }
    for ([_]u32{ 89, 90, 100, 103, 120, 121 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 132);
        const g1 = try act.selectGluQuantize(dev, .fp8_rowwise, .swiglu, 128, 2048, 2048);
        try std.testing.expect(g1.second == null);
        try std.testing.expectEqual(@as(u32, 128), g1.launch.block[0]);
        const g_mid = try act.selectGluQuantize(dev, .fp8_rowwise, .geglu_tanh, 128, 4096, 4096);
        try std.testing.expect(g_mid.second == null);
        try std.testing.expectEqual(@as(u32, 256), g_mid.launch.block[0]);
        const g_wide_swi = try act.selectGluQuantize(dev, .fp8_rowwise, .swiglu, 128, 8192, 8192);
        try std.testing.expect(g_wide_swi.second == null);
        const g_wide_ge = try act.selectGluQuantize(dev, .fp8_rowwise, .geglu_tanh, 128, 8192, 8192);
        try std.testing.expect(g_wide_ge.second != null);
        _ = try act.selectGluBwd(dev, .mxfp8_operands, .swiglu, 128, 2048);
    }
}

test "Attention and QKV selector edge cases: SM120 QKV k-alignment, twoCtaHeadSplits, and scheduleEfficiency" {
    const attn = host.select.attn;
    const gemm = host.select.gemm;

    // SM120 QKV fused kernel requires k % 128 == 0; misaligned k falls back cleanly to composed path.
    const dev120 = DeviceInfo.synthetic(120, 170);
    const qkv_aligned = try gemm.selectGemmMxfp8QkRmsNormRope(dev120, 1024, 2048, 4096, 128, false, false);
    try std.testing.expect(qkv_aligned.fused);
    const qkv_unaligned = try gemm.selectGemmMxfp8QkRmsNormRope(dev120, 1024, 2048, 192, 128, false, false);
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
    const bwd_idx = try attn.selectAttnBwd(dev100, facts, attn.Window.unbounded);
    const bwd_info = host.select.types.attn_modules[bwd_idx].launch;
    const splits = attn.twoCtaHeadSplits(dev100, bwd_info, facts, attn.Window.unbounded);
    try std.testing.expect(splits >= 1 and splits <= facts.qhead_per_kvhead);

    // Direct selectAttnFwd / selectAttnBwd coverage across all SM generations including 103 and 121.
    for ([_]u32{ 80, 86, 89, 90, 100, 103, 120, 121 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 132);
        const f = attn.ShapeFacts.init(false, 2, 1024, 1024, 16, 4, 128, 1024, 1024);
        const fwd_i = try attn.selectAttnFwd(dev, f, .{ .left = -1, .right = 0 }, null);
        const bwd_i = try attn.selectAttnBwd(dev, f, .{ .left = -1, .right = 0 });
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
        const g_few = gemm.selectGemmSm80(dev, .store_bf16, 16, 4096, 4096);
        try std.testing.expectEqual(expect_pdl, g_few.launch.pdl);
        if (g_few.tail_n != 0) try std.testing.expectEqual(expect_pdl, g_few.tail_launch.pdl);

        const g_tiled = gemm.selectGemmSm80(dev, .store_bf16, 1024, 4096, 4096);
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
        const glu_mx = try act.selectGluQuantize(dev, .mxfp8, .swiglu, 128, 1024, 1024);
        try std.testing.expectEqual(expect_pdl, glu_mx.launch.pdl);

        const glu_b128 = try act.selectGluQuantize(dev, .fp8_block128_e8m0, .swiglu, 128, 1024, 1024);
        try std.testing.expectEqual(expect_pdl, glu_b128.launch.pdl);

        const glu_r1 = try act.selectGluQuantize(dev, .fp8_rowwise, .swiglu, 128, 2048, 2048);
        try std.testing.expect(glu_r1.second == null);
        try std.testing.expectEqual(expect_pdl, glu_r1.launch.pdl);

        const glu_r2 = try act.selectGluQuantize(dev, .fp8_rowwise, .geglu_tanh, 128, 8192, 8192);
        try std.testing.expectEqual(expect_pdl, glu_r2.launch.pdl);
        try std.testing.expectEqual(expect_pdl, glu_r2.second.?.launch.pdl);

        // GLU backward (mxfp8_operands and bf16)
        const gb_mx = try act.selectGluBwd(dev, .mxfp8_operands, .swiglu, 128, 1024);
        try std.testing.expectEqual(expect_pdl, gb_mx.launch.pdl);

        const gb_bf16 = try act.selectGluBwd(dev, .bf16, .swiglu, 128, 1024);
        try std.testing.expectEqual(expect_pdl, gb_bf16.launch.pdl);

        // FP8 GEMM (tiled, decode, split, and SM89 direct/fallback)
        const recipe: gemm.Recipe = if (arch == 90) .fp8_block128_e8m0 else .mxfp8;
        const p_tiled = try gemm.selectGemmFp8(dev, recipe, 1024, 4096, 4096, 4096, false, false, false, false, false);
        try std.testing.expectEqual(expect_pdl, p_tiled.launch.pdl);
        if (p_tiled.sm89_plan) |sp| {
            try std.testing.expectEqual(expect_pdl, sp.launch.pdl);
            if (sp.tail_n != 0) try std.testing.expectEqual(expect_pdl, sp.tail_launch.pdl);
        }

        const p_decode = try gemm.selectGemmFp8(dev, recipe, 16, 4096, 4096, 4096, false, false, false, false, false);
        try std.testing.expectEqual(expect_pdl, p_decode.launch.pdl);
        if (p_decode.sm89_plan) |sp| {
            try std.testing.expectEqual(expect_pdl, sp.launch.pdl);
            if (sp.tail_n != 0) try std.testing.expectEqual(expect_pdl, sp.tail_launch.pdl);
        }

        const p_split = try gemm.selectGemmFp8(dev, recipe, 128 * 11, 4096, 4096, 4096, false, false, false, false, false);
        try std.testing.expectEqual(expect_pdl, p_split.launch.pdl);
        if (p_split.sm89_plan) |sp| {
            try std.testing.expectEqual(expect_pdl, sp.launch.pdl);
            if (sp.tail_n != 0) try std.testing.expectEqual(expect_pdl, sp.tail_launch.pdl);
        }

        // Direct SM89-family GEMM selector (compiled for SM89/SM90/SM100/SM120)
        const s89 = try gemm.selectGemmFp8Sm89(dev, .block128, .store, false, true, 1024, 4096, 4096);
        try std.testing.expectEqual(expect_pdl, s89.launch.pdl);
        if (s89.tail_n != 0) try std.testing.expectEqual(expect_pdl, s89.tail_launch.pdl);

        // Fused and composed GEMM + GLU quantize
        const glu_fused = try gemm.selectGemmGluQuantize(dev, recipe, .swiglu, 1024, 4096, 4096, 4096, false, false);
        try std.testing.expectEqual(expect_pdl, glu_fused.launch.pdl);
        if (glu_fused.sm89_plan) |sp| {
            try std.testing.expectEqual(expect_pdl, sp.launch.pdl);
            if (sp.tail_n != 0) try std.testing.expectEqual(expect_pdl, sp.tail_launch.pdl);
        }

        const glu_comp = try gemm.selectGemmGluQuantize(dev, recipe, .swiglu, 1024, 512, 400, 1024, false, false);
        try std.testing.expect(!glu_comp.fused);
        try std.testing.expectEqual(expect_pdl, glu_comp.launch.pdl);
        try std.testing.expectEqual(expect_pdl, glu_comp.mm_plan.?.launch.pdl);

        // Fused and composed GEMM MXFP8 + QK RMSNorm RoPE
        if (arch != 90) {
            const qkv_fused = try gemm.selectGemmMxfp8QkRmsNormRope(dev, 1024, 2048, 4096, 128, false, false);
            try std.testing.expect(qkv_fused.fused);
            try std.testing.expectEqual(expect_pdl, qkv_fused.launch.pdl);
            if (qkv_fused.sm89_plan) |sp| {
                try std.testing.expectEqual(expect_pdl, sp.launch.pdl);
                if (sp.tail_n != 0) try std.testing.expectEqual(expect_pdl, sp.tail_launch.pdl);
            }
            const qkv_comp = try gemm.selectGemmMxfp8QkRmsNormRope(dev, 1024, 384, 192, 128, false, false);
            try std.testing.expect(!qkv_comp.fused);
            try std.testing.expectEqual(expect_pdl, qkv_comp.launch.pdl);
            try std.testing.expectEqual(expect_pdl, qkv_comp.mm_plan.?.launch.pdl);
        }
    }

    // SM100 plain fp8_block128_f32 fallback uses the SM89 tiled kernel compiled for sm_100 with PDL.
    const dev100 = DeviceInfo.synthetic(100, 148);
    const sm100_b128_f32 = try gemm.selectGemmFp8(dev100, .fp8_block128_f32, 1024, 4096, 4096, 4096, false, false, false, false, false);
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
