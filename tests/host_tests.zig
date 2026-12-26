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
        const prefixes = comptime canonicalCasePrefixes(entry.name);
        for (op_cases) |c| {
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
    const GluOp = host.launch.glu.glu_quantize;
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
                for (std.enums.values(host.select.glu.GluFormat)) |fmt| {
                    for (std.enums.values(host.select.glu.GluAct)) |act| {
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

/// Exact formula mirror of `gemm_bf16_sm80.rasterPosition` and `gemm_fp8_sm89.Gemm(...).Problem.tileAt`.
fn sm80Sm89SerpentineTile(
    panel: u32,
    by_columns: bool,
    tile: u32,
    tiles_m: u32,
    tiles_n: u32,
) struct { row_tile: u32, column_tile: u32 } {
    if (!by_columns) {
        const panel_idx = tile / (panel * tiles_n);
        const first = panel_idx * panel;
        const height = @min(panel, tiles_m - first);
        const within = tile - first * tiles_n;
        const col = within / height;
        const column_tile = if ((panel_idx & 1) == 1) tiles_n - 1 - col else col;
        return .{ .row_tile = first + within % height, .column_tile = column_tile };
    }
    const panel_idx = tile / (panel * tiles_m);
    const first = panel_idx * panel;
    const width = @min(panel, tiles_n - first);
    const within = tile - first * tiles_m;
    const row = within / width;
    const row_tile = if ((panel_idx & 1) == 1) tiles_m - 1 - row else row;
    return .{ .row_tile = row_tile, .column_tile = first + within % width };
}

test "SM80/SM89 serpentine raster tile mapping is a bijection across odd/non-divisible grids" {
    const alloc = std.testing.allocator;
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
            var panel: u32 = 1;
            while (panel <= 32) : (panel += 1) {
                @memset(seen, false);
                var idx: u32 = 0;
                while (idx < total) : (idx += 1) {
                    const pos = sm80Sm89SerpentineTile(panel, by_col, idx, tm, tn);
                    try std.testing.expect(pos.row_tile < tm);
                    try std.testing.expect(pos.column_tile < tn);
                    const flat = pos.row_tile * tn + pos.column_tile;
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
                                const p = sel.selectGemmFp8Sm89(dev, scaling, kind, fast, true, m, n, k);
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

fn sm120RasterPosition(
    panel: u32,
    by_columns: bool,
    tile: u32,
    tiles_m: u32,
    tiles_n: u32,
) struct { row_tile: u32, column_tile: u32 } {
    if (!by_columns) {
        const p = @max(@as(u32, 1), @min(panel, tiles_m));
        const panel_idx = tile / (p * tiles_n);
        const first = panel_idx * p;
        const height = @min(p, tiles_m - first);
        const within = tile - first * tiles_n;
        const col = within / height;
        const column_tile = if (panel_idx & 1 == 1) tiles_n - 1 - col else col;
        return .{ .row_tile = first + within % height, .column_tile = column_tile };
    }
    const p = @max(@as(u32, 1), @min(panel, tiles_n));
    const panel_idx = tile / (p * tiles_m);
    const first = panel_idx * p;
    const width = @min(p, tiles_n - first);
    const within = tile - first * tiles_m;
    const row = within / width;
    const row_tile = if (panel_idx & 1 == 1) tiles_m - 1 - row else row;
    return .{ .row_tile = row_tile, .column_tile = first + within % width };
}

test "sm120 gemm rasterPosition bijection, serpentine order, and split-K coverage" {
    const alloc = std.testing.allocator;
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
                        const pos = sm120RasterPosition(panel, by_col, cta, tm, tn);
                        try std.testing.expect(pos.row_tile < tm);
                        try std.testing.expect(pos.column_tile < tn);
                        const idx = pos.row_tile * tn + pos.column_tile;
                        try std.testing.expect(!seen[idx]);
                        seen[idx] = true;
                    }
                    for (seen[0..total]) |visited| try std.testing.expect(visited);

                    // Serpentine direction check on first two panels when both exist.
                    const eff_p = @max(@as(u32, 1), @min(panel, if (by_col) tn else tm));
                    if (!by_col and eff_p < tm and tn >= 2) {
                        const p0_start = sm120RasterPosition(panel, false, 0, tm, tn);
                        const p1_start = sm120RasterPosition(panel, false, eff_p * tn, tm, tn);
                        try std.testing.expectEqual(@as(u32, 0), p0_start.column_tile);
                        try std.testing.expectEqual(tn - 1, p1_start.column_tile);
                    }
                    if (by_col and eff_p < tn and tm >= 2) {
                        const p0_start = sm120RasterPosition(panel, true, 0, tm, tn);
                        const p1_start = sm120RasterPosition(panel, true, eff_p * tm, tm, tn);
                        try std.testing.expectEqual(@as(u32, 0), p0_start.row_tile);
                        try std.testing.expectEqual(tm - 1, p1_start.row_tile);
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
                                const pos = sm120RasterPosition(panel, by_col, cta, wb, tn);
                                try std.testing.expect(pos.row_tile < wb);
                                try std.testing.expect(pos.column_tile < tn);
                                const idx = pos.row_tile * tn + pos.column_tile;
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
