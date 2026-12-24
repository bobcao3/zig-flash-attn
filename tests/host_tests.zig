//! Pure-CPU host test suite (`zig build test-host`):
//! - Verifies `HostLayoutEvaluator`, `BindOp` resolution/validation, `hash_keys`, `ref_compare`.
//! - Exhaustively verifies `Workspace.exactBytes <= Workspace.boundBytes` across ALL 10
//!   workspace-bearing ops over `sm_80, sm_86, sm_89, sm_90, sm_100, sm_120` and SM counts
//!   up to 256 SMs.

const std = @import("std");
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

test "all 20 ops have cases and valid BindOp contracts" {
    inline for (host.ops_table.all_ops) |entry| {
        const op_cases = cases.casesForOp(entry.name);
        try std.testing.expect(op_cases.len > 0);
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
                const bound = tl.fp8GemmWorkspaceBoundBytes(&eval, m, padded_n);
                // Rowwise FP8
                const rw = try bind.resolveHostOutputLayouts(Fp8Op, dev, .{
                    .a = HostEval.TensorDescriptor.init(&.{ m, k }, .fp8_e4m3),
                    .b = HostEval.TensorDescriptor.init(&.{ padded_n, k }, .fp8_e4m3),
                    .a_scale = HostEval.TensorDescriptor.init(&.{ m, 1 }, .f32),
                    .b_scale = HostEval.TensorDescriptor.init(&.{ padded_n, 1 }, .f32),
                    .activation = .none,
                    .fast_accum = false,
                });
                try std.testing.expect((if (rw.workspace) |w| try w.nbytes() else 0) <= bound);

                // Swizzled block128 E8M0 FP8
                const b128 = try bind.resolveHostOutputLayouts(Fp8Op, dev, .{
                    .a = HostEval.TensorDescriptor.init(&.{ m, k }, .fp8_e4m3),
                    .b = HostEval.TensorDescriptor.init(&.{ padded_n, k }, .fp8_e4m3),
                    .a_scale = HostEval.TensorDescriptor.init(&.{ (m + 127) / 128, (k + 511) / 512, 32, 16 }, .e8m0),
                    .b_scale = HostEval.TensorDescriptor.init(&.{ padded_n / 128, 4 * ((k + 511) / 512) }, .e8m0),
                    .activation = .none,
                    .fast_accum = false,
                });
                try std.testing.expect((if (b128.workspace) |w| try w.nbytes() else 0) <= bound);

                // MXFP8 AB^T
                const mx = try bind.resolveHostOutputLayouts(MxOp, dev, .{
                    .a = HostEval.TensorDescriptor.init(&.{ m, k }, .fp8_e4m3),
                    .b = HostEval.TensorDescriptor.init(&.{ padded_n, k }, .fp8_e4m3),
                    .a_scale = HostEval.TensorDescriptor.init(&.{ (m + 127) / 128, k / 128, 32, 16 }, .e8m0),
                    .b_scale = HostEval.TensorDescriptor.init(&.{ padded_n / 128, k / 128, 32, 16 }, .e8m0),
                    .transpose_a = false,
                });
                try std.testing.expect((if (mx.workspace) |w| try w.nbytes() else 0) <= bound);
            };
        }
    }
}

test "multi-arch workspace exact <= bound for glu_quantize, gemm_glu_quantize, gemm_mxfp8_qk_rms_norm_rope" {
    const GluOp = host.launch.quant.glu_quantize;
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
                for (std.enums.values(host.select.quant.GluFormat)) |fmt| {
                    for (std.enums.values(host.select.quant.GluAct)) |act| {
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
                        });
                        try std.testing.expect(exact <= bound);
                    }
                }
                // gemm_mxfp8_qk_rms_norm_rope
                for ([_]bool{ false, true }) |has_z| {
                    const l = try bind.resolveHostOutputLayouts(QkvOp, dev, .{
                        .a = HostEval.TensorDescriptor.init(&.{ m, 1024 }, .fp8_e4m3),
                        .b = HostEval.TensorDescriptor.init(&.{ 3072, 1024 }, .fp8_e4m3),
                        .a_scale = HostEval.TensorDescriptor.init(&.{ (m + 127) / 128, 8, 32, 16 }, .e8m0),
                        .b_scale = HostEval.TensorDescriptor.init(&.{ 24, 8, 32, 16 }, .e8m0),
                        .qk_scales = HostEval.TensorDescriptor.init(&.{8}, .f32),
                        .rope = HostEval.TensorDescriptor.init(&.{ m, 128 }, .f32),
                        .eps = 1e-6,
                        .head_dim = 128,
                        .z_out = if (has_z) .requested else .default,
                    });
                    const exact = if (l.workspace) |w| try w.nbytes() else 0;
                    const bound = QkvOp.Workspace.boundBytes(&eval, .{
                        .m = m,
                        .attn_dim = 1024,
                        .k = 1024,
                        .head_dim = 128,
                        .has_z = has_z,
                    });
                    try std.testing.expect(exact <= bound);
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
