//! Pure-CPU host test suite (`zig build test-host`):
//! - Verifies `HostLayoutEvaluator`, `BindOp` resolution/validation, `hash_keys`, `ref_compare`.
//! - Exhaustively verifies `Workspace.exactBytes <= Workspace.boundBytes` across ALL 10
//!   workspace-bearing ops over `sm_80, sm_86, sm_89, sm_90, sm_100, sm_120` and SM counts
//!   up to 256 SMs.

const std = @import("std");
const configs = @import("configs");
const host = @import("host");
const tl = host.layout;
const bind = host.bind;
const DeviceInfo = tl.DeviceInfo;
const HostEval = tl.HostLayoutEvaluator;

const hash_keys = @import("hash_keys.zig");
const ref_compare = @import("ref_compare.zig");
const cases = @import("cases_index");

const test_arches = [_]u32{ 80, 86, 89, 90, 100, 120 };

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
    const fp8 = @import("hw_base").fp8;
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
                    const out_word = fp8.preshiftE4m3x4(word, shift);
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

test "all registered ops have valid cases, tolerances, unique IDs, and filter routing" {
    @setEvalBranchQuota(100_000);
    const alloc = std.testing.allocator;
    var seen_ids: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_ids.deinit(alloc);

    inline for (host.all_ops) |entry| {
        const op_cases = cases.casesForOp(entry.name);
        try std.testing.expect(op_cases.len > 0);
        var bench_count: usize = 0;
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
            try std.testing.expectEqualStrings(entry.name, cases.catalog.owner(c.id) orelse "");
            if (c.dynamic_group) |dg| {
                try std.testing.expectEqualStrings(entry.name, cases.catalog.owner(dg) orelse "");
            }
        }
        try std.testing.expect(bench_count > 0);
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

test "configs.tile_order.serpentineTile is a bijection across odd/non-divisible grids" {
    const alloc = std.testing.allocator;
    const raster = configs.tile_order;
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

test "RoPE width follows the flattened row count for partial and batched angles" {
    const dev = DeviceInfo.synthetic(89, 96);
    const plan = try host.ops.gemm.selection.selectGemmMxfp8QkRmsNormRope(dev, 128, 384, 1024, 128, false, false, unlimited_ws);
    try std.testing.expect(!plan.fused);
    try std.testing.expectError(error.InvalidAttnDimAlignment, host.ops.norm.selection.selectQkRmsNormRope(dev, 128, 128, 320));
    const width = host.ops.norm.selection.ropeWidth;
    try std.testing.expectEqual(64, try width(10 * 32 * 2, 10, 128));
    try std.testing.expectEqual(128, try width(2 * 5 * 64 * 2, 2 * 5, 128));
    try std.testing.expectError(error.InvalidRopeShape, width(99, 10, 128));
    try std.testing.expectError(error.InvalidRopeWidth, width(630, 10, 128));
    try std.testing.expectError(error.InvalidRopeWidth, width(1300, 10, 128));
}

test "barrier parity masks wrapped producer and consumer phases" {
    const parity = @import("mbarrier").phaseParity;
    for ([_]u32{ 0, 1, 2, 3, 0x8000_0000, 0xffff_ffff }) |phase| {
        try std.testing.expectEqual(phase % 2, parity(phase));
        try std.testing.expectEqual(1 - phase % 2, parity(~phase));
    }
}

test "CUDA driver layout matches the C ABI" {
    const driver = host.runtime.driver;
    try std.testing.expectEqual(8, @alignOf(driver.CUlaunchAttribute));
    try std.testing.expectEqual(8, @offsetOf(driver.CUlaunchAttribute, "value"));
    try std.testing.expectEqual(128, @sizeOf(driver.CUtensorMap));
    try std.testing.expectEqual(64, @alignOf(driver.CUtensorMap));
}

test "linear chunk counts validate in u64 before grid narrowing" {
    const dev = DeviceInfo.synthetic(89, 128);
    const quant = host.ops.quantize.selection;
    try std.testing.expectEqual(1 << 24, try quant.chunkGrid(std.math.maxInt(u32), 256));
    try std.testing.expectError(error.GridDimOverflow, quant.chunkGrid(1 << 32, 256));
    try std.testing.expectError(error.GridDimOverflow, quant.selectQuantizeMxfp8(dev, .row, .bf16, 1, 1 << 20, 1 << 16));
    try std.testing.expectError(error.GridDimOverflow, host.ops.gemm.selection.selectGemmGluQuantize(dev, .mxfp8, .swiglu, 1 << 21, 65536, 32768, 128, false, false, unlimited_ws));
    for ([_]u32{ 89, 100, 120 }) |arch| {
        try std.testing.expectError(error.GridDimOverflow, host.ops.gemm.selection.selectGemmGluQuantize(DeviceInfo.synthetic(arch, 96), .mxfp8, .swiglu, 1 << 24, 1 << 24, 1 << 24, 128, false, false, unlimited_ws));
    }
    try std.testing.expectError(error.GridDimOverflow, host.ops.gemm.gemm_glu_quantize.Workspace.exactBytes(dev, .{
        .format = host.ops.gemm.selection.Fp8Format.mxfp8,
        .activation = host.ops.gemm.selection.GluActivation.swiglu,
        .m = 1 << 21,
        .half = 65536,
        .hidden = 32768,
        .k = 128,
        .has_z = false,
        .fast_accum = false,
    }));
    try std.testing.expectError(error.GridDimOverflow, host.ops.norm.selection.selectQkRmsNormRope(dev, 128, 1 << 24, 4096));
}

test "unaligned N%8!=0 falls back to tiled on SM89/SM90/SM120 and is rejected on SM100" {
    const gemm = host.ops.gemm.selection;

    const dev89 = DeviceInfo.synthetic(89, 142);
    const p89 = try gemm.selectGemmFp8(dev89, .fp8_rowwise, 4, 4092, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(gemm.ArchPath.sm89_tiled, p89.path);

    const dev90 = DeviceInfo.synthetic(90, 132);
    const p90 = try gemm.selectGemmFp8(dev90, .fp8_rowwise, 4, 4092, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(gemm.ArchPath.sm90_tiled, p90.path);

    const dev120 = DeviceInfo.synthetic(120, 170);
    const p120 = try gemm.selectGemmFp8(dev120, .mxfp8, 4, 4092, 4096, 4096, false, false, false, false, false, unlimited_ws);
    try std.testing.expectEqual(gemm.ArchPath.sm120_tiled, p120.path);

    const dev100 = DeviceInfo.synthetic(100, 148);
    try std.testing.expectError(error.UnsupportedShape, gemm.selectGemmFp8(dev100, .fp8_rowwise, 256, 4092, 4096, 4096, false, false, false, false, false, unlimited_ws));
    try std.testing.expectError(error.UnsupportedShape, gemm.selectGemmFp8(dev100, .mxfp8, 256, 4092, 4096, 4096, true, false, false, false, false, unlimited_ws));
    try std.testing.expectError(error.UnsupportedShape, gemm.selectGemmFp8(dev100, .mxfp8, 256, 4092, 4096, 4096, false, true, false, false, false, unlimited_ws));
}

test "SmGen resource table models SM80-SM121 generations distinctly and accurately" {
    const dt = host.runtime.device_table;
    try std.testing.expectEqual(@as(?dt.SmGen, null), dt.SmGen.fromSmArch(75));
    try std.testing.expectEqual(@as(?dt.SmGen, .sm80), dt.SmGen.fromSmArch(80));
    try std.testing.expectEqual(@as(?dt.SmGen, .sm86), dt.SmGen.fromSmArch(86));
    try std.testing.expectEqual(@as(?dt.SmGen, .sm86), dt.SmGen.fromSmArch(87));
    try std.testing.expectEqual(@as(?dt.SmGen, .sm89), dt.SmGen.fromSmArch(89));
    try std.testing.expectEqual(@as(?dt.SmGen, .sm90), dt.SmGen.fromSmArch(90));
    try std.testing.expectEqual(@as(?dt.SmGen, .sm100), dt.SmGen.fromSmArch(100));
    try std.testing.expectEqual(@as(?dt.SmGen, .sm100), dt.SmGen.fromSmArch(103));
    try std.testing.expectEqual(@as(?dt.SmGen, .sm120), dt.SmGen.fromSmArch(120));
    try std.testing.expectEqual(@as(?dt.SmGen, .sm120), dt.SmGen.fromSmArch(121));

    for (std.enums.values(dt.SmGen)) |gen| {
        const res = gen.resources();
        try std.testing.expect(res.smem_per_sm > res.smem_optin);
        try std.testing.expectEqual(res.max_warps_per_sm * 32, res.max_threads_per_sm);
    }

    // Datacenter Blackwell (SM100/103) vs workstation Blackwell (SM120/121) must stay distinct.
    const r100 = dt.SmGen.sm100.resources();
    const r120 = dt.SmGen.sm120.resources();
    try std.testing.expectEqual(@as(u32, 64), r100.max_warps_per_sm);
    try std.testing.expectEqual(@as(u32, 48), r120.max_warps_per_sm);
    try std.testing.expect(r100.has_tcgen05 and r100.has_f32x2);
    try std.testing.expect(!r120.has_tcgen05 and !r120.has_f32x2);
    try std.testing.expectEqual(dt.MemClass.hbm, r100.mem_class);
    try std.testing.expectEqual(dt.MemClass.gddr, r120.mem_class);
    try std.testing.expectEqual(@as(u32, 8), r100.maxCtasForThreads(256));
    try std.testing.expectEqual(@as(u32, 6), r120.maxCtasForThreads(256));
    try std.testing.expectEqual(@as(u32, 6), dt.SmGen.sm89.resources().maxCtasForThreads(256));
    try std.testing.expectEqual(@as(u32, 8), dt.SmGen.sm90.resources().maxCtasForThreads(256));

    // DeviceInfo.synthetic derives distinct smem_per_sm / optin / L2 / TMA from SmGen.
    const d86 = DeviceInfo.synthetic(86, 82);
    try std.testing.expectEqual(@as(u32, 6 * 1024 * 1024), d86.l2_cache_bytes);
    try std.testing.expect(!d86.has_tma);
    const d100 = DeviceInfo.synthetic(100, 148);
    try std.testing.expectEqual(@as(u32, 126 * 1024 * 1024), d100.l2_cache_bytes);
    try std.testing.expect(d100.max_shared_mem_per_sm > d100.max_shared_mem_optin);
    try std.testing.expect(d100.has_tma);
}

test "Attention and QKV selector edge cases: SM120 QKV k-alignment, twoCtaHeadSplits, and scheduleEfficiency" {
    const attn = host.ops.attn.selection;
    const gemm = host.ops.gemm.selection;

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
    const bwd_info = host.runtime.device_table.attn_modules[bwd_idx].launch;
    const splits = attn.twoCtaHeadSplits(dev100, bwd_info, facts, attn.Window.unbounded);
    try std.testing.expect(splits >= 1 and splits <= facts.qhead_per_kvhead);

    // Direct selectAttnFwd / selectAttnBwd coverage across all SM generations including 103 and 121.
    for ([_]u32{ 80, 86, 89, 90, 100, 103, 120, 121 }) |arch| {
        const dev = DeviceInfo.synthetic(arch, 132);
        const f = attn.ShapeFacts.init(false, 2, 1024, 1024, 16, 4, 128, 1024, 1024);
        const fwd_i = try attn.selectAttnFwd(dev, f, .{ .left = -1, .right = 0 }, null, unlimited_ws);
        const bwd_i = try attn.selectAttnBwd(dev, f, .{ .left = -1, .right = 0 }, unlimited_ws);
        try std.testing.expectEqual(dev.resources().?.attn_std_arch, host.runtime.device_table.attn_modules[fwd_i].launch.arch);
        try std.testing.expectEqual(dev.resources().?.attn_std_arch, host.runtime.device_table.attn_modules[bwd_i].launch.arch);
    }
}

test "pdl host parity across all op selectors" {
    const elem = host.ops.elementwise.selection;
    const norm = host.ops.norm.selection;
    const quant = host.ops.quantize.selection;
    const act = host.ops.activations.selection;
    const gemm = host.ops.gemm.selection;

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

        // Conv pixel shuffle / unshuffle (uniform + varlen, vec8 + scalar)
        const shuf_sel = host.ops.conv.shuffle;
        for ([_]shuf_sel.Direction{ .to_fine, .to_coarse }) |dir| {
            for ([_]u32{ 0, 128 }) |uw| {
                const p_vec = try shuf_sel.selectPixelShuffle(dev, dir, 8, 3, uw, 128 * 128 * 192, 0x1000, 0x2000);
                try std.testing.expectEqual(expect_pdl, p_vec.launch.pdl);
                const p_sca = try shuf_sel.selectPixelShuffle(dev, dir, 2, 3, uw, 32 * 32 * 12, 0x1000, 0x2000);
                try std.testing.expectEqual(expect_pdl, p_sca.launch.pdl);
            }
        }

        // Conv2d forward and backward
        const c2d_fwd = try host.ops.conv.conv2d.selectConv2d(dev, 3, .space_to_depth, .rows, .silu, true, false, 8192, 64, 1152, 1024);
        try std.testing.expectEqual(expect_pdl, c2d_fwd.launch.pdl);
        const c2d_bwd = try host.ops.conv.conv2d_bwd.selectBackward(dev, 3, .space_to_depth, .rows, 1152, 1024, 64);
        try std.testing.expectEqual(expect_pdl, c2d_bwd.weight_pack.launch.pdl);
        try std.testing.expectEqual(expect_pdl, c2d_bwd.grad_weight.launch.pdl);
        if (c2d_bwd.reduce) |red| try std.testing.expectEqual(expect_pdl, red.launch.pdl);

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
        const recipe: gemm.Fp8Format = if (arch == 90) .fp8_block128_e8m0 else .mxfp8;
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
        for ([_]gemm.GemmFp8Scaling{ .block128_f32, .block128_e8m0 }) |b128| {
            const s89 = try gemm.selectGemmFp8Sm89(dev, b128, .store, .none, false, true, 1024, 4096, 4096, unlimited_ws);
            try std.testing.expectEqual(expect_pdl, s89.launch.pdl);
            if (s89.tail_n != 0) try std.testing.expectEqual(expect_pdl, s89.tail_launch.pdl);
        }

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
    try std.testing.expectEqual(@as(i32, 4), host.runtime.driver.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION);
    try std.testing.expectEqual(@as(i32, 6), host.runtime.driver.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION);

    // FlashAttention manifest PDL parity: dense & varlen SM90/SM100 fwd enabled; SM80 fwd/bwd & SM120 fwd disabled.
    for (host.runtime.device_table.attn_modules) |m| {
        switch (m.source) {
            .flash_fwd_sm90, .flash_fwd_sm100, .flash_bwd_sm90 => try std.testing.expectEqual(@as(u32, 1), m.launch.pdl),
            .flash_fwd_sm80, .flash_bwd_sm80, .flash_fwd_sm120 => try std.testing.expectEqual(@as(u32, 0), m.launch.pdl),
            else => {},
        }
    }
}

test "cuda.workspace explicit cuBLAS-style registry: default 0 B, per-device & per-stream precedence, validation" {
    const ws = host.runtime.workspace;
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
    const gemm = host.ops.gemm.selection;
    const act = host.ops.activations.selection;
    const attn = host.ops.attn.selection;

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
            for ([_]gemm.GemmFp8Scaling{ .rowwise, .block128_f32, .block128_e8m0, .mxfp8 }) |scaling| {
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
        const recipe: gemm.Fp8Format = if (arch == 90) .fp8_block128_e8m0 else .mxfp8;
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
            const info = host.runtime.device_table.attn_modules[mod_idx].launch;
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
        const vl_ws0 = attn.computeFwdWorkspace(dev, host.runtime.device_table.attn_modules[vl_mod0].launch, vl_facts, attn.Window.unbounded, 1, 0);
        try std.testing.expectEqual(@as(u64, 0), vl_ws0.total_bytes);
        try std.testing.expect(!vl_ws0.has_sched_meta);
    }
    try std.testing.expect(attn_unlocked_split_kv);

    // SM90 attn_fwd dynamic scheduler requires >= 256 B semaphore.
    const dev90 = DeviceInfo.synthetic(90, 132);
    const sm90_facts = attn.ShapeFacts.init(false, 2, 1024, 1024, 16, 4, 128, 1024, 1024);
    try std.testing.expectError(error.WorkspaceRequired, attn.selectAttnFwd(dev90, sm90_facts, attn.Window.unbounded, null, 0));
    const sm90_mod = try attn.selectAttnFwd(dev90, sm90_facts, attn.Window.unbounded, null, 256);
    const sm90_ws = attn.computeFwdWorkspace(dev90, host.runtime.device_table.attn_modules[sm90_mod].launch, sm90_facts, attn.Window.unbounded, 1, 256);
    try std.testing.expectEqual(@as(u64, 256), sm90_ws.total_bytes);
}

test "each device kernel has one typed slot, matching host ABI, and matching launch metadata" {
    @setEvalBranchQuota(80_000_000);
    const ops_index = host.ops;
    std.testing.refAllDecls(ops_index);
    const dm = configs.device_module;
    comptime {
        configs.catalog.validateFamilies();
        dm.validate(configs.catalog.catalog_modules);
    }
    const kernels = host.runtime.device_table.device_kernels;
    comptime var id: usize = 0;
    comptime for (dm.modules, 0..) |m, mi| {
        if (m.kernels.len > 16) @compileError("device module exceeds 16 entries");
        for (m.kernels) |k| {
            const s = dm.slot(k.Key);
            if (@backingInt(s) != id) @compileError("typed slot ID mismatch");
            if (dm.HostArgsOf(@TypeOf(s)) != configs.kernel_abi.HostArgs(k.KernelAbi)) @compileError("typed slot host ABI mismatch");
            if (kernels[id].module_idx != mi) @compileError("slot module index mismatch");
            if (!std.mem.eql(u8, k.Key.symbol, kernels[id].name)) @compileError("slot symbol mismatch");
            if (!std.meta.eql(k.launch, kernels[id].launch)) @compileError("slot launch metadata mismatch");
            id += 1;
        }
    };
    try std.testing.expectEqual(kernels.len, id);
    inline for (host.bindings) |entry| _ = bind.BindOp("zfa", entry.name, entry.Op);
}

test "catalog.needs traverses family dependencies transitively" {
    const SyntheticFamily = struct { name: []const u8, family_deps: []const []const u8 };
    const synthetic = [_]SyntheticFamily{
        .{ .name = "top", .family_deps = &.{"mid"} },
        .{ .name = "mid", .family_deps = &.{"leaf"} },
        .{ .name = "leaf", .family_deps = &.{} },
        .{ .name = "unrelated", .family_deps = &.{} },
    };
    try std.testing.expect(configs.catalog.familyNeedsIn(synthetic, "top", "top"));
    try std.testing.expect(configs.catalog.familyNeedsIn(synthetic, "top", "mid"));
    try std.testing.expect(configs.catalog.familyNeedsIn(synthetic, "top", "leaf"));
    try std.testing.expect(!configs.catalog.familyNeedsIn(synthetic, "top", "unrelated"));
    try std.testing.expect(!configs.catalog.familyNeedsIn(synthetic, "mid", "top"));

    const gemm_op = configs.catalog.OpBuildInfo{ .name = "gemm_bf16", .family = "gemm" };
    const moe_op = configs.catalog.OpBuildInfo{ .name = "grouped_gemm_bf16", .family = "moe" };
    const act_op = configs.catalog.OpBuildInfo{ .name = "glu_quantize", .family = "activations" };
    try std.testing.expect(configs.catalog.needs(gemm_op, "gemm"));
    try std.testing.expect(configs.catalog.needs(gemm_op, "quantize"));
    try std.testing.expect(configs.catalog.needs(moe_op, "activations"));
    try std.testing.expect(configs.catalog.needs(moe_op, "quantize"));
    try std.testing.expect(configs.catalog.needs(act_op, "quantize"));
    try std.testing.expect(!configs.catalog.needs(act_op, "gemm"));
    try std.testing.expect(!configs.catalog.needs(gemm_op, "attn"));
}

test "routing inverse, padding, repeated offsets and sorted weights" {
    const r: @import("cases_index").kc.Routing = .{ .tokens = 2, .experts = 3, .top_k = 2, .pattern = .tagged, .weights = .powers };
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

test "reference cache keys are deterministic and invalidate on comparison-extent changes" {
    const moe = host.ops.moe;
    const case = cases.moe.grouped_gemm_bf16_gated_cases[4];
    const key = @import("dump_json.zig").computeCaseRefCacheKey;
    var change = case;
    change.outputs.out.compare_rows = 1;
    const name = "grouped_gemm_bf16_gated";
    const prior = try key(moe.grouped_gemm_bf16_gated, name, case, std.testing.allocator);
    const repeat = try key(moe.grouped_gemm_bf16_gated, name, case, std.testing.allocator);
    const after = try key(moe.grouped_gemm_bf16_gated, name, change, std.testing.allocator);
    try std.testing.expectEqualStrings(&prior, &repeat);
    try std.testing.expect(!std.mem.eql(u8, &prior, &after));
}

test "kernel_abi projects native Zig pointers and unifies polymorphic host slots" {
    const ka = configs.kernel_abi;
    const dm = configs.device_module;
    const ew = configs.elementwise;
    const norm = configs.norm;
    const quant = configs.quantize;

    try std.testing.expect(ka.HostArgs(ew.Randn(f32)) == ka.HostArgs(ew.Randn(u16)));
    try std.testing.expect(ka.HostArgs(ew.Randn(u8)) == ew.RandnHost);
    try std.testing.expect(dm.Slots(ew.Randn(f32)) == dm.Slots(ew.Randn(u8)));
    try std.testing.expect(dm.Slots(ew.Randn(f32)) == dm.Slots(ew.RandnHost));
    try std.testing.expect(dm.Slots(quant.QuantizeColumn(u32, false)) == dm.Slots(quant.QuantizeColumn(u32, true)));

    const bf16_scales = @typeInfo(@FieldType(ka.DeviceParams(norm.RmsNorm(.{ .output = .bf16 })), "y_scales")).pointer;
    try std.testing.expect(bf16_scales.attrs.@"allowzero");
    try std.testing.expectEqual(u8, bf16_scales.child);

    const tw_scales = @typeInfo(@FieldType(ka.DeviceParams(norm.RmsNorm(.{ .output = .fp8_tensorwise })), "y_scales")).pointer;
    try std.testing.expect(!tw_scales.attrs.@"allowzero");
    try std.testing.expect(tw_scales.attrs.@"const");
    try std.testing.expectEqual(f32, tw_scales.child);

    const mx_scales = @typeInfo(@FieldType(ka.DeviceParams(norm.RmsNorm(.{ .output = .mxfp8 })), "y_scales")).pointer;
    try std.testing.expect(!mx_scales.attrs.@"allowzero");
    try std.testing.expect(!mx_scales.attrs.@"const");
    try std.testing.expectEqual(u8, mx_scales.child);

    const col_only = @typeInfo(@FieldType(ka.DeviceParams(quant.QuantizeColumn(u32, false)), "row_codes")).pointer;
    const dual = @typeInfo(@FieldType(ka.DeviceParams(quant.QuantizeColumn(u32, true)), "row_codes")).pointer;
    try std.testing.expect(col_only.attrs.@"allowzero");
    try std.testing.expect(!dual.attrs.@"allowzero");

    try std.testing.expectEqual(@as(u64, 8), ka.pointerAlign(norm.RmsNorm(.{ .output = .fp8_rowwise }), "y"));
    try std.testing.expectEqual(@as(u64, 16), ka.pointerAlign(norm.RmsNorm(.{ .output = .bf16 }), "y"));
    try std.testing.expectEqual(@as(u64, 8), ka.pointerAlign(configs.gemm.Reduce, "bias"));
    try std.testing.expectEqual(@as(u64, 8), ka.pointerAlign(configs.gemm.Sm120Split(.mxfp8), "partials"));
    try std.testing.expectEqual(@as(u64, 16), ka.pointerAlign(configs.moe.GroupedMxfp8(true), "out"));
    try std.testing.expectEqual(@as(u64, 4), ka.pointerAlign(quant.QuantizeBlock(u8), "scales"));
    try std.testing.expectEqual(@as(u64, 16), ka.pointerAlign(quant.QuantizeBlock(f32), "scales"));
}

test "registry manifest filtering accepts active modules, rejects stale ones, and allows unmanaged dirs" {
    const reg = host.runtime.registry;
    const ops_txt =
        \\# kernel module arch
        \\# options -Dsm=sm_89
        \\# targets axpby_sm80 sm_89
        \\axpby_bf16 axpby_sm80 80 64
        \\# targets gemm_fp8_sm100
        \\gemm_fp8_sm100_k gemm_fp8_sm100 100 128
        \\
    ;
    const kernels_txt =
        \\# name block_m
        \\flash_fwd_sm80_hd64 128
        \\
    ;
    try std.testing.expect(reg.opsManifestAllows(ops_txt, "axpby_sm80"));
    try std.testing.expect(!reg.opsManifestAllows(ops_txt, "gemm_fp8_sm100"));
    try std.testing.expect(!reg.opsManifestAllows(ops_txt, "unknown_mod"));
    try std.testing.expect(reg.kernelsManifestAllows(kernels_txt, "flash_fwd_sm80_hd64"));
    try std.testing.expect(!reg.kernelsManifestAllows(kernels_txt, "flash_fwd_sm120_hd64"));

    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Install-prefix layout (`<prefix>/ops.manifest`, `<prefix>/kernels.manifest`, `<prefix>/cubin/`).
    try tmp.dir.createDirPath(io, "prefix/cubin");
    try tmp.dir.writeFile(io, .{ .sub_path = "prefix/ops.manifest", .data = ops_txt });
    try tmp.dir.writeFile(io, .{ .sub_path = "prefix/kernels.manifest", .data = kernels_txt });
    const prefix_cubin = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/prefix/cubin", .{tmp.sub_path});
    defer std.testing.allocator.free(prefix_cubin);

    try reg.checkManifestAllowsPath(prefix_cubin, "axpby_sm80", false);
    try std.testing.expectError(error.CubinLoadFailed, reg.checkManifestAllowsPath(prefix_cubin, "gemm_fp8_sm100", false));
    try reg.checkManifestAllowsPath(prefix_cubin, "flash_fwd_sm80_hd64", true);
    try std.testing.expectError(error.CubinLoadFailed, reg.checkManifestAllowsPath(prefix_cubin, "flash_fwd_sm120_hd64", true));

    // Wheel layout (manifests inside `<cubin_dir>/`).
    try tmp.dir.createDirPath(io, "wheel");
    try tmp.dir.writeFile(io, .{ .sub_path = "wheel/ops.manifest", .data = ops_txt });
    const wheel_cubin = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/wheel", .{tmp.sub_path});
    defer std.testing.allocator.free(wheel_cubin);

    try reg.checkManifestAllowsPath(wheel_cubin, "axpby_sm80", false);
    try std.testing.expectError(error.CubinLoadFailed, reg.checkManifestAllowsPath(wheel_cubin, "gemm_fp8_sm100", false));
    // Attention manifest absent in `wheel/` -> attention domain remains unmanaged.
    try reg.checkManifestAllowsPath(wheel_cubin, "flash_fwd_sm120_hd64", true);

    // Unmanaged staging directory (no manifests in dir or parent).
    try tmp.dir.createDirPath(io, "staged");
    const staged_cubin = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/staged", .{tmp.sub_path});
    defer std.testing.allocator.free(staged_cubin);
    try reg.checkManifestAllowsPath(staged_cubin, "gemm_fp8_sm100", false);
    try reg.checkManifestAllowsPath(staged_cubin, "flash_fwd_sm120_hd64", true);
}

test "host boundary regressions: head-split bwd budget, swizzled scale alignment, gemm scale shape, rms_norm null scale, CPU randn tvmFfi, profiling registry" {
    const attn_sel = host.ops.attn.selection;
    const dev80 = DeviceInfo.synthetic(80, 108);
    const dev89 = DeviceInfo.synthetic(89, 142);
    const dev90 = DeviceInfo.synthetic(90, 132);

    const facts = attn_sel.ShapeFacts.init(false, 1, 2048, 2048, 8, 2, 64, 0, 0);
    const unbounded_idx = try attn_sel.selectAttnBwd(dev80, facts, attn_sel.Window.unbounded, std.math.maxInt(u64));
    const unbounded_info = host.runtime.device_table.attn_modules[unbounded_idx].launch;
    if (unbounded_info.head_split != 0 and unbounded_info.cluster_ctas <= 1) {
        const full_ws = attn_sel.computeBwdWorkspace(dev80, unbounded_info, facts, attn_sel.Window.unbounded, std.math.maxInt(u64));
        try std.testing.expect(full_ws.use_dkv_accum);
        const tight_budget = full_ws.total_bytes - 1;
        const fallback_idx = try attn_sel.selectAttnBwd(dev80, facts, attn_sel.Window.unbounded, tight_budget);
        const fallback_info = host.runtime.device_table.attn_modules[fallback_idx].launch;
        try std.testing.expect(fallback_info.head_split == 0 or fallback_info.cluster_ctas > 1);
    }

    var shape2 = [_]i64{ 128, 512 };
    var strides2 = [_]i64{ 512, 1 };
    var sc_shape = [_]i64{ 1, 1, 32, 16 };
    var sc_strides = [_]i64{ 512, 512, 16, 1 };
    const x_dl: tl.DLTensor = .{ .data = @ptrFromInt(0x10000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &shape2, .strides = &strides2, .byte_offset = 0 };
    const q_dl: tl.DLTensor = .{ .data = @ptrFromInt(0x20000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLFloat8_e4m3fn, .bits = 8, .lanes = 1 }, .shape = &shape2, .strides = &strides2, .byte_offset = 0 };
    const bad_e8m0_sc: tl.DLTensor = .{ .data = @ptrFromInt(0x30002), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 4, .dtype = .{ .code = tl.kDLFloat8_e8m0fnu, .bits = 8, .lanes = 1 }, .shape = &sc_shape, .strides = &sc_strides, .byte_offset = 0 };
    const bad_f32_sc: tl.DLTensor = .{ .data = @ptrFromInt(0x30004), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 4, .dtype = .{ .code = tl.kDLFloat, .bits = 32, .lanes = 1 }, .shape = &sc_shape, .strides = &sc_strides, .byte_offset = 0 };
    const env89: host.runtime.context.PlanEnv = .{ .dev = dev89 };
    try std.testing.expectError(error.AlignmentRequired, host.ops.quantize.quantize_fp8.plan(env89, .{
        .x = .{ .dl = &x_dl },
        .granularity = .block128,
        .scale_layout = .swizzled_128x4,
        .static_scale = null,
        .q_out = .{ .dl = &q_dl },
        .scale_out = .{ .dl = &bad_e8m0_sc },
        .amax_scratch = null,
    }));
    try std.testing.expectError(error.AlignmentRequired, host.ops.quantize.quantize_fp8.plan(env89, .{
        .x = .{ .dl = &x_dl },
        .granularity = .block128,
        .scale_layout = .swizzled_128x4,
        .static_scale = null,
        .q_out = .{ .dl = &q_dl },
        .scale_out = .{ .dl = &bad_f32_sc },
        .amax_scratch = null,
    }));

    const tensor = HostEval.TensorDescriptor.init;
    const bad_gemm_args: bind.OutputLayoutArgs(HostEval, host.ops.gemm.GemmFp8Params) = .{
        .a = tensor(&.{ 128, 512 }, .fp8_e4m3),
        .b = tensor(&.{ 256, 512 }, .fp8_e4m3),
        .a_scale = tensor(&.{ 1, 1, 32, 16 }, .e8m0),
        .b_scale = tensor(&.{1}, .e8m0),
        .activation = .none,
        .fast_accum = false,
    };
    try std.testing.expectError(error.InvalidScaleShape, bind.resolveHostOutputLayouts(host.ops.gemm.gemm_fp8, dev90, bad_gemm_args));
    try std.testing.expectError(error.InvalidScaleShape, bind.resolveHostOutputLayouts(host.ops.gemm.gemm_fp8, dev89, bad_gemm_args));

    var s1 = [_]i64{1};
    var st1 = [_]i64{1};
    const null_sc: tl.DLTensor = .{ .data = null, .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 1, .dtype = .{ .code = tl.kDLFloat, .bits = 32, .lanes = 1 }, .shape = &s1, .strides = &st1, .byte_offset = 0 };
    try std.testing.expectError(error.NullPointer, host.ops.norm.rms_norm.plan(env89, .{
        .x = .{ .dl = &x_dl },
        .weight = null,
        .a = 1.0,
        .eps = 1e-6,
        .fp8_scaling = .tensorwise,
        .fp8_scale_in = .{ .dl = &null_sc },
        .out = .{ .dl = &q_dl },
        .scales_out = null,
    }));

    const RandnBind = bind.BindOp("zfa", "randn", host.ops.elementwise.randn);
    var cpu_buf: [8]f32 = @splat(0.0);
    var cpu_shape = [_]i64{8};
    var cpu_strides = [_]i64{1};
    var cpu_dl: tl.DLTensor = .{
        .data = @ptrCast(&cpu_buf),
        .device = .{ .device_type = tl.kDLCPU, .device_id = 0 },
        .ndim = 1,
        .dtype = .{ .code = tl.kDLFloat, .bits = 32, .lanes = 1 },
        .shape = &cpu_shape,
        .strides = &cpu_strides,
        .byte_offset = 0,
    };
    var ffi_args = [_]bind.TVMFFIAny{
        .{ .type_index = bind.kTVMFFIDLTensorPtr, .zero_padding = 0, .payload = .{ .v_ptr = &cpu_dl } },
        .{ .type_index = bind.kTVMFFIInt, .zero_padding = 0, .payload = .{ .v_int64 = 12345 } },
        .{ .type_index = bind.kTVMFFIFloat, .zero_padding = 0, .payload = .{ .v_float64 = 0.0 } },
        .{ .type_index = bind.kTVMFFIFloat, .zero_padding = 0, .payload = .{ .v_float64 = 1.0 } },
    };
    var ffi_res: bind.TVMFFIAny = .{ .type_index = bind.kTVMFFINone, .zero_padding = 0, .payload = .{ .v_uint64 = 0 } };
    try std.testing.expectEqual(@as(c_int, 0), RandnBind.tvmFfi(null, &ffi_args, ffi_args.len, &ffi_res));
    var any_nonzero = false;
    for (cpu_buf) |v| {
        if (v != 0.0) any_nonzero = true;
    }
    try std.testing.expect(any_nonzero);

    const prof = host.runtime.profiling;
    try std.testing.expectError(error.InvalidDevice, prof.set(-1, 0x1000));
    try std.testing.expectError(error.AlignmentRequired, prof.set(0, 0x1008));
    try prof.set(0, 0x1000);
    try std.testing.expectEqual(@as(u64, 0x1000), prof.get(0));
    try prof.set(0, 0);
    try std.testing.expectEqual(@as(u64, 0), prof.get(0));

    // Explicit workspace contiguity and 16-byte alignment validation.
    var ws_shape = [_]i64{ 4, 64 };
    var ws_strided = [_]i64{ 128, 1 };
    var ws_contig = [_]i64{ 64, 1 };
    const strided_ws: tl.DLTensor = .{ .data = @ptrFromInt(0x40000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLUInt, .bits = 8, .lanes = 1 }, .shape = &ws_shape, .strides = &ws_strided, .byte_offset = 0 };
    const unaligned_ws: tl.DLTensor = .{ .data = @ptrFromInt(0x40008), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLUInt, .bits = 8, .lanes = 1 }, .shape = &ws_shape, .strides = &ws_contig, .byte_offset = 0 };
    const good_ws: tl.DLTensor = .{ .data = @ptrFromInt(0x40000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLUInt, .bits = 8, .lanes = 1 }, .shape = &ws_shape, .strides = &ws_contig, .byte_offset = 0 };
    try std.testing.expectError(error.ExpectedContiguous, host.runtime.workspace.validateExplicit(0, .{ .dl = &strided_ws }));
    try std.testing.expectError(error.AlignmentRequired, host.runtime.workspace.validateExplicit(0, .{ .dl = &unaligned_ws }));
    try std.testing.expectEqual(@as(u64, 0x40000), (try host.runtime.workspace.validateExplicit(0, .{ .dl = &good_ws })).ptr);

    // quantize_fp8 tile128 swizzled e8m0 only needs 1-byte alignment (QuantizeTile), not 4-byte QuantizeBlock alignment.
    var tile_sc_shape = [_]i64{ 1, 4 };
    var tile_sc_strides = [_]i64{ 4, 1 };
    const tile_e8m0_sc: tl.DLTensor = .{ .data = @ptrFromInt(0x30001), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLFloat8_e8m0fnu, .bits = 8, .lanes = 1 }, .shape = &tile_sc_shape, .strides = &tile_sc_strides, .byte_offset = 0 };
    try std.testing.expect((try host.ops.quantize.quantize_fp8.plan(env89, .{
        .x = .{ .dl = &x_dl },
        .granularity = .tile128,
        .scale_layout = .swizzled_128x4,
        .static_scale = null,
        .q_out = .{ .dl = &q_dl },
        .scale_out = .{ .dl = &tile_e8m0_sc },
        .amax_scratch = null,
    })) != null);

    // glu_quantize rejects strided rowwise scales and misaligned outputs.
    var glu_z_shape = [_]i64{ 128, 1024 };
    var glu_z_strides = [_]i64{ 1024, 1 };
    var glu_h_shape = [_]i64{ 128, 512 };
    var glu_h_strides = [_]i64{ 512, 1 };
    var row_sc_shape = [_]i64{ 128, 1 };
    var row_sc_strided = [_]i64{ 2, 1 };
    var row_sc_contig = [_]i64{ 1, 1 };
    const glu_z_dl: tl.DLTensor = .{ .data = @ptrFromInt(0x50000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &glu_z_shape, .strides = &glu_z_strides, .byte_offset = 0 };
    const glu_h_dl: tl.DLTensor = .{ .data = @ptrFromInt(0x60000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLFloat8_e4m3fn, .bits = 8, .lanes = 1 }, .shape = &glu_h_shape, .strides = &glu_h_strides, .byte_offset = 0 };
    const glu_h_unaligned: tl.DLTensor = .{ .data = @ptrFromInt(0x60008), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLFloat8_e4m3fn, .bits = 8, .lanes = 1 }, .shape = &glu_h_shape, .strides = &glu_h_strides, .byte_offset = 0 };
    const glu_sc_strided: tl.DLTensor = .{ .data = @ptrFromInt(0x70000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLFloat, .bits = 32, .lanes = 1 }, .shape = &row_sc_shape, .strides = &row_sc_strided, .byte_offset = 0 };
    const glu_sc_good: tl.DLTensor = .{ .data = @ptrFromInt(0x70000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLFloat, .bits = 32, .lanes = 1 }, .shape = &row_sc_shape, .strides = &row_sc_contig, .byte_offset = 0 };
    try std.testing.expectError(error.ExpectedContiguous, host.ops.activations.glu_quantize.plan(env89, .{
        .z = .{ .dl = &glu_z_dl },
        .format = .fp8_rowwise,
        .activation = .swiglu,
        .gate_first = true,
        .clamp_limit = 0.0,
        .hidden = @fromBackingInt(512),
        .h_out = .{ .dl = &glu_h_dl },
        .h_scale_out = .{ .dl = &glu_sc_strided },
        .workspace = null,
    }));
    try std.testing.expectError(error.AlignmentRequired, host.ops.activations.glu_quantize.plan(env89, .{
        .z = .{ .dl = &glu_z_dl },
        .format = .fp8_rowwise,
        .activation = .swiglu,
        .gate_first = true,
        .clamp_limit = 0.0,
        .hidden = @fromBackingInt(512),
        .h_out = .{ .dl = &glu_h_unaligned },
        .h_scale_out = .{ .dl = &glu_sc_good },
        .workspace = null,
    }));
    try std.testing.expectError(error.AlignmentRequired, host.ops.activations.glu_quantize.plan(env89, .{
        .z = .{ .dl = &glu_z_dl },
        .format = .fp8_block128_f32,
        .activation = .swiglu,
        .gate_first = true,
        .clamp_limit = 0.0,
        .hidden = @fromBackingInt(512),
        .h_out = .{ .dl = &glu_h_dl },
        .h_scale_out = .{ .dl = &bad_f32_sc },
        .workspace = null,
    }));

    // glu_bwd rejects misaligned dz.
    const dh_dl: tl.DLTensor = .{ .data = @ptrFromInt(0x80000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &glu_h_shape, .strides = &glu_h_strides, .byte_offset = 0 };
    const bad_dz_dl: tl.DLTensor = .{ .data = @ptrFromInt(0x90004), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &glu_z_shape, .strides = &glu_z_strides, .byte_offset = 0 };
    try std.testing.expectError(error.AlignmentRequired, host.ops.activations.glu_bwd.plan(env89, .{
        .dh = .{ .dl = &dh_dl },
        .z = .{ .dl = &glu_z_dl },
        .activation = .swiglu,
        .gate_first = true,
        .clamp_limit = 0.0,
        .dz = .{ .dl = &bad_dz_dl },
        .out_dz_fp8 = null,
        .out_dz_scale = null,
        .out_h = null,
    }));

    // gemm_bf16 rejects misaligned bias (8B for 16B Sm80Bf16) and non-packed 3D [4, 1, 512] strides.
    var bf_b_shape = [_]i64{ 512, 512 };
    var bf_b_strides = [_]i64{ 512, 1 };
    var bf_bias_shape = [_]i64{512};
    var bf_bias_strides = [_]i64{1};
    const bf_b_dl: tl.DLTensor = .{ .data = @ptrFromInt(0xa0000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &bf_b_shape, .strides = &bf_b_strides, .byte_offset = 0 };
    const bf_out_dl: tl.DLTensor = .{ .data = @ptrFromInt(0xb0000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &shape2, .strides = &strides2, .byte_offset = 0 };
    const bf_bad_bias: tl.DLTensor = .{ .data = @ptrFromInt(0xc0008), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 1, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &bf_bias_shape, .strides = &bf_bias_strides, .byte_offset = 0 };
    const env80: host.runtime.context.PlanEnv = .{ .dev = dev80 };
    try std.testing.expectError(error.AlignmentRequired, host.ops.gemm.gemm_bf16.plan(env80, .{
        .a = .{ .dl = &x_dl },
        .b = .{ .dl = &bf_b_dl },
        .b_up = null,
        .bias = .{ .dl = &bf_bad_bias },
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .out = .{ .dl = &bf_out_dl },
        .workspace = null,
    }));
    var bf_3d_shape = [_]i64{ 4, 1, 512 };
    var bf_3d_bad_strides = [_]i64{ 512, 1, 1 };
    var bf_3d_good_strides = [_]i64{ 512, 512, 1 };
    const bf_3d_bad_a: tl.DLTensor = .{ .data = @ptrFromInt(0xa4000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 3, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &bf_3d_shape, .strides = &bf_3d_bad_strides, .byte_offset = 0 };
    const bf_3d_out: tl.DLTensor = .{ .data = @ptrFromInt(0xb4000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 3, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &bf_3d_shape, .strides = &bf_3d_good_strides, .byte_offset = 0 };
    try std.testing.expectError(error.InvalidStride, host.ops.gemm.gemm_bf16.plan(env80, .{
        .a = .{ .dl = &bf_3d_bad_a },
        .b = .{ .dl = &bf_b_dl },
        .b_up = null,
        .bias = null,
        .bias_up = null,
        .residual = null,
        .activation = .none,
        .out = .{ .dl = &bf_3d_out },
        .workspace = null,
    }));
    try std.testing.expectEqual(@as(u64, 16), configs.kernel_abi.pointerAlign(configs.gemm.Sm90Glu(f32, false), "codes"));

    // GEMM runtime scale validation requires 16-byte alignment for 4D E8M0 scale atoms,
    // while 2D E8M0 block128 b_scale permits 1-byte alignment on SM89/SM90/SM120 and 4-byte on SM100.
    const bad_e8m0_atom4: tl.DLTensor = .{ .data = @ptrFromInt(0x30004), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 4, .dtype = .{ .code = tl.kDLFloat8_e8m0fnu, .bits = 8, .lanes = 1 }, .shape = &sc_shape, .strides = &sc_strides, .byte_offset = 0 };
    try std.testing.expectError(error.AlignmentRequired, host.ops.gemm.validateRuntimeScale(0, &bad_e8m0_atom4));
    const sm89_e8m0_plan = try host.ops.gemm.selection.selectGemmFp8Sm89(dev89, .block128_e8m0, .store, .none, false, true, 128, 256, 512, 0);
    try std.testing.expectEqual(@as(u64, 1), host.ops.gemm.requiredBScaleAlign(host.ops.gemm.selection.fromSm89(sm89_e8m0_plan, .fp8_block128_e8m0, false)));
    const dev100 = DeviceInfo.synthetic(100, 148);
    const sm100_e8m0_plan = try host.ops.gemm.selection.selectGemmFp8(dev100, .fp8_block128_e8m0, 128, 256, 256, 512, false, false, false, false, false, 0);
    try std.testing.expectEqual(@as(u64, 4), host.ops.gemm.requiredBScaleAlign(sm100_e8m0_plan));

    // Null input pointers are rejected even though @intFromPtr(null) == 0 is aligned.
    const null_glu_z: tl.DLTensor = .{ .data = null, .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &glu_z_shape, .strides = &glu_z_strides, .byte_offset = 0 };
    try std.testing.expectError(error.NullPointer, host.ops.activations.glu_quantize.plan(env89, .{
        .z = .{ .dl = &null_glu_z },
        .format = .fp8_rowwise,
        .activation = .swiglu,
        .gate_first = true,
        .clamp_limit = 0.0,
        .hidden = @fromBackingInt(512),
        .h_out = .{ .dl = &glu_h_dl },
        .h_scale_out = .{ .dl = &glu_sc_good },
        .workspace = null,
    }));

    // qk_rms_norm_rope rejects 2-byte aligned f32 qk_scales and 8-byte aligned z.
    var qk_z_shape = [_]i64{ 16, 384 };
    var qk_z_strides = [_]i64{ 384, 1 };
    var qk_q_shape = [_]i64{ 16, 128 };
    var qk_q_strides = [_]i64{ 128, 1 };
    var qk_kv_shape = [_]i64{ 16, 256 };
    var qk_kv_strides = [_]i64{ 256, 1 };
    var qk_rope_shape = [_]i64{ 16, 128 };
    var qk_rope_strides = [_]i64{ 128, 1 };
    const qk_z_dl: tl.DLTensor = .{ .data = @ptrFromInt(0xd0000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &qk_z_shape, .strides = &qk_z_strides, .byte_offset = 0 };
    const qk_bad_z_dl: tl.DLTensor = .{ .data = @ptrFromInt(0xd0008), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &qk_z_shape, .strides = &qk_z_strides, .byte_offset = 0 };
    const qk_q_dl: tl.DLTensor = .{ .data = @ptrFromInt(0xe0000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &qk_q_shape, .strides = &qk_q_strides, .byte_offset = 0 };
    const qk_kv_dl: tl.DLTensor = .{ .data = @ptrFromInt(0xf0000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLBfloat, .bits = 16, .lanes = 1 }, .shape = &qk_kv_shape, .strides = &qk_kv_strides, .byte_offset = 0 };
    const qk_rope_dl: tl.DLTensor = .{ .data = @ptrFromInt(0x100000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLFloat, .bits = 32, .lanes = 1 }, .shape = &qk_rope_shape, .strides = &qk_rope_strides, .byte_offset = 0 };
    const qk_bad_sc: tl.DLTensor = .{ .data = @ptrFromInt(0x110002), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 1, .dtype = .{ .code = tl.kDLFloat, .bits = 32, .lanes = 1 }, .shape = &s1, .strides = &st1, .byte_offset = 0 };
    const qk_good_sc: tl.DLTensor = .{ .data = @ptrFromInt(0x110000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 1, .dtype = .{ .code = tl.kDLFloat, .bits = 32, .lanes = 1 }, .shape = &s1, .strides = &st1, .byte_offset = 0 };
    try std.testing.expectError(error.AlignmentRequired, host.ops.norm.qk_rms_norm_rope.plan(env89, .{
        .z = .{ .dl = &qk_z_dl },
        .qk_scales = .{ .dl = &qk_bad_sc },
        .rope = .{ .dl = &qk_rope_dl },
        .eps = 1e-6,
        .head_dim = 128,
        .q_out = .{ .dl = &qk_q_dl },
        .kv_out = .{ .dl = &qk_kv_dl },
    }));
    try std.testing.expectError(error.UnalignedInput, host.ops.norm.qk_rms_norm_rope.plan(env89, .{
        .z = .{ .dl = &qk_bad_z_dl },
        .qk_scales = .{ .dl = &qk_good_sc },
        .rope = .{ .dl = &qk_rope_dl },
        .eps = 1e-6,
        .head_dim = 128,
        .q_out = .{ .dl = &qk_q_dl },
        .kv_out = .{ .dl = &qk_kv_dl },
    }));

    // Composed gemm_glu_quantize on SM100 enforces requiredBScaleAlign (16B for fp8_rowwise w1_scale).
    var fp8_a_shape = [_]i64{ 128, 512 };
    var fp8_a_strides = [_]i64{ 512, 1 };
    var fp8_w1_shape = [_]i64{ 512, 512 };
    var fp8_w1_strides = [_]i64{ 512, 1 };
    var fp8_h_shape = [_]i64{ 128, 256 };
    var fp8_h_strides = [_]i64{ 256, 1 };
    var fp8_as_shape = [_]i64{ 128, 1 };
    var fp8_ws_shape = [_]i64{ 512, 1 };
    const fp8_a_dl: tl.DLTensor = .{ .data = @ptrFromInt(0x120000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLFloat8_e4m3fn, .bits = 8, .lanes = 1 }, .shape = &fp8_a_shape, .strides = &fp8_a_strides, .byte_offset = 0 };
    const fp8_w1_dl: tl.DLTensor = .{ .data = @ptrFromInt(0x130000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLFloat8_e4m3fn, .bits = 8, .lanes = 1 }, .shape = &fp8_w1_shape, .strides = &fp8_w1_strides, .byte_offset = 0 };
    const fp8_as_dl: tl.DLTensor = .{ .data = @ptrFromInt(0x140000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLFloat, .bits = 32, .lanes = 1 }, .shape = &fp8_as_shape, .strides = &row_sc_contig, .byte_offset = 0 };
    const fp8_bad_ws_dl: tl.DLTensor = .{ .data = @ptrFromInt(0x150004), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLFloat, .bits = 32, .lanes = 1 }, .shape = &fp8_ws_shape, .strides = &row_sc_contig, .byte_offset = 0 };
    const fp8_h_dl: tl.DLTensor = .{ .data = @ptrFromInt(0x160000), .device = .{ .device_type = tl.kDLCUDA, .device_id = 0 }, .ndim = 2, .dtype = .{ .code = tl.kDLFloat8_e4m3fn, .bits = 8, .lanes = 1 }, .shape = &fp8_h_shape, .strides = &fp8_h_strides, .byte_offset = 0 };
    const env100: host.runtime.context.PlanEnv = .{ .dev = dev100, .workspace = .{ .ptr = 0x200000, .bytes = 16 * 1024 * 1024 } };
    try std.testing.expectError(error.AlignmentRequired, host.ops.gemm.gemm_glu_quantize.plan(env100, .{
        .a = .{ .dl = &fp8_a_dl },
        .w1 = .{ .dl = &fp8_w1_dl },
        .a_scale = .{ .dl = &fp8_as_dl },
        .w1_scale = .{ .dl = &fp8_bad_ws_dl },
        .format = .fp8_rowwise,
        .activation = .swiglu,
        .gate_first = true,
        .clamp_limit = 0.0,
        .hidden = @fromBackingInt(256),
        .fast_accum = false,
        .h_out = .{ .dl = &fp8_h_dl },
        .h_scale_out = .{ .dl = &glu_sc_good },
        .z_out = null,
        .workspace = null,
    }));
}

test "conv family registered op indices remain stable" {
    try std.testing.expectEqual(@as(u32, 30), host.findIndex("pixel_shuffle_varlen"));
    try std.testing.expectEqual(@as(u32, 31), host.findIndex("pixel_unshuffle_varlen"));
    try std.testing.expectEqual(@as(u32, 32), host.findIndex("conv2d_varlen"));
    try std.testing.expectEqual(@as(u32, 33), host.findIndex("conv2d_varlen_bwd"));
}
