//! Declarative test and benchmark cases for `pixel_shuffle_varlen`, `pixel_unshuffle_varlen`,
//! `conv2d_varlen`, and `conv2d_varlen_bwd`.

const configs = @import("configs");
const host = @import("host");
const kc = @import("../kernel_case.zig");
const ib = @import("../input_builder.zig");

const conv = host.ops.conv;
const ConvLayout = configs.conv.ConvLayout;
const ConvActivation = configs.conv.ConvActivation;
const Axis = kc.Axis;
const fixed = Axis.fixed;

const bitwise: kc.OutputTolerance = .{ .default = .bitwise };
const conv_tol: kc.OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 2e-2, .rtol = 2e-2 } },
};
const tol_grad_input: kc.OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 2e-2, .rtol = 2e-2 } },
};
const tol_grad_weight: kc.OutputTolerance = .{
    .default = .{ .atol_rtol = .{ .atol = 5e-2, .rtol = 3e-2 } },
};

const img_bounds: kc.DynamicBounds = .{ .min = 1, .max = 64 };
const coarse_rows_bounds: kc.DynamicBounds = .{ .min = 1, .max = 131072 };

fn imageSizes(comptime pairs: []const u32, comptime dyn_n: ?Axis) kc.TensorInput {
    comptime {
        if (pairs.len == 0 or pairs.len % 2 != 0) @compileError("imageSizes expects non-empty [h, w, ...] pairs");
    }
    const n_axis = dyn_n orelse fixed(pairs.len / 2);
    return .{
        .axes = &.{ n_axis, fixed(2) },
        .element_type = .i32,
        .init = .{ .offsets = pairs },
    };
}

fn imageSizesPairs(comptime pairs: []const [2]u32) kc.TensorInput {
    const flat: []const u32 = comptime blk: {
        var arr: [pairs.len * 2]u32 = undefined;
        for (pairs, 0..) |p, i| {
            arr[2 * i] = p[0];
            arr[2 * i + 1] = p[1];
        }
        const final = arr;
        break :blk &final;
    };
    return imageSizes(flat, null);
}

fn dynamicImageSizes(comptime values: []const u32) kc.TensorInput {
    return imageSizes(values, Axis.dynamic("num_images", values.len / 2, img_bounds));
}

fn layoutRows(comptime pixels: u64, comptime layout: ConvLayout, comptime r: u64) u64 {
    return switch (layout) {
        .rows => pixels,
        .space_to_depth => pixels / (r * r),
        .depth_to_space => pixels * r * r,
    };
}

fn layoutCols(comptime seen: u64, comptime layout: ConvLayout, comptime r: u64) u64 {
    return switch (layout) {
        .rows => seen,
        .space_to_depth => seen * r * r,
        .depth_to_space => seen / (r * r),
    };
}

fn sumPixels(comptime sizes: []const u32) u64 {
    var total: u64 = 0;
    var i: usize = 0;
    while (i < sizes.len) : (i += 2) {
        total += @as(u64, sizes[i]) * @as(u64, sizes[i + 1]);
    }
    return total;
}

fn sumTiles(comptime sizes: []const u32) u64 {
    var total: u64 = 0;
    var i: usize = 0;
    while (i < sizes.len) : (i += 2) {
        const p = @as(u64, sizes[i]) * @as(u64, sizes[i + 1]);
        total += (p + 127) / 128;
    }
    return total;
}

// ============================================================================
// Pixel shuffle and unshuffle cases
// ============================================================================

// 300 small heterogeneous images (exercises multi-chunk 256-image block prefix scan and chunk-boundary straddling).
const many_300_sizes: [600]u32 = blk: {
    @setEvalBranchQuota(10_000);
    var vals: [600]u32 = undefined;
    for (0..300) |i| {
        const h: u32 = @intCast((i % 5) + 1);
        const w: u32 = @intCast(((i * 3) % 7) + 1);
        vals[2 * i] = h;
        vals[2 * i + 1] = w;
    }
    break :blk vals;
};

const many_300_coarse_rows: u64 = blk: {
    var total: u64 = 0;
    for (0..300) |i| {
        total += @as(u64, many_300_sizes[2 * i]) * @as(u64, many_300_sizes[2 * i + 1]);
    }
    break :blk total;
};

pub const pixel_shuffle_varlen_cases: []const kc.KernelCase(conv.ShuffleParams) = &.{
    // Scalar uniform (`r=2, c_fine=3` -> `r * c_fine = 6`, not divisible by 8)
    .{
        .id = "pixel_shuffle_varlen_uniform_scalar_r2_c3",
        .inputs = .{
            .a = ib.gaussian(.{ fixed(16 * 24), fixed(12) }, .bf16, 1.0),
            .image_sizes = imageSizes(&.{ 16, 24 }, null),
            .block_size = 2,
            .uniform_width = 24,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Scalar varlen (`r=2, c_fine=3` heterogeneous 4-image batch)
    .{
        .id = "pixel_shuffle_varlen_varlen_scalar_r2_c3",
        .inputs = .{
            .a = ib.gaussian(.{ fixed(12 * 16 + 7 * 9 + 5 * 11 + 3 * 4), fixed(12) }, .bf16, 1.0),
            .image_sizes = imageSizes(&.{ 12, 16, 7, 9, 5, 11, 3, 4 }, null),
            .block_size = 2,
            .uniform_width = 0,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Single-image r=4, c_fine=64 (`vec8` uniform)
    .{
        .id = "pixel_shuffle_varlen_uniform_r4_c64",
        .inputs = .{
            .a = ib.gaussian(.{ fixed(32 * 32), fixed(16 * 64) }, .bf16, 1.0),
            .image_sizes = imageSizes(&.{ 32, 32 }, null),
            .block_size = 4,
            .uniform_width = 32,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Heterogeneous 4-image r=4, c_fine=64 (`vec8` varlen)
    .{
        .id = "pixel_shuffle_varlen_varlen_r4_c64",
        .inputs = .{
            .a = ib.gaussian(.{ fixed(16 * 24 + 8 * 16 + 12 * 12 + 4 * 8), fixed(16 * 64) }, .bf16, 1.0),
            .image_sizes = imageSizes(&.{ 16, 24, 8, 16, 12, 12, 4, 8 }, null),
            .block_size = 4,
            .uniform_width = 0,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Single-image r=2, c_fine=512 (`vec8` uniform)
    .{
        .id = "pixel_shuffle_varlen_uniform_r2_c512",
        .benchmark = true,
        .inputs = .{
            .a = ib.gaussian(.{ fixed(32 * 32), fixed(4 * 512) }, .bf16, 1.0),
            .image_sizes = imageSizes(&.{ 32, 32 }, null),
            .block_size = 2,
            .uniform_width = 32,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Multi-chunk 300-image heterogeneous varlen (`num_images > 256`)
    .{
        .id = "pixel_shuffle_varlen_varlen_300img_r2_c64",
        .inputs = .{
            .a = ib.gaussian(.{ fixed(many_300_coarse_rows), fixed(4 * 64) }, .bf16, 1.0),
            .image_sizes = imageSizes(&many_300_sizes, null),
            .block_size = 2,
            .uniform_width = 0,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Dynamic group 1: uniform r=8, c_fine=3 (batch-2 & batch-3, plus benchmark batch-2 256x256)
    .{
        .id = "pixel_shuffle_varlen_uniform_1024_r8_c3_b2",
        .dynamic_group = "pixel_shuffle_varlen_uniform_r8_c3",
        .benchmark = true,
        .inputs = .{
            .a = ib.gaussian(.{ Axis.dynamic("coarse_rows", 2 * 128 * 128, coarse_rows_bounds), fixed(192) }, .bf16, 1.0),
            .image_sizes = dynamicImageSizes(&.{ 128, 128, 128, 128 }),
            .block_size = 8,
            .uniform_width = 128,
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "pixel_shuffle_varlen_uniform_1024_r8_c3_b3",
        .dynamic_group = "pixel_shuffle_varlen_uniform_r8_c3",
        .inputs = .{
            .a = ib.gaussian(.{ Axis.dynamic("coarse_rows", 3 * 128 * 128, coarse_rows_bounds), fixed(192) }, .bf16, 1.0),
            .image_sizes = dynamicImageSizes(&.{ 128, 128, 128, 128, 128, 128 }),
            .block_size = 8,
            .uniform_width = 128,
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "pixel_shuffle_varlen_uniform_2048_r8_c3_b2",
        .benchmark = true,
        .inputs = .{
            .a = ib.gaussian(.{ fixed(2 * 256 * 256), fixed(192) }, .bf16, 1.0),
            .image_sizes = imageSizes(&.{ 256, 256, 256, 256 }, null),
            .block_size = 8,
            .uniform_width = 256,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Dynamic group 2: heterogeneous varlen r=2, c_fine=256
    .{
        .id = "pixel_shuffle_varlen_varlen_small_r2_c256",
        .dynamic_group = "pixel_shuffle_varlen_varlen_r2_c256",
        .inputs = .{
            .a = ib.gaussian(.{ Axis.dynamic("coarse_rows", 32 * 32 + 16 * 32, coarse_rows_bounds), fixed(1024) }, .bf16, 1.0),
            .image_sizes = dynamicImageSizes(&.{ 32, 32, 16, 32 }),
            .block_size = 2,
            .uniform_width = 0,
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "pixel_shuffle_varlen_varlen_4img_r2_c256",
        .dynamic_group = "pixel_shuffle_varlen_varlen_r2_c256",
        .benchmark = true,
        .inputs = .{
            .a = ib.gaussian(.{ Axis.dynamic("coarse_rows", 64 * 64 + 32 * 64 + 48 * 32 + 16 * 16, coarse_rows_bounds), fixed(1024) }, .bf16, 1.0),
            .image_sizes = dynamicImageSizes(&.{ 64, 64, 32, 64, 48, 32, 16, 16 }),
            .block_size = 2,
            .uniform_width = 0,
        },
        .tolerances = .{ .out = bitwise },
    },
};

pub const pixel_unshuffle_varlen_cases: []const kc.KernelCase(conv.ShuffleParams) = &.{
    // Scalar uniform (`r=2, c_fine=3` -> `r * c_fine = 6`, not divisible by 8)
    .{
        .id = "pixel_unshuffle_varlen_uniform_scalar_r2_c3",
        .inputs = .{
            .a = ib.gaussian(.{ fixed(4 * 16 * 24), fixed(3) }, .bf16, 1.0),
            .image_sizes = imageSizes(&.{ 16, 24 }, null),
            .block_size = 2,
            .uniform_width = 24,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Scalar varlen (`r=2, c_fine=3` heterogeneous 4-image batch)
    .{
        .id = "pixel_unshuffle_varlen_varlen_scalar_r2_c3",
        .inputs = .{
            .a = ib.gaussian(.{ fixed(4 * (12 * 16 + 7 * 9 + 5 * 11 + 3 * 4)), fixed(3) }, .bf16, 1.0),
            .image_sizes = imageSizes(&.{ 12, 16, 7, 9, 5, 11, 3, 4 }, null),
            .block_size = 2,
            .uniform_width = 0,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Single-image r=4, c_fine=64 (`vec8` uniform)
    .{
        .id = "pixel_unshuffle_varlen_uniform_r4_c64",
        .inputs = .{
            .a = ib.gaussian(.{ fixed(16 * 32 * 32), fixed(64) }, .bf16, 1.0),
            .image_sizes = imageSizes(&.{ 32, 32 }, null),
            .block_size = 4,
            .uniform_width = 32,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Heterogeneous 4-image r=4, c_fine=64 (`vec8` varlen)
    .{
        .id = "pixel_unshuffle_varlen_varlen_r4_c64",
        .inputs = .{
            .a = ib.gaussian(.{ fixed(16 * (16 * 24 + 8 * 16 + 12 * 12 + 4 * 8)), fixed(64) }, .bf16, 1.0),
            .image_sizes = imageSizes(&.{ 16, 24, 8, 16, 12, 12, 4, 8 }, null),
            .block_size = 4,
            .uniform_width = 0,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Single-image r=2, c_fine=512 (`vec8` uniform)
    .{
        .id = "pixel_unshuffle_varlen_uniform_r2_c512",
        .benchmark = true,
        .inputs = .{
            .a = ib.gaussian(.{ fixed(4 * 32 * 32), fixed(512) }, .bf16, 1.0),
            .image_sizes = imageSizes(&.{ 32, 32 }, null),
            .block_size = 2,
            .uniform_width = 32,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Multi-chunk 300-image heterogeneous varlen (`num_images > 256`)
    .{
        .id = "pixel_unshuffle_varlen_varlen_300img_r2_c64",
        .inputs = .{
            .a = ib.gaussian(.{ fixed(4 * many_300_coarse_rows), fixed(64) }, .bf16, 1.0),
            .image_sizes = imageSizes(&many_300_sizes, null),
            .block_size = 2,
            .uniform_width = 0,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Single-image benchmarks matching 1024 and 2048 r=8, c_fine=3
    .{
        .id = "pixel_unshuffle_varlen_uniform_1024_r8_c3",
        .benchmark = true,
        .inputs = .{
            .a = ib.gaussian(.{ fixed(64 * 128 * 128), fixed(3) }, .bf16, 1.0),
            .image_sizes = imageSizes(&.{ 128, 128 }, null),
            .block_size = 8,
            .uniform_width = 128,
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "pixel_unshuffle_varlen_uniform_2048_r8_c3",
        .benchmark = true,
        .inputs = .{
            .a = ib.gaussian(.{ fixed(64 * 256 * 256), fixed(3) }, .bf16, 1.0),
            .image_sizes = imageSizes(&.{ 256, 256 }, null),
            .block_size = 8,
            .uniform_width = 256,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Dynamic group 1: uniform r=8, c_fine=3 (batch-2 & batch-3)
    .{
        .id = "pixel_unshuffle_varlen_uniform_1024_r8_c3_b2",
        .dynamic_group = "pixel_unshuffle_varlen_uniform_r8_c3",
        .inputs = .{
            .a = ib.gaussian(.{ Axis.dynamic("coarse_rows", 2 * 128 * 128, coarse_rows_bounds).derived(64, 0), fixed(3) }, .bf16, 1.0),
            .image_sizes = dynamicImageSizes(&.{ 128, 128, 128, 128 }),
            .block_size = 8,
            .uniform_width = 128,
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "pixel_unshuffle_varlen_uniform_1024_r8_c3_b3",
        .dynamic_group = "pixel_unshuffle_varlen_uniform_r8_c3",
        .inputs = .{
            .a = ib.gaussian(.{ Axis.dynamic("coarse_rows", 3 * 128 * 128, coarse_rows_bounds).derived(64, 0), fixed(3) }, .bf16, 1.0),
            .image_sizes = dynamicImageSizes(&.{ 128, 128, 128, 128, 128, 128 }),
            .block_size = 8,
            .uniform_width = 128,
        },
        .tolerances = .{ .out = bitwise },
    },
    // Dynamic group 2: heterogeneous varlen r=2, c_fine=256
    .{
        .id = "pixel_unshuffle_varlen_varlen_small_r2_c256",
        .dynamic_group = "pixel_unshuffle_varlen_varlen_r2_c256",
        .inputs = .{
            .a = ib.gaussian(.{ Axis.dynamic("coarse_rows", 32 * 32 + 16 * 32, coarse_rows_bounds).derived(4, 0), fixed(256) }, .bf16, 1.0),
            .image_sizes = dynamicImageSizes(&.{ 32, 32, 16, 32 }),
            .block_size = 2,
            .uniform_width = 0,
        },
        .tolerances = .{ .out = bitwise },
    },
    .{
        .id = "pixel_unshuffle_varlen_varlen_4img_r2_c256",
        .dynamic_group = "pixel_unshuffle_varlen_varlen_r2_c256",
        .benchmark = true,
        .inputs = .{
            .a = ib.gaussian(.{ Axis.dynamic("coarse_rows", 64 * 64 + 32 * 64 + 48 * 32 + 16 * 16, coarse_rows_bounds).derived(4, 0), fixed(256) }, .bf16, 1.0),
            .image_sizes = dynamicImageSizes(&.{ 64, 64, 32, 64, 48, 32, 16, 16 }),
            .block_size = 2,
            .uniform_width = 0,
        },
        .tolerances = .{ .out = bitwise },
    },
};

// ============================================================================
// conv2d_varlen forward cases
// ============================================================================

const FwdCaseSpec = struct {
    id: []const u8,
    dynamic_group: ?[]const u8 = null,
    benchmark: bool = false,
    sizes: []const u32,
    uniform_h: u32 = 0,
    uniform_w: u32 = 0,
    replayable_tiles: bool = false,
    kernel: u32 = 3,
    a_layout: ConvLayout = .rows,
    a_r: u32 = 1,
    out_layout: ConvLayout = .rows,
    out_r: u32 = 1,
    c_a_seen: u32,
    c_b: u32 = 0,
    c_out: u32,
    activation: ConvActivation = .none,
    save_pre_act: bool = false,
    std_a: f32 = 0.25,
    std_w: f32 = 0.05,
};

fn makeFwdCase(comptime s: FwdCaseSpec) kc.KernelCase(conv.Conv2dParams) {
    const pixels = comptime sumPixels(s.sizes);
    const num_images = s.sizes.len / 2;
    const tiles = comptime if (s.replayable_tiles) pixels / 128 + num_images else sumTiles(s.sizes);
    const a_rows = comptime layoutRows(pixels, s.a_layout, s.a_r);
    const a_cols = comptime layoutCols(s.c_a_seen, s.a_layout, s.a_r);
    const c_in = s.c_a_seen + s.c_b;

    return .{
        .id = s.id,
        .dynamic_group = s.dynamic_group,
        .benchmark = s.benchmark,
        .min_sm_arch = 80,
        .inputs = .{
            .a = ib.gaussian(.{ fixed(a_rows), fixed(a_cols) }, .bf16, s.std_a),
            .weight = ib.gaussian(.{ fixed(s.c_out), fixed(c_in), fixed(s.kernel), fixed(s.kernel) }, .bf16, s.std_w),
            .skip = if (s.c_b > 0) ib.gaussian(.{ fixed(pixels), fixed(s.c_b) }, .bf16, s.std_a) else null,
            .image_sizes = imageSizes(s.sizes, null),
            .kernel = s.kernel,
            .a_layout = s.a_layout,
            .a_block_size = s.a_r,
            .out_layout = s.out_layout,
            .out_block_size = s.out_r,
            .activation = s.activation,
            .pixels = @intCast(pixels),
            .tile_count = @intCast(tiles),
            .uniform_h = s.uniform_h,
            .uniform_w = s.uniform_w,
        },
        .outputs = .{
            .out = .{},
            .pre_act = .{ .presence = if (s.save_pre_act) .requested else .default },
        },
        .tolerances = .{
            .out = conv_tol,
            .pre_act = if (s.save_pre_act) conv_tol else null,
        },
    };
}

/// Dynamic-shape case parameterized by uniform batch count `N` (so AOTInductor exports once
/// for symbolic `N` and executes across unseen batch sizes).
fn makeDynamicUniformBatchCase(
    comptime id: []const u8,
    comptime group: []const u8,
    comptime n: u32,
    comptime h: u32,
    comptime w: u32,
    comptime kernel: u32,
    comptime a_layout: ConvLayout,
    comptime a_r: u32,
    comptime out_layout: ConvLayout,
    comptime out_r: u32,
    comptime c_a_seen: u32,
    comptime c_b: u32,
    comptime c_out: u32,
    comptime activation: ConvActivation,
) kc.KernelCase(conv.Conv2dParams) {
    const img_pixels = @as(u64, h) * w;
    const pixels = @as(u64, n) * img_pixels;
    const tiles_per_img = (img_pixels + 127) / 128;
    const tiles = @as(u64, n) * tiles_per_img;
    const a_rows_per_img = layoutRows(img_pixels, a_layout, a_r);
    const a_cols = layoutCols(c_a_seen, a_layout, a_r);
    const c_in = c_a_seen + c_b;

    const sizes_arr: [n * 2]u32 = comptime blk: {
        var arr: [n * 2]u32 = undefined;
        for (0..n) |bi| {
            arr[bi * 2] = h;
            arr[bi * 2 + 1] = w;
        }
        break :blk arr;
    };
    const n_axis = Axis.dynamic("batch", n, .{ .min = 2, .max = 8 });
    const a_row_axis = n_axis.derived(a_rows_per_img, 0);
    const skip_row_axis = n_axis.derived(img_pixels, 0);

    return .{
        .id = id,
        .dynamic_group = group,
        .benchmark = false,
        .min_sm_arch = 80,
        .inputs = .{
            .a = ib.gaussian(.{ a_row_axis, fixed(a_cols) }, .bf16, 0.25),
            .weight = ib.gaussian(.{ fixed(c_out), fixed(c_in), fixed(kernel), fixed(kernel) }, .bf16, 0.05),
            .skip = if (c_b > 0) ib.gaussian(.{ skip_row_axis, fixed(c_b) }, .bf16, 0.25) else null,
            .image_sizes = imageSizes(&sizes_arr, n_axis),
            .kernel = kernel,
            .a_layout = a_layout,
            .a_block_size = a_r,
            .out_layout = out_layout,
            .out_block_size = out_r,
            .activation = activation,
            .pixels = @intCast(pixels),
            .tile_count = @intCast(tiles),
            .uniform_h = h,
            .uniform_w = w,
        },
        .outputs = .{},
        .tolerances = .{ .out = conv_tol },
    };
}

const varlen_small = [_]u32{ 16, 16, 12, 16, 8, 8 }; // 256 + 192 + 64 = 512 px
const varlen_odd = [_]u32{ 13, 11, 7, 9, 17, 5 }; // 143 + 63 + 85 = 291 px (non-multiple-of-128 tiles!)
const varlen_4img = [_]u32{ 64, 64, 32, 64, 48, 32, 16, 16 }; // 7936 px, 62 tiles

pub const conv2d_varlen_cases: []const kc.KernelCase(conv.Conv2dParams) = &.{
    // --- All 9 (a_layout, out_layout) pairs for k = 3 ---
    makeFwdCase(.{
        .id = "conv2d_varlen_k3_rows_rows_varlen",
        .sizes = &varlen_small,
        .kernel = 3,
        .a_layout = .rows,
        .a_r = 1,
        .out_layout = .rows,
        .out_r = 1,
        .c_a_seen = 64,
        .c_out = 64,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k3_rows_s2d_varlen",
        .sizes = &varlen_small,
        .kernel = 3,
        .a_layout = .rows,
        .a_r = 1,
        .out_layout = .space_to_depth,
        .out_r = 2,
        .c_a_seen = 64,
        .c_out = 64,
        .activation = .silu,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k3_rows_d2s_varlen",
        .sizes = &varlen_small,
        .kernel = 3,
        .a_layout = .rows,
        .a_r = 1,
        .out_layout = .depth_to_space,
        .out_r = 2,
        .c_a_seen = 64,
        .c_out = 64,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k3_s2d_rows_skip_silu_pre",
        .sizes = &varlen_small,
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .out_layout = .rows,
        .out_r = 1,
        .c_a_seen = 48,
        .c_b = 32,
        .c_out = 128,
        .activation = .silu,
        .save_pre_act = true,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k3_s2d_s2d_varlen",
        .sizes = &varlen_small,
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .out_layout = .space_to_depth,
        .out_r = 2,
        .c_a_seen = 32,
        .c_out = 64,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k3_s2d_d2s_r8_c3",
        .sizes = &varlen_small,
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .out_layout = .depth_to_space,
        .out_r = 8,
        .c_a_seen = 64,
        .c_b = 64,
        .c_out = 192,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k3_d2s_rows_varlen",
        .sizes = &varlen_small,
        .kernel = 3,
        .a_layout = .depth_to_space,
        .a_r = 2,
        .out_layout = .rows,
        .out_r = 1,
        .c_a_seen = 32, // c_a_fine = 8 (aligned cp.async path)
        .c_out = 64,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k3_d2s_s2d_unaligned_cfine",
        .sizes = &varlen_small,
        .kernel = 3,
        .a_layout = .depth_to_space,
        .a_r = 2,
        .out_layout = .space_to_depth,
        .out_r = 2,
        .c_a_seen = 12, // c_a_fine = 3 (scalar fallback path)
        .c_b = 8,
        .c_out = 36, // non-multiple-of-8 c_out
        .activation = .silu,
        .save_pre_act = true,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k3_d2s_d2s_varlen",
        .sizes = &varlen_small,
        .kernel = 3,
        .a_layout = .depth_to_space,
        .a_r = 2,
        .out_layout = .depth_to_space,
        .out_r = 2,
        .c_a_seen = 64, // c_a_fine = 16
        .c_out = 128, // c_out_fine = 32
        .activation = .silu,
    }),

    // --- Odd tiles, replayable upper-bound tile_count, and non-multiple-of-16 channels ---
    makeFwdCase(.{
        .id = "conv2d_varlen_k3_odd_tiles_replayable",
        .sizes = &varlen_odd,
        .replayable_tiles = true,
        .kernel = 3,
        .a_layout = .rows,
        .a_r = 1,
        .out_layout = .rows,
        .out_r = 1,
        .c_a_seen = 24, // c_in % 16 == 8 partial tail c_block
        .c_b = 16,
        .c_out = 72, // partial N-tile
        .activation = .silu,
        .save_pre_act = true,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k3_d2s_unaligned_run",
        .sizes = &varlen_small,
        .kernel = 3,
        .a_layout = .rows,
        .a_r = 1,
        .out_layout = .depth_to_space,
        .out_r = 2,
        .c_a_seen = 32,
        .c_out = 12, // c_out_fine = 3, run = 6 (scalar D2S epilogue)
    }),

    // --- All 9 (a_layout, out_layout) pairs for k = 1 ---
    makeFwdCase(.{
        .id = "conv2d_varlen_k1_rows_rows_silu",
        .sizes = &varlen_odd,
        .kernel = 1,
        .a_layout = .rows,
        .a_r = 1,
        .out_layout = .rows,
        .out_r = 1,
        .c_a_seen = 64,
        .c_out = 64,
        .activation = .silu,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k1_rows_rows_skip_pre",
        .sizes = &varlen_small,
        .kernel = 1,
        .a_layout = .rows,
        .a_r = 1,
        .out_layout = .rows,
        .out_r = 1,
        .c_a_seen = 64,
        .c_b = 32,
        .c_out = 128,
        .activation = .silu,
        .save_pre_act = true,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k1_rows_s2d",
        .sizes = &varlen_small,
        .kernel = 1,
        .a_layout = .rows,
        .a_r = 1,
        .out_layout = .space_to_depth,
        .out_r = 2,
        .c_a_seen = 64,
        .c_out = 64,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k1_rows_d2s",
        .sizes = &varlen_small,
        .kernel = 1,
        .a_layout = .rows,
        .a_r = 1,
        .out_layout = .depth_to_space,
        .out_r = 2,
        .c_a_seen = 64,
        .c_out = 64,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k1_s2d_rows",
        .sizes = &varlen_small,
        .kernel = 1,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .out_layout = .rows,
        .out_r = 1,
        .c_a_seen = 64,
        .c_out = 64,
        .activation = .silu,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k1_s2d_s2d",
        .sizes = &varlen_small,
        .kernel = 1,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .out_layout = .space_to_depth,
        .out_r = 2,
        .c_a_seen = 32,
        .c_out = 64,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k1_s2d_d2s",
        .sizes = &varlen_small,
        .kernel = 1,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .out_layout = .depth_to_space,
        .out_r = 4,
        .c_a_seen = 32,
        .c_out = 128,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k1_d2s_rows",
        .sizes = &varlen_small,
        .kernel = 1,
        .a_layout = .depth_to_space,
        .a_r = 2,
        .out_layout = .rows,
        .out_r = 1,
        .c_a_seen = 32,
        .c_out = 64,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k1_d2s_s2d",
        .sizes = &varlen_small,
        .kernel = 1,
        .a_layout = .depth_to_space,
        .a_r = 2,
        .out_layout = .space_to_depth,
        .out_r = 2,
        .c_a_seen = 12, // scalar k=1 fallback
        .c_out = 24,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_k1_d2s_d2s",
        .sizes = &varlen_small,
        .kernel = 1,
        .a_layout = .depth_to_space,
        .a_r = 2,
        .out_layout = .depth_to_space,
        .out_r = 2,
        .c_a_seen = 64,
        .c_out = 128,
        .activation = .silu,
    }),

    // --- Dynamic-shape AOTInductor groups (varying batch count N) ---
    makeDynamicUniformBatchCase("conv2d_varlen_k3_s2d_rows_b2_16x16", "conv2d_varlen_k3_s2d_rows_16x16", 2, 16, 16, 3, .space_to_depth, 2, .rows, 1, 64, 32, 128, .silu),
    makeDynamicUniformBatchCase("conv2d_varlen_k3_s2d_rows_b4_16x16", "conv2d_varlen_k3_s2d_rows_16x16", 4, 16, 16, 3, .space_to_depth, 2, .rows, 1, 64, 32, 128, .silu),
    makeDynamicUniformBatchCase("conv2d_varlen_k3_s2d_d2s_b2_16x16", "conv2d_varlen_k3_s2d_d2s_16x16", 2, 16, 16, 3, .space_to_depth, 2, .depth_to_space, 8, 64, 64, 192, .none),
    makeDynamicUniformBatchCase("conv2d_varlen_k3_s2d_d2s_b3_16x16", "conv2d_varlen_k3_s2d_d2s_16x16", 3, 16, 16, 3, .space_to_depth, 2, .depth_to_space, 8, 64, 64, 192, .none),

    // --- 6 Benchmark workloads ---
    makeFwdCase(.{
        .id = "conv2d_varlen_1024_to16_b2",
        .benchmark = true,
        .sizes = &.{ 64, 64, 64, 64 },
        .uniform_h = 64,
        .uniform_w = 64,
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .out_layout = .rows,
        .out_r = 1,
        .c_a_seen = 640,
        .c_b = 512,
        .c_out = 1024,
        .activation = .silu,
        .std_a = 0.25,
        .std_w = 0.02,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_1024_to8_b2",
        .benchmark = true,
        .sizes = &.{ 128, 128, 128, 128 },
        .uniform_h = 128,
        .uniform_w = 128,
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .out_layout = .depth_to_space,
        .out_r = 8,
        .c_a_seen = 256,
        .c_b = 256,
        .c_out = 192,
        .activation = .none,
        .std_a = 0.25,
        .std_w = 0.03,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_2048_to16_b2",
        .benchmark = true,
        .sizes = &.{ 128, 128, 128, 128 },
        .uniform_h = 128,
        .uniform_w = 128,
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .out_layout = .rows,
        .out_r = 1,
        .c_a_seen = 640,
        .c_b = 512,
        .c_out = 1024,
        .activation = .silu,
        .std_a = 0.25,
        .std_w = 0.02,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_2048_to8_b2",
        .benchmark = true,
        .sizes = &.{ 256, 256, 256, 256 },
        .uniform_h = 256,
        .uniform_w = 256,
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .out_layout = .depth_to_space,
        .out_r = 8,
        .c_a_seen = 256,
        .c_b = 256,
        .c_out = 192,
        .activation = .none,
        .std_a = 0.25,
        .std_w = 0.03,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_3x3_s2d_skip",
        .benchmark = true,
        .sizes = &varlen_4img,
        .uniform_h = 0,
        .uniform_w = 0,
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .out_layout = .rows,
        .out_r = 1,
        .c_a_seen = 640,
        .c_b = 512,
        .c_out = 1024,
        .activation = .silu,
        .std_a = 0.25,
        .std_w = 0.02,
    }),
    makeFwdCase(.{
        .id = "conv2d_varlen_1x1_rows",
        .benchmark = true,
        .sizes = &varlen_4img,
        .uniform_h = 0,
        .uniform_w = 0,
        .kernel = 1,
        .a_layout = .rows,
        .a_r = 1,
        .out_layout = .rows,
        .out_r = 1,
        .c_a_seen = 512,
        .c_b = 0,
        .c_out = 512,
        .activation = .none,
        .std_a = 0.25,
        .std_w = 0.03,
    }),
};

// ============================================================================
// conv2d_varlen_bwd backward cases
// ============================================================================

const BwdCaseSpec = struct {
    id: []const u8,
    sizes: []const [2]u32,
    kernel: u32,
    a_layout: ConvLayout,
    a_r: u32,
    c_a_seen: u32,
    c_b: u32 = 0,
    out_layout: ConvLayout,
    out_r: u32,
    c_out: u32,
    replayable: bool = false,
    benchmark: bool = false,
    dynamic_group: ?[]const u8 = null,
    std_dev: f32 = 0.125,
};

fn makeBwdCase(comptime spec: BwdCaseSpec) kc.KernelCase(conv.Conv2dBwdParams) {
    comptime var pixels: u64 = 0;
    comptime var tiles: u64 = 0;
    comptime var uniform = true;
    const first = spec.sizes[0];
    inline for (spec.sizes) |sz| {
        const px = @as(u64, sz[0]) * @as(u64, sz[1]);
        pixels += px;
        tiles += (px + 127) / 128;
        if (sz[0] != first[0] or sz[1] != first[1]) uniform = false;
    }
    const tile_count: u64 = if (spec.replayable) pixels / 128 + spec.sizes.len else tiles;
    const uh: i64 = if (!spec.replayable and uniform) first[0] else 0;
    const uw: i64 = if (!spec.replayable and uniform) first[1] else 0;

    const a_rows = layoutRows(pixels, spec.a_layout, spec.a_r);
    const a_cols = layoutCols(spec.c_a_seen, spec.a_layout, spec.a_r);
    const out_rows = layoutRows(pixels, spec.out_layout, spec.out_r);
    const out_cols = layoutCols(spec.c_out, spec.out_layout, spec.out_r);
    const c_in = spec.c_a_seen + spec.c_b;
    const c_out_axis = if (spec.dynamic_group != null and spec.out_layout == .rows)
        Axis.dynamic("c_out_blocks", spec.c_out / 8, .{ .min = 2 }).derived(8, 0)
    else
        fixed(spec.c_out);

    return .{
        .id = "conv2d_varlen_bwd_" ++ spec.id,
        .dynamic_group = spec.dynamic_group,
        .benchmark = spec.benchmark,
        .inputs = .{
            .grad_out = ib.gaussian(.{ fixed(out_rows), if (spec.out_layout == .rows) c_out_axis else fixed(out_cols) }, .bf16, spec.std_dev),
            .a = ib.gaussian(.{ fixed(a_rows), fixed(a_cols) }, .bf16, spec.std_dev),
            .skip = if (spec.c_b > 0) ib.gaussian(.{ fixed(pixels), fixed(spec.c_b) }, .bf16, spec.std_dev) else null,
            .weight = ib.gaussian(.{ c_out_axis, fixed(c_in), fixed(spec.kernel), fixed(spec.kernel) }, .bf16, spec.std_dev),
            .image_sizes = imageSizesPairs(spec.sizes),
            .kernel = spec.kernel,
            .a_layout = spec.a_layout,
            .a_block_size = spec.a_r,
            .out_layout = spec.out_layout,
            .out_block_size = spec.out_r,
            .pixels = @intCast(pixels),
            .tile_count = @intCast(tile_count),
            .uniform_h = uh,
            .uniform_w = uw,
        },
        .tolerances = .{
            .grad_a = tol_grad_input,
            .grad_skip = if (spec.c_b > 0) tol_grad_input else null,
            .grad_weight = tol_grad_weight,
        },
    };
}

pub const conv2d_varlen_bwd_cases: []const kc.KernelCase(conv.Conv2dBwdParams) = &.{
    // Wide 3x3 S2D + skip (`splits = 1`, `128x128x32`)
    makeBwdCase(.{
        .id = "k3_s2d_rows_skip_1024_to16_b2",
        .sizes = &.{ .{ 64, 64 }, .{ 64, 64 } },
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .c_a_seen = 640,
        .c_b = 512,
        .out_layout = .rows,
        .out_r = 1,
        .c_out = 1024,
        .benchmark = true,
    }),
    // Narrow 3x3 S2D + skip -> D2S r=8 c_fine=3 (`splits > 1`, `64x64x32`)
    makeBwdCase(.{
        .id = "k3_s2d_d2s_skip_1024_to8_b2",
        .sizes = &.{ .{ 128, 128 }, .{ 128, 128 } },
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .c_a_seen = 256,
        .c_b = 256,
        .out_layout = .depth_to_space,
        .out_r = 8,
        .c_out = 192,
        .benchmark = true,
    }),
    // Varlen heterogeneous 3x3 S2D + skip (`splits = 1`, `128x128x32`)
    makeBwdCase(.{
        .id = "k3_s2d_rows_skip_varlen",
        .sizes = &.{ .{ 64, 64 }, .{ 32, 64 }, .{ 48, 32 }, .{ 16, 16 } },
        .kernel = 3,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .c_a_seen = 640,
        .c_b = 512,
        .out_layout = .rows,
        .out_r = 1,
        .c_out = 1024,
        .benchmark = true,
    }),
    // Varlen heterogeneous 1x1 rows (`splits > 1`, `64x64x32`)
    makeBwdCase(.{
        .id = "k1_rows_rows_varlen",
        .sizes = &.{ .{ 64, 64 }, .{ 32, 64 }, .{ 48, 32 }, .{ 16, 16 } },
        .kernel = 1,
        .a_layout = .rows,
        .a_r = 1,
        .c_a_seen = 512,
        .out_layout = .rows,
        .out_r = 1,
        .c_out = 512,
        .benchmark = true,
    }),
    // Small uniform 3x3 rows -> rows (dynamic_group for AOTInductor symbolic workspace check)
    makeBwdCase(.{
        .id = "k3_rows_rows_uniform_16x16_b2",
        .sizes = &.{ .{ 16, 16 }, .{ 16, 16 } },
        .kernel = 3,
        .a_layout = .rows,
        .a_r = 1,
        .c_a_seen = 64,
        .out_layout = .rows,
        .out_r = 1,
        .c_out = 64,
        .dynamic_group = "conv2d_varlen_bwd_k3_rows_cout",
    }),
    makeBwdCase(.{
        .id = "k3_rows_rows_uniform_16x16_b2_c128",
        .sizes = &.{ .{ 16, 16 }, .{ 16, 16 } },
        .kernel = 3,
        .a_layout = .rows,
        .a_r = 1,
        .c_a_seen = 64,
        .out_layout = .rows,
        .out_r = 1,
        .c_out = 128,
        .dynamic_group = "conv2d_varlen_bwd_k3_rows_cout",
    }),
    // Varlen D2S input + straddling skip -> rows
    makeBwdCase(.{
        .id = "k3_d2s_rows_skip_varlen",
        .sizes = &.{ .{ 16, 16 }, .{ 8, 12 } },
        .kernel = 3,
        .a_layout = .depth_to_space,
        .a_r = 2,
        .c_a_seen = 64,
        .c_b = 32,
        .out_layout = .rows,
        .out_r = 1,
        .c_out = 64,
    }),
    // Varlen rows -> S2D output
    makeBwdCase(.{
        .id = "k3_rows_s2d_varlen",
        .sizes = &.{ .{ 16, 16 }, .{ 12, 8 } },
        .kernel = 3,
        .a_layout = .rows,
        .a_r = 1,
        .c_a_seen = 64,
        .out_layout = .space_to_depth,
        .out_r = 2,
        .c_out = 64,
    }),
    // Narrow D2S scalar fallback (`strip = 4`, not divisible by 8)
    makeBwdCase(.{
        .id = "k3_d2s_d2s_narrow_varlen",
        .sizes = &.{ .{ 8, 8 }, .{ 6, 10 } },
        .kernel = 3,
        .a_layout = .depth_to_space,
        .a_r = 2,
        .c_a_seen = 16,
        .out_layout = .depth_to_space,
        .out_r = 2,
        .c_out = 8,
    }),
    // 1x1 S2D + skip -> D2S
    makeBwdCase(.{
        .id = "k1_s2d_d2s_skip_varlen",
        .sizes = &.{ .{ 16, 16 }, .{ 8, 16 } },
        .kernel = 1,
        .a_layout = .space_to_depth,
        .a_r = 2,
        .c_a_seen = 32,
        .c_b = 32,
        .out_layout = .depth_to_space,
        .out_r = 2,
        .c_out = 64,
    }),
    // Replayable CUDA-graph tile_count bound with non-multiple-of-32 image size (10x10)
    makeBwdCase(.{
        .id = "k3_rows_rows_replayable",
        .sizes = &.{ .{ 16, 16 }, .{ 10, 10 } },
        .kernel = 3,
        .a_layout = .rows,
        .a_r = 1,
        .c_a_seen = 64,
        .out_layout = .rows,
        .out_r = 1,
        .c_out = 64,
        .replayable = true,
    }),
};
