//! An instance computes `y = rms_norm(x) * (a + w) [+ r]` where
//! `rms_norm(x) = x * rsqrt(mean(x * x) + epsilon)`.
//! `a` is an FP32 scalar parameter; `w` and `r` are optional and broadcastable via
//! `(stride, group_rows)`.

const std = @import("std");
const ops = @import("root.zig");

pub const Element = enum { bf16, f32 };
pub const Weight = enum { none, bf16, f32 };
pub const Residual = enum { none, bf16, f32 };
pub const Output = enum {
    bf16,
    f32,
    fp8_tensorwise,
    fp8_rowwise,
    fp8_blockwise,
    fp8_blockwise_e8m0,
};

pub const Options = struct {
    x: Element = .bf16,
    weight: Weight = .none,
    residual: Residual = .none,
    output: Output = .bf16,
};

pub const Size = struct {
    chunks_per_thread: u32,
    /// The most work items of a work group. Fewer work items leave each one more registers.
    threads: u32 = max_threads,
    /// The most registers of a work item on `sm_100` and later, or null for the limit that
    /// `threads` sets. ptxas spills the `sm_90` kernels under the same limit.
    max_registers: ?u32 = null,

    pub fn maxWidth(size: Size) u32 {
        return size.threads * size.chunks_per_thread * values_per_chunk;
    }
};

/// The register engine loads each row with `ld.global`. The bulk engine stages the rows in shared
/// memory with bulk copies and needs `sm_90`.
pub const Engine = enum { registers, bulk };

pub const values_per_chunk = 8;
pub const scale_group = 128;
pub const max_threads = 1024;
pub const max_stages = 32;

/// One chunk per work item serves only the rows of fewer than 32 chunks, and with at most 256 work
/// items, each work item has ample registers.
const sizes = [_]Size{
    .{ .chunks_per_thread = 1, .threads = 256 },
    .{ .chunks_per_thread = 2 },
    .{ .chunks_per_thread = 4 },
};

/// Eight chunks per work item spread the per-row work of an FP8 output over twice the values of four
/// chunks, and six chunks split rows of 384, 768, 1536 or 3072 values among work items without
/// padding. With 96 registers per work item, five work groups of 128 work items fit on a streaming
/// multiprocessor.
const fp8_sizes = sizes ++ [_]Size{
    .{ .chunks_per_thread = 6, .threads = 512, .max_registers = 96 },
    .{ .chunks_per_thread = 8, .threads = 512, .max_registers = 96 },
};

pub fn sizesOf(comptime options: Options) []const Size {
    return if (isFp8(options.output)) &fp8_sizes else &sizes;
}

pub const instances = blk: {
    const bf16_vec_weights = [_]Weight{ .none, .bf16, .f32 };
    const bf16_vec_residuals = [_]Residual{ .none, .bf16, .f32 };
    const f32_weights = [_]Weight{ .none, .f32 };
    const f32_residuals = [_]Residual{ .none, .f32 };
    const fp8_outputs = [_]Output{
        .fp8_tensorwise,
        .fp8_rowwise,
        .fp8_blockwise,
        .fp8_blockwise_e8m0,
    };
    var list: [49]Options = undefined;
    var n: usize = 0;

    // x = bf16, output = bf16 (9): matrices are bf16; vector W and R may be bf16 or f32.
    for (bf16_vec_weights) |w| {
        for (bf16_vec_residuals) |r| {
            list[n] = .{ .x = .bf16, .weight = w, .residual = r, .output = .bf16 };
            n += 1;
        }
    }
    // x = f32, output = f32 (4): all arguments are f32.
    for (f32_weights) |w| {
        for (f32_residuals) |r| {
            list[n] = .{ .x = .f32, .weight = w, .residual = r, .output = .f32 };
            n += 1;
        }
    }
    // x = bf16, output = fp8_* (36): matrices are bf16; vector W and R may be bf16 or f32.
    for (fp8_outputs) |out| {
        for (bf16_vec_weights) |w| {
            for (bf16_vec_residuals) |r| {
                list[n] = .{ .x = .bf16, .weight = w, .residual = r, .output = out };
                n += 1;
            }
        }
    }
    break :blk list;
};

pub fn instanceName(comptime options: Options) []const u8 {
    const weight = switch (options.weight) {
        .none => "",
        .bf16 => "_w_bf16",
        .f32 => "_w_f32",
    };
    const residual = switch (options.residual) {
        .none => "",
        .bf16 => "_r_bf16",
        .f32 => "_r_f32",
    };
    return "rms_norm_" ++ @tagName(options.x) ++ weight ++ residual ++ "_to_" ++
        @tagName(options.output);
}

fn engineSuffix(comptime engine: Engine) []const u8 {
    return switch (engine) {
        .registers => "",
        .bulk => "_bulk",
    };
}

pub fn kernelName(comptime options: Options, comptime size: Size, comptime engine: Engine) []const u8 {
    const suffix = engineSuffix(engine);
    return std.fmt.comptimePrint("{s}_c{d}_max{d}{s}", .{
        instanceName(options),
        size.chunks_per_thread,
        size.maxWidth(),
        suffix,
    });
}

pub fn arch(comptime options: Options) u32 {
    return if (isFp8(options.output)) 89 else 80;
}

pub fn isFp8(output: Output) bool {
    return switch (output) {
        .bf16, .f32 => false,
        .fp8_tensorwise, .fp8_rowwise, .fp8_blockwise, .fp8_blockwise_e8m0 => true,
    };
}

pub const modules: []const ops.Module = modules: {
    @setEvalBranchQuota(400_000);
    var list: [std.enums.values(Engine).len * instances.len]ops.Module = undefined;
    for (std.enums.values(Engine)) |engine| {
        for (instances, 0..) |options, index| {
            const options_sizes = sizesOf(options);
            var kernels: [options_sizes.len]ops.Kernel = undefined;
            for (&kernels, options_sizes) |*kernel, size| kernel.* = .{
                .name = kernelName(options, size, engine),
                .launch = .{
                    .threads = size.threads,
                    .max_width = size.maxWidth(),
                    .chunks_per_thread = size.chunks_per_thread,
                },
            };
            const final = kernels;
            const module_arch = if (engine == .bulk) 90 else arch(options);
            const suffix = engineSuffix(engine);
            const export_path = switch (engine) {
                .bulk => "zig/kernels/exports/sm90/rms_norm_bulk.zig",
                .registers => if (module_arch == 89)
                    "zig/kernels/exports/sm89/rms_norm.zig"
                else
                    "zig/kernels/exports/sm80/rms_norm.zig",
            };
            list[@backingInt(engine) * instances.len + index] = .{
                .name = std.fmt.comptimePrint("{s}{s}_sm{d}", .{ instanceName(options), suffix, module_arch }),
                .source = "rms_norm",
                .export_path = export_path,
                .family = if (engine == .bulk) .norm_bulk else .norm_registers,
                .variant = index,
                .arch = module_arch,
                .kernels = &final,
            };
        }
    }
    const final = list;
    break :modules &final;
};
