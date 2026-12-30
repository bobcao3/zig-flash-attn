const std = @import("std");
pub const device_spec = @import("device_spec.zig");
pub const kernel_abi = @import("kernel_abi.zig");
pub const smem_layout = @import("smem_layout.zig");
pub const tile_order = @import("tile_order.zig");

const ops = device_spec;
fn RmsNormScalePtr(comptime output: rms_norm.Output) type {
    return switch (output) {
        .bf16, .f32 => [*]allowzero u8,
        .fp8_tensorwise => [*]const f32,
        .fp8_rowwise, .fp8_blockwise => [*]f32,
        .fp8_rowwise_e8m0, .fp8_blockwise_e8m0, .mxfp8 => [*]u8,
    };
}
pub fn RmsNorm(comptime opts: rms_norm.Options) type {
    return struct {
        x: [*]const @Vector(4, u32),
        x_stride: u32,
        w: if (opts.weight == .none) [*]allowzero const @Vector(4, u32) else [*]const @Vector(4, u32),
        w_stride: u32,
        w_group_rows: u32,
        r: if (opts.residual == .none) [*]allowzero const @Vector(4, u32) else [*]const @Vector(4, u32),
        r_stride: u32,
        r_group_rows: u32,
        y: if (rms_norm.isFp8(opts.output)) [*]@Vector(2, u32) else [*]@Vector(4, u32),
        y_stride: u32,
        y_scales: RmsNormScalePtr(opts.output),
        y_scale_stride: u32,
        rows: u32,
        width: u32,
        a: f32,
        eps: f32,
    };
}
pub const RmsNormHost = kernel_abi.HostArgs(RmsNorm(.{}));
pub fn RmsNormVarlen(comptime opts: rms_norm.Options) type {
    return struct {
        x: [*]const @Vector(4, u32),
        x_stride: u32,
        w: [*]const @Vector(4, u32),
        w_stride: u32,
        cu_seqlens: [*]const u32,
        batch: u32,
        y: if (rms_norm.isFp8(opts.output)) [*]@Vector(2, u32) else [*]@Vector(4, u32),
        y_stride: u32,
        y_scales: RmsNormScalePtr(opts.output),
        y_scale_stride: u32,
        rows: u32,
        width: u32,
        a: f32,
        eps: f32,
    };
}
pub const RmsNormVarlenHost = kernel_abi.HostArgs(RmsNormVarlen(.{}));
pub const QkRope = struct {
    z: [*]const @Vector(4, u32),
    q: [*]@Vector(4, u32),
    kv: [*]@Vector(4, u32),
    qk_scales: [*]const u16,
    scales_bf16: u32,
    rope: [*]const f32,
    rows: u32,
    attn_dim: u32,
    rope_width: u32,
    eps: f32,
};
pub const rms_norm = struct {
    //! An instance computes `y = rms_norm(x) * (a + w) [+ r]` where
    //! `rms_norm(x) = x * rsqrt(mean(x * x) + epsilon)`.
    //! `a` is an FP32 scalar parameter; `w` and `r` are optional and broadcastable via
    //! `(stride, group_rows)`.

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
        fp8_rowwise_e8m0,
        mxfp8,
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

    pub const values_per_chunk = 8;
    pub const scale_group = 128;
    pub const max_threads = 1024;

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
        var list: [55]Options = undefined;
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
        for ([_]Output{ .mxfp8, .fp8_rowwise_e8m0 }) |out| {
            for (bf16_vec_weights) |w| {
                list[n] = .{ .weight = w, .output = out };
                n += 1;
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

    pub fn Key(comptime options: Options, comptime size: Size) type {
        return struct {
            pub const symbol = kernelName(options, size);
            pub fn Body(comptime pkg: type) type {
                return struct {
                    pub const run = pkg.rms_norm.RmsNorm(options, size).kernel;
                };
            }
        };
    }
    pub fn kernelName(comptime options: Options, comptime size: Size) []const u8 {
        return std.fmt.comptimePrint("{s}_c{d}_max{d}", .{
            instanceName(options),
            size.chunks_per_thread,
            size.maxWidth(),
        });
    }

    pub fn arch(comptime options: Options) u32 {
        return if (isFp8(options.output)) 89 else 80;
    }

    pub fn isFp8(output: Output) bool {
        return switch (output) {
            .bf16, .f32 => false,
            .fp8_tensorwise, .fp8_rowwise, .fp8_blockwise, .fp8_blockwise_e8m0, .fp8_rowwise_e8m0, .mxfp8 => true,
        };
    }

    pub const modules: []const ops.DeviceModule = modules: {
        @setEvalBranchQuota(400_000);
        var list: [instances.len]ops.DeviceModule = undefined;
        for (instances, 0..) |options, index| {
            const options_sizes = sizesOf(options);
            var kernels: [options_sizes.len]ops.KernelSpec = undefined;
            for (&kernels, options_sizes) |*kernel, size| kernel.* = .{
                .Key = Key(options, size),
                .block = .maximum,
                .max_registers = if (ops.sm >= 100) size.max_registers else null,
                .KernelAbi = RmsNorm(options),
                .launch = .{
                    .threads = size.threads,
                    .max_width = size.maxWidth(),
                    .chunks_per_thread = size.chunks_per_thread,
                },
            };
            const final = kernels;
            const module_arch = arch(options);

            list[index] = .{
                .name = std.fmt.comptimePrint("{s}_sm{d}", .{ instanceName(options), module_arch }),

                .package = .{ .name = "norm", .path = "src/kernels/norm/root.zig", .imports = &.{ ops.hw, ops.hw_fp8 } },

                .arch = module_arch,
                .kernels = &final,
            };
        }
        const final = list;
        break :modules &final;
    };
};
pub const rms_norm_varlen = struct {
    const dense = rms_norm;
    pub const instances = blk: {
        var list: [13]dense.Options = undefined;
        var count: usize = 0;
        for (dense.instances) |opts| {
            if (opts.residual != .none or opts.weight == .none or opts.output == .fp8_tensorwise) continue;
            list[count] = opts;
            count += 1;
        }
        std.debug.assert(count == list.len);
        break :blk list;
    };
    fn instanceName(comptime options: dense.Options) []const u8 {
        return "rms_norm_varlen_" ++ dense.instanceName(options)["rms_norm_".len..];
    }
    pub fn Key(comptime options: dense.Options, comptime size: dense.Size) type {
        return struct {
            pub const symbol = kernelName(options, size);
            pub fn Body(comptime pkg: type) type {
                return struct {
                    pub const run = pkg.rms_norm.Mapped(options, size, .varlen).varlenKernel;
                };
            }
        };
    }
    pub fn kernelName(comptime options: dense.Options, comptime size: dense.Size) []const u8 {
        return "rms_norm_varlen_" ++ dense.kernelName(options, size)["rms_norm_".len..];
    }
    pub const modules: []const ops.DeviceModule = modules: {
        @setEvalBranchQuota(400_000);
        var list: [instances.len]ops.DeviceModule = undefined;
        for (instances, 0..) |options, index| {
            const options_sizes = dense.sizesOf(options);
            var kernels: [options_sizes.len]ops.KernelSpec = undefined;
            for (&kernels, options_sizes) |*kernel, size| kernel.* = .{
                .Key = Key(options, size),
                .block = .maximum,
                .max_registers = if (ops.sm >= 100) size.max_registers else null,
                .KernelAbi = RmsNormVarlen(options),
                .launch = .{
                    .threads = size.threads,
                    .max_width = size.maxWidth(),
                    .chunks_per_thread = size.chunks_per_thread,
                },
            };
            const final = kernels;
            const module_arch = dense.arch(options);

            list[index] = .{
                .name = std.fmt.comptimePrint("{s}_sm{d}", .{ instanceName(options), module_arch }),

                .package = .{ .name = "norm", .path = "src/kernels/norm/root.zig", .imports = &.{ ops.hw, ops.hw_fp8 } },

                .arch = module_arch,
                .kernels = &final,
            };
        }
        const final = list;
        break :modules &final;
    };
};
pub const qk_rms_norm_rope = struct {
    pub const threads = 256;
    pub const head_dims = [_]u32{ 64, 128, 256 };

    pub fn Key(comptime head_dim: u32) type {
        return struct {
            pub const symbol = kernelName(head_dim);

            pub fn Body(comptime pkg: type) type {
                return struct {
                    pub const run = pkg.qk_rms_norm_rope.QkRmsNormRope(head_dim, threads).kernel;
                };
            }
        };
    }
    pub fn kernelName(comptime head_dim: u32) []const u8 {
        return std.fmt.comptimePrint("qk_rms_norm_rope_d{d}", .{head_dim});
    }

    pub const modules: []const ops.DeviceModule = &.{.{
        .name = "qk_rms_norm_rope_sm89",

        .package = .{ .name = "norm", .path = "src/kernels/norm/root.zig", .imports = &.{ ops.hw, ops.hw_fp8 } },
        .arch = 89,
        .kernels = kernels(),
    }};

    fn kernels() []const ops.KernelSpec {
        var list: []const ops.KernelSpec = &.{};
        for (head_dims) |head_dim| {
            list = list ++ .{ops.KernelSpec{
                .Key = Key(head_dim),
                .block = .required,
                .KernelAbi = QkRope,
                .launch = .{ .threads = threads },
            }};
        }
        return list;
    }
};
pub const modules: []const ops.DeviceModule = rms_norm.modules ++ rms_norm_varlen.modules ++ qk_rms_norm_rope.modules;

comptime {
    const bf16_sc = @typeInfo(@FieldType(kernel_abi.DeviceParams(RmsNorm(.{ .output = .bf16 })), "y_scales")).pointer;
    std.debug.assert(bf16_sc.attrs.@"allowzero");
    std.debug.assert(bf16_sc.child == u8);
    const tw_sc = @typeInfo(@FieldType(kernel_abi.DeviceParams(RmsNorm(.{ .output = .fp8_tensorwise })), "y_scales")).pointer;
    std.debug.assert(!tw_sc.attrs.@"allowzero");
    std.debug.assert(tw_sc.attrs.@"const");
    std.debug.assert(tw_sc.child == f32);
    const mx_sc = @typeInfo(@FieldType(kernel_abi.DeviceParams(RmsNorm(.{ .output = .mxfp8 })), "y_scales")).pointer;
    std.debug.assert(!mx_sc.attrs.@"allowzero");
    std.debug.assert(!mx_sc.attrs.@"const");
    std.debug.assert(mx_sc.child == u8);
    std.debug.assert(kernel_abi.pointerAlign(RmsNorm(.{ .output = .fp8_rowwise }), "y") == 8);
    std.debug.assert(kernel_abi.pointerAlign(RmsNorm(.{ .output = .bf16 }), "y") == 16);
}
