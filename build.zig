const std = @import("std");
const configurations = @import("zig/configs/root.zig");

const Source = configurations.Source;
const ops = configurations.ops;
const Sha256 = std.crypto.hash.sha2.Sha256;

const catalog = @import("tests/cases/catalog.zig");
const OpBuildInfo = catalog.OpBuildInfo;
const registered_ops = catalog.registered_ops;

fn referenceInputs(b: *std.Build, run: *std.Build.Step.Run, op: OpBuildInfo, allocators: std.Build.LazyPath) void {
    run.addFileInput(allocators);
    for ([_][]const u8{ "tests/torch/runner.py", "tests/torch/__main__.py", "tests/torch/reference/_common.py", "src/zigfa/_ops.py", "src/zigfa/quantize.py", "src/zigfa/elementwise.py" }) |path| run.addFileInput(b.path(path));
    run.addFileInput(b.path(b.fmt("tests/torch/reference/{s}.py", .{op.family})));
    const gemm = std.mem.eql(u8, op.family, "gemm");
    const moe = std.mem.eql(u8, op.family, "moe");
    if (gemm or moe or std.mem.eql(u8, op.family, "norm") or std.mem.eql(u8, op.family, "activations")) run.addFileInput(b.path("tests/torch/reference/quantize.py"));
    if (gemm or moe) run.addFileInput(b.path("tests/torch/reference/activations.py"));
    if (gemm) run.addFileInput(b.path("tests/torch/reference/norm.py"));
}

const CubinEntry = struct {
    name: []const u8,
    cubin: std.Build.LazyPath,
    ops_family: ?ops.Family = null,
    is_attn: bool = false,
};

fn instance(comptime source: Source, comptime variant: []const u8, head_dim: u32) []const u8 {
    return std.fmt.comptimePrint("{s}{s}_hd{d}", .{ @tagName(source), variant, head_dim });
}

fn ptxTarget(comptime source: Source) []const u8 {
    return switch (source.arch()) {
        80 => "sm_80",
        90 => "sm_90a",
        100 => "sm_100f",
        else => "sm_120f",
    };
}

fn defaultAttnTargets(comptime source: Source) []const []const u8 {
    if (source.arch() == 80) return &.{ "sm_80", "sm_89", "sm_90", "sm_100f", "sm_120f", "ptx_80" };
    return &.{ptxTarget(source)};
}

fn cubinTargets(comptime source: Source) []const []const u8 {
    if (source.arch() == 80) {
        return &.{ "sm_80", "sm_86", "sm_89", "sm_90", "sm_90a", "sm_100", "sm_100f", "sm_120", "sm_120f", "ptx_80" };
    }
    return &.{ptxTarget(source)};
}

fn defaultSolTargets() []const []const u8 {
    return &.{ "sm_80", "sm_89", "sm_90", "sm_100f", "sm_120f", "ptx_80" };
}

fn solCubinTargets() []const []const u8 {
    return &.{ "sm_80", "sm_86", "sm_89", "sm_90", "sm_90a", "sm_100", "sm_100f", "sm_120", "sm_120f", "ptx_80" };
}

fn defaultHostTarget(host: std.Target) std.Target.Query {
    return .{
        .cpu_arch = host.cpu.arch,
        .cpu_model = switch (host.cpu.arch) {
            .x86_64 => .{ .explicit = &std.Target.x86.cpu.x86_64_v3 },
            .aarch64 => .{ .explicit = &std.Target.aarch64.cpu.cortex_a725 },
            else => .determined_by_arch_os,
        },
        .os_tag = host.os.tag,
        .abi = if (host.abi.isGnu()) host.abi else null,
        .glibc_version = if (host.abi.isGnu()) .{ .major = 2, .minor = 34, .patch = 0 } else null,
    };
}

pub fn build(b: *std.Build) void {
    @setEvalBranchQuota(400_000);
    const optimize_option =
        b.option(std.lang.Optimize, "kernel-optimize", "Kernel optimization mode");
    const optimize = optimize_option orelse .fast;
    const ptxas_option = b.option([]const u8, "ptxas", "Path to ptxas");
    const profile = b.option(bool, "profile", "Record kernel zones into a profile buffer") orelse false;
    const targets = b.option([]const []const u8, "sm", "Only assemble cubins for these targets");
    const filter = b.option([]const u8, "filter", "Filter ops or case IDs for test/bench/test-torch");
    const force = b.option(bool, "force", "Force GPU test/test-torch steps to rerun even on cache hit") orelse false;
    const python_opt = b.option([]const u8, "python", "Python interpreter with PyTorch for reference generation and test-torch");
    const bundle_hashes_only = b.option(
        bool,
        "bundle-bitwise-hashes-only",
        "Ship only SHA-256 hashes (omit .bin files) for .bitwise cases in test-bundle",
    ) orelse false;
    const report_runs = b.option([]const []const u8, "runs", "JSONL run directories or files for `zig build report` (priority order)");
    const report_baseline = b.option([]const []const u8, "baseline", "Baseline JSONL directories or files for delta computation in `zig build report`");
    const report_cubins = b.option([]const u8, "cubins", "Cubin directory for SHA-256 freshness checking in `zig build report`");
    const report_out_json = b.option([]const u8, "out-json", "Output JSON path for `zig build report` (default: reports/ops_perf_data.json)");
    const report_out_html = b.option([]const u8, "out-html", "Output HTML path for `zig build report` (default: reports/ops_perf.html)");

    const ptxas = ptxas_option orelse b.findProgram(.{ .names = &.{"ptxas"} }) orelse
        b.findProgram(.{ .names = &.{"/usr/local/cuda/bin/ptxas"} }) orelse "ptxas";
    const fatbinary = b.pathJoin(&.{ std.fs.path.dirname(ptxas) orelse "", "fatbinary" });
    const python = python_opt orelse "python3";

    for (targets orelse &.{}) |target| {
        if (isKnownTarget(target)) continue;
        std.process.fatal("-Dsm={s} names no target of any kernel", .{target});
    }

    const host_target = b.standardTargetOptions(.{
        .default_target = defaultHostTarget(b.graph.host.result),
    });
    const host_optimize = b.option(std.lang.Optimize, "host-optimize", "Host library optimization mode") orelse .fast;

    const attn_step = b.step("attn", "Build only the FlashAttention kernels");
    const ops_step = b.step("ops", "Build only the GEMM, norm, quantization, GLU, and elementwise kernels");
    const host_step = b.step("host", "Build libzigfa.so and generate src/zigfa/_output_allocators.py");

    var cubins: std.ArrayList(CubinEntry) = .empty;
    buildAttn(b, attn_step, optimize, profile, ptxas, fatbinary, targets, &cubins);
    buildOps(b, ops_step, optimize_option, optimize, ptxas, fatbinary, targets, &cubins);
    const sol_cubin = buildSolCubin(b, ops_step, optimize, ptxas, fatbinary, targets);

    const native_target = b.graph.host;
    const host_artifacts = buildHost(b, host_step, host_target, native_target, host_optimize);

    b.getInstallStep().dependOn(attn_step);
    b.getInstallStep().dependOn(ops_step);
    b.getInstallStep().dependOn(host_step);

    const all_step = b.step("all", "Build all kernels and the host library");
    all_step.dependOn(b.getInstallStep());

    // Build test/benchmark tools & Kit.zig TUI integration
    const kit_dep = b.dependency("kit", .{
        .target = host_target,
        .optimize = host_optimize,
    });
    const kit_mod = kit_dep.module("kit");

    const dump_json_exe = buildDumpJson(b, native_target, host_optimize, host_artifacts.native_configs_mod, host_artifacts.native_meta_mod);
    const report_gen_exe = buildReportGen(b, native_target, host_optimize, host_artifacts.native_configs_mod, host_artifacts.native_meta_mod);
    const gpu_runner_exe = buildGpuRunner(
        b,
        host_target,
        host_optimize,
        host_artifacts.configs_mod,
        host_artifacts.meta_mod,
        host_artifacts.lib,
        kit_mod,
    );
    const gpu_runner_step = b.step("gpu-runner", "Build gpu_runner and libzigfa.so without rebuilding cubins");
    gpu_runner_step.dependOn(host_step);
    gpu_runner_step.dependOn(&b.addInstallArtifact(gpu_runner_exe, .{}).step);

    // Pure-CPU host unit & multi-arch property tests (zero GPU required)
    const test_host_step = b.step("test-host", "Run pure-CPU layout, multi-arch workspace bound, and TUI unit tests");
    buildTestHost(b, test_host_step, host_target, host_optimize, host_artifacts.configs_mod, host_artifacts.meta_mod, kit_mod);

    // Query GPU hardware/driver stamp once for cache invalidation on GPU/driver switches
    const gpu_stamp = queryGpuStamp(b);

    // Shared helper cubin directory for PyTorch reference generation (randn + quantize cubins only)
    const refgen_cubins_wf = b.addWriteFiles();
    for (cubins.items) |entry| {
        if (std.mem.eql(u8, entry.name, "randn_sm80") or entry.ops_family == .quantize) {
            _ = refgen_cubins_wf.addCopyFile(entry.cubin, b.fmt("{s}.cubin", .{entry.name}));
        }
    }

    // All cubins directory (including sol_bw.cubin) for bench and bundle
    const all_cubins_wf = b.addWriteFiles();
    for (cubins.items) |entry| {
        _ = all_cubins_wf.addCopyFile(entry.cubin, b.fmt("{s}.cubin", .{entry.name}));
    }
    if (sol_cubin) |sc| {
        _ = all_cubins_wf.addCopyFile(sc, "sol_bw.cubin");
    }

    // Per-op cached `test`, `test-torch`, and `test-bundle` DAGs
    const test_step = b.step("test", "Run per-op cached GPU accuracy verification with Kit.zig TUI summary");
    const test_torch_step = b.step("test-torch", "Run per-op cached PyTorch eager, cpp_wrapper, and AOTInductor checks");
    const bench_step = b.step("bench", "Run live SoL calibration and cold-L2 GPU benchmarks with Kit.zig TUI");
    const bundle_step = b.step("test-bundle", "Package self-contained zig-out/test-bundle/ for remote GPU testing");

    const build_start_ns = std.Io.Clock.real.now(b.graph.io).nanoseconds;
    const report_cmd = b.addRunArtifact(gpu_runner_exe);
    report_cmd.addArgs(&.{ "report-tests", b.fmt("--fresh-since={d}", .{build_start_ns}), "--results" });
    report_cmd.stdio = .inherit;
    report_cmd.has_side_effects = true;
    var matched_ops: usize = 0;
    const case_owner = if (filter) |f| blk: {
        for (registered_ops) |op| if (matchesFilter(f, op.name, op.family)) break :blk null;
        break :blk catalog.owner(f);
    } else null;

    // Bundle staging
    const bundle_bin = b.addInstallFile(gpu_runner_exe.getEmittedBin(), "test-bundle/bin/gpu_runner");
    const bundle_lib = b.addInstallFile(host_artifacts.lib.getEmittedBin(), "test-bundle/lib/libzigfa.so");
    bundle_step.dependOn(&bundle_bin.step);
    bundle_step.dependOn(&bundle_lib.step);
    for (cubins.items) |entry| {
        if (filter != null) {
            const needed = for (registered_ops) |op| {
                if ((matchesFilter(filter, op.name, op.family) or std.mem.eql(u8, case_owner orelse "", op.name)) and opNeedsCubin(op, entry)) break true;
            } else false;
            if (!needed) continue;
        }
        bundle_step.dependOn(&b.addInstallFile(entry.cubin, b.fmt("test-bundle/cubin/{s}.cubin", .{entry.name})).step);
    }
    if (if (filter == null) sol_cubin else null) |sc| {
        bundle_step.dependOn(&b.addInstallFile(sc, "test-bundle/cubin/sol_bw.cubin").step);
    }

    for (registered_ops) |op| {
        const op_matches_filter = matchesFilter(filter, op.name, op.family) or std.mem.eql(u8, case_owner orelse "", op.name);

        // Step 1: dump_json --op=X -> X.cases.json (cached)
        const dump_run = b.addRunArtifact(dump_json_exe);
        dump_run.addArg(b.fmt("--op={s}", .{op.name}));
        const cases_json = dump_run.addOutputFileArg2(b.fmt("{s}.cases.json", .{op.name}), .{ .prefix = "--out=" });

        // Step 2: python -m tests.torch generate-refs -> X.refs/ (cached per op)
        const ref_run = b.addSystemCommand(&.{ python, "-m", "tests.torch", "generate-refs" });
        ref_run.addFileArg2(cases_json, .{ .prefix = "--cases=" });
        const refs_dir = ref_run.addOutputDirectoryArg2(b.fmt("{s}.refs", .{op.name}), .{ .prefix = "--out-dir=" });
        ref_run.addFileArg2(host_artifacts.lib.getEmittedBin(), .{ .prefix = "--lib=" });
        ref_run.addDirectoryArg2(refgen_cubins_wf.getDirectory(), .{ .prefix = "--cubins=" });
        ref_run.addArg("--lock-file=.zig-cache/gpu.lock");
        referenceInputs(b, ref_run, op, host_artifacts.allocators_py);

        // Bundle reference generation (honors -Dbundle-bitwise-hashes-only)
        if (op_matches_filter) {
            const bundle_ref_dir = if (bundle_hashes_only) blk: {
                const bref = b.addSystemCommand(&.{ python, "-m", "tests.torch", "generate-refs", "--bitwise-hashes-only" });
                bref.addFileArg2(cases_json, .{ .prefix = "--cases=" });
                const bdir = bref.addOutputDirectoryArg2(b.fmt("{s}.bundle.refs", .{op.name}), .{ .prefix = "--out-dir=" });
                bref.addFileArg2(host_artifacts.lib.getEmittedBin(), .{ .prefix = "--lib=" });
                bref.addDirectoryArg2(refgen_cubins_wf.getDirectory(), .{ .prefix = "--cubins=" });
                bref.addArg("--lock-file=.zig-cache/gpu.lock");
                referenceInputs(b, bref, op, host_artifacts.allocators_py);
                break :blk bdir;
            } else refs_dir;
            bundle_step.dependOn(&b.addInstallDirectory(.{
                .source_dir = bundle_ref_dir,
                .install_dir = .prefix,
                .install_subdir = "test-bundle/refs",
            }).step);
        }

        if (!op_matches_filter) continue;
        matched_ops += 1;

        // Per-op minimal cubin directory so editing one kernel only invalidates its ops!
        const op_cubins_wf = b.addWriteFiles();
        for (cubins.items) |entry| {
            if (opNeedsCubin(op, entry)) {
                _ = op_cubins_wf.addCopyFile(entry.cubin, b.fmt("{s}.cubin", .{entry.name}));
            }
        }

        // Step 3: gpu_runner verify --op=X -> X.result.json (cached per op unless -Dforce)
        const gpu_run = b.addRunArtifact(gpu_runner_exe);
        gpu_run.addArgs(&.{ "verify", b.fmt("--op={s}", .{op.name}), b.fmt("--gpu-stamp={s}", .{gpu_stamp}), "--lock-file=.zig-cache/gpu.lock" });
        gpu_run.addDirectoryArg2(op_cubins_wf.getDirectory(), .{ .prefix = "--cubins=" });
        gpu_run.addDirectoryArg2(refs_dir, .{ .prefix = "--refs=" });
        gpu_run.addFileInput(cases_json);
        if (!matchesFilter(filter, op.name, op.family)) gpu_run.addArg(b.fmt("--filter={s}", .{filter.?}));
        const result_json = gpu_run.addOutputFileArg2(b.fmt("{s}.result.json", .{op.name}), .{ .prefix = "--out-result=" });
        if (force) gpu_run.has_side_effects = true;

        report_cmd.addFileArg(result_json);

        // Per-op cached PyTorch binding test (eager + dynamic cpp_wrapper + grouped AOTInductor)
        const torch_run = b.addSystemCommand(&.{ python, "-m", "tests.torch", "test-bindings" });
        torch_run.addArg(b.fmt("--op={s}", .{op.name}));
        if (!matchesFilter(filter, op.name, op.family)) torch_run.addArg(b.fmt("--filter={s}", .{filter.?}));
        torch_run.addArg(b.fmt("--gpu-stamp={s}", .{gpu_stamp}));
        torch_run.addArg("--lock-file=.zig-cache/gpu.lock");
        torch_run.addFileArg2(cases_json, .{ .prefix = "--cases=" });
        torch_run.addFileArg2(host_artifacts.lib.getEmittedBin(), .{ .prefix = "--lib=" });
        const compositions = std.mem.eql(u8, op.name, "combine_tokens_bf16") or std.mem.eql(u8, op.name, "rms_norm_varlen");
        const torch_cubins = if (compositions) blk: {
            const wf = b.addWriteFiles();
            for (cubins.items) |entry| {
                if (entry.is_attn) continue;
                _ = wf.addCopyFile(entry.cubin, b.fmt("{s}.cubin", .{entry.name}));
            }
            for ([_][]const u8{ "moe", "gemm", "quantize", "activations" }) |family| torch_run.addFileInput(b.path(b.fmt("src/zigfa/{s}.py", .{family})));
            torch_run.addFileInput(b.path("tests/torch/compositions.py"));
            torch_run.addFileInput(b.path("tests/torch/reference/quantize.py"));
            torch_run.addFileInput(b.path("tests/torch/reference/moe.py"));
            break :blk wf;
        } else op_cubins_wf;
        torch_run.addDirectoryArg2(torch_cubins.getDirectory(), .{ .prefix = "--cubins=" });
        const torch_out = torch_run.addOutputFileArg2(b.fmt("{s}.torch.json", .{op.name}), .{ .prefix = "--out=" });
        _ = torch_out;
        torch_run.addFileInput(host_artifacts.allocators_py);
        torch_run.addFileInput(b.path("src/zigfa/_ops.py"));
        torch_run.addFileInput(b.path("src/zigfa/__init__.py"));
        torch_run.addFileInput(b.path(b.fmt("src/zigfa/{s}.py", .{op.family})));
        torch_run.addFileInput(b.path("tests/torch/runner.py"));
        torch_run.addFileInput(b.path("tests/torch/__main__.py"));
        if (force) torch_run.has_side_effects = true;
        test_torch_step.dependOn(&torch_run.step);
    }

    if (matched_ops > 0) {
        test_step.dependOn(&report_cmd.step);
    } else if (filter) |f| {
        var f_hash_bytes: [Sha256.digest_length]u8 = undefined;
        Sha256.hash(f, &f_hash_bytes, .{});
        const f_hash = std.fmt.bytesToHex(f_hash_bytes[0..8], .lower);

        const all_dump = b.addRunArtifact(dump_json_exe);
        all_dump.addArg("--all");
        const all_cases_json = all_dump.addOutputFileArg2(b.fmt("filter-{s}.cases.json", .{&f_hash}), .{ .prefix = "--out=" });

        const filtered_ref_run = b.addSystemCommand(&.{ python, "-m", "tests.torch", "generate-refs" });
        filtered_ref_run.addFileArg2(all_cases_json, .{ .prefix = "--cases=" });
        const filtered_refs_dir = filtered_ref_run.addOutputDirectoryArg2(b.fmt("filter-{s}.refs", .{&f_hash}), .{ .prefix = "--out-dir=" });
        filtered_ref_run.addFileArg2(host_artifacts.lib.getEmittedBin(), .{ .prefix = "--lib=" });
        filtered_ref_run.addDirectoryArg2(refgen_cubins_wf.getDirectory(), .{ .prefix = "--cubins=" });
        filtered_ref_run.addArg(b.fmt("--filter={s}", .{f}));
        filtered_ref_run.addArg("--lock-file=.zig-cache/gpu.lock");
        filtered_ref_run.addFileInput(host_artifacts.allocators_py);
        filtered_ref_run.addFileInput(b.path("tests/torch/runner.py"));
        filtered_ref_run.addFileInput(b.path("tests/torch/__main__.py"));
        filtered_ref_run.addFileInput(b.path("tests/torch/reference/_common.py"));
        for ([_][]const u8{ "elementwise", "norm", "quantize", "activations", "gemm", "moe", "attn" }) |fam| {
            filtered_ref_run.addFileInput(b.path(b.fmt("tests/torch/reference/{s}.py", .{fam})));
        }

        const fallback_run = b.addRunArtifact(gpu_runner_exe);
        fallback_run.addArgs(&.{
            "verify",
            b.fmt("--filter={s}", .{f}),
            b.fmt("--gpu-stamp={s}", .{gpu_stamp}),
            "--lock-file=.zig-cache/gpu.lock",
        });
        fallback_run.addDirectoryArg2(all_cubins_wf.getDirectory(), .{ .prefix = "--cubins=" });
        fallback_run.addDirectoryArg2(filtered_refs_dir, .{ .prefix = "--refs=" });
        fallback_run.stdio = .inherit;
        fallback_run.has_side_effects = true;
        test_step.dependOn(&fallback_run.step);
    }

    // Bench step: prereqs cached, live GPU timing always executes
    const bench_run = b.addRunArtifact(gpu_runner_exe);
    bench_run.addArgs(&.{ "bench", "--lock-file=.zig-cache/gpu.lock" });
    bench_run.addDirectoryArg2(all_cubins_wf.getDirectory(), .{ .prefix = "--cubins=" });
    if (filter) |f| bench_run.addArg(b.fmt("--filter={s}", .{f}));
    bench_run.addPassthruArgs();
    bench_run.stdio = .inherit;
    bench_run.has_side_effects = true;
    bench_step.dependOn(&bench_run.step);

    // Report step: aggregate multi-GPU JSONL runs into Platinum JSON + offline HTML
    const report_step = b.step("report", "Compile multi-GPU JSONL runs into reports/ops_perf_data.json and reports/ops_perf.html");
    const report_gen_run = b.addRunArtifact(report_gen_exe);
    if (report_runs) |runs_list| {
        for (runs_list) |r| report_gen_run.addArg(b.fmt("--runs={s}", .{r}));
    }
    if (report_baseline) |base_list| {
        for (base_list) |bl| report_gen_run.addArg(b.fmt("--baseline={s}", .{bl}));
    }
    if (report_cubins) |rc| report_gen_run.addArg(b.fmt("--cubins={s}", .{rc}));
    if (report_out_json) |oj| report_gen_run.addArg(b.fmt("--out-json={s}", .{oj}));
    if (report_out_html) |oh| report_gen_run.addArg(b.fmt("--out-html={s}", .{oh}));
    report_gen_run.addPassthruArgs();
    report_gen_run.stdio = .inherit;
    report_gen_run.has_side_effects = true;
    report_step.dependOn(&report_gen_run.step);
}

fn matchesFilter(filter: ?[]const u8, op_name: []const u8, family: []const u8) bool {
    const f = filter orelse return true;
    return std.mem.indexOf(u8, op_name, f) != null or std.mem.indexOf(u8, family, f) != null;
}

fn opNeedsCubin(op: OpBuildInfo, entry: CubinEntry) bool {
    if (std.mem.eql(u8, entry.name, "randn_sm80")) return true;
    if (std.mem.eql(u8, op.name, "axpby")) {
        return std.mem.eql(u8, entry.name, "axpby_sm80");
    }
    if (std.mem.eql(u8, op.name, "randn")) {
        return false;
    }
    if (std.mem.eql(u8, op.family, "norm")) {
        return if (std.mem.eql(u8, op.name, "rms_norm_varlen")) std.mem.startsWith(u8, entry.name, "rms_norm_varlen_") else if (std.mem.eql(u8, op.name, "qk_rms_norm_rope")) std.mem.startsWith(u8, entry.name, "qk_rms_norm_rope") else entry.ops_family == .norm and !std.mem.startsWith(u8, entry.name, "rms_norm_varlen_");
    }
    if (std.mem.eql(u8, op.family, "moe")) {
        const name = if (std.mem.eql(u8, op.name, "grouped_gemm_mxfp8_glu_quantize")) "grouped_gemm_mxfp8_glu_" else if (std.mem.eql(u8, op.name, "grouped_gemm_mxfp8")) "grouped_gemm_mxfp8_sm" else if (std.mem.eql(u8, op.name, "grouped_gemm_bf16")) "grouped_gemm_bf16_sm" else op.name;
        return std.mem.startsWith(u8, entry.name, name) or (std.mem.indexOf(u8, op.name, "mxfp8") != null and entry.ops_family == .quantize);
    }
    if (std.mem.eql(u8, op.family, "quantize")) {
        return entry.ops_family == .quantize;
    }
    if (std.mem.eql(u8, op.family, "activations")) {
        return entry.ops_family == .activations or entry.ops_family == .quantize;
    }
    if (std.mem.eql(u8, op.family, "gemm")) {
        const fam = entry.ops_family orelse return false;
        if (std.mem.startsWith(u8, entry.name, "grouped_gemm_")) return false;
        if (fam == .norm) return std.mem.eql(u8, op.name, "gemm_mxfp8_qk_rms_norm_rope") and std.mem.startsWith(u8, entry.name, "qk_rms_norm_rope");
        return fam == .gemm_mma_sync or fam == .gemm_wgmma or fam == .gemm_tcgen05 or
            fam == .gemm_sm120 or fam == .gemm_decode_reduce or fam == .quantize or
            fam == .activations;
    }
    if (std.mem.eql(u8, op.family, "attn")) {
        return entry.is_attn;
    }
    return true;
}

fn queryGpuStamp(b: *std.Build) []const u8 {
    const res = std.process.run(b.allocator, b.graph.io, .{
        .argv = &.{
            "nvidia-smi",
            "--query-gpu=name,compute_cap,driver_version",
            "--format=csv,noheader",
        },
    }) catch return "no-gpu";
    if (res.term != .exited or res.term.exited != 0) return "no-gpu";
    var lines = std.mem.splitScalar(u8, std.mem.trim(u8, res.stdout, " \t\r\n"), '\n');
    const first = std.mem.trim(u8, lines.first(), " \t\r\n");
    if (first.len == 0) return "no-gpu";
    var out: std.ArrayList(u8) = .empty;
    var parts = std.mem.splitScalar(u8, first, ',');
    var idx: usize = 0;
    while (parts.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t\r\n");
        if (idx > 0) out.append(b.allocator, '|') catch @panic("OOM");
        out.appendSlice(b.allocator, trimmed) catch @panic("OOM");
        idx += 1;
    }
    return out.items;
}

const HostArtifacts = struct {
    lib: *std.Build.Step.Compile,
    configs_mod: *std.Build.Module,
    meta_mod: *std.Build.Module,
    native_configs_mod: *std.Build.Module,
    native_meta_mod: *std.Build.Module,
    allocators_py: std.Build.LazyPath,
};

fn buildHost(
    b: *std.Build,
    step: *std.Build.Step,
    host_target: std.Build.ResolvedTarget,
    native_target: std.Build.ResolvedTarget,
    host_optimize: std.lang.Optimize,
) HostArtifacts {
    const host_configs = b.createModule(.{
        .root_source_file = b.path("zig/configs/root.zig"),
        .target = host_target,
        .optimize = host_optimize,
    });
    const host_mod = b.createModule(.{
        .root_source_file = b.path("zig/host/root.zig"),
        .target = host_target,
        .optimize = host_optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "configs", .module = host_configs }},
    });
    const lib = b.addLibrary(.{
        .name = "zigfa",
        .linkage = .dynamic,
        .root_module = host_mod,
    });
    step.dependOn(&b.addInstallArtifact(lib, .{}).step);

    const meta_mod = b.createModule(.{
        .root_source_file = b.path("zig/host/meta.zig"),
        .target = host_target,
        .optimize = host_optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "configs", .module = host_configs }},
    });

    // Build-time host tools run on the build machine even when cross-compiling libzigfa.so.
    const native_configs = b.createModule(.{
        .root_source_file = b.path("zig/configs/root.zig"),
        .target = native_target,
        .optimize = host_optimize,
    });
    const native_meta = b.createModule(.{
        .root_source_file = b.path("zig/host/meta.zig"),
        .target = native_target,
        .optimize = host_optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "configs", .module = native_configs }},
    });

    // Build-time Python allocator codegen: emits src/zigfa/_output_allocators.py
    const gen_exe = b.addExecutable(.{
        .name = "emit_python_allocators",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tools/emit_python_allocators.zig"),
            .target = native_target,
            .optimize = .debug,
            .imports = &.{
                .{ .name = "configs", .module = native_configs },
                .{ .name = "host", .module = native_meta },
            },
        }),
    });
    const run_gen = b.addRunArtifact(gen_exe);
    const allocators_py = run_gen.addOutputFileArg("_output_allocators.py");
    const update_py = b.addUpdateSourceFiles();
    update_py.addCopyFileToSource(allocators_py, "src/zigfa/_output_allocators.py");
    step.dependOn(&update_py.step);

    return .{
        .lib = lib,
        .configs_mod = host_configs,
        .meta_mod = meta_mod,
        .native_configs_mod = native_configs,
        .native_meta_mod = native_meta,
        .allocators_py = allocators_py,
    };
}

fn buildDumpJson(
    b: *std.Build,
    host_target: std.Build.ResolvedTarget,
    host_optimize: std.lang.Optimize,
    configs_mod: *std.Build.Module,
    meta_mod: *std.Build.Module,
) *std.Build.Step.Compile {
    return b.addExecutable(.{
        .name = "dump_json",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/dump_json.zig"),
            .target = host_target,
            .optimize = host_optimize,
            .imports = &.{
                .{ .name = "configs", .module = configs_mod },
                .{ .name = "host", .module = meta_mod },
            },
        }),
    });
}

fn buildReportGen(
    b: *std.Build,
    host_target: std.Build.ResolvedTarget,
    host_optimize: std.lang.Optimize,
    configs_mod: *std.Build.Module,
    meta_mod: *std.Build.Module,
) *std.Build.Step.Compile {
    return b.addExecutable(.{
        .name = "report_gen",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/report_gen.zig"),
            .target = host_target,
            .optimize = host_optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "configs", .module = configs_mod },
                .{ .name = "host", .module = meta_mod },
            },
        }),
    });
}

fn buildGpuRunner(
    b: *std.Build,
    host_target: std.Build.ResolvedTarget,
    host_optimize: std.lang.Optimize,
    configs_mod: *std.Build.Module,
    meta_mod: *std.Build.Module,
    libzigfa: *std.Build.Step.Compile,
    kit_mod: *std.Build.Module,
) *std.Build.Step.Compile {
    const runner_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_runner.zig"),
        .target = host_target,
        .optimize = host_optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "configs", .module = configs_mod },
            .{ .name = "host", .module = meta_mod },
            .{ .name = "kit", .module = kit_mod },
        },
    });
    runner_mod.linkLibrary(libzigfa);
    runner_mod.addRPathSpecial("$ORIGIN/../lib");
    return b.addExecutable(.{
        .name = "gpu_runner",
        .root_module = runner_mod,
    });
}

fn buildTestHost(
    b: *std.Build,
    step: *std.Build.Step,
    host_target: std.Build.ResolvedTarget,
    host_optimize: std.lang.Optimize,
    configs_mod: *std.Build.Module,
    meta_mod: *std.Build.Module,
    kit_mod: *std.Build.Module,
) void {
    const hw_base = b.createModule(.{
        .root_source_file = b.path("zig/hw/base/root.zig"),
        .target = host_target,
        .optimize = host_optimize,
        .imports = &.{.{ .name = "configs", .module = configs_mod }},
    });
    const host_tests = b.addTest(.{
        .name = "host_tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/host_tests.zig"),
            .target = host_target,
            .optimize = host_optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "configs", .module = configs_mod },
                .{ .name = "hw_base", .module = hw_base },
                .{ .name = "segments", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/gemm/mma_sync/segments.zig"), .target = host_target, .optimize = host_optimize }) },
                .{ .name = "mbarrier", .module = b.createModule(.{
                    .root_source_file = b.path("zig/hw/async/mbarrier.zig"),
                    .target = host_target,
                    .optimize = host_optimize,
                    .imports = &.{.{ .name = "hw_base", .module = hw_base }},
                }) },
                .{ .name = "host", .module = meta_mod },
            },
        }),
    });
    const run_host_tests = b.addRunArtifact(host_tests);
    run_host_tests.has_side_effects = true;
    step.dependOn(&run_host_tests.step);

    const sol_tests = b.addTest(.{
        .name = "sol_bench_tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/sol_bench.zig"),
            .target = host_target,
            .optimize = host_optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "configs", .module = configs_mod },
                .{ .name = "host", .module = meta_mod },
            },
        }),
    });
    step.dependOn(&b.addRunArtifact(sol_tests).step);

    const tui_tests = b.addTest(.{
        .name = "tui_report_tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/tui_report.zig"),
            .target = host_target,
            .optimize = host_optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "configs", .module = configs_mod },
                .{ .name = "host", .module = meta_mod },
                .{ .name = "kit", .module = kit_mod },
            },
        }),
    });
    step.dependOn(&b.addRunArtifact(tui_tests).step);

    const report_gen_tests = b.addTest(.{
        .name = "report_gen_tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/report_gen.zig"),
            .target = host_target,
            .optimize = host_optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "configs", .module = configs_mod },
                .{ .name = "host", .module = meta_mod },
            },
        }),
    });
    step.dependOn(&b.addRunArtifact(report_gen_tests).step);

    const cupti_timer_tests = b.addTest(.{
        .name = "cupti_timer_tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/cupti_timer.zig"),
            .target = host_target,
            .optimize = host_optimize,
            .link_libc = true,
        }),
    });
    step.dependOn(&b.addRunArtifact(cupti_timer_tests).step);
}

/// Mixed-architecture bundles include a separate ELF image for each target.
/// Keep single-target development builds on the fast default packer.
fn opsPack(b: *std.Build, fatbinary: []const u8, multi: bool) *std.Build.Step.Run {
    const pack = b.addSystemCommand(&.{ fatbinary, "-64" });
    if (multi) pack.addArgs(&.{ "--compress-all", "--compress-mode=size" });
    return pack;
}

fn buildSolCubin(
    b: *std.Build,
    step: *std.Build.Step,
    optimize: std.lang.Optimize,
    ptxas: []const u8,
    fatbinary: []const u8,
    targets: ?[]const []const u8,
) ?std.Build.LazyPath {
    const device_target = b.resolveTargetQuery(std.Target.Query.parse(.{
        .arch_os_abi = "nvptx64-cuda",
        .cpu_features = "sm_80+ptx90",
    }) catch @panic("invalid target"));
    const sol_mod = b.createModule(.{
        .root_source_file = b.path("tests/sol_kernels.zig"),
        .target = device_target,
        .optimize = optimize,
    });
    const kernel = b.addExecutable(.{
        .name = "sol_bw",
        .use_llvm = false,
        .root_module = sol_mod,
    });
    const ptx = kernel.getEmittedBin();
    step.dependOn(&b.addInstallFile(ptx, "ptx/sol_bw.ptx").step);

    const pack = opsPack(b, fatbinary, targets == null or targets.?.len > 1);
    const cubin = pack.addOutputFileArg2("sol_bw.cubin", .{ .prefix = "--create=" });
    var images: u32 = 0;
    const sol_targets = if (targets == null) defaultSolTargets() else solCubinTargets();
    for (sol_targets) |target| {
        if (selected(targets, target)) {
            if (ops.isPtxTarget(target)) {
                pack.addFileArg2(ptx, .{ .prefix = b.fmt("--image3=kind=ptx,sm={s},file=", .{
                    ops.targetSmSuffix(target),
                }) });
            } else {
                const assemble = b.addSystemCommand(&.{ ptxas, b.fmt("-arch={s}", .{target}) });
                assemble.addFileArg2(ptx, .{});
                assemble.addArg("-o");
                const image = assemble.addOutputFileArg2(b.fmt("sol_bw.{s}.cubin", .{target}), .{});
                pack.addFileArg2(image, .{ .prefix = b.fmt("--image3=kind=elf,sm={s},file=", .{
                    ops.targetSmSuffix(target),
                }) });
            }
            images += 1;
        }
    }
    if (images == 0) return null;
    step.dependOn(&b.addInstallFile(cubin, "cubin/sol_bw.cubin").step);
    return cubin;
}

fn buildAttn(
    b: *std.Build,
    step: *std.Build.Step,
    optimize: std.lang.Optimize,
    profile: bool,
    ptxas: []const u8,
    fatbinary: []const u8,
    targets: ?[]const []const u8,
    cubins: *std.ArrayList(CubinEntry),
) void {
    var manifest: std.Io.Writer.Allocating = .init(b.allocator);
    manifest.writer.writeAll("# name") catch @panic("OOM");
    inline for (@typeInfo(configurations.Launch).@"struct".field_names) |field_name| {
        manifest.writer.print(" {s}", .{field_name}) catch @panic("OOM");
    }
    manifest.writer.writeByte('\n') catch @panic("OOM");
    @setEvalBranchQuota(300_000);
    inline for (comptime std.enums.values(Source)) |source| {
        inline for (comptime source.headDims()) |head_dim| {
            const variants = comptime configurations.variants(source, head_dim);
            inline for (0..variants.len) |index| {
                const variant = comptime variants[index].specialization.name();
                const launch = comptime configurations.launch(source, head_dim, index);
                const name = comptime instance(source, variant, head_dim);
                if (addAttnInstance(b, step, source, index, head_dim, optimize, profile, ptxas, fatbinary, targets, cubins)) {
                    manifest.writer.writeAll(name) catch @panic("OOM");
                    inline for (@typeInfo(
                        configurations.Launch,
                    ).@"struct".field_names) |field_name| {
                        const value = @field(launch, field_name);
                        if (@typeInfo(@TypeOf(value)) == .@"enum") {
                            manifest.writer.print(" {s}", .{@tagName(value)}) catch
                                @panic("OOM");
                        } else {
                            manifest.writer.print(" {d}", .{value}) catch @panic("OOM");
                        }
                    }
                    manifest.writer.writeByte('\n') catch @panic("OOM");
                }
            }
        }
    }
    const files = b.addWriteFiles();
    step.dependOn(&b.addInstallFile(files.add("kernels.manifest", manifest.written()), "kernels.manifest").step);
}

fn buildOps(
    b: *std.Build,
    step: *std.Build.Step,
    optimize_option: ?std.lang.Optimize,
    optimize: std.lang.Optimize,
    ptxas: []const u8,
    fatbinary: []const u8,
    targets: ?[]const []const u8,
    cubins: *std.ArrayList(CubinEntry),
) void {
    @setEvalBranchQuota(400_000);
    var manifest: std.Io.Writer.Allocating = .init(b.allocator);
    manifest.writer.writeAll("# kernel module arch") catch @panic("OOM");
    inline for (@typeInfo(ops.Launch).@"struct".field_names) |field_name| {
        manifest.writer.print(" {s}", .{field_name}) catch @panic("OOM");
    }
    manifest.writer.print("\n# sources sha256 {s}\n# options", .{&sourceDigest(b)}) catch
        @panic("OOM");
    if (optimize_option) |mode| {
        manifest.writer.print(" -Dkernel-optimize={t}", .{mode}) catch @panic("OOM");
    }
    for (targets orelse &.{}) |value| {
        manifest.writer.print(" -Dsm={s}", .{value}) catch @panic("OOM");
    }
    manifest.writer.writeByte('\n') catch @panic("OOM");

    var module_installs: std.ArrayList(*std.Build.Step) = .empty;
    inline for (ops.modules) |module| {
        const module_targets = selectedOpsTargets(b, module, targets);
        manifest.writer.print("# targets {s}", .{module.name}) catch @panic("OOM");
        for (module_targets) |target| {
            manifest.writer.print(" {s}", .{target}) catch @panic("OOM");
        }
        manifest.writer.writeByte('\n') catch @panic("OOM");
        inline for (module.kernels) |kernel| {
            manifest.writer.print("{s} {s} {d}", .{ kernel.name, module.name, module.arch }) catch
                @panic("OOM");
            inline for (@typeInfo(ops.Launch).@"struct".field_names) |field_name| {
                manifest.writer.print(" {d}", .{@field(kernel.launch, field_name)}) catch
                    @panic("OOM");
            }
            manifest.writer.writeByte('\n') catch @panic("OOM");
        }
        addOpsModule(b, module, optimize, ptxas, fatbinary, module_targets, &module_installs, cubins);
    }
    const files = b.addWriteFiles();
    const install = b.addInstallFile(files.add("ops.manifest", manifest.written()), "ops.manifest");
    for (module_installs.items) |module_install| install.step.dependOn(module_install);
    step.dependOn(&install.step);
}

fn selected(filter: ?[]const []const u8, name: []const u8) bool {
    const names = filter orelse return true;
    for (names) |candidate| if (std.mem.eql(u8, candidate, name)) return true;
    return false;
}

fn isKnownTarget(name: []const u8) bool {
    @setEvalBranchQuota(400_000);
    inline for (comptime std.enums.values(Source)) |source| {
        for (comptime cubinTargets(source)) |target| {
            if (std.mem.eql(u8, target, name)) return true;
        }
    }
    inline for (ops.modules) |module| {
        for (comptime ops.cubinTargets(module)) |target| {
            if (std.mem.eql(u8, target, name)) return true;
        }
    }
    return false;
}

fn selectedOpsTargets(
    b: *std.Build,
    comptime module: ops.Module,
    filter: ?[]const []const u8,
) []const []const u8 {
    if (filter == null) return comptime ops.defaultTargets(module);
    var list: std.ArrayList([]const u8) = .empty;
    for (comptime ops.cubinTargets(module)) |target| {
        if (selected(filter, target)) list.append(b.allocator, target) catch @panic("OOM");
    }
    return list.items;
}

fn addAttnInstance(
    b: *std.Build,
    step: *std.Build.Step,
    comptime source: Source,
    comptime index: usize,
    comptime head_dim: u32,
    optimize: std.lang.Optimize,
    profile: bool,
    ptxas: []const u8,
    fatbinary: []const u8,
    targets: ?[]const []const u8,
    cubins: *std.ArrayList(CubinEntry),
) bool {
    const variant = comptime configurations.variants(source, head_dim)[index].specialization.name();
    const name = comptime instance(source, variant, head_dim);
    const build_options = b.addOptions();
    build_options.addOption(u32, "head_dim", head_dim);
    build_options.addOption(usize, "variant", index);
    const profile_opts = b.addOptions();
    profile_opts.addOption(bool, "profile", profile);
    const device_target = b.resolveTargetQuery(std.Target.Query.parse(.{
        .arch_os_abi = "nvptx64-cuda",
        .cpu_features = b.fmt("{s}+ptx90", .{ptxTarget(source)}),
    }) catch @panic("invalid target"));
    const device_configs = b.createModule(.{
        .root_source_file = b.path("zig/configs/root.zig"),
        .target = device_target,
        .optimize = optimize,
    });
    const device_hw_base = b.createModule(.{
        .root_source_file = b.path("zig/hw/base/root.zig"),
        .target = device_target,
        .optimize = optimize,
        .imports = &.{.{ .name = "configs", .module = device_configs }},
    });
    const device_hw_async = b.createModule(.{
        .root_source_file = b.path("zig/hw/async/root.zig"),
        .target = device_target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "configs", .module = device_configs },
            .{ .name = "hw_base", .module = device_hw_base },
        },
    });
    const device_attn = b.createModule(.{
        .root_source_file = b.path("zig/attn/root.zig"),
        .target = device_target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "configs", .module = device_configs },
            .{ .name = "hw_base", .module = device_hw_base },
            .{ .name = "hw_async", .module = device_hw_async },
            .{ .name = "profile_opts", .module = profile_opts.createModule() },
        },
    });
    const root_mod = b.createModule(.{
        .root_source_file = b.path(comptime source.exportPath()),
        .target = device_target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "build_options", .module = build_options.createModule() },
            .{ .name = "configs", .module = device_configs },
            .{ .name = "attn", .module = device_attn },
        },
    });
    switch (source.family()) {
        .mma_sync => root_mod.addImport("mma_sync", b.createModule(.{
            .root_source_file = b.path("zig/kernels/attn/mma_sync/root.zig"),
            .target = device_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "configs", .module = device_configs },
                .{ .name = "hw_base", .module = device_hw_base },
                .{ .name = "hw_async", .module = device_hw_async },
                .{ .name = "attn", .module = device_attn },
            },
        })),
        .wgmma => {
            const device_hw_wgmma = b.createModule(.{
                .root_source_file = b.path("zig/hw/wgmma/root.zig"),
                .target = device_target,
                .optimize = optimize,
            });
            root_mod.addImport("wgmma", b.createModule(.{
                .root_source_file = b.path("zig/kernels/attn/wgmma/root.zig"),
                .target = device_target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "configs", .module = device_configs },
                    .{ .name = "hw_base", .module = device_hw_base },
                    .{ .name = "hw_async", .module = device_hw_async },
                    .{ .name = "hw_wgmma", .module = device_hw_wgmma },
                    .{ .name = "attn", .module = device_attn },
                },
            }));
        },
        .tcgen05 => {
            const device_hw_tcgen05 = b.createModule(.{
                .root_source_file = b.path("zig/hw/tcgen05/root.zig"),
                .target = device_target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "configs", .module = device_configs },
                    .{ .name = "hw_base", .module = device_hw_base },
                },
            });
            root_mod.addImport("tcgen05", b.createModule(.{
                .root_source_file = b.path("zig/kernels/attn/tcgen05/root.zig"),
                .target = device_target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "configs", .module = device_configs },
                    .{ .name = "hw_base", .module = device_hw_base },
                    .{ .name = "hw_async", .module = device_hw_async },
                    .{ .name = "hw_tcgen05", .module = device_hw_tcgen05 },
                    .{ .name = "attn", .module = device_attn },
                },
            }));
        },
    }
    const kernel = b.addExecutable(.{
        .name = name,
        .use_llvm = false,
        .root_module = root_mod,
    });
    const ptx = kernel.getEmittedBin();
    step.dependOn(&b.addInstallFile(ptx, b.fmt("ptx/{s}.ptx", .{name})).step);
    const pack = b.addSystemCommand(&.{ fatbinary, "-64" });
    const cubin = pack.addOutputFileArg2(b.fmt("{s}.cubin", .{name}), .{ .prefix = "--create=" });
    var images: u32 = 0;
    const attn_targets = if (targets == null) comptime defaultAttnTargets(source) else comptime cubinTargets(source);
    for (attn_targets) |target| {
        if (selected(targets, target)) {
            if (ops.isPtxTarget(target)) {
                pack.addFileArg2(ptx, .{ .prefix = b.fmt("--image3=kind=ptx,sm={s},file=", .{
                    ops.targetSmSuffix(target),
                }) });
            } else {
                const assemble = b.addSystemCommand(&.{ ptxas, b.fmt("-arch={s}", .{target}) });
                assemble.addFileArg2(ptx, .{});
                assemble.addArg("-o");
                const image = assemble.addOutputFileArg2(b.fmt("{s}.{s}.cubin", .{ name, target }), .{});
                pack.addFileArg2(image, .{ .prefix = b.fmt("--image3=kind=elf,sm={s},file=", .{
                    ops.targetSmSuffix(target),
                }) });
            }
            images += 1;
        }
    }
    if (images > 0) {
        step.dependOn(&b.addInstallFile(cubin, b.fmt("cubin/{s}.cubin", .{name})).step);
        cubins.append(b.allocator, .{
            .name = name,
            .cubin = cubin,
            .is_attn = true,
        }) catch @panic("OOM");
        return true;
    }
    return false;
}

fn opsModulePtx(
    b: *std.Build,
    comptime module: ops.Module,
    optimize: std.lang.Optimize,
    cpu: []const u8,
) std.Build.LazyPath {
    const device_target = b.resolveTargetQuery(std.Target.Query.parse(.{
        .arch_os_abi = "nvptx64-cuda",
        .cpu_features = b.fmt("{s}+ptx90", .{cpu}),
    }) catch @panic("invalid target"));
    const device_configs = b.createModule(.{
        .root_source_file = b.path("zig/configs/root.zig"),
        .target = device_target,
        .optimize = optimize,
    });
    const device_hw_base = b.createModule(.{
        .root_source_file = b.path("zig/hw/base/root.zig"),
        .target = device_target,
        .optimize = optimize,
        .imports = &.{.{ .name = "configs", .module = device_configs }},
    });
    const device_gemm_common = switch (module.family) {
        .gemm_mma_sync, .gemm_decode_reduce, .gemm_wgmma, .gemm_tcgen05, .gemm_sm120 => b.createModule(.{
            .root_source_file = b.path("zig/kernels/gemm/common/root.zig"),
            .target = device_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "configs", .module = device_configs },
                .{ .name = "hw_base", .module = device_hw_base },
            },
        }),
        else => {},
    };
    const device_activations = switch (module.family) {
        .gemm_mma_sync, .gemm_wgmma, .gemm_tcgen05, .gemm_sm120 => b.createModule(.{
            .root_source_file = b.path("zig/kernels/activations/root.zig"),
            .target = device_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "configs", .module = device_configs },
                .{ .name = "hw_base", .module = device_hw_base },
            },
        }),
        else => {},
    };
    const device_norm = switch (module.family) {
        .gemm_mma_sync, .gemm_tcgen05, .gemm_sm120 => b.createModule(.{
            .root_source_file = b.path("zig/kernels/norm/root.zig"),
            .target = device_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "configs", .module = device_configs },
                .{ .name = "hw_base", .module = device_hw_base },
            },
        }),
        else => {},
    };
    switch (module.family) {
        .gemm_mma_sync, .gemm_tcgen05, .gemm_sm120 => device_gemm_common.addImport("norm", device_norm),
        else => {},
    }
    const build_options = b.addOptions();
    build_options.addOption(usize, "variant", module.variant);
    const root_mod = b.createModule(.{
        .root_source_file = b.path(module.export_path),
        .target = device_target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "build_options", .module = build_options.createModule() },
            .{ .name = "configs", .module = device_configs },
        },
    });
    switch (module.family) {
        .moe => root_mod.addImport("moe", b.createModule(.{
            .root_source_file = b.path("zig/kernels/moe/root.zig"),
            .target = device_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "configs", .module = device_configs },
                .{ .name = "hw_base", .module = device_hw_base },
            },
        })),
        .elementwise => root_mod.addImport("elementwise", b.createModule(.{
            .root_source_file = b.path("zig/kernels/elementwise/root.zig"),
            .target = device_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "configs", .module = device_configs },
                .{ .name = "hw_base", .module = device_hw_base },
            },
        })),
        .gemm_mma_sync => root_mod.addImport("gemm_mma_sync", b.createModule(.{
            .root_source_file = b.path("zig/kernels/gemm/mma_sync/root.zig"),
            .target = device_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "configs", .module = device_configs },
                .{ .name = "hw_base", .module = device_hw_base },
                .{ .name = "gemm_common", .module = device_gemm_common },
                .{ .name = "activations", .module = device_activations },
                .{ .name = "norm", .module = device_norm },
            },
        })),
        .norm => root_mod.addImport("norm", b.createModule(.{
            .root_source_file = b.path("zig/kernels/norm/root.zig"),
            .target = device_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "configs", .module = device_configs },
                .{ .name = "hw_base", .module = device_hw_base },
            },
        })),
        .quantize => root_mod.addImport("quantize", b.createModule(.{
            .root_source_file = b.path("zig/kernels/quantize/root.zig"),
            .target = device_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "configs", .module = device_configs },
                .{ .name = "hw_base", .module = device_hw_base },
            },
        })),
        .activations => root_mod.addImport("activations", b.createModule(.{
            .root_source_file = b.path("zig/kernels/activations/root.zig"),
            .target = device_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "configs", .module = device_configs },
                .{ .name = "hw_base", .module = device_hw_base },
            },
        })),
        .gemm_decode_reduce => root_mod.addImport("gemm_decode_reduce", b.createModule(.{
            .root_source_file = b.path("zig/kernels/gemm/gemm_decode_reduce.zig"),
            .target = device_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "configs", .module = device_configs },
                .{ .name = "hw_base", .module = device_hw_base },
                .{ .name = "gemm_common", .module = device_gemm_common },
            },
        })),
        .gemm_wgmma => {
            const device_hw_async = b.createModule(.{
                .root_source_file = b.path("zig/hw/async/root.zig"),
                .target = device_target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "configs", .module = device_configs },
                    .{ .name = "hw_base", .module = device_hw_base },
                },
            });
            const device_hw_wgmma = b.createModule(.{
                .root_source_file = b.path("zig/hw/wgmma/root.zig"),
                .target = device_target,
                .optimize = optimize,
            });
            root_mod.addImport("gemm_wgmma", b.createModule(.{
                .root_source_file = b.path("zig/kernels/gemm/wgmma/root.zig"),
                .target = device_target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "configs", .module = device_configs },
                    .{ .name = "hw_base", .module = device_hw_base },
                    .{ .name = "hw_async", .module = device_hw_async },
                    .{ .name = "hw_wgmma", .module = device_hw_wgmma },
                    .{ .name = "gemm_common", .module = device_gemm_common },
                    .{ .name = "activations", .module = device_activations },
                },
            }));
        },
        .gemm_tcgen05 => {
            const device_hw_async = b.createModule(.{
                .root_source_file = b.path("zig/hw/async/root.zig"),
                .target = device_target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "configs", .module = device_configs },
                    .{ .name = "hw_base", .module = device_hw_base },
                },
            });
            const device_hw_tcgen05 = b.createModule(.{
                .root_source_file = b.path("zig/hw/tcgen05/root.zig"),
                .target = device_target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "configs", .module = device_configs },
                    .{ .name = "hw_base", .module = device_hw_base },
                },
            });
            root_mod.addImport("gemm_tcgen05", b.createModule(.{
                .root_source_file = b.path("zig/kernels/gemm/tcgen05/root.zig"),
                .target = device_target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "configs", .module = device_configs },
                    .{ .name = "hw_base", .module = device_hw_base },
                    .{ .name = "hw_async", .module = device_hw_async },
                    .{ .name = "hw_tcgen05", .module = device_hw_tcgen05 },
                    .{ .name = "gemm_common", .module = device_gemm_common },
                    .{ .name = "activations", .module = device_activations },
                    .{ .name = "norm", .module = device_norm },
                },
            }));
        },
        .gemm_sm120 => {
            const device_hw_async = b.createModule(.{
                .root_source_file = b.path("zig/hw/async/root.zig"),
                .target = device_target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "configs", .module = device_configs },
                    .{ .name = "hw_base", .module = device_hw_base },
                },
            });
            const device_hw_mma_sm120 = b.createModule(.{
                .root_source_file = b.path("zig/hw/mma_sm120/mma_sm120.zig"),
                .target = device_target,
                .optimize = optimize,
            });
            root_mod.addImport("gemm_sm120", b.createModule(.{
                .root_source_file = b.path("zig/kernels/gemm/sm120/root.zig"),
                .target = device_target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "configs", .module = device_configs },
                    .{ .name = "hw_base", .module = device_hw_base },
                    .{ .name = "hw_async", .module = device_hw_async },
                    .{ .name = "hw_mma_sm120", .module = device_hw_mma_sm120 },
                    .{ .name = "gemm_common", .module = device_gemm_common },
                    .{ .name = "activations", .module = device_activations },
                    .{ .name = "norm", .module = device_norm },
                },
            }));
        },
    }
    const own = std.mem.eql(u8, cpu, ops.ownCpu(module));
    const kernel = b.addExecutable(.{
        .name = if (own) module.name else b.fmt("{s}_sm{s}", .{ module.name, cpu["sm_".len..] }),
        .use_llvm = false,
        .root_module = root_mod,
    });
    return kernel.getEmittedBin();
}

fn addOpsModule(
    b: *std.Build,
    comptime module: ops.Module,
    optimize: std.lang.Optimize,
    ptxas: []const u8,
    fatbinary: []const u8,
    targets: []const []const u8,
    installs: *std.ArrayList(*std.Build.Step),
    cubins: *std.ArrayList(CubinEntry),
) void {
    if (targets.len == 0) {
        const ptx = opsModulePtx(b, module, optimize, ops.ownCpu(module));
        const ptx_install = b.addInstallFile(ptx, b.fmt("ptx/{s}.ptx", .{module.name}));
        installs.append(b.allocator, &ptx_install.step) catch @panic("OOM");
        return;
    }
    const pack = opsPack(b, fatbinary, targets.len > 1);
    const cubin = pack.addOutputFileArg2(b.fmt("{s}.cubin", .{module.name}), .{ .prefix = "--create=" });
    var cpus: [8][]const u8 = undefined;
    var ptxs: [8]std.Build.LazyPath = undefined;
    var compiled: usize = 0;
    for (targets) |target| {
        const cpu = ops.ptxCpu(module, target);
        const ptx = for (cpus[0..compiled], ptxs[0..compiled]) |known, known_ptx| {
            if (std.mem.eql(u8, known, cpu)) break known_ptx;
        } else ptx: {
            const ptx = opsModulePtx(b, module, optimize, cpu);
            const name = if (std.mem.eql(u8, cpu, ops.ownCpu(module)))
                b.fmt("ptx/{s}.ptx", .{module.name})
            else
                b.fmt("ptx/{s}.sm{s}.ptx", .{ module.name, cpu["sm_".len..] });
            const ptx_install = b.addInstallFile(ptx, name);
            installs.append(b.allocator, &ptx_install.step) catch @panic("OOM");
            cpus[compiled] = cpu;
            ptxs[compiled] = ptx;
            compiled += 1;
            break :ptx ptx;
        };
        if (ops.isPtxTarget(target)) {
            pack.addFileArg2(ptx, .{ .prefix = b.fmt("--image3=kind=ptx,sm={s},file=", .{
                ops.targetSmSuffix(target),
            }) });
        } else {
            const assemble = b.addSystemCommand(&.{ ptxas, b.fmt("-arch={s}", .{target}) });
            assemble.addFileArg2(ptx, .{});
            assemble.addArg("-o");
            const image = assemble.addOutputFileArg2(b.fmt("{s}.{s}.cubin", .{ module.name, target }), .{});
            pack.addFileArg2(image, .{ .prefix = b.fmt("--image3=kind=elf,sm={s},file=", .{
                ops.targetSmSuffix(target),
            }) });
        }
    }
    const cubin_install = b.addInstallFile(cubin, b.fmt("cubin/{s}.cubin", .{module.name}));
    installs.append(b.allocator, &cubin_install.step) catch @panic("OOM");
    cubins.append(b.allocator, .{
        .name = module.name,
        .cubin = cubin,
        .ops_family = module.family,
    }) catch @panic("OOM");
}

fn sourceDigest(b: *std.Build) [Sha256.digest_length * 2]u8 {
    const io = b.graph.io;
    const zig_path = b.root().join(b.allocator, "zig") catch @panic("OOM");
    var zig_dir = zig_path.root_dir.handle.openDir(io, zig_path.sub_path, .{ .iterate = true }) catch |err|
        std.process.fatal("unable to open zig/: {t}", .{err});
    defer zig_dir.close(io);

    var paths: std.ArrayList([]const u8) = .empty;
    paths.append(b.allocator, "build.zig") catch @panic("OOM");
    var walker = zig_dir.walk(b.allocator) catch @panic("OOM");
    defer walker.deinit(io);
    while (walker.next(io) catch |err| std.process.fatal("unable to walk zig/: {t}", .{err})) |entry| {
        if (entry.kind == .file and std.mem.endsWith(u8, entry.basename, ".zig")) {
            paths.append(b.allocator, b.fmt("zig/{s}", .{entry.path})) catch @panic("OOM");
        }
    }
    std.mem.sortUnstable([]const u8, paths.items, {}, lessThan);

    var digest: Sha256 = .init(.{});
    for (paths.items) |path| {
        b.dependOnFileContents(b.path(path));
        const full = b.root().join(b.allocator, path) catch @panic("OOM");
        const contents = full.root_dir.handle.readFileAlloc(io, full.sub_path, b.allocator, .unlimited) catch |err|
            std.process.fatal("unable to read {s}: {t}", .{ path, err });
        var size: [8]u8 = undefined;
        std.mem.writeInt(u64, &size, contents.len, .little);
        digest.update(path);
        digest.update(&.{0});
        digest.update(&size);
        digest.update(contents);
    }
    return std.fmt.bytesToHex(digest.finalResult(), .lower);
}

fn lessThan(_: void, lhs: []const u8, rhs: []const u8) bool {
    return std.mem.lessThan(u8, lhs, rhs);
}
