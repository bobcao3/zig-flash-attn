const std = @import("std");
const configurations = @import("src/configs/root.zig");

const Source = configurations.Source;
const dm = configurations.device_module;
const Sha256 = std.crypto.hash.sha2.Sha256;

const catalog = configurations.catalog;
const OpBuildInfo = catalog.OpBuildInfo;
const registered_ops = catalog.registered_ops;

const MatchedOp = struct {
    op: OpBuildInfo,
    cases_json: std.Build.LazyPath,
    op_cubins_wf: *std.Build.Step.WriteFile,
    torch_cubins_wf: *std.Build.Step.WriteFile,
    case_filter: ?[]const u8,
};

fn batchReferenceInputs(
    b: *std.Build,
    run: *std.Build.Step.Run,
    matched: []const MatchedOp,
    allocators: std.Build.LazyPath,
) void {
    run.addFileInput(allocators);
    for ([_][]const u8{
        "tests/torch/runner.py",
        "tests/torch/__main__.py",
        "tests/torch/reference/_common.py",
        "python/zigfa/_ops.py",
        "python/zigfa/quantize.py",
        "python/zigfa/elementwise.py",
    }) |path| run.addFileInput(b.path(path));
    inline for (catalog.families) |f| {
        const needed = for (matched) |m| {
            if (catalog.needs(m.op, f.name)) break true;
        } else false;
        if (needed) run.addFileInput(b.path("tests/torch/reference/" ++ f.name ++ ".py"));
    }
}

const CubinEntry = struct {
    name: []const u8,
    cubin: std.Build.LazyPath,
    family: []const u8 = "attn",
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
    comptime {
        @setEvalBranchQuota(80_000_000);
        catalog.validateFamilies();
        dm.validate(catalog.modules);
    }
    @setEvalBranchQuota(40_000_000);
    const optimize_option =
        b.option(std.lang.Optimize, "kernel-optimize", "Kernel optimization mode");
    const optimize = optimize_option orelse .fast;
    const ptxas_option = b.option([]const u8, "ptxas", "Path to ptxas");
    const profiling = b.option(bool, "profiling", "Record attention forward kernel zones into a profiling buffer") orelse false;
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

    const tools = resolveCudaTools(b, ptxas_option);
    const python = python_opt orelse "python3";

    for (targets orelse &.{}) |target| {
        if (isKnownTarget(target)) continue;
        std.process.fatal("-Dsm={s} names no target of any kernel", .{target});
    }

    const host_target = b.standardTargetOptions(.{
        .default_target = defaultHostTarget(b.graph.host.result),
    });
    const host_optimize_opt = b.option(std.lang.Optimize, "host-optimize", "Host library optimization mode");
    const host_optimize = host_optimize_opt orelse .fast;
    const test_optimize = host_optimize_opt orelse .debug;

    const attn_step = b.step("attn", "Build only the FlashAttention kernels");
    const ops_step = b.step("ops", "Build only the GEMM, norm, quantization, GLU, and elementwise kernels");
    const host_step = b.step("host", "Build libzigfa.so and generate python/zigfa/_output_allocators.py");

    const profiling_opts = b.addOptions();
    profiling_opts.addOption(bool, "profiling", profiling);
    const profiling_mod = profiling_opts.createModule();
    const profiling_off_opts = b.addOptions();
    profiling_off_opts.addOption(bool, "profiling", false);
    const profiling_off_mod = profiling_off_opts.createModule();

    var cubins: std.ArrayList(CubinEntry) = .empty;
    buildAttn(b, attn_step, optimize, profiling_mod, tools, targets, &cubins);
    buildOps(b, ops_step, optimize_option, optimize, profiling_off_mod, tools, targets, &cubins);
    const sol_cubin = buildSolCubin(b, ops_step, optimize, tools, targets);

    const native_target = b.graph.host;
    const host_artifacts = buildHost(b, host_step, host_target, native_target, host_optimize, test_optimize, profiling_mod);

    b.getInstallStep().dependOn(attn_step);
    b.getInstallStep().dependOn(ops_step);
    b.getInstallStep().dependOn(host_step);

    const all_step = b.step("all", "Build all kernels and the host library");
    all_step.dependOn(b.getInstallStep());

    // Build test/benchmark tools & Kit.zig TUI integration
    const kit_dep = b.createNamespace().dependency("kit", .{
        .target = host_target,
        .optimize = host_optimize,
    });
    const kit_mod = kit_dep.module("kit");
    const kit_test_mod = if (test_optimize == host_optimize)
        kit_mod
    else
        b.createNamespace().dependency("kit", .{
            .target = host_target,
            .optimize = test_optimize,
        }).module("kit");

    const dump_json_exe = buildDumpJson(
        b,
        native_target,
        test_optimize,
        host_artifacts.native_configs_mod,
        host_artifacts.native_meta_mod,
        host_artifacts.native_layouts,
    );
    const report_gen_exe = buildReportGen(
        b,
        native_target,
        test_optimize,
        host_artifacts.native_configs_mod,
        host_artifacts.native_meta_mod,
        host_artifacts.native_layouts,
    );
    const gpu_runner_exe = buildGpuRunner(
        b,
        host_target,
        host_optimize,
        host_artifacts.configs_mod,
        host_artifacts.meta_mod,
        host_artifacts.layouts,
        host_artifacts.lib,
        kit_mod,
    );
    const gpu_runner_step = b.step("gpu-runner", "Build gpu_runner and libzigfa.so without rebuilding cubins");
    gpu_runner_step.dependOn(host_step);
    gpu_runner_step.dependOn(&b.addInstallArtifact(gpu_runner_exe, .{}).step);

    // Pure-CPU host unit & multi-arch property tests (zero GPU required)
    const test_layouts = if (test_optimize == host_optimize)
        host_artifacts.layouts
    else
        createLayoutMods(b, host_target, test_optimize);
    const test_configs_mod = if (test_optimize == host_optimize)
        host_artifacts.configs_mod
    else
        b.createModule(.{
            .root_source_file = b.path("src/configs/root.zig"),
            .target = host_target,
            .optimize = test_optimize,
            .imports = &.{.{ .name = "profiling_opts", .module = profiling_mod }},
        });
    const test_meta_mod = if (test_optimize == host_optimize)
        host_artifacts.meta_mod
    else
        hostRoot(b, test_configs_mod, test_layouts);

    const test_host_step = b.step("test-host", "Run pure-CPU layout, multi-arch workspace bound, and TUI unit tests");
    buildTestHost(b, test_host_step, host_target, test_optimize, test_configs_mod, test_meta_mod, test_layouts, kit_test_mod, force);

    // Local GPU steps (`test`, `test-torch`, `bench`) target only the local GPU SM when `-Dsm`
    // is omitted, while `all`, `ops`, `attn`, and `test-bundle` remain full-matrix.
    var local_cubins: std.ArrayList(CubinEntry) = .empty;
    const local_sm = if (targets == null) queryLocalSm(b) else null;
    if (local_sm) |sm| {
        collectLocalCubins(b, optimize, profiling_mod, profiling_off_mod, tools, sm, &local_cubins);
    }
    const test_cubins: []const CubinEntry = if (local_sm != null) local_cubins.items else cubins.items;
    const test_sol_cubin: ?std.Build.LazyPath = if (local_sm) |sm|
        buildSolCubinLocal(b, optimize, tools, sm)
    else
        sol_cubin;

    // Shared helper cubin directory for local PyTorch reference generation (randn + quantize cubins only)
    const refgen_cubins_wf = b.addWriteFiles();
    for (test_cubins) |entry| {
        if (std.mem.eql(u8, entry.name, "randn_sm80") or std.mem.eql(u8, entry.family, "quantize")) {
            _ = refgen_cubins_wf.addCopyFile(entry.cubin, b.fmt("{s}.cubin", .{entry.name}));
        }
    }

    // All local-target cubins directory (including sol_bw.cubin) for bench and fallback verify
    const all_cubins_wf = b.addWriteFiles();
    for (test_cubins) |entry| {
        _ = all_cubins_wf.addCopyFile(entry.cubin, b.fmt("{s}.cubin", .{entry.name}));
    }
    if (test_sol_cubin) |sc| {
        _ = all_cubins_wf.addCopyFile(sc, "sol_bw.cubin");
    }

    // Cached `test`, `test-torch`, and `test-bundle` DAGs
    const test_step = b.step("test", "Run per-op cached GPU accuracy verification with Kit.zig TUI summary");
    const test_torch_step = b.step("test-torch", "Run warm 1-process-per-GPU PyTorch eager, cpp_wrapper, and AOTInductor checks");
    const bench_step = b.step("bench", "Run live SoL calibration and cold-L2 GPU benchmarks with Kit.zig TUI");
    const bundle_step = b.step("test-bundle", "Package self-contained zig-out/test-bundle/ for remote GPU testing");

    const session_ts_run = b.addRunArtifact(gpu_runner_exe);
    session_ts_run.addArg("timestamp");
    session_ts_run.has_side_effects = true;
    const session_ts = session_ts_run.captureStdOut(.{ .trim_whitespace = .all });

    const report_cmd = b.addRunArtifact(gpu_runner_exe);
    report_cmd.addArg("report-tests");
    report_cmd.addFileContentArg2(session_ts, .{ .prefix = "--fresh-since=" });
    report_cmd.addArg("--results");
    report_cmd.stdio = .inherit;
    report_cmd.has_side_effects = true;
    const case_owner = if (filter) |f| blk: {
        for (registered_ops) |op| if (matchesFilter(f, op.name, op.family)) break :blk null;
        break :blk catalog.owner(f);
    } else null;

    // Bundle staging (always uses full-matrix `cubins` / `sol_cubin` unless `-Dsm` was set)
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

    var matched_cases: std.ArrayList(MatchedOp) = .empty;
    var non_attn_cubins_wf: ?*std.Build.Step.WriteFile = null;
    var has_compositions = false;

    for (registered_ops) |op| {
        const op_matches_filter = matchesFilter(filter, op.name, op.family) or std.mem.eql(u8, case_owner orelse "", op.name);
        if (!op_matches_filter) continue;

        // Step 1: dump_json --op=X -> X.cases.json (cached)
        const dump_run = b.addRunArtifact(dump_json_exe);
        dump_run.addArg(b.fmt("--op={s}", .{op.name}));
        const cases_json = dump_run.addOutputFileArg2(b.fmt("{s}.cases.json", .{op.name}), .{ .prefix = "--out=" });

        // Per-op minimal cubin directory so editing one kernel only invalidates its ops.
        const op_cubins_wf = b.addWriteFiles();
        for (test_cubins) |entry| {
            if (opNeedsCubin(op, entry)) {
                _ = op_cubins_wf.addCopyFile(entry.cubin, b.fmt("{s}.cubin", .{entry.name}));
            }
        }

        const is_composition = std.mem.eql(u8, op.name, "combine_tokens_bf16") or std.mem.eql(u8, op.name, "rms_norm_varlen");
        const op_torch_cubins = if (is_composition) blk: {
            has_compositions = true;
            if (non_attn_cubins_wf == null) {
                const wf = b.addWriteFiles();
                for (test_cubins) |entry| {
                    if (entry.is_attn) continue;
                    _ = wf.addCopyFile(entry.cubin, b.fmt("{s}.cubin", .{entry.name}));
                }
                non_attn_cubins_wf = wf;
            }
            break :blk non_attn_cubins_wf.?;
        } else op_cubins_wf;

        matched_cases.append(b.allocator, .{
            .op = op,
            .cases_json = cases_json,
            .op_cubins_wf = op_cubins_wf,
            .torch_cubins_wf = op_torch_cubins,
            .case_filter = if (!matchesFilter(filter, op.name, op.family)) filter else null,
        }) catch @panic("OOM");
    }

    if (matched_cases.items.len > 0) {
        // Step 2: ONE warm 1-process-per-GPU PyTorch `generate-refs` invocation for all matched ops,
        // backed by persistent per-case caching in `.zig-cache/torch-refs`.
        const ref_run = b.addSystemCommand(&.{ python, "-m", "tests.torch", "generate-refs" });
        for (matched_cases.items) |m| {
            ref_run.addFileArg2(m.cases_json, .{ .prefix = "--cases=" });
        }
        if (matched_cases.items.len == 1) {
            if (matched_cases.items[0].case_filter) |cf| {
                ref_run.addArg(b.fmt("--filter={s}", .{cf}));
            }
        }
        const refs_dir = ref_run.addOutputDirectoryArg2("matched.refs", .{ .prefix = "--out-dir=" });
        ref_run.addArg("--cache-dir=.zig-cache/torch-refs");
        ref_run.addFileArg2(host_artifacts.lib.getEmittedBin(), .{ .prefix = "--lib=" });
        ref_run.addDirectoryArg2(refgen_cubins_wf.getDirectory(), .{ .prefix = "--cubins=" });
        ref_run.addArg("--lock-file=.zig-cache/gpu.lock");
        batchReferenceInputs(b, ref_run, matched_cases.items, host_artifacts.allocators_py);

        // Bundle reference generation (honors -Dbundle-bitwise-hashes-only in ONE warm batch)
        const bundle_ref_dir = if (bundle_hashes_only) blk: {
            const bref = b.addSystemCommand(&.{ python, "-m", "tests.torch", "generate-refs", "--bitwise-hashes-only" });
            for (matched_cases.items) |m| {
                bref.addFileArg2(m.cases_json, .{ .prefix = "--cases=" });
            }
            if (matched_cases.items.len == 1) {
                if (matched_cases.items[0].case_filter) |cf| {
                    bref.addArg(b.fmt("--filter={s}", .{cf}));
                }
            }
            const bdir = bref.addOutputDirectoryArg2("bundle.refs", .{ .prefix = "--out-dir=" });
            bref.addArg("--cache-dir=.zig-cache/torch-refs");
            bref.addFileArg2(host_artifacts.lib.getEmittedBin(), .{ .prefix = "--lib=" });
            bref.addDirectoryArg2(refgen_cubins_wf.getDirectory(), .{ .prefix = "--cubins=" });
            bref.addArg("--lock-file=.zig-cache/gpu.lock");
            batchReferenceInputs(b, bref, matched_cases.items, host_artifacts.allocators_py);
            break :blk bdir;
        } else refs_dir;
        bundle_step.dependOn(&b.addInstallDirectory(.{
            .source_dir = bundle_ref_dir,
            .install_dir = .prefix,
            .install_subdir = "test-bundle/refs",
        }).step);

        // Step 3: per-op cached `gpu_runner verify --op=X -> X.result.json`
        for (matched_cases.items) |m| {
            const gpu_run = b.addRunArtifact(gpu_runner_exe);
            gpu_run.step.dependOn(&session_ts_run.step);
            gpu_run.addArgs(&.{ "verify", b.fmt("--op={s}", .{m.op.name}), "--lock-file=.zig-cache/gpu.lock" });
            gpu_run.addDirectoryArg2(m.op_cubins_wf.getDirectory(), .{ .prefix = "--cubins=" });
            gpu_run.addDirectoryArg2(refs_dir, .{ .prefix = "--refs=" });
            gpu_run.addFileInput(m.cases_json);
            if (m.case_filter) |cf| gpu_run.addArg(b.fmt("--filter={s}", .{cf}));
            const result_json = gpu_run.addOutputFileArg2(b.fmt("{s}.result.json", .{m.op.name}), .{ .prefix = "--out-result=" });
            if (force) gpu_run.has_side_effects = true;
            report_cmd.addFileArg(result_json);
        }
        test_step.dependOn(&report_cmd.step);

        // ONE warm 1-process-per-GPU PyTorch `test-bindings` batch for all matched ops,
        // backed by per-op persistent caching in `.zig-cache/torch-bindings`.
        const torch_cubins_wf = b.addWriteFiles();
        for (test_cubins) |entry| {
            const needed = (has_compositions and !entry.is_attn) or for (matched_cases.items) |m| {
                if (opNeedsCubin(m.op, entry)) break true;
            } else false;
            if (needed) {
                _ = torch_cubins_wf.addCopyFile(entry.cubin, b.fmt("{s}.cubin", .{entry.name}));
            }
        }

        const torch_run = b.addSystemCommand(&.{ python, "-m", "tests.torch", "test-bindings" });
        for (matched_cases.items) |m| {
            torch_run.addArg(b.fmt("--op={s}", .{m.op.name}));
            torch_run.addFileArg2(m.cases_json, .{ .prefix = "--cases=" });
            torch_run.addDirectoryArg2(m.torch_cubins_wf.getDirectory(), .{ .prefix = "--op-cubins=" });
        }
        if (matched_cases.items.len == 1) {
            if (matched_cases.items[0].case_filter) |cf| {
                torch_run.addArg(b.fmt("--filter={s}", .{cf}));
            }
        }
        torch_run.addArg("--lock-file=.zig-cache/gpu.lock");
        torch_run.addArg("--cache-dir=.zig-cache/torch-bindings");
        if (force) torch_run.addArg("--force");
        torch_run.addFileArg2(host_artifacts.lib.getEmittedBin(), .{ .prefix = "--lib=" });
        torch_run.addDirectoryArg2(torch_cubins_wf.getDirectory(), .{ .prefix = "--cubins=" });
        const torch_out = torch_run.addOutputFileArg2("matched.torch.json", .{ .prefix = "--out=" });
        _ = torch_out;
        torch_run.addFileInput(host_artifacts.allocators_py);
        torch_run.addFileInput(b.path("python/zigfa/_ops.py"));
        torch_run.addFileInput(b.path("python/zigfa/__init__.py"));
        torch_run.addFileInput(b.path("tests/torch/runner.py"));
        torch_run.addFileInput(b.path("tests/torch/__main__.py"));
        inline for (catalog.families) |f| {
            const fam_matched = for (matched_cases.items) |m| {
                if (std.mem.eql(u8, m.op.family, f.name)) break true;
            } else false;
            if (fam_matched or (has_compositions and !std.mem.eql(u8, f.name, "attn") and !std.mem.eql(u8, f.name, "elementwise"))) {
                torch_run.addFileInput(b.path("python/zigfa/" ++ f.name ++ ".py"));
            }
            if (fam_matched) {
                torch_run.addFileInput(b.path("tests/torch/reference/" ++ f.name ++ ".py"));
            }
        }
        if (has_compositions) {
            torch_run.addFileInput(b.path("tests/torch/compositions.py"));
            torch_run.addFileInput(b.path("tests/torch/reference/_common.py"));
            torch_run.addFileInput(b.path("tests/torch/reference/quantize.py"));
            torch_run.addFileInput(b.path("tests/torch/reference/activations.py"));
            torch_run.addFileInput(b.path("tests/torch/reference/moe.py"));
        }
        if (force) torch_run.has_side_effects = true;
        test_torch_step.dependOn(&torch_run.step);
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
        filtered_ref_run.addArg("--cache-dir=.zig-cache/torch-refs");
        filtered_ref_run.addFileArg2(host_artifacts.lib.getEmittedBin(), .{ .prefix = "--lib=" });
        filtered_ref_run.addDirectoryArg2(refgen_cubins_wf.getDirectory(), .{ .prefix = "--cubins=" });
        filtered_ref_run.addArg(b.fmt("--filter={s}", .{f}));
        filtered_ref_run.addArg("--lock-file=.zig-cache/gpu.lock");
        filtered_ref_run.addFileInput(host_artifacts.allocators_py);
        filtered_ref_run.addFileInput(b.path("tests/torch/runner.py"));
        filtered_ref_run.addFileInput(b.path("tests/torch/__main__.py"));
        filtered_ref_run.addFileInput(b.path("tests/torch/reference/_common.py"));
        inline for (catalog.families) |fam| {
            filtered_ref_run.addFileInput(b.path(b.fmt("tests/torch/reference/{s}.py", .{fam.name})));
        }

        const fallback_run = b.addRunArtifact(gpu_runner_exe);
        fallback_run.addArgs(&.{
            "verify",
            b.fmt("--filter={s}", .{f}),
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
    return std.mem.eql(u8, entry.name, "randn_sm80") or catalog.needs(op, entry.family);
}

const CudaTools = struct {
    ptxas: std.Build.LazyPath,
    fatbinary: std.Build.LazyPath,
};

fn resolveCudaTools(b: *std.Build, ptxas_option: ?[]const u8) CudaTools {
    const ptxas: std.Build.LazyPath = if (ptxas_option) |opt|
        if (std.fs.path.dirname(opt) != null)
            b.graph.cwdRelativePath(opt)
        else
            b.findProgramLazy(.{ .names = &.{opt} })
    else
        b.findProgramLazy(.{ .names = &.{"ptxas"} });
    return .{
        .ptxas = ptxas,
        .fatbinary = ptxas.dirname().path(b, "fatbinary"),
    };
}

fn assembleCubin(
    b: *std.Build,
    ptxas: std.Build.LazyPath,
    ptx: std.Build.LazyPath,
    module_name: []const u8,
    target: []const u8,
) std.Build.LazyPath {
    const assemble = b.addRunFile(ptxas);
    assemble.addArg(b.fmt("-arch={s}", .{target}));
    assemble.addFileArg2(ptx, .{});
    assemble.addArg("-o");
    return assemble.addOutputFileArg2(b.fmt("{s}.{s}.cubin", .{ module_name, target }), .{});
}

fn queryLocalSm(b: *std.Build) ?[]const u8 {
    b.graph.poisonCache();
    const res = std.process.run(b.allocator, b.graph.io, .{
        .argv = &.{
            "nvidia-smi",
            "--query-gpu=compute_cap",
            "--format=csv,noheader",
        },
    }) catch return null;
    if (res.term != .exited or res.term.exited != 0) return null;
    var lines = std.mem.splitScalar(u8, std.mem.trim(u8, res.stdout, " \t\r\n"), '\n');
    const cap = std.mem.trim(u8, lines.first(), " \t\r\n");
    if (std.mem.eql(u8, cap, "8.0")) return "sm_80";
    if (std.mem.eql(u8, cap, "8.6")) return "sm_86";
    if (std.mem.eql(u8, cap, "8.9")) return "sm_89";
    if (std.mem.eql(u8, cap, "9.0")) return "sm_90a";
    if (std.mem.eql(u8, cap, "10.0")) return "sm_100f";
    if (std.mem.eql(u8, cap, "12.0")) return "sm_120f";
    return null;
}

fn collectLocalCubins(
    b: *std.Build,
    optimize: std.lang.Optimize,
    profiling_mod: *std.Build.Module,
    profiling_off_mod: *std.Build.Module,
    tools: CudaTools,
    local_sm: []const u8,
    out: *std.ArrayList(CubinEntry),
) void {
    @setEvalBranchQuota(40_000_000);
    const filter = [_][]const u8{local_sm};
    inline for (catalog.modules) |module| {
        if (comptime module.attention) |inst| {
            var matched = false;
            for (comptime cubinTargets(inst.source)) |target| {
                if (selected(&filter, target)) {
                    matched = true;
                    break;
                }
            }
            if (matched) {
                const ptx = devicePtx(b, module, optimize, ptxTarget(inst.source), profiling_mod);
                const pack = b.addRunFile(tools.fatbinary);
                pack.addArg("-64");
                const cubin = pack.addOutputFileArg2(b.fmt("{s}.local.cubin", .{module.name}), .{ .prefix = "--create=" });
                const image = assembleCubin(b, tools.ptxas, ptx, module.name, local_sm);
                pack.addFileArg2(image, .{ .prefix = b.fmt("--image3=kind=elf,sm={s},file=", .{
                    dm.targetSmSuffix(local_sm),
                }) });
                out.append(b.allocator, .{
                    .name = module.name,
                    .cubin = cubin,
                    .is_attn = true,
                }) catch @panic("OOM");
            }
        } else {
            const module_targets = selectedOpsTargets(b, module, &filter);
            if (module_targets.len > 0) {
                const cpu = dm.ptxCpu(module, local_sm);
                const ptx = devicePtx(b, module, optimize, cpu, profiling_off_mod);
                const pack = opsPack(b, tools.fatbinary, false);
                const cubin = pack.addOutputFileArg2(b.fmt("{s}.local.cubin", .{module.name}), .{ .prefix = "--create=" });
                const image = assembleCubin(b, tools.ptxas, ptx, module.name, local_sm);
                pack.addFileArg2(image, .{ .prefix = b.fmt("--image3=kind=elf,sm={s},file=", .{
                    dm.targetSmSuffix(local_sm),
                }) });
                out.append(b.allocator, .{
                    .name = module.name,
                    .cubin = cubin,
                    .family = comptime familyOf(module),
                }) catch @panic("OOM");
            }
        }
    }
}

fn buildSolCubinLocal(
    b: *std.Build,
    optimize: std.lang.Optimize,
    tools: CudaTools,
    local_sm: []const u8,
) ?std.Build.LazyPath {
    const filter = [_][]const u8{local_sm};
    var matched = false;
    for (solCubinTargets()) |target| {
        if (selected(&filter, target)) {
            matched = true;
            break;
        }
    }
    if (!matched) return null;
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
        .name = "sol_bw_local",
        .use_llvm = false,
        .root_module = sol_mod,
    });
    const ptx = kernel.getEmittedBin();
    const pack = opsPack(b, tools.fatbinary, false);
    const cubin = pack.addOutputFileArg2("sol_bw.local.cubin", .{ .prefix = "--create=" });
    const image = assembleCubin(b, tools.ptxas, ptx, "sol_bw", local_sm);
    pack.addFileArg2(image, .{ .prefix = b.fmt("--image3=kind=elf,sm={s},file=", .{
        dm.targetSmSuffix(local_sm),
    }) });
    return cubin;
}

const LayoutMods = struct {
    device_info: *std.Build.Module,
    layout: *std.Build.Module,
    tolerance: *std.Build.Module,
};

fn createLayoutMods(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
) LayoutMods {
    const device_info = b.createModule(.{
        .root_source_file = b.path("src/host/runtime/device_info.zig"),
        .target = target,
        .optimize = optimize,
    });
    const layout = b.createModule(.{
        .root_source_file = b.path("src/host/runtime/layout.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "device_info", .module = device_info }},
    });
    const tolerance = b.createModule(.{
        .root_source_file = b.path("tests/tolerance.zig"),
        .target = target,
        .optimize = optimize,
    });
    return .{
        .device_info = device_info,
        .layout = layout,
        .tolerance = tolerance,
    };
}

const HostArtifacts = struct {
    lib: *std.Build.Step.Compile,
    configs_mod: *std.Build.Module,
    meta_mod: *std.Build.Module,
    layouts: LayoutMods,
    native_configs_mod: *std.Build.Module,
    native_meta_mod: *std.Build.Module,
    native_layouts: LayoutMods,
    allocators_py: std.Build.LazyPath,
};

fn hostRoot(b: *std.Build, configs: *std.Build.Module, layouts: LayoutMods) *std.Build.Module {
    const runtime = b.createModule(.{ .root_source_file = b.path("src/host/runtime/internal.zig"), .link_libc = true });
    runtime.addImport("configs", configs);
    runtime.addImport("device_info", layouts.device_info);
    runtime.addImport("layout", layouts.layout);
    const host = b.createModule(.{ .root_source_file = b.path("src/host/runtime/framework.zig") });
    host.addImport("runtime", runtime);
    host.addImport("configs", configs);
    const files = b.addWriteFiles();
    var index = std.Io.Writer.Allocating.init(b.allocator);
    var modules: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    inline for (catalog.families) |f| {
        const m = b.createModule(.{ .root_source_file = b.path(f.host_source) });
        m.addImport("configs", configs);
        m.addImport("host", host);
        modules.put(b.allocator, f.name, m) catch @panic("OOM");
        index.writer.print("pub const {s} = @import(\"{s}\");\n", .{ f.name, f.name }) catch @panic("OOM");
    }
    const ops_index = b.createModule(.{ .root_source_file = files.add("ops_index.zig", index.written()) });
    inline for (catalog.families) |f| {
        const m = modules.get(f.name).?;
        for (f.family_deps) |dep| m.addImport(dep, modules.get(dep).?);
        ops_index.addImport(f.name, m);
    }
    const root = b.createModule(.{ .root_source_file = b.path("src/host/root.zig"), .target = configs.resolved_target, .optimize = configs.optimize, .link_libc = true });
    root.addImport("configs", configs);
    root.addImport("runtime", runtime);
    root.addImport("ops_index", ops_index);
    root.addImport("framework", host);
    return root;
}

fn casesIndex(b: *std.Build, host: *std.Build.Module, layouts: LayoutMods) *std.Build.Module {
    const files = b.addWriteFiles();
    var index = std.Io.Writer.Allocating.init(b.allocator);
    for ([_][]const u8{ "kernel_case.zig", "input_builder.zig" }) |n| _ = files.addCopyFile(b.path(b.fmt("tests/{s}", .{n})), n);
    inline for (catalog.families) |f| {
        _ = files.addCopyFile(b.path(f.cases_source), "cases/" ++ f.name ++ ".zig");
        index.writer.print("pub const {s} = @import(\"cases/{s}.zig\");\n", .{ f.name, f.name }) catch @panic("OOM");
    }
    index.writer.writeAll(
        \\const host=@import("host");
        \\pub const catalog=@import("configs").catalog;
        \\pub const kc=@import("kernel_case.zig");
        \\pub fn familyForOp(comptime name:[]const u8) []const u8 {return catalog.registered_ops[host.findIndex(name)].family;}
        \\pub fn casesForOp(comptime name:[]const u8) []const kc.KernelCase(host.all_ops[host.findIndex(name)].Op.Params){
        \\const list=@field(@field(@This(), familyForOp(name)),name++"_cases");
        \\return if (@typeInfo(@TypeOf(list))==.array) &list else list;
        \\}
    ) catch @panic("OOM");
    const m = b.createModule(.{ .root_source_file = files.add("cases_index.zig", index.written()) });
    m.addImport("host", host);
    m.addImport("configs", host.import_table.get("configs").?);
    m.addImport("layout", layouts.layout);
    m.addImport("tolerance", layouts.tolerance);
    return m;
}

fn buildHost(
    b: *std.Build,
    step: *std.Build.Step,
    host_target: std.Build.ResolvedTarget,
    native_target: std.Build.ResolvedTarget,
    host_optimize: std.lang.Optimize,
    test_optimize: std.lang.Optimize,
    profiling_mod: *std.Build.Module,
) HostArtifacts {
    const host_layouts = createLayoutMods(b, host_target, host_optimize);
    const host_configs = b.createModule(.{
        .root_source_file = b.path("src/configs/root.zig"),
        .target = host_target,
        .optimize = host_optimize,
        .imports = &.{.{ .name = "profiling_opts", .module = profiling_mod }},
    });
    const meta_mod = hostRoot(b, host_configs, host_layouts);
    const host_mod = b.createModule(.{ .root_source_file = b.path("src/host/cdylib.zig"), .target = host_target, .optimize = host_optimize, .link_libc = true });
    host_mod.addImport("host", meta_mod);
    host_mod.addImport("runtime", meta_mod.import_table.get("runtime").?);
    const lib = b.addLibrary(.{
        .name = "zigfa",
        .linkage = .dynamic,
        .root_module = host_mod,
    });
    step.dependOn(&b.addInstallArtifact(lib, .{}).step);

    // Build-time host tools run on the build machine even when cross-compiling libzigfa.so.
    const native_layouts_debug = createLayoutMods(b, native_target, .debug);
    const native_configs_debug = b.createModule(.{
        .root_source_file = b.path("src/configs/root.zig"),
        .target = native_target,
        .optimize = .debug,
        .imports = &.{.{ .name = "profiling_opts", .module = profiling_mod }},
    });
    const native_meta_debug = hostRoot(b, native_configs_debug, native_layouts_debug);

    const native_layouts = if (test_optimize == .debug)
        native_layouts_debug
    else
        createLayoutMods(b, native_target, test_optimize);
    const native_configs = if (test_optimize == .debug)
        native_configs_debug
    else
        b.createModule(.{
            .root_source_file = b.path("src/configs/root.zig"),
            .target = native_target,
            .optimize = test_optimize,
            .imports = &.{.{ .name = "profiling_opts", .module = profiling_mod }},
        });
    const native_meta = if (test_optimize == .debug)
        native_meta_debug
    else
        hostRoot(b, native_configs, native_layouts);

    // Build-time Python allocator codegen: emits python/zigfa/_output_allocators.py
    const gen_exe = b.addExecutable(.{
        .name = "emit_python_allocators",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/tools/emit_python_allocators.zig"),
            .target = native_target,
            .optimize = .debug,
            .imports = &.{
                .{ .name = "configs", .module = native_configs_debug },
                .{ .name = "host", .module = native_meta_debug },
            },
        }),
    });
    const run_gen = b.addRunArtifact(gen_exe);
    const allocators_py = run_gen.addOutputFileArg("_output_allocators.py");
    const update_py = b.addUpdateSourceFiles();
    update_py.addCopyFileToSource(allocators_py, "python/zigfa/_output_allocators.py");
    step.dependOn(&update_py.step);

    return .{
        .lib = lib,
        .configs_mod = host_configs,
        .meta_mod = meta_mod,
        .layouts = host_layouts,
        .native_configs_mod = native_configs,
        .native_meta_mod = native_meta,
        .native_layouts = native_layouts,
        .allocators_py = allocators_py,
    };
}

fn buildDumpJson(
    b: *std.Build,
    host_target: std.Build.ResolvedTarget,
    host_optimize: std.lang.Optimize,
    configs_mod: *std.Build.Module,
    meta_mod: *std.Build.Module,
    layouts: LayoutMods,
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
                .{ .name = "cases_index", .module = casesIndex(b, meta_mod, layouts) },
                .{ .name = "layout", .module = layouts.layout },
                .{ .name = "tolerance", .module = layouts.tolerance },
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
    layouts: LayoutMods,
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
                .{ .name = "cases_index", .module = casesIndex(b, meta_mod, layouts) },
                .{ .name = "layout", .module = layouts.layout },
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
    layouts: LayoutMods,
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
            .{ .name = "cases_index", .module = casesIndex(b, meta_mod, layouts) },
            .{ .name = "layout", .module = layouts.layout },
            .{ .name = "tolerance", .module = layouts.tolerance },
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
    test_optimize: std.lang.Optimize,
    configs_mod: *std.Build.Module,
    meta_mod: *std.Build.Module,
    layouts: LayoutMods,
    kit_mod: *std.Build.Module,
    force: bool,
) void {
    const hw_base = b.createModule(.{
        .root_source_file = b.path("src/hw/base/root.zig"),
        .target = host_target,
        .optimize = test_optimize,
        .imports = &.{.{ .name = "configs", .module = configs_mod }},
    });
    // Zig only discovers tests in the root module. Stage the same family
    // sources under a test index while production keeps isolated module roots.
    const test_files = b.addWriteFiles();
    _ = test_files.addCopyDirectory(b.path("src/host/ops"), "ops", .{ .include_extensions = &.{".zig"} });
    var index = std.Io.Writer.Allocating.init(b.allocator);
    inline for (catalog.families) |family| {
        index.writer.print("pub const {s} = @import(\"{s}\");\n", .{ family.name, family.host_source["src/host/".len..] }) catch @panic("OOM");
    }
    index.writer.writeAll("test { const ops_index=@This(); @import(\"std\").testing.refAllDecls(ops_index); }\n") catch @panic("OOM");
    const tests = b.createModule(.{ .root_source_file = test_files.add("ops_index.zig", index.written()), .target = host_target, .optimize = test_optimize, .link_libc = true });
    tests.addImport("host", meta_mod.import_table.get("framework").?);
    tests.addImport("configs", configs_mod);
    const families = meta_mod.import_table.get("ops_index").?;
    inline for (catalog.families) |family| tests.addImport(family.name, families.import_table.get(family.name).?);
    const family_tests = b.addTest(.{ .name = "operator_tests", .root_module = tests });
    const run_family_tests = b.addRunArtifact(family_tests);
    if (force) run_family_tests.has_side_effects = true;
    step.dependOn(&run_family_tests.step);
    const host_tests = b.addTest(.{
        .name = "host_tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/host_tests.zig"),
            .target = host_target,
            .optimize = test_optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "configs", .module = configs_mod },
                .{ .name = "hw_base", .module = hw_base },
                .{ .name = "segments", .module = b.createModule(.{ .root_source_file = b.path("src/kernels/gemm/mma_sync/segments.zig"), .target = host_target, .optimize = test_optimize }) },
                .{ .name = "mbarrier", .module = b.createModule(.{
                    .root_source_file = b.path("src/hw/async/mbarrier.zig"),
                    .target = host_target,
                    .optimize = test_optimize,
                    .imports = &.{.{ .name = "hw_base", .module = hw_base }},
                }) },
                .{ .name = "host", .module = meta_mod },
                .{ .name = "cases_index", .module = casesIndex(b, meta_mod, layouts) },
                .{ .name = "layout", .module = layouts.layout },
                .{ .name = "tolerance", .module = layouts.tolerance },
            },
        }),
    });
    negativeTests(b, step, host_target, configs_mod, meta_mod.import_table.get("framework").?);
    const run_host_tests = b.addRunArtifact(host_tests);
    if (force) run_host_tests.has_side_effects = true;
    step.dependOn(&run_host_tests.step);

    const sol_tests = b.addTest(.{
        .name = "sol_bench_tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/sol_bench.zig"),
            .target = host_target,
            .optimize = test_optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "layout", .module = layouts.layout },
            },
        }),
    });
    const run_sol_tests = b.addRunArtifact(sol_tests);
    if (force) run_sol_tests.has_side_effects = true;
    step.dependOn(&run_sol_tests.step);

    const tui_tests = b.addTest(.{
        .name = "tui_report_tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/tui_report.zig"),
            .target = host_target,
            .optimize = test_optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "layout", .module = layouts.layout },
                .{ .name = "tolerance", .module = layouts.tolerance },
                .{ .name = "kit", .module = kit_mod },
            },
        }),
    });
    const run_tui_tests = b.addRunArtifact(tui_tests);
    if (force) run_tui_tests.has_side_effects = true;
    step.dependOn(&run_tui_tests.step);

    const report_gen_tests = b.addTest(.{
        .name = "report_gen_tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/report_gen_core.zig"),
            .target = host_target,
            .optimize = test_optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "layout", .module = layouts.layout },
            },
        }),
    });
    const run_report_gen_tests = b.addRunArtifact(report_gen_tests);
    if (force) run_report_gen_tests.has_side_effects = true;
    step.dependOn(&run_report_gen_tests.step);

    const cupti_timer_tests = b.addTest(.{
        .name = "cupti_timer_tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/cupti_timer.zig"),
            .target = host_target,
            .optimize = test_optimize,
            .link_libc = true,
        }),
    });
    const run_cupti_tests = b.addRunArtifact(cupti_timer_tests);
    if (force) run_cupti_tests.has_side_effects = true;
    step.dependOn(&run_cupti_tests.step);
}

/// Mixed-architecture bundles include a separate ELF image for each target.
/// Keep single-target development builds on the fast default packer.
fn opsPack(b: *std.Build, fatbinary: std.Build.LazyPath, multi: bool) *std.Build.Step.Run {
    const pack = b.addRunFile(fatbinary);
    pack.addArg("-64");
    if (multi) pack.addArgs(&.{ "--compress-all", "--compress-mode=size" });
    return pack;
}

fn buildSolCubin(
    b: *std.Build,
    step: *std.Build.Step,
    optimize: std.lang.Optimize,
    tools: CudaTools,
    targets: ?[]const []const u8,
) ?std.Build.LazyPath {
    const sol_targets = if (targets == null) defaultSolTargets() else solCubinTargets();
    var matched_targets: std.ArrayList([]const u8) = .empty;
    for (sol_targets) |target| {
        if (selected(targets, target)) matched_targets.append(b.allocator, target) catch @panic("OOM");
    }
    if (matched_targets.items.len == 0) return null;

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

    const pack = opsPack(b, tools.fatbinary, matched_targets.items.len > 1);
    const cubin = pack.addOutputFileArg2("sol_bw.cubin", .{ .prefix = "--create=" });
    for (matched_targets.items) |target| {
        if (dm.isPtxTarget(target)) {
            pack.addFileArg2(ptx, .{ .prefix = b.fmt("--image3=kind=ptx,sm={s},file=", .{
                dm.targetSmSuffix(target),
            }) });
        } else {
            const image = assembleCubin(b, tools.ptxas, ptx, "sol_bw", target);
            pack.addFileArg2(image, .{ .prefix = b.fmt("--image3=kind=elf,sm={s},file=", .{
                dm.targetSmSuffix(target),
            }) });
        }
    }
    step.dependOn(&b.addInstallFile(cubin, "cubin/sol_bw.cubin").step);
    return cubin;
}

fn buildAttn(
    b: *std.Build,
    step: *std.Build.Step,
    optimize: std.lang.Optimize,
    profiling_mod: *std.Build.Module,
    tools: CudaTools,
    targets: ?[]const []const u8,
    cubins: *std.ArrayList(CubinEntry),
) void {
    var manifest: std.Io.Writer.Allocating = .init(b.allocator);
    manifest.writer.writeAll("# name") catch @panic("OOM");
    inline for (@typeInfo(configurations.Launch).@"struct".field_names) |field_name| {
        manifest.writer.print(" {s}", .{field_name}) catch @panic("OOM");
    }
    manifest.writer.writeByte('\n') catch @panic("OOM");
    @setEvalBranchQuota(30_000_000);
    inline for (catalog.modules) |module| {
        if (comptime module.attention) |inst| {
            const name = module.name;
            const launch = inst.launch;
            if (addAttnInstance(b, step, module, optimize, profiling_mod, tools, targets, cubins)) {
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
    const files = b.addWriteFiles();
    step.dependOn(&b.addInstallFile(files.add("kernels.manifest", manifest.written()), "kernels.manifest").step);
}

fn buildOps(
    b: *std.Build,
    step: *std.Build.Step,
    optimize_option: ?std.lang.Optimize,
    optimize: std.lang.Optimize,
    profiling_off_mod: *std.Build.Module,
    tools: CudaTools,
    targets: ?[]const []const u8,
    cubins: *std.ArrayList(CubinEntry),
) void {
    @setEvalBranchQuota(40_000_000);
    var manifest: std.Io.Writer.Allocating = .init(b.allocator);
    manifest.writer.writeAll("# kernel module arch") catch @panic("OOM");
    inline for (@typeInfo(dm.LaunchMeta).@"struct".field_names) |field_name| {
        manifest.writer.print(" {s}", .{field_name}) catch @panic("OOM");
    }
    manifest.writer.writeAll("\n# options") catch @panic("OOM");
    if (optimize_option) |mode| {
        manifest.writer.print(" -Dkernel-optimize={t}", .{mode}) catch @panic("OOM");
    }
    for (targets orelse &.{}) |value| {
        manifest.writer.print(" -Dsm={s}", .{value}) catch @panic("OOM");
    }
    manifest.writer.writeByte('\n') catch @panic("OOM");

    var module_installs: std.ArrayList(*std.Build.Step) = .empty;
    inline for (dm.modules) |module| {
        if (comptime module.attention != null) continue;
        const module_targets = selectedOpsTargets(b, module, targets);
        manifest.writer.print("# targets {s}", .{module.name}) catch @panic("OOM");
        for (module_targets) |target| {
            manifest.writer.print(" {s}", .{target}) catch @panic("OOM");
        }
        manifest.writer.writeByte('\n') catch @panic("OOM");
        inline for (module.kernels) |kernel| {
            manifest.writer.print("{s} {s} {d}", .{ kernel.Key.symbol, module.name, module.arch }) catch
                @panic("OOM");
            inline for (@typeInfo(dm.LaunchMeta).@"struct".field_names) |field_name| {
                manifest.writer.print(" {d}", .{@field(kernel.launch, field_name)}) catch
                    @panic("OOM");
            }
            manifest.writer.writeByte('\n') catch @panic("OOM");
        }
        addOpsModule(b, module, optimize, profiling_off_mod, tools, module_targets, &module_installs, cubins);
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
    @setEvalBranchQuota(40_000_000);
    inline for (comptime std.enums.values(Source)) |source| {
        for (comptime cubinTargets(source)) |target| {
            if (std.mem.eql(u8, target, name)) return true;
        }
    }
    inline for (dm.modules) |module| {
        if (comptime module.attention != null) continue;
        for (comptime dm.cubinTargets(module)) |target| {
            if (std.mem.eql(u8, target, name)) return true;
        }
    }
    return false;
}

fn selectedOpsTargets(
    b: *std.Build,
    comptime module: dm.DeviceModule,
    filter: ?[]const []const u8,
) []const []const u8 {
    if (filter == null) return comptime dm.defaultTargets(module);
    var list: std.ArrayList([]const u8) = .empty;
    for (comptime dm.cubinTargets(module)) |target| {
        if (selected(filter, target)) list.append(b.allocator, target) catch @panic("OOM");
    }
    return list.items;
}

fn addAttnInstance(
    b: *std.Build,
    step: *std.Build.Step,
    comptime module: dm.DeviceModule,
    optimize: std.lang.Optimize,
    profiling_mod: *std.Build.Module,
    tools: CudaTools,
    targets: ?[]const []const u8,
    cubins: *std.ArrayList(CubinEntry),
) bool {
    const source = comptime module.attention.?.source;
    const attn_targets = if (targets == null) comptime defaultAttnTargets(source) else comptime cubinTargets(source);
    var matched_targets: std.ArrayList([]const u8) = .empty;
    for (attn_targets) |target| {
        if (selected(targets, target)) matched_targets.append(b.allocator, target) catch @panic("OOM");
    }
    if (matched_targets.items.len == 0) return false;

    const name = module.name;
    const ptx = devicePtx(b, module, optimize, ptxTarget(source), profiling_mod);
    step.dependOn(&b.addInstallFile(ptx, b.fmt("ptx/{s}.ptx", .{name})).step);
    const pack = b.addRunFile(tools.fatbinary);
    pack.addArg("-64");
    const cubin = pack.addOutputFileArg2(b.fmt("{s}.cubin", .{name}), .{ .prefix = "--create=" });
    for (matched_targets.items) |target| {
        if (dm.isPtxTarget(target)) {
            pack.addFileArg2(ptx, .{ .prefix = b.fmt("--image3=kind=ptx,sm={s},file=", .{
                dm.targetSmSuffix(target),
            }) });
        } else {
            const image = assembleCubin(b, tools.ptxas, ptx, name, target);
            pack.addFileArg2(image, .{ .prefix = b.fmt("--image3=kind=elf,sm={s},file=", .{
                dm.targetSmSuffix(target),
            }) });
        }
    }
    step.dependOn(&b.addInstallFile(cubin, b.fmt("cubin/{s}.cubin", .{name})).step);
    cubins.append(b.allocator, .{
        .name = name,
        .cubin = cubin,
        .is_attn = true,
    }) catch @panic("OOM");
    return true;
}

fn familyOf(comptime module: dm.DeviceModule) []const u8 {
    for (catalog.families) |family| for (family.config.modules) |m| {
        if (std.mem.eql(u8, module.name, m.name)) return family.name;
    };
    unreachable;
}

const DeviceGraph = struct {
    b: *std.Build,
    configs: *std.Build.Module,
    cache: std.StringHashMapUnmanaged(*std.Build.Module) = .empty,
    fn resolve(g: *DeviceGraph, spec: dm.DeviceImport) *std.Build.Module {
        if (g.cache.get(spec.name)) |m| return m;
        const m = g.b.createModule(.{ .root_source_file = g.b.path(spec.path), .target = g.configs.resolved_target, .optimize = g.configs.optimize });
        m.addImport("configs", g.configs);
        g.cache.put(g.b.allocator, spec.name, m) catch @panic("OOM");
        for (spec.imports) |dep| m.addImport(dep.name, g.resolve(dep));
        return m;
    }
};

fn devicePtx(
    b: *std.Build,
    comptime module: dm.DeviceModule,
    optimize: std.lang.Optimize,
    cpu: []const u8,
    profiling_mod: *std.Build.Module,
) std.Build.LazyPath {
    const device_target = b.resolveTargetQuery(std.Target.Query.parse(.{
        .arch_os_abi = "nvptx64-cuda",
        .cpu_features = b.fmt("{s}+ptx90", .{cpu}),
    }) catch @panic("invalid target"));
    const device_configs = b.createModule(.{
        .root_source_file = b.path("src/configs/root.zig"),
        .target = device_target,
        .optimize = optimize,
        .imports = &.{.{ .name = "profiling_opts", .module = profiling_mod }},
    });
    var graph: DeviceGraph = .{ .b = b, .configs = device_configs };
    const opts = b.addOptions();
    if (module.attention) |inst| {
        opts.addOption([]const u8, "source", @tagName(inst.source));
        opts.addOption(u32, "head_dim", inst.head_dim);
        opts.addOption(usize, "variant", inst.variant_index);
    } else {
        inline for (catalog.families) |family| {
            if (comptime std.mem.eql(u8, family.name, familyOf(module))) {
                const idx = comptime for (family.config.modules, 0..) |m, i| {
                    if (std.mem.eql(u8, m.name, module.name)) break i;
                } else unreachable;
                opts.addOption([]const u8, "family", family.name);
                opts.addOption(usize, "module_index", idx);
            }
        }
    }
    const root_mod = b.createModule(.{
        .root_source_file = b.path("src/kernels/export_entry.zig"),
        .target = device_target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "configs", .module = device_configs },
            .{ .name = "build_options", .module = opts.createModule() },
            .{ .name = "device", .module = graph.resolve(module.package) },
        },
    });
    const own = module.attention != null or std.mem.eql(u8, cpu, dm.ownCpu(module));
    const kernel = b.addExecutable(.{
        .name = if (own) module.name else b.fmt("{s}_sm{s}", .{ module.name, cpu["sm_".len..] }),
        .use_llvm = false,
        .root_module = root_mod,
    });
    return kernel.getEmittedBin();
}

fn addOpsModule(
    b: *std.Build,
    comptime module: dm.DeviceModule,
    optimize: std.lang.Optimize,
    profiling_off_mod: *std.Build.Module,
    tools: CudaTools,
    targets: []const []const u8,
    installs: *std.ArrayList(*std.Build.Step),
    cubins: *std.ArrayList(CubinEntry),
) void {
    if (targets.len == 0) return;
    const pack = opsPack(b, tools.fatbinary, targets.len > 1);
    const cubin = pack.addOutputFileArg2(b.fmt("{s}.cubin", .{module.name}), .{ .prefix = "--create=" });
    var cpus: [8][]const u8 = undefined;
    var ptxs: [8]std.Build.LazyPath = undefined;
    var compiled: usize = 0;
    for (targets) |target| {
        const cpu = dm.ptxCpu(module, target);
        const ptx = for (cpus[0..compiled], ptxs[0..compiled]) |known, known_ptx| {
            if (std.mem.eql(u8, known, cpu)) break known_ptx;
        } else ptx: {
            const ptx = devicePtx(b, module, optimize, cpu, profiling_off_mod);
            const name = if (std.mem.eql(u8, cpu, dm.ownCpu(module)))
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
        if (dm.isPtxTarget(target)) {
            pack.addFileArg2(ptx, .{ .prefix = b.fmt("--image3=kind=ptx,sm={s},file=", .{
                dm.targetSmSuffix(target),
            }) });
        } else {
            const image = assembleCubin(b, tools.ptxas, ptx, module.name, target);
            pack.addFileArg2(image, .{ .prefix = b.fmt("--image3=kind=elf,sm={s},file=", .{
                dm.targetSmSuffix(target),
            }) });
        }
    }
    const cubin_install = b.addInstallFile(cubin, b.fmt("cubin/{s}.cubin", .{module.name}));
    installs.append(b.allocator, &cubin_install.step) catch @panic("OOM");
    cubins.append(b.allocator, .{
        .name = module.name,
        .cubin = cubin,
        .family = comptime familyOf(module),
    }) catch @panic("OOM");
}

fn negativeTests(b: *std.Build, step: *std.Build.Step, target: std.Build.ResolvedTarget, configs: *std.Build.Module, host: *std.Build.Module) void {
    const kernel_abi_mod = b.createModule(.{
        .root_source_file = b.path("src/configs/kernel_abi.zig"),
        .target = target,
    });
    const catalog_mod = b.createModule(.{
        .root_source_file = b.path("src/configs/catalog.zig"),
        .target = target,
        .imports = &.{.{ .name = "profiling_opts", .module = configs.import_table.get("profiling_opts").? }},
    });
    const GuardKind = enum { configs_only, configs_and_host, kernel_abi_only, catalog_only, isolated };
    const Guard = struct {
        kind: GuardKind,
        source: []const u8,
        expected: []const u8,
    };
    const guards = [_]Guard{
        .{
            .kind = .configs_only,
            .source =
            \\const dm = @import("configs").device_module;
            \\comptime {
            \\    @setEvalBranchQuota(4000000);
            \\    _ = dm.slot(struct {});
            \\}
            \\
            ,
            .expected = "absent specialization key",
        },
        .{
            .kind = .configs_only,
            .source =
            \\const cfg = @import("configs");
            \\const dm = cfg.device_module;
            \\const original = cfg.elementwise.modules[0];
            \\const kernel = original.kernels[0];
            \\comptime {
            \\    @setEvalBranchQuota(4000000);
            \\    var m = original;
            \\    m.kernels = &.{ kernel, kernel };
            \\    dm.validate(&.{m});
            \\}
            \\
            ,
            .expected = "duplicate specialization key",
        },
        .{
            .kind = .configs_only,
            .source =
            \\const cfg = @import("configs");
            \\const dm = cfg.device_module;
            \\const original = cfg.elementwise.modules[0];
            \\const kernel = original.kernels[0];
            \\comptime {
            \\    @setEvalBranchQuota(4000000);
            \\    var m = original;
            \\    var copy = kernel;
            \\    copy.Key = struct {
            \\        pub const symbol = kernel.Key.symbol;
            \\    };
            \\    m.kernels = &.{ kernel, copy };
            \\    dm.validate(&.{m});
            \\}
            \\
            ,
            .expected = "duplicate kernel symbol",
        },
        .{
            .kind = .configs_only,
            .source =
            \\const cfg = @import("configs");
            \\const dm = cfg.device_module;
            \\const original = cfg.elementwise.modules[0];
            \\const kernel = original.kernels[0];
            \\comptime {
            \\    @setEvalBranchQuota(4000000);
            \\    var m = original;
            \\    m.name = "oversized";
            \\    m.kernels = &@as([17]dm.KernelSpec, @splat(kernel));
            \\    dm.validate(&.{m});
            \\}
            \\
            ,
            .expected = "more than 16 kernels in module oversized",
        },
        .{
            .kind = .kernel_abi_only,
            .source =
            \\const kernel_abi = @import("kernel_abi");
            \\comptime {
            \\    kernel_abi.validate(struct { activation: u32 });
            \\}
            \\
            ,
            .expected = "runtime specialization field: activation",
        },
        .{
            .kind = .catalog_only,
            .source =
            \\const catalog = @import("catalog");
            \\comptime {
            \\    _ = catalog.operator(struct {}, catalog.operators[0].name);
            \\}
            \\
            ,
            .expected = "missing operator axpby",
        },
        .{
            .kind = .isolated,
            .source =
            \\comptime {
            \\    _ = @import("../runtime/driver.zig");
            \\}
            \\
            ,
            .expected = "outside module path",
        },
        .{
            .kind = .configs_and_host,
            .source =
            \\const cfg = @import("configs");
            \\const host = @import("host");
            \\const dm = cfg.device_module;
            \\comptime {
            \\    @setEvalBranchQuota(4000000);
            \\    const ctx: host.Context = undefined;
            \\    _ = ctx.launch(dm.slot(cfg.elementwise.axpby.Key(.bf16)), undefined, @as(cfg.kernel_abi.HostArgs(cfg.elementwise.Randn(f32)), undefined)) catch unreachable;
            \\}
            \\
            ,
            .expected = "[0..8],&.{ u64, u64, u32, u32, u32, u32, f32, f32 }[0..8])'",
        },
        .{
            .kind = .kernel_abi_only,
            .source =
            \\const kernel_abi = @import("kernel_abi");
            \\comptime {
            \\    kernel_abi.validate(struct { x: *const u32 });
            \\}
            \\
            ,
            .expected = "kernel ABI pointer must be many-item ([*]T): x",
        },
    };
    const files = b.addWriteFiles();
    for (guards, 0..) |guard, i| {
        const file = if (guard.kind == .isolated) blk: {
            const isolated_files = b.addWriteFiles();
            break :blk isolated_files.add(b.fmt("ops/invalid{d}.zig", .{i}), guard.source);
        } else files.add(b.fmt("ops/invalid{d}.zig", .{i}), guard.source);
        const imports: []const std.Build.Module.Import = switch (guard.kind) {
            .configs_only => &.{.{ .name = "configs", .module = configs }},
            .configs_and_host => &.{
                .{ .name = "configs", .module = configs },
                .{ .name = "host", .module = host },
            },
            .kernel_abi_only => &.{.{ .name = "kernel_abi", .module = kernel_abi_mod }},
            .catalog_only => &.{.{ .name = "catalog", .module = catalog_mod }},
            .isolated => &.{},
        };
        const check = b.addObject(.{
            .name = b.fmt("invalid{d}", .{i}),
            .root_module = b.createModule(.{
                .root_source_file = file,
                .target = target,
                .imports = imports,
            }),
        });
        check.expect_errors = .{ .contains = guard.expected };
        step.dependOn(&check.step);
    }
}
