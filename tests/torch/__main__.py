"""CLI entrypoint for `python -m tests.torch <subcommand>`."""

from __future__ import annotations

import argparse
import os
import sys

from . import ensure_python_on_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tests.torch",
        description="PyTorch reference generator, binding tester, and baseline benchmarker for zig-flash-attn.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ref = sub.add_parser(
        "generate-refs",
        help="Generate content-addressed PyTorch reference tensors and SHA-256 metadata.",
    )
    p_ref.add_argument(
        "--cases",
        action="append",
        required=True,
        help="Path to <op>.cases.json or all.cases.json (repeatable for warm batch runs).",
    )
    p_ref.add_argument("--out-dir", required=True, help="Output root directory for <ref_cache_key>/ entries.")
    p_ref.add_argument("--cache-dir", default=None, help="Optional persistent per-case cache directory.")
    p_ref.add_argument(
        "--bitwise-hashes-only",
        action="store_true",
        help="Omit .bin payloads for outputs whose tolerance is strictly bitwise.",
    )
    p_ref.add_argument("--lock-file", default=None, help="Optional flock path to serialize CUDA access.")
    p_ref.add_argument("--lib", default=None, help="Optional path to libzigfa.so (sets ZIGFA_LIB_PATH).")
    p_ref.add_argument("--cubins", default=None, help="Optional cubin directory (sets ZIGFA_CUBIN_DIR).")
    p_ref.add_argument("--filter", default=None, help="Optional substring filter on op or case id.")
    p_ref.add_argument("--force", action="store_true", help="Ignore persistent cache entries and regenerate.")
    p_ref.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)

    p_bind = sub.add_parser(
        "test-bindings",
        help="Verify eager, torch.compile(cpp_wrapper), and grouped AOTInductor through python/zigfa/.",
    )
    p_bind.add_argument(
        "--op",
        action="append",
        required=True,
        help="Registered op name (repeatable for warm 1-process-per-GPU batch runs).",
    )
    p_bind.add_argument(
        "--cases",
        action="append",
        required=True,
        help="Path to <op>.cases.json (paired 1:1 with --op, or one combined cases JSON).",
    )
    p_bind.add_argument("--out", default=None, help="Optional output JSON path for test summary.")
    p_bind.add_argument("--cache-dir", default=None, help="Optional persistent per-op cache directory.")
    p_bind.add_argument("--lib", default=None, help="Optional path to libzigfa.so (sets ZIGFA_LIB_PATH).")
    p_bind.add_argument("--cubins", default=None, help="Optional cubin directory (sets ZIGFA_CUBIN_DIR).")
    p_bind.add_argument(
        "--op-cubins",
        action="append",
        default=None,
        help="Optional per-op cubin directory (paired 1:1 with --op) for exact per-op cache keys.",
    )
    p_bind.add_argument("--lock-file", default=None, help="Optional flock path to serialize CUDA access.")
    p_bind.add_argument("--gpu-stamp", default=None, help="Optional GPU/driver cache stamp recorded in summary.")
    p_bind.add_argument("--filter", default=None, help="Optional substring filter on case id.")
    p_bind.add_argument("--force", action="store_true", help="Ignore persistent per-op cache entries.")
    p_bind.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p_bind.add_argument(
        "--check-accuracy",
        action="store_true",
        help="Also compare eager outputs against tests.torch.reference.<family>.ref_<op>.",
    )

    p_bench = sub.add_parser(
        "bench-baselines",
        help="Time PyTorch baselines and emit JSONL compatible with `gpu_runner bench --compare`.",
    )
    p_bench.add_argument("--cases", required=True, help="Path to all.cases.json or <op>.cases.json.")
    p_bench.add_argument("--out", required=True, help="Output JSONL path.")
    p_bench.add_argument("--filter", default=None, help="Optional substring filter on op or case id.")
    p_bench.add_argument("--lock-file", default=None, help="Optional flock path to serialize CUDA access.")
    p_bench.add_argument("--lib", default=None, help="Optional path to libzigfa.so (sets ZIGFA_LIB_PATH).")
    p_bench.add_argument("--cubins", default=None, help="Optional cubin directory (sets ZIGFA_CUBIN_DIR).")
    p_bench.add_argument("--warmup", type=int, default=10, help="Warmup iterations per case.")
    p_bench.add_argument("--iters", type=int, default=40, help="Timed iterations per case.")

    return parser


def main(argv: list[str] | None = None) -> int:
    ensure_python_on_path()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "lib", None):
        os.environ["ZIGFA_LIB_PATH"] = args.lib

    from . import runner

    if args.command == "generate-refs":
        return runner.run_generate_refs(
            cases_path=args.cases,
            out_dir=args.out_dir,
            bitwise_hashes_only=args.bitwise_hashes_only,
            lock_file=args.lock_file,
            cubins_dir=args.cubins,
            case_filter=args.filter,
            cache_dir=args.cache_dir,
            force=args.force,
            worker=args.worker,
        )
    if args.command == "test-bindings":
        return runner.run_test_bindings(
            op_name=args.op,
            cases_path=args.cases,
            out_path=args.out,
            cubins_dir=args.cubins,
            op_cubins_dirs=args.op_cubins,
            lock_file=args.lock_file,
            gpu_stamp=args.gpu_stamp,
            case_filter=args.filter,
            check_accuracy=args.check_accuracy,
            cache_dir=args.cache_dir,
            force=args.force,
            worker=args.worker,
        )
    if args.command == "bench-baselines":
        return runner.run_bench_baselines(
            cases_path=args.cases,
            out_path=args.out,
            case_filter=args.filter,
            lock_file=args.lock_file,
            cubins_dir=args.cubins,
            warmup=args.warmup,
            iters=args.iters,
        )
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
