"""Reusable Modal remote GPU benchmark fleet collector.

Uploads the prebuilt `gpu_runner` binary, `libzigfa.so`, and `.cubin` images once to a
Modal Volume, fans out `gpu_runner bench --skip-unsupported --jsonl=...` in parallel across
the requested GPU fleet (zero PyTorch required in the remote container), and writes
standardized `<arch>_<gpu>.jsonl` files into `--out` ready for `zig build report`.

Usage:
    # Preview fleet plan and estimated cost without launching Modal containers:
    uvx modal run tools/modal_bench.py --gpus=A100,L4,H100,B200,RTX-PRO-6000 --dry-run

    # Build once locally, collect across fleet, and compile reports:
    zig build test-bundle -Dsm=sm_80 -Dsm=sm_89 -Dsm=sm_90a -Dsm=sm_100f -Dsm=sm_120f
    uvx modal run tools/modal_bench.py --gpus=A100,L4,H100,B200,RTX-PRO-6000 --out=reports/runs/latest
    zig build report -Druns=reports/runs/latest
"""

from __future__ import annotations

import asyncio
import glob
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import modal

VOLUME_NAME = os.environ.get("ZIGFA_MODAL_VOLUME", "zigfa-bench-bundle")
app = modal.App("zigfa-fleet-bench")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Minimal image: cuBLAS for SoL GEMM microbench + CUPTI for hardware kernel timestamps; zero PyTorch.
image = modal.Image.debian_slim(python_version="3.12").pip_install("nvidia-cublas", "nvidia-cuda-cupti")


@dataclass(frozen=True)
class GpuTarget:
    key: str
    modal_gpu: str
    arch_tag: str
    cpu: float
    memory_mb: int
    rate_usd_per_s: float  # Approximate GPU + CPU/RAM USD/s for cost reporting
    est_bench_s: int  # Typical full-suite benchmark duration in seconds


GPU_TARGETS: dict[str, GpuTarget] = {
    "A100": GpuTarget("A100", "A100-40GB", "sm80", 2.0, 8192, 0.000608 + 2 * 0.0000131 + 8 * 0.00000222, 65),
    "L4": GpuTarget("L4", "L4", "sm89", 2.0, 8192, 0.000222 + 2 * 0.0000131 + 8 * 0.00000222, 85),
    "L40S": GpuTarget("L40S", "L40S", "sm89", 4.0, 16384, 0.000542 + 4 * 0.0000131 + 16 * 0.00000222, 65),
    "H100": GpuTarget("H100", "H100", "sm90a", 4.0, 16384, 0.001192 + 4 * 0.0000131 + 16 * 0.00000222, 60),
    "B200": GpuTarget("B200", "B200", "sm100f", 4.0, 16384, 0.002081 + 4 * 0.0000131 + 16 * 0.00000222, 55),
    "RTX-PRO-6000": GpuTarget("RTX-PRO-6000", "RTX-PRO-6000", "sm120f", 4.0, 16384, 0.000942 + 4 * 0.0000131 + 16 * 0.00000222, 65),
}


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "gpu"


def _detect_git_rev() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short=8", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        if out:
            return out
    except Exception:
        pass
    return "unknown"


def _run_bench_remote(
    target_key: str,
    remote_prefix: str,
    git_rev: str,
    op_filter: str,
    case_filter: str,
    warm_l2: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    spec = GPU_TARGETS[target_key]

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    gpu_line = (smi.stdout.strip().splitlines() or [spec.modal_gpu])[0]
    gpu_name = gpu_line.split(",")[0].strip() if "," in gpu_line else gpu_line.strip()
    print(f"[{target_key}] GPU: {gpu_line}", flush=True)

    # Copy executable + shared library locally so RPATH=$ORIGIN/../lib and +x are preserved.
    bundle_src = f"/bundle/{remote_prefix}"
    local_root = "/tmp/zigfa_bench"
    os.makedirs(f"{local_root}/bin", exist_ok=True)
    os.makedirs(f"{local_root}/lib", exist_ok=True)
    subprocess.run(["cp", "-a", f"{bundle_src}/bin/gpu_runner", f"{local_root}/bin/gpu_runner"], check=True)
    subprocess.run(["cp", "-a", f"{bundle_src}/lib/libzigfa.so", f"{local_root}/lib/libzigfa.so"], check=True)
    os.chmod(f"{local_root}/bin/gpu_runner", 0o755)

    cublas_dirs = glob.glob("/usr/local/lib/python*/site-packages/nvidia/cublas/lib") + glob.glob(
        "/usr/local/lib/python*/site-packages/nvidia/cu*/lib"
    )
    env = os.environ.copy()
    ld_paths = [f"{local_root}/lib"] + cublas_dirs
    if env.get("LD_LIBRARY_PATH"):
        ld_paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_paths)

    jsonl_path = f"/tmp/{spec.arch_tag}_{_slugify(gpu_name)}.jsonl"
    cmd = [
        f"{local_root}/bin/gpu_runner",
        "bench",
        "--skip-unsupported",
        f"--cubins={bundle_src}/cubin",
        "--env=modal",
        f"--git-rev={git_rev}",
        f"--jsonl={jsonl_path}",
    ]
    if op_filter:
        cmd.append(f"--op={op_filter}")
    if case_filter:
        cmd.append(f"--filter={case_filter}")
    if warm_l2:
        cmd.append("--warm-l2")

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed_s = time.monotonic() - t0
    if proc.returncode != 0:
        print(proc.stdout[-2000:], flush=True)
        print(proc.stderr[-2000:], flush=True)
        raise RuntimeError(f"[{target_key}] gpu_runner bench failed (rc={proc.returncode})")

    jsonl_text = Path(jsonl_path).read_text(encoding="utf-8")
    case_count = sum(1 for line in jsonl_text.splitlines() if '"kind":"bench_case"' in line)
    est_usd = elapsed_s * spec.rate_usd_per_s
    print(f"[{target_key}] done: {case_count} cases in {elapsed_s:.1f}s (~${est_usd:.4f})", flush=True)
    return {
        "target_key": target_key,
        "gpu_name": gpu_name,
        "filename": f"{spec.arch_tag}_{_slugify(gpu_name)}.jsonl",
        "jsonl": jsonl_text,
        "case_count": case_count,
        "elapsed_s": round(elapsed_s, 2),
        "est_usd": round(est_usd, 4),
    }


@app.function(image=image, gpu="A100-40GB", cpu=2.0, memory=8192, timeout=900, volumes={"/bundle": vol})
def bench_a100(remote_prefix: str, git_rev: str, op_filter: str, case_filter: str, warm_l2: bool) -> dict[str, Any]:
    return _run_bench_remote("A100", remote_prefix, git_rev, op_filter, case_filter, warm_l2)


@app.function(image=image, gpu="L4", cpu=2.0, memory=8192, timeout=900, volumes={"/bundle": vol})
def bench_l4(remote_prefix: str, git_rev: str, op_filter: str, case_filter: str, warm_l2: bool) -> dict[str, Any]:
    return _run_bench_remote("L4", remote_prefix, git_rev, op_filter, case_filter, warm_l2)


@app.function(image=image, gpu="L40S", cpu=4.0, memory=16384, timeout=900, volumes={"/bundle": vol})
def bench_l40s(remote_prefix: str, git_rev: str, op_filter: str, case_filter: str, warm_l2: bool) -> dict[str, Any]:
    return _run_bench_remote("L40S", remote_prefix, git_rev, op_filter, case_filter, warm_l2)


@app.function(image=image, gpu="H100", cpu=4.0, memory=16384, timeout=900, volumes={"/bundle": vol})
def bench_h100(remote_prefix: str, git_rev: str, op_filter: str, case_filter: str, warm_l2: bool) -> dict[str, Any]:
    return _run_bench_remote("H100", remote_prefix, git_rev, op_filter, case_filter, warm_l2)


@app.function(image=image, gpu="B200", cpu=4.0, memory=16384, timeout=900, volumes={"/bundle": vol})
def bench_b200(remote_prefix: str, git_rev: str, op_filter: str, case_filter: str, warm_l2: bool) -> dict[str, Any]:
    return _run_bench_remote("B200", remote_prefix, git_rev, op_filter, case_filter, warm_l2)


@app.function(image=image, gpu="RTX-PRO-6000", cpu=4.0, memory=16384, timeout=900, volumes={"/bundle": vol})
def bench_rtx_pro_6000(remote_prefix: str, git_rev: str, op_filter: str, case_filter: str, warm_l2: bool) -> dict[str, Any]:
    return _run_bench_remote("RTX-PRO-6000", remote_prefix, git_rev, op_filter, case_filter, warm_l2)


MODAL_FNS = {
    "A100": bench_a100,
    "L4": bench_l4,
    "L40S": bench_l40s,
    "H100": bench_h100,
    "B200": bench_b200,
    "RTX-PRO-6000": bench_rtx_pro_6000,
}


def _resolve_bundle(bundle_dir: Path) -> tuple[Path, Path, Path]:
    runner = bundle_dir / "bin" / "gpu_runner"
    lib = bundle_dir / "lib" / "libzigfa.so"
    cubins = bundle_dir / "cubin"
    for p in (runner, lib, cubins):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing '{p}'. Build a bundle first (e.g. `zig build all gpu-runner` or `zig build test-bundle`)."
            )
    return runner, lib, cubins


async def _dispatch_fleet(
    targets: list[str],
    remote_prefix: str,
    git_rev: str,
    op_filter: str,
    case_filter: str,
    warm_l2: bool,
) -> list[dict[str, Any]]:
    tasks = [
        MODAL_FNS[t].remote.aio(remote_prefix, git_rev, op_filter, case_filter, warm_l2)
        for t in targets
    ]
    return list(await asyncio.gather(*tasks))


@app.local_entrypoint()
def main(
    gpus: str = "A100,L4,H100,B200,RTX-PRO-6000",
    bundle: str = "zig-out/test-bundle",
    out: str = "reports/runs/latest",
    op: str = "",
    filter: str = "",
    git_rev: str = "",
    warm_l2: bool = False,
    no_upload: bool = False,
    dry_run: bool = False,
) -> None:
    selected = [g.strip() for g in gpus.split(",") if g.strip()]
    unknown = [g for g in selected if g not in GPU_TARGETS]
    if unknown:
        raise ValueError(f"Unknown GPU target(s): {unknown}. Valid: {', '.join(GPU_TARGETS)}")

    rev = git_rev.strip() or _detect_git_rev()
    remote_prefix = f"runs/{rev}"
    bundle_dir = Path(bundle)
    if not bundle_dir.exists() and Path("zig-out/bin/gpu_runner").exists():
        bundle_dir = Path("zig-out")

    est_total = sum(GPU_TARGETS[g].rate_usd_per_s * GPU_TARGETS[g].est_bench_s for g in selected)
    print(f"Fleet target(s): {', '.join(selected)} | git_rev={rev} | bundle={bundle_dir} | out={out}")
    for g in selected:
        t = GPU_TARGETS[g]
        print(f"  - {g:14s} ({t.modal_gpu:12s}, {t.arch_tag:6s}) est ~{t.est_bench_s}s (~${t.rate_usd_per_s * t.est_bench_s:.3f})")
    print(f"Estimated total fleet cost: ~${est_total:.3f}")

    if dry_run:
        print("Dry run complete — no Modal containers launched.")
        return

    runner_path, lib_path, cubins_dir = _resolve_bundle(bundle_dir)
    if not no_upload:
        cubin_files = sorted(cubins_dir.glob("*.cubin"))
        print(f"Uploading {len(cubin_files)} cubins + gpu_runner + libzigfa.so to volume '{VOLUME_NAME}:/{remote_prefix}'...")
        with vol.batch_upload(force=True) as batch:
            batch.put_file(str(runner_path), f"{remote_prefix}/bin/gpu_runner")
            batch.put_file(str(lib_path), f"{remote_prefix}/lib/libzigfa.so")
            batch.put_directory(str(cubins_dir), f"{remote_prefix}/cubin")

    results = asyncio.run(_dispatch_fleet(selected, remote_prefix, rev, op, filter, warm_l2))

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    actual_total = 0.0
    print("\nCollected JSONL runs:")
    for res in results:
        dest = out_dir / res["filename"]
        dest.write_text(res["jsonl"], encoding="utf-8")
        actual_total += res["est_usd"]
        print(f"  {dest}  ({res['case_count']} cases, {res['elapsed_s']:.1f}s, ~${res['est_usd']:.4f})")
    print(f"\nTotal estimated Modal spend: ~${actual_total:.4f}")
    print(f"Next: zig build report -Druns={out}")
