"""Pure-CPU behavioral tests for multi-thread and ContextVar AOTInductor C-shim registration."""

from __future__ import annotations

import concurrent.futures
import contextvars
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
import zipfile

from tests.torch import ensure_python_on_path

ensure_python_on_path()

import torch  # noqa: E402
import zigfa  # noqa: E402, F401
from zigfa import _ops  # noqa: E402


def _expected_zfa_shims() -> dict[object, list[str]]:
    manifest = _ops._DLL.zig_ops_manifest().decode()
    expected: dict[object, list[str]] = {}
    for line in manifest.splitlines():
        if not line:
            continue
        full_name, _, cshim_decl = line.split("\t")
        expected[getattr(torch.ops.zfa, full_name).default] = [cshim_decl]
    return expected


def _run_in_thread(fn):
    box: dict[str, object] = {}

    def target() -> None:
        try:
            box["result"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=target)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["result"]


def _assert_all_shims_present(
    test: unittest.TestCase,
    actual: dict[object, list[str]],
    expected: dict[object, list[str]],
    label: str,
) -> None:
    test.assertGreater(len(expected), 0, f"{label}: manifest must not be empty")
    missing = [str(op) for op in expected if op not in actual]
    test.assertEqual(missing, [], f"{label}: missing zfa C-shims ({len(missing)}/{len(expected)})")
    for op, decls in expected.items():
        test.assertEqual(actual[op], decls, f"{label}: C-shim mismatch for {op}")


class TestInductorCShimRegistration(unittest.TestCase):
    def test_c_shims_visible_across_threads_and_contexts(self) -> None:
        expected = _expected_zfa_shims()

        _assert_all_shims_present(
            self,
            torch._inductor.config.aot_inductor.custom_ops_to_c_shims,
            expected,
            "main thread",
        )

        worker_shims = _run_in_thread(
            lambda: dict(torch._inductor.config.aot_inductor.custom_ops_to_c_shims)
        )
        _assert_all_shims_present(self, worker_shims, expected, "worker thread")

        ctx = contextvars.Context()
        ctx_shims = ctx.run(
            lambda: dict(torch._inductor.config.aot_inductor.custom_ops_to_c_shims)
        )
        _assert_all_shims_present(self, ctx_shims, expected, "fresh contextvars.Context")

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(lambda: dict(torch._inductor.config.aot_inductor.custom_ops_to_c_shims))
                for _ in range(8)
            ]
            for idx, fut in enumerate(futures):
                _assert_all_shims_present(self, fut.result(), expected, f"pool worker {idx}")

    def test_inductor_config_patch_hash_and_copy_in_worker_thread(self) -> None:
        expected = _expected_zfa_shims()
        main_hash = torch._inductor.config.get_hash()
        main_copy = torch._inductor.config.get_config_copy()
        _assert_all_shims_present(
            self,
            main_copy["aot_inductor.custom_ops_to_c_shims"],
            expected,
            "main get_config_copy",
        )

        def check_worker() -> tuple[bytes, dict[object, list[str]], dict[object, list[str]], dict[object, list[str]], dict[object, list[str]]]:
            worker_hash = torch._inductor.config.get_hash()
            worker_copy = torch._inductor.config.get_config_copy()["aot_inductor.custom_ops_to_c_shims"]
            with torch._inductor.config.patch({"memory_planning": False}):
                during_mem_patch = dict(torch._inductor.config.aot_inductor.custom_ops_to_c_shims)
            with torch._inductor.config.patch({"aot_inductor.custom_ops_to_c_shims": {}}):
                during_clear_patch = dict(torch._inductor.config.aot_inductor.custom_ops_to_c_shims)
            after_clear_patch = dict(torch._inductor.config.aot_inductor.custom_ops_to_c_shims)
            return worker_hash, worker_copy, during_mem_patch, during_clear_patch, after_clear_patch

        worker_hash, worker_copy, during_mem_patch, during_clear_patch, after_clear_patch = _run_in_thread(
            check_worker
        )
        self.assertEqual(worker_hash, main_hash)
        _assert_all_shims_present(self, worker_copy, expected, "worker get_config_copy")
        _assert_all_shims_present(self, during_mem_patch, expected, "worker patch(memory_planning=False)")
        self.assertEqual(during_clear_patch, {})
        _assert_all_shims_present(self, after_clear_patch, expected, "worker after patch restore")

    def test_import_invalidates_warm_caches_and_preserves_prior_overrides(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        python_dir = str(ensure_python_on_path() or "")
        if python_dir:
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{python_dir}{os.pathsep}{existing}" if existing else python_dir

        warm_cache_script = textwrap.dedent(
            """
            import threading
            import torch

            cfg = torch._inductor.config
            key = "aot_inductor.custom_ops_to_c_shims"
            h_before = cfg.get_hash()
            d_before = cfg._get_dict(readonly_values=True)
            assert d_before[key] == {}, d_before[key]

            import zigfa
            from zigfa import _ops

            expected = {
                getattr(torch.ops.zfa, line.split("\\t")[0]).default: [line.split("\\t")[2]]
                for line in _ops._DLL.zig_ops_manifest().decode().splitlines()
                if line
            }
            h_after = cfg.get_hash()
            assert h_after != h_before, "get_hash() stayed stale after import zigfa"
            d_after = cfg._get_dict(readonly_values=True)[key]
            assert len(d_after) == len(expected), (len(d_after), len(expected))
            for op, decls in expected.items():
                assert d_after[op] == decls

            out = {}
            def worker():
                out["hash"] = cfg.get_hash()
                out["shims"] = dict(cfg.aot_inductor.custom_ops_to_c_shims)

            t = threading.Thread(target=worker)
            t.start()
            t.join()
            assert out["hash"] == h_after, "worker hash differed from main thread hash"
            for op, decls in expected.items():
                assert out["shims"][op] == decls
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", warm_cache_script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")

        prior_override_script = textwrap.dedent(
            """
            import threading
            import torch

            cfg = torch._inductor.config
            sentinel_key = object()
            sentinel_val = ["AOTITorchError custom_sentinel(void*)"]
            prior_ref = cfg.aot_inductor.custom_ops_to_c_shims
            prior_ref[sentinel_key] = sentinel_val

            import zigfa
            from zigfa import _ops

            expected = {
                getattr(torch.ops.zfa, line.split("\\t")[0]).default: [line.split("\\t")[2]]
                for line in _ops._DLL.zig_ops_manifest().decode().splitlines()
                if line
            }
            assert prior_ref[sentinel_key] == sentinel_val
            for op, decls in expected.items():
                assert prior_ref[op] == decls
                assert cfg.aot_inductor.custom_ops_to_c_shims[op] == decls

            out = {}
            def worker():
                out["shims"] = dict(cfg.aot_inductor.custom_ops_to_c_shims)

            t = threading.Thread(target=worker)
            t.start()
            t.join()
            assert sentinel_key not in out["shims"]
            for op, decls in expected.items():
                assert out["shims"][op] == decls
            """
        )
        proc2 = subprocess.run(
            [sys.executable, "-c", prior_override_script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc2.returncode, 0, f"stdout:\n{proc2.stdout}\nstderr:\n{proc2.stderr}")

    def test_register_c_shims_idempotent_in_pre_materialized_context(self) -> None:
        expected = _expected_zfa_shims()
        ctx = contextvars.Context()

        def run_in_ctx() -> tuple[bytes, bytes, dict[object, list[str]]]:
            torch._inductor.config.aot_inductor.custom_ops_to_c_shims = {}
            h_empty = torch._inductor.config.get_hash()
            _ops.register_c_shims()
            _ops.register_c_shims()
            h_restored = torch._inductor.config.get_hash()
            return h_empty, h_restored, dict(torch._inductor.config.aot_inductor.custom_ops_to_c_shims)

        h_empty, h_restored, shims = ctx.run(run_in_ctx)
        self.assertNotEqual(h_empty, h_restored)
        _assert_all_shims_present(self, shims, expected, "pre-materialized context after register_c_shims()")

    def test_aoti_worker_thread_emits_c_shim_for_inf_arg(self) -> None:
        lib = torch.library.Library("zfa_test_cpu", "DEF")
        lib.define(
            "zfa_test_cpu_clamp(Tensor x, float clamp_limit, Tensor(a!) out) -> ()",
            tags=[torch.Tag.pt2_compliant_tag],
        )
        torch.library.register_fake("zfa_test_cpu::zfa_test_cpu_clamp")(
            lambda x, clamp_limit, out: None
        )

        def impl_cpu(x: torch.Tensor, clamp_limit: float, out: torch.Tensor) -> None:
            del clamp_limit
            out.copy_(x)

        lib.impl("zfa_test_cpu_clamp", impl_cpu, "CPU")
        op = torch.ops.zfa_test_cpu.zfa_test_cpu_clamp.default
        decl = "AOTITorchError aoti_torch_cpu_zfa_test_cpu_clamp(AtenTensorHandle, double, AtenTensorHandle, void*)"

        class ClampModule(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                op(x, float("inf"), out)
                return out

        _ops.register_c_shims({op: [decl]})
        try:
            def compile_in_worker() -> tuple[list[str], str]:
                with tempfile.TemporaryDirectory(prefix="zigfa_cshim_cpu_aoti_") as tmp:
                    pkg_path = os.path.join(tmp, "clamp.pt2")
                    ep = torch.export.export(ClampModule().eval(), (torch.randn(8),))
                    torch._inductor.aoti_compile_and_package(
                        ep,
                        package_path=pkg_path,
                        inductor_configs={"aot_inductor.package_cpp_only": True},
                    )
                    with zipfile.ZipFile(pkg_path, "r") as zf:
                        names = zf.namelist()
                        cpp = "\n".join(
                            zf.read(name).decode("utf-8", errors="replace")
                            for name in names
                            if name.endswith(".cpp")
                        )
                    return names, cpp

            archive_names, cpp_source = _run_in_thread(compile_in_worker)
        finally:
            cfg = torch._inductor.config
            entry = getattr(cfg, "_config", {}).get("aot_inductor.custom_ops_to_c_shims")
            if entry is not None and isinstance(getattr(entry, "default", None), dict):
                entry.default = {k: v for k, v in entry.default.items() if k is not op}
            cfg.aot_inductor.custom_ops_to_c_shims.pop(op, None)
            _ops.register_c_shims()
            del lib

        wrapper_jsons = [name for name in archive_names if name.endswith(".wrapper.json")]
        self.assertEqual(wrapper_jsons, [], f"unexpected proxy wrapper json files: {wrapper_jsons}")
        self.assertNotIn("aoti_torch_proxy_executor_call_function", cpp_source)
        self.assertIn("aoti_torch_cpu_zfa_test_cpu_clamp(", cpp_source)
        self.assertIn("std::numeric_limits<double>::infinity()", cpp_source)


if __name__ == "__main__":
    unittest.main()
