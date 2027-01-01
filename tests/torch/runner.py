"""PyTorch reference generation, binding verification (eager/compile/AOTI), and baseline timing."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import importlib
import inspect
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
import torch.nn.functional as F
from torch import Tensor

from . import ensure_python_on_path

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

_E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", None)

_ELEMENT_TYPE_TO_TORCH: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "f16": torch.float16,
    "f32": torch.float32,
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
    "e8m0": torch.uint8,
    "u8": torch.uint8,
    "i32": torch.int32,
    "i64": torch.int64,
    "bool": torch.bool,
}

_TORCH_TO_ELEMENT_TYPE: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float16: "f16",
    torch.float32: "f32",
    torch.float8_e4m3fn: "fp8_e4m3",
    torch.float8_e5m2: "fp8_e5m2",
    torch.uint8: "u8",
    torch.int32: "i32",
    torch.int64: "i64",
    torch.bool: "bool",
}
if _E8M0_DTYPE is not None:
    _TORCH_TO_ELEMENT_TYPE[_E8M0_DTYPE] = "e8m0"

# Enum name <-> integer tables mirroring src/host/ops/.
_ENUM_NAME_TO_INT: dict[str, dict[str, int]] = {
    "fp8_scaling": {
        "none": 0,
        "tensorwise": 1,
        "rowwise": 2,
        "block128_f32": 3,
        "block128_e8m0": 4,
    },
    "granularity": {
        "tensorwise": 0,
        "rowwise": 1,
        "block128": 2,
        "tile128": 3,
    },
    "scale_layout": {
        "linear": 0,
        "swizzled_128x4": 1,
    },
    "axis_mode": {
        "row": 0,
        "col": 1,
        "dual": 2,
    },
    "format": {
        "mxfp8": 0,
        "fp8_block128_e8m0": 1,
        "fp8_block128_f32": 2,
        "fp8_rowwise": 3,
    },
    "glu_activation": {
        "swiglu": 0,
        "geglu_tanh": 1,
    },
    "gemm_activation": {
        "none": 0,
        "silu": 1,
        "gelu_tanh": 2,
        "gelu": 3,
    },
    "a_layout": {
        "rows": 0,
        "space_to_depth": 1,
        "depth_to_space": 2,
    },
    "out_layout": {
        "rows": 0,
        "space_to_depth": 1,
        "depth_to_space": 2,
    },
}

_INT_TO_GRANULARITY = {v: k for k, v in _ENUM_NAME_TO_INT["granularity"].items()}
_INT_TO_SCALE_LAYOUT = {v: k for k, v in _ENUM_NAME_TO_INT["scale_layout"].items()}
_INT_TO_GLU_ACT = {v: k for k, v in _ENUM_NAME_TO_INT["glu_activation"].items()}
_INT_TO_GEMM_ACT = {v: k for k, v in _ENUM_NAME_TO_INT["gemm_activation"].items()}
_INT_TO_FP8_SCALING = {v: k for k, v in _ENUM_NAME_TO_INT["fp8_scaling"].items()}

_GLU_OPS = {"glu_quantize", "glu_bwd", "glu_quantize_mxfp8_bwd", "gemm_glu_quantize"}

_DISPATCH_FORBIDDEN_RE = re.compile(
    r"(?:at::_ops::[^\n]*zfa|c10::Dispatcher[^\n]*zfa|aoti_torch_proxy_executor_call_function)"
)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _pad128(a: int) -> int:
    return _cdiv(a, 128) * 128


def configure_cubin_dir(cubins_dir: str | None) -> None:
    """Set `ZIGFA_CUBIN_DIR` before importing `zigfa`, and update libzigfa if already loaded."""
    if not cubins_dir:
        return
    os.environ["ZIGFA_CUBIN_DIR"] = cubins_dir
    if "zigfa._ops" in sys.modules:
        ops_mod = sys.modules["zigfa._ops"]
        dll = getattr(ops_mod, "_DLL", None)
        if dll is not None:
            rc = dll.zig_set_cubin_dir(cubins_dir.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"zig_set_cubin_dir failed for {cubins_dir!r} (rc={rc})")


def _import_zigfa():
    ensure_python_on_path()
    import zigfa

    return zigfa


@contextlib.contextmanager
def gpu_lock(lock_file: str | None) -> Iterator[None]:
    """Serialize CUDA initialization and execution across parallel `zig build` steps."""
    if not lock_file:
        yield
        return
    lock_path = Path(lock_file)
    if lock_path.parent:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _make_temp_dir(prefix: str) -> tempfile.TemporaryDirectory[str]:
    base = os.environ.get("TMPDIR") or os.environ.get("ZIG_LOCAL_CACHE_DIR")
    if base:
        os.makedirs(base, exist_ok=True)
        return tempfile.TemporaryDirectory(prefix=prefix, dir=base)
    return tempfile.TemporaryDirectory(prefix=prefix)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(path, raw)


def _cuda_sm_arch() -> int | None:
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability(0)
    return int(major) * 10 + int(minor)


# ============================================================================
# Deterministic input reconstruction (0-bit identical to tests/gpu_runner.zig)
# ============================================================================


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _splitmix64_array(key: int, count: int) -> Any:
    k = int(key) & 0xFFFFFFFFFFFFFFFF
    if np is not None:
        idx = np.arange(count, dtype=np.uint64)
        with np.errstate(over="ignore"):
            z = np.uint64(k) + idx + np.uint64(0x9E3779B97F4A7C15)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z = z ^ (z >> np.uint64(31))
        return z
    return [_splitmix64((k + i) & 0xFFFFFFFFFFFFFFFF) for i in range(count)]


def _derive_randn_key(op_name: str, case_id: str, field_name: str, seed_epoch: int) -> int:
    """Match `tests/hash_keys.zig::randnKey` byte-for-byte."""
    h = hashlib.sha256()
    for s in (op_name, case_id, field_name):
        b = s.encode("utf-8")
        h.update(struct.pack("<I", len(b)))
        h.update(b)
    h.update(struct.pack("<Q", int(seed_epoch) & 0xFFFFFFFFFFFFFFFF))
    return struct.unpack("<Q", h.digest()[:8])[0]


def _parse_int_key(raw: Any) -> int:
    if isinstance(raw, int):
        return raw & 0xFFFFFFFFFFFFFFFF
    if isinstance(raw, str):
        return int(raw.strip(), 0) & 0xFFFFFFFFFFFFFFFF
    raise TypeError(f"Unsupported key value: {raw!r}")


def _parse_float(raw: Any) -> float:
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("inf", "+inf", "infinity", "+infinity"):
            return float("inf")
        if s in ("-inf", "-infinity"):
            return float("-inf")
        if s == "nan":
            return float("nan")
        return float(s)
    raise TypeError(f"Unsupported float value: {raw!r}")


def _normalize_enum_int(field_name: str, value: Any, op_name: str = "") -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        table_key = field_name
        if field_name == "activation":
            table_key = "glu_activation" if op_name in _GLU_OPS else "gemm_activation"
        if table_key in _ENUM_NAME_TO_INT and value in _ENUM_NAME_TO_INT[table_key]:
            return _ENUM_NAME_TO_INT[table_key][value]
        for tbl in _ENUM_NAME_TO_INT.values():
            if value in tbl:
                return tbl[value]
        return int(value, 0)
    raise TypeError(f"Unsupported enum value for {field_name}: {value!r}")


def _is_tensor_spec(val: Any) -> bool:
    if not isinstance(val, dict):
        return False
    if val.get("kind") == "tensor":
        return True
    return ("axes" in val or "shape" in val) and ("element_type" in val or "dtype" in val or "init" in val)


def _spec_shape(spec: dict[str, Any]) -> tuple[int, ...]:
    if "shape" in spec and spec["shape"] is not None:
        return tuple(int(d) for d in spec["shape"])
    if "axes" in spec and spec["axes"] is not None:
        return tuple(int(a["extent"]) if isinstance(a, dict) else int(a) for a in spec["axes"])
    raise ValueError(f"Tensor spec missing shape/axes: {spec!r}")


def _spec_element_type(spec: dict[str, Any]) -> str:
    et = spec.get("element_type") or spec.get("dtype")
    if not isinstance(et, str):
        raise ValueError(f"Tensor spec missing element_type: {spec!r}")
    return et


def _spec_dtype(spec: dict[str, Any]) -> torch.dtype:
    return _ELEMENT_TYPE_TO_TORCH[_spec_element_type(spec)]


def _parse_init(raw_init: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(raw_init, str):
        return raw_init, {}
    if not isinstance(raw_init, dict):
        raise ValueError(f"Invalid init spec: {raw_init!r}")
    if "kind" in raw_init:
        kind = str(raw_init["kind"])
        params = {k: v for k, v in raw_init.items() if k != "kind"}
        if "params" in params and isinstance(params["params"], dict):
            params = {**params, **params["params"]}
        return kind, params
    if len(raw_init) == 1:
        (kind, body) = next(iter(raw_init.items()))
        if isinstance(body, dict):
            return str(kind), body
        return str(kind), {"value": body}
    raise ValueError(f"Cannot parse init spec: {raw_init!r}")


def _apply_stride_override(tensor: Tensor, stride_override: list[int] | None) -> Tensor:
    if not stride_override:
        return tensor
    strides = tuple(int(s) for s in stride_override)
    if tensor.stride() == strides:
        return tensor
    out = torch.empty_strided(tensor.shape, strides, dtype=tensor.dtype, device=tensor.device)
    out.copy_(tensor)
    return out


def _build_positive_scale(shape: tuple[int, ...], dt: torch.dtype, dev: torch.device, key: int, init: dict[str, Any]) -> Tensor:
    min_v = float(init.get("min", 0.25))
    max_v = float(init.get("max", 4.0))
    count = math.prod(shape) if shape else 1
    if count == 0:
        return torch.empty(shape, dtype=dt, device=dev)
    raw = _splitmix64_array(key, count)
    if np is not None:
        u = (raw >> np.uint64(40)).astype(np.float64) / 16777216.0
        vals = (min_v + (max_v - min_v) * u).astype(np.float32)
        t = torch.from_numpy(vals).reshape(shape)
    else:
        vals_py = [min_v + (max_v - min_v) * ((r >> 40) / 16777216.0) for r in raw]
        t = torch.tensor(vals_py, dtype=torch.float32).reshape(shape)
    return t.to(device=dev, dtype=dt)


def _build_e8m0_exponents(shape: tuple[int, ...], dev: torch.device, key: int, init: dict[str, Any]) -> Tensor:
    min_exp = int(init.get("min_exp", -4))
    max_exp = int(init.get("max_exp", 4))
    span = max_exp - min_exp + 1
    count = math.prod(shape) if shape else 1
    if count == 0:
        return torch.empty(shape, dtype=torch.uint8, device=dev)
    raw = _splitmix64_array(key, count)
    if np is not None:
        vals = (127 + min_exp + (raw % np.uint64(span)).astype(np.int64)).astype(np.uint8)
        t = torch.from_numpy(vals).reshape(shape)
    else:
        vals_py = [127 + min_exp + (r % span) for r in raw]
        t = torch.tensor(vals_py, dtype=torch.uint8).reshape(shape)
    return t.to(device=dev)


def _build_rope_freqs(shape: tuple[int, ...], dev: torch.device, init: dict[str, Any]) -> Tensor:
    base = float(init.get("base", 10000.0))
    width = shape[-1]
    head_dim = int(init.get("head_dim", width))
    rows = math.prod(shape[:-1]) if len(shape) > 1 else 1
    half = width // 2
    if np is not None:
        j = np.arange(half, dtype=np.float64)
        inv_freq = np.float64(base) ** (-2.0 * j / np.float64(head_dim))
        r = np.arange(rows, dtype=np.float64)[:, None]
        theta = r * inv_freq[None, :]
        out = np.empty((rows, width), dtype=np.float32)
        out[:, 0::2] = np.cos(theta).astype(np.float32)
        out[:, 1::2] = np.sin(theta).astype(np.float32)
        return torch.from_numpy(out).reshape(shape).to(device=dev)
    out_py = [[0.0] * width for _ in range(rows)]
    inv_freqs = [base ** (-2.0 * j / float(head_dim)) for j in range(half)]
    for ri in range(rows):
        row = out_py[ri]
        for ji, inv_f in enumerate(inv_freqs):
            th = float(ri) * inv_f
            row[2 * ji] = math.cos(th)
            row[2 * ji + 1] = math.sin(th)
    return torch.tensor(out_py, dtype=torch.float32, device=dev).reshape(shape)


def _build_varlen_seqlens(dev: torch.device, init: dict[str, Any]) -> Tensor:
    lengths = [int(x) for x in init.get("lengths", [])]
    cu = [0]
    acc = 0
    for ln in lengths:
        acc += ln
        cu.append(acc)
    return torch.tensor(cu, dtype=torch.int32, device=dev)


def _build_visibility_bits(shape: tuple[int, ...], dev: torch.device, init: dict[str, Any]) -> Tensor:
    num_seq = shape[0]
    num_words = (num_seq + 31) // 32
    pattern = str(init.get("pattern", "causal_block"))
    words = [[0] * num_words for _ in range(num_seq)]
    for i in range(num_seq):
        for j in range(num_seq):
            if pattern == "all_visible":
                vis = True
            elif pattern == "causal_block":
                vis = j <= i
            elif pattern == "diagonal":
                vis = j == i
            elif pattern == "checkerboard":
                vis = ((i + j) % 2) == 0
            else:
                raise ValueError(f"Unsupported visibility pattern: {pattern!r}")
            if vis:
                words[i][j // 32] |= 1 << (j % 32)
    signed = [
        [w - (1 << 32) if w >= (1 << 31) else w for w in row]
        for row in words
    ]
    return torch.tensor(signed, dtype=torch.int32, device=dev)


def _build_window_sizes(shape: tuple[int, ...], dev: torch.device, init: dict[str, Any]) -> Tensor:
    left = int(init.get("left", -1))
    right = int(init.get("right", -1))
    num_seq = shape[1] if len(shape) == 2 else shape[0] // 2
    out = torch.empty((2, num_seq), dtype=torch.int32, device=dev)
    out[0, :] = left
    out[1, :] = right
    return out.reshape(shape)


def _build_adversarial(shape: tuple[int, ...], et: str, dt: torch.dtype, dev: torch.device, pattern: str) -> Tensor:
    count = math.prod(shape) if shape else 1
    if pattern == "all_zeros":
        return torch.zeros(shape, dtype=dt, device=dev)
    if pattern == "subnormals":
        if et == "bf16":
            val = math.ldexp(1.0, -130)
        elif et == "f16":
            val = math.ldexp(1.0, -18)
        elif et == "fp8_e4m3":
            val = math.ldexp(1.0, -9)
        elif et == "fp8_e5m2":
            val = math.ldexp(1.0, -16)
        else:
            val = math.ldexp(1.0, -130)
        return torch.full(shape, val, dtype=torch.float32, device=dev).to(dt)
    if pattern == "large_finite":
        val = {"f16": 65000.0, "fp8_e4m3": 400.0, "fp8_e5m2": 50000.0}.get(et, 1e4)
        return torch.full(shape, val, dtype=torch.float32, device=dev).to(dt)
    if pattern == "near_fp8_max":
        if count == 0:
            return torch.empty(shape, dtype=dt, device=dev)
        signs = torch.where((torch.arange(count, device=dev) % 2) == 0, 1.0, -1.0)
        return (signs * 448.0).reshape(shape).to(dt)
    if pattern == "alternating_sign":
        if count == 0:
            return torch.empty(shape, dtype=dt, device=dev)
        signs = torch.where((torch.arange(count, device=dev) % 2) == 0, 1.0, -1.0)
        return signs.reshape(shape).to(dt)
    raise ValueError(f"Unsupported adversarial pattern: {pattern!r}")


def _unwrap_scalar(op_name: str, field_name: str, raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, dict) and not _is_tensor_spec(raw):
        kind = raw.get("kind")
        val = raw.get("value")
        if kind == "float":
            return _parse_float(val)
        if kind == "int":
            return int(val)
        if kind == "bool":
            return bool(val)
        if kind in ("enum", "int_enum"):
            return _normalize_enum_int(field_name, val, op_name)
        if "value" in raw:
            raw = val
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("inf", "+inf", "infinity", "+infinity", "-inf", "-infinity", "nan"):
            return _parse_float(raw)
        if field_name in (
            "fp8_scaling",
            "granularity",
            "scale_layout",
            "axis_mode",
            "format",
            "activation",
        ):
            return _normalize_enum_int(field_name, raw, op_name)
        try:
            return int(raw, 0)
        except ValueError:
            try:
                return float(raw)
            except ValueError:
                return raw
    return raw


def _routing(recipe, device):
    t, e, k = (recipe[key] for key in ("tokens", "experts", "top_k"))
    m = t * k
    align = recipe["alignment"]
    slots = torch.arange(m)
    ids = slots % (k if recipe["pattern"] == "concentrated" else e)
    if recipe["pattern"] == "tagged":
        ids = torch.tensor([2, 0, 0, 2])
    weights = (2 ** (slots % 4)).float() if recipe["weights"] == "powers" else (1 + slots % 13).float() / 17
    perm = ids.argsort(stable=True)
    counts = ids.bincount(minlength=e)
    padded = ((counts + align - 1) // align) * align
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), padded.cumsum(0)))
    rows = slots + (offsets[:-1] - counts.cumsum(0) + counts)[ids[perm]]
    order = torch.full((m + align * e,), -1, dtype=torch.long)
    src = order.clone()
    order[rows], src[rows] = perm, slots
    inverse = torch.empty_like(slots)
    inverse[perm] = rows
    return {key: value.int().to(device) for key, value in dict(
        padded_offsets=offsets, padded_order=order, gather_index=inverse, padded_to_src=src
    ).items()} | {"combine_sorted": weights[perm].to(device)}


def _view(tensor, spec):
    if "view" not in spec:
        return _apply_stride_override(tensor, spec.get("stride_override"))
    view = spec["view"]
    if tuple(tensor.shape) != tuple(view["shape"]):
        raise ValueError("Parent shape mismatch")
    return tensor.as_strided(_spec_shape(spec), view["strides"], view["offset"])


def build_case_inputs(
    op_name: str,
    case: dict[str, Any],
    *,
    device: str | torch.device,
) -> dict[str, Any]:
    """Deterministically reconstruct all tensor and scalar inputs for one case."""
    zigfa = _import_zigfa()
    target_dev = torch.device(device)
    sm_arch = _cuda_sm_arch() if target_dev.type == "cuda" else None
    case_id = str(case["id"])
    case_seed_epoch = int(case.get("seed_epoch", 0))
    raw_inputs: dict[str, Any] = case.get("inputs", {})

    # Pre-scan quantized pairs grouped by parent_id so each parent is generated & quantized ONCE.
    fp8_groups: dict[str, dict[str, tuple[str, dict[str, Any], dict[str, Any]]]] = {}
    mxfp8_groups: dict[str, dict[str, tuple[str, dict[str, Any], dict[str, Any]]]] = {}

    for fname, raw in raw_inputs.items():
        if not _is_tensor_spec(raw):
            continue
        init_kind, init_params = _parse_init(raw.get("init", {"kind": "gaussian"}))
        if init_kind in ("fp8_quantized_data", "fp8_quantized_scale"):
            pid = str(init_params["parent_id"])
            role = "data" if init_kind == "fp8_quantized_data" else "scale"
            fp8_groups.setdefault(pid, {})[role] = (fname, raw, init_params)
        elif init_kind in ("mxfp8_quantized_data", "mxfp8_quantized_scale"):
            pid = str(init_params["parent_id"])
            role = "data" if init_kind == "mxfp8_quantized_data" else "scale"
            mxfp8_groups.setdefault(pid, {})[role] = (fname, raw, init_params)

    quantized_results: dict[str, Tensor] = {}

    for pid, roles in fp8_groups.items():
        if "data" not in roles:
            raise ValueError(f"Case {case_id}: fp8_quantized group {pid!r} missing data field")
        data_fname, data_spec, data_init = roles["data"]
        data_shape = tuple(data_spec.get("view", {}).get("shape", _spec_shape(data_spec)))
        parent_et = str(data_init.get("parent_element", "bf16"))
        parent_dt = _ELEMENT_TYPE_TO_TORCH[parent_et]
        std_dev = float(data_init.get("std_dev", 1.0))
        gran_int = _normalize_enum_int("granularity", data_init["granularity"], op_name)
        layout_int = _normalize_enum_int("scale_layout", data_init["scale_layout"], op_name)
        scale_et = str(data_init.get("scale_element", "f32"))
        field_epoch = int(data_spec.get("seed_epoch", case_seed_epoch))

        raw_pkey = data_init.get("parent_key") or data_spec.get("parent_key") or data_spec.get("key")
        parent_key = (
            _parse_int_key(raw_pkey)
            if raw_pkey is not None
            else _derive_randn_key(op_name, case_id, pid, field_epoch)
        )

        use_cuda_quant = target_dev.type == "cuda" and sm_arch is not None and sm_arch >= 89
        quant_dev = target_dev if use_cuda_quant else torch.device("cpu")
        parent = zigfa.randn(data_shape, key=parent_key, mean=0.0, std=std_dev, dtype=parent_dt, device=quant_dev)

        if use_cuda_quant:
            gran_str = _INT_TO_GRANULARITY[gran_int]
            layout_str = _INT_TO_SCALE_LAYOUT[layout_int]
            scale_dt = torch.uint8 if scale_et in ("e8m0", "u8") else torch.float32
            q_t, s_t = zigfa.quantize_fp8(
                parent, granularity=gran_str, scale_dtype=scale_dt, scale_layout=layout_str
            )
            if scale_et in ("e8m0", "u8") and s_t.dtype != torch.uint8:
                s_t = s_t.view(torch.uint8)
        else:
            from .reference.quantize import ref_quantize_fp8

            res = ref_quantize_fp8(
                parent,
                granularity=gran_int,
                scale_layout=layout_int,
                static_scale=None,
                out_specs={"scale_out": {"element_type": scale_et}},
            )
            q_t = res["q_out"].to(target_dev)
            s_t = res["scale_out"].to(target_dev)

        quantized_results[data_fname] = _apply_stride_override(q_t, data_spec.get("stride_override"))
        if "scale" in roles:
            scale_fname, scale_spec, _ = roles["scale"]
            quantized_results[scale_fname] = _apply_stride_override(s_t, scale_spec.get("stride_override"))

    for pid, roles in mxfp8_groups.items():
        if "data" not in roles:
            raise ValueError(f"Case {case_id}: mxfp8_quantized group {pid!r} missing data field")
        data_fname, data_spec, data_init = roles["data"]
        data_shape = tuple(data_spec.get("view", {}).get("shape", _spec_shape(data_spec)))
        parent_et = str(data_init.get("parent_element", "bf16"))
        parent_dt = _ELEMENT_TYPE_TO_TORCH[parent_et]
        std_dev = float(data_init.get("std_dev", 1.0))
        axis_mode = _normalize_enum_int("axis_mode", data_init["axis_mode"], op_name)
        field_epoch = int(data_spec.get("seed_epoch", case_seed_epoch))

        raw_pkey = data_init.get("parent_key") or data_spec.get("parent_key") or data_spec.get("key")
        parent_key = (
            _parse_int_key(raw_pkey)
            if raw_pkey is not None
            else _derive_randn_key(op_name, case_id, pid, field_epoch)
        )

        use_cuda_quant = target_dev.type == "cuda" and sm_arch is not None and sm_arch >= 89
        quant_dev = target_dev if use_cuda_quant else torch.device("cpu")
        parent = zigfa.randn(data_shape, key=parent_key, mean=0.0, std=std_dev, dtype=parent_dt, device=quant_dev)

        if use_cuda_quant:
            if axis_mode == 0:
                q_t, s_t = zigfa.quantize_mxfp8(parent)
            elif axis_mode == 1:
                q_t, s_t = zigfa.quantize_mxfp8_col(parent)
            else:
                q_t, s_t, _, _ = zigfa.quantize_mxfp8_dual(parent)
            if s_t.dtype != torch.uint8:
                s_t = s_t.view(torch.uint8)
        else:
            from .reference.quantize import ref_quantize_mxfp8

            res = ref_quantize_mxfp8(parent, axis_mode=axis_mode)
            q_t = res["q_out"].to(target_dev)
            s_t = res["scale_out"].to(target_dev)

        for name, spec in raw_inputs.items():
            if _is_tensor_spec(spec) and spec["init"].get("parent_id") == pid:
                parent = q_t if spec["init"]["kind"].endswith("_data") else s_t
                quantized_results[name] = _view(parent, spec)

    parents = {}
    maps = {}
    built: dict[str, Any] = {}
    for fname, raw in raw_inputs.items():
        if fname in quantized_results:
            built[fname] = quantized_results[fname]
            continue
        if not _is_tensor_spec(raw):
            built[fname] = _unwrap_scalar(op_name, fname, raw)
            continue

        shape = _spec_shape(raw)
        et = _spec_element_type(raw)
        dt = _ELEMENT_TYPE_TO_TORCH[et]
        dev = torch.device("cpu") if raw.get("is_cpu") else target_dev
        init_kind, init_params = _parse_init(raw.get("init", {"kind": "gaussian"}))
        field_epoch = int(raw.get("seed_epoch", case_seed_epoch))
        key = (
            _parse_int_key(raw["key"])
            if raw.get("key") is not None
            else _derive_randn_key(op_name, case_id, fname, field_epoch)
        )

        if init_kind == "offsets":
            tensor = torch.tensor(init_params["values"], dtype=dt, device=dev).reshape(shape)
        elif init_kind == "routing":
            cfg = init_params["routing"]
            if not maps:
                maps = _routing(cfg["recipe"], dev)
            tensor = maps[cfg["field"]]
        elif init_kind == "gaussian":
            mean = float(init_params.get("mean", 0.0))
            std_dev = float(init_params.get("std_dev", 1.0))
            if "view" in raw:
                view = raw["view"]
                pid = view["id"]
                if pid not in parents:
                    key = _derive_randn_key(op_name, case_id, pid, field_epoch)
                    parents[pid] = zigfa.randn(tuple(view["shape"]), key=key, mean=mean, std=std_dev, dtype=dt, device=dev)
                tensor = _view(parents[pid], raw)
            else:
                tensor = zigfa.randn(shape, key=key, mean=mean, std=std_dev, dtype=dt, device=dev)
        elif init_kind == "positive_scale":
            tensor = _build_positive_scale(shape, dt, dev, key, init_params)
        elif init_kind == "e8m0_exponents":
            tensor = _build_e8m0_exponents(shape, dev, key, init_params)
        elif init_kind == "constant_f32":
            val = _parse_float(init_params.get("value", 0.0))
            tensor = torch.full(shape, val, dtype=torch.float32, device=dev).to(dt)
        elif init_kind == "cyclic_i32":
            tensor = (torch.arange(math.prod(shape), dtype=dt, device=dev) % init_params["modulus"]).reshape(shape)
        elif init_kind == "constant_i32":
            val = int(init_params.get("value", 0))
            tensor = torch.full(shape, val, dtype=torch.int32, device=dev)
            if dt != torch.int32:
                tensor = tensor.to(dt)
        elif init_kind == "rope_freqs":
            tensor = _build_rope_freqs(shape, dev, init_params)
            if dt != torch.float32:
                tensor = tensor.to(dt)
        elif init_kind == "varlen_seqlens":
            tensor = _build_varlen_seqlens(dev, init_params)
        elif init_kind == "visibility_bits":
            tensor = _build_visibility_bits(shape, dev, init_params)
        elif init_kind == "window_sizes":
            tensor = _build_window_sizes(shape, dev, init_params)
        elif init_kind == "adversarial":
            pattern = str(init_params.get("pattern") or init_params.get("value"))
            tensor = _build_adversarial(shape, et, dt, dev, pattern)
        else:
            raise ValueError(f"Unsupported init kind {init_kind!r} for {op_name}/{case_id}.{fname}")

        built[fname] = _apply_stride_override(tensor, raw.get("stride_override"))

    return built


# ============================================================================
# Subcommand 1: generate-refs
# ============================================================================


def _load_cases_payload(cases_path: str) -> list[dict[str, Any]]:
    with open(cases_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "ops" in data and isinstance(data["ops"], list):
        return data["ops"]
    if isinstance(data, dict) and "op" in data and "cases" in data:
        return [data]
    raise ValueError(f"Unrecognized cases JSON format in {cases_path!r}")


def _tolerance_kind(tol_obj: Any) -> str | None:
    if tol_obj is None:
        return None
    if isinstance(tol_obj, str):
        return tol_obj
    if isinstance(tol_obj, dict):
        if "kind" in tol_obj:
            return str(tol_obj["kind"])
        if len(tol_obj) == 1:
            return str(next(iter(tol_obj.keys())))
    return None


def _is_strictly_bitwise_tolerance(tol_spec: Any) -> bool:
    if tol_spec is None:
        return False
    if isinstance(tol_spec, str):
        return tol_spec == "bitwise"
    if isinstance(tol_spec, dict):
        if "default" in tol_spec:
            default_kind = _tolerance_kind(tol_spec["default"])
            split_k = tol_spec.get("on_split_k")
            split_kind = _tolerance_kind(split_k) if split_k is not None else None
            return default_kind == "bitwise" and (split_kind is None or split_kind == "bitwise")
        return _tolerance_kind(tol_spec) == "bitwise"
    return False


def _tensor_to_contiguous_bytes(t: Tensor) -> bytes:
    cpu_t = t.detach().cpu().contiguous()
    if cpu_t.numel() == 0:
        return b""
    return cpu_t.reshape(-1).view(torch.uint8).numpy().tobytes()


def _element_type_for_output(t: Tensor, out_spec: dict[str, Any] | None) -> str:
    spec_et = out_spec.get("element_type") if isinstance(out_spec, dict) else None
    if t.dtype == torch.uint8 and spec_et == "e8m0":
        return "e8m0"
    if _E8M0_DTYPE is not None and t.dtype == _E8M0_DTYPE:
        return "e8m0"
    if t.dtype in _TORCH_TO_ELEMENT_TYPE:
        return _TORCH_TO_ELEMENT_TYPE[t.dtype]
    if isinstance(spec_et, str) and spec_et in _ELEMENT_TYPE_TO_TORCH:
        return spec_et
    raise ValueError(f"Unsupported output tensor dtype: {t.dtype}")


def _normalize_out_specs(raw_outputs: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not raw_outputs:
        return {}
    norm: dict[str, dict[str, Any]] = {}
    for k, v in raw_outputs.items():
        if not isinstance(v, dict):
            continue
        entry = dict(v)
        if "shape" not in entry and isinstance(entry.get("axes"), list):
            entry["shape"] = [int(a["extent"]) if isinstance(a, dict) else int(a) for a in entry["axes"]]
        norm[k] = entry
    return norm


def _call_ref_fn(
    ref_fn: Callable[..., dict[str, Tensor]],
    inputs: dict[str, Any],
    out_specs: dict[str, dict[str, Any]],
    schema: dict[str, Any],
) -> dict[str, Tensor]:
    sig = inspect.signature(ref_fn)
    kwargs: dict[str, Any] = {}
    for pname, param in sig.parameters.items():
        if pname == "out_specs":
            kwargs["out_specs"] = {k: out_specs[k] for k in schema}
        elif pname in inputs:
            kwargs[pname] = inputs[pname]
        elif param.default is inspect.Parameter.empty:
            raise KeyError(f"Reference function {ref_fn.__name__} missing required input {pname!r}")
    results = ref_fn(**kwargs)
    if results.keys() != schema.keys():
        raise ValueError(f"{ref_fn.__name__} returned {list(results)}, expected {list(schema)}")
    for name, spec in schema.items():
        value = results[name]
        shape = list(spec["shape"])
        rows = out_specs[name].get("compare_rows")
        if rows is not None:
            if not 0 <= rows <= shape[0]:
                raise ValueError(f"Invalid comparison extent for {name}")
            shape[0] = rows
        if not isinstance(value, Tensor) or list(value.shape) != shape:
            raise ValueError(f"{ref_fn.__name__}.{name} expected {shape}, got {getattr(value, 'shape', None)}")
        dtype = _ELEMENT_TYPE_TO_TORCH[spec["element_type"]]
        if value.dtype != dtype and not (dtype == torch.uint8 and value.dtype == _E8M0_DTYPE):
            raise TypeError(f"{ref_fn.__name__}.{name} expected {dtype}, got {value.dtype}")
    return results


_REPO_ROOT = Path(__file__).resolve().parents[2]

_FAMILY_REF_DEPS: dict[str, tuple[str, ...]] = {
    "elementwise": (),
    "quantize": (),
    "attn": (),
    "norm": ("quantize",),
    "activations": ("quantize",),
    "gemm": ("norm", "quantize", "activations"),
    "moe": ("quantize", "activations"),
    "conv": (),
}


def _resolve_libzigfa_path() -> Path | None:
    env_path = os.environ.get("ZIGFA_LIB_PATH")
    if env_path:
        p = Path(env_path)
        return p if p.exists() else None
    default_path = _REPO_ROOT / "zig-out" / "lib" / "libzigfa.so"
    return default_path if default_path.exists() else None


def _file_sha256(path: Path | None, memo: dict[Path, str]) -> str:
    if path is None:
        return "none"
    resolved = path.resolve()
    cached = memo.get(resolved)
    if cached is not None:
        return cached
    if not resolved.is_file():
        memo[resolved] = "missing"
        return "missing"
    h = hashlib.sha256()
    with open(resolved, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    memo[resolved] = digest
    return digest


def _dir_sha256(
    dir_path: Path | None,
    file_memo: dict[Path, str],
    dir_memo: dict[tuple[Path, str], str],
    *,
    suffix: str = ".cubin",
) -> str:
    if dir_path is None:
        return "none"
    resolved = dir_path.resolve()
    key = (resolved, suffix)
    cached = dir_memo.get(key)
    if cached is not None:
        return cached
    if not resolved.is_dir():
        dir_memo[key] = "missing"
        return "missing"
    h = hashlib.sha256()
    for entry in sorted(resolved.iterdir(), key=lambda p: p.name):
        if entry.is_file() and (not suffix or entry.name.endswith(suffix)):
            h.update(entry.name.encode("utf-8"))
            h.update(b"\0")
            h.update(_file_sha256(entry, file_memo).encode("ascii"))
            h.update(b"\n")
    digest = h.hexdigest()
    dir_memo[key] = digest
    return digest


def _atomic_link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.parent / f".{dst.name}.{os.getpid()}.{time.monotonic_ns()}.tmp"
    try:
        try:
            os.link(src, tmp_path)
        except OSError:
            shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _visible_gpu_ids() -> list[str]:
    if not torch.cuda.is_available():
        return []
    count = torch.cuda.device_count()
    if count <= 0:
        return []
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None:
        ids = [tok.strip() for tok in raw.split(",") if tok.strip()]
        if ids:
            return ids[:count]
    return [str(i) for i in range(count)]


def _default_gpu_stamp() -> str:
    if not torch.cuda.is_available():
        return "no-gpu"
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    return f"{name}|{major}.{minor}|cuda-{torch.version.cuda or 'unknown'}"


def _load_cases_payloads(cases_path: str | list[str]) -> list[dict[str, Any]]:
    paths = [cases_path] if isinstance(cases_path, str) else list(cases_path)
    blocks: list[dict[str, Any]] = []
    for p in paths:
        blocks.extend(_load_cases_payload(p))
    return blocks


def _ref_family_files(family: str) -> list[Path]:
    ref_dir = _REPO_ROOT / "tests" / "torch" / "reference"
    files = [ref_dir / "_common.py"]
    if family in _FAMILY_REF_DEPS:
        for name in (family, *_FAMILY_REF_DEPS[family]):
            files.append(ref_dir / f"{name}.py")
    else:
        files.extend(sorted(ref_dir.glob("*.py")))
    return files


def _ref_family_digest(
    family: str,
    bitwise_hashes_only: bool,
    cubins_dir: str | None,
    file_memo: dict[Path, str],
    dir_memo: dict[tuple[Path, str], str],
    family_memo: dict[str, str],
) -> str:
    cached = family_memo.get(family)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    h.update(b"refs-v1\n")
    h.update(f"bitwise={int(bitwise_hashes_only)}\n".encode("ascii"))
    h.update(f"family={family}\n".encode("utf-8"))
    deps = [
        _REPO_ROOT / "tests" / "torch" / "runner.py",
        _REPO_ROOT / "tests" / "torch" / "__main__.py",
        _REPO_ROOT / "python" / "zigfa" / "_ops.py",
        _REPO_ROOT / "python" / "zigfa" / "quantize.py",
        _REPO_ROOT / "python" / "zigfa" / "elementwise.py",
        _REPO_ROOT / "python" / "zigfa" / "_output_allocators.py",
        *_ref_family_files(family),
    ]
    for path in deps:
        h.update(str(path.relative_to(_REPO_ROOT)).encode("utf-8"))
        h.update(b"=")
        h.update(_file_sha256(path, file_memo).encode("ascii"))
        h.update(b"\n")
    h.update(b"lib=")
    h.update(_file_sha256(_resolve_libzigfa_path(), file_memo).encode("ascii"))
    h.update(b"\ncubins=")
    h.update(_dir_sha256(Path(cubins_dir) if cubins_dir else None, file_memo, dir_memo).encode("ascii"))
    h.update(b"\n")
    digest = h.hexdigest()
    family_memo[family] = digest
    return digest


def _try_restore_cached_ref(cache_entry_dir: Path, dst_case_dir: Path) -> bool:
    meta_path = cache_entry_dir / "meta.json"
    if not meta_path.is_file():
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        outputs = meta.get("outputs")
        if not isinstance(outputs, dict):
            return False
        bins: list[Path] = []
        for field_name, info in outputs.items():
            if isinstance(info, dict) and info.get("has_bin", True):
                bin_path = cache_entry_dir / f"{field_name}.bin"
                if not bin_path.is_file():
                    return False
                bins.append(bin_path)
    except (OSError, ValueError, TypeError):
        return False

    dst_case_dir.mkdir(parents=True, exist_ok=True)
    for bin_path in bins:
        _atomic_link_or_copy(bin_path, dst_case_dir / bin_path.name)
    _atomic_link_or_copy(meta_path, dst_case_dir / "meta.json")
    return True


def _run_sharded_ref_workers(
    pending_blocks: list[dict[str, Any]],
    gpu_ids: list[str],
    *,
    out_dir: str,
    bitwise_hashes_only: bool,
    lock_file: str | None,
    cubins_dir: str | None,
    cache_dir: str | None,
    force: bool,
) -> int:
    num_workers = min(len(gpu_ids), len(pending_blocks))
    # Balance shards by case count (greedy largest-block-first).
    shards: list[list[dict[str, Any]]] = [[] for _ in range(num_workers)]
    shard_loads = [0] * num_workers
    for block in sorted(pending_blocks, key=lambda b: len(b.get("cases", [])), reverse=True):
        idx = min(range(num_workers), key=lambda i: shard_loads[i])
        shards[idx].append(block)
        shard_loads[idx] += len(block.get("cases", []))

    procs: list[tuple[str, subprocess.Popen[bytes]]] = []
    with _make_temp_dir(prefix="zigfa_ref_shards_") as td:
        for idx, shard_blocks in enumerate(shards):
            if not shard_blocks:
                continue
            shard_json = Path(td) / f"shard_{idx}.cases.json"
            _atomic_write_json(shard_json, shard_blocks)
            cmd = [
                sys.executable,
                "-m",
                "tests.torch",
                "generate-refs",
                f"--cases={shard_json}",
                f"--out-dir={out_dir}",
                "--worker",
            ]
            if bitwise_hashes_only:
                cmd.append("--bitwise-hashes-only")
            if cache_dir:
                cmd.append(f"--cache-dir={cache_dir}")
            if cubins_dir:
                cmd.append(f"--cubins={cubins_dir}")
            if lock_file:
                cmd.append(f"--lock-file={lock_file}.gpu{idx}")
            if force:
                cmd.append("--force")
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gpu_ids[idx]
            procs.append((gpu_ids[idx], subprocess.Popen(cmd, env=env)))

        rc = 0
        for gpu_id, proc in procs:
            code = proc.wait()
            if code != 0:
                print(f"generate-refs worker on GPU {gpu_id} failed with exit code {code}", file=sys.stderr)
                rc = code
    return rc


def run_generate_refs(
    *,
    cases_path: str | list[str],
    out_dir: str,
    bitwise_hashes_only: bool = False,
    lock_file: str | None = None,
    cubins_dir: str | None = None,
    case_filter: str | None = None,
    cache_dir: str | None = None,
    force: bool = False,
    worker: bool = False,
) -> int:
    t0 = time.monotonic()
    configure_cubin_dir(cubins_dir)
    op_blocks = _load_cases_payloads(cases_path)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cache_root = Path(cache_dir) if cache_dir else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)

    file_memo: dict[Path, str] = {}
    dir_memo: dict[tuple[Path, str], str] = {}
    family_memo: dict[str, str] = {}

    cached_hits = 0
    pending_blocks: list[dict[str, Any]] = []
    entry_hashes: dict[tuple[str, str], str] = {}

    for block in op_blocks:
        op_name = str(block["op"])
        family = str(block["family"])
        fam_digest = (
            _ref_family_digest(family, bitwise_hashes_only, cubins_dir, file_memo, dir_memo, family_memo)
            if cache_root is not None
            else ""
        )
        pending_cases: list[dict[str, Any]] = []
        for case in block.get("cases", []):
            case_id = str(case["id"])
            if case_filter and case_filter not in case_id and case_filter not in op_name:
                continue
            cache_key = str(case["ref_cache_key"])
            if cache_root is not None:
                h = hashlib.sha256()
                h.update(fam_digest.encode("ascii"))
                h.update(b"\0")
                h.update(cache_key.encode("utf-8"))
                h.update(b"\0")
                h.update(json.dumps(case, sort_keys=True, separators=(",", ":")).encode("utf-8"))
                entry_hash = h.hexdigest()
                entry_hashes[(op_name, cache_key)] = entry_hash
                if not force and _try_restore_cached_ref(cache_root / entry_hash, out_root / cache_key):
                    cached_hits += 1
                    continue
            pending_cases.append(case)
        if pending_cases:
            pending_blocks.append({"op": op_name, "family": family, "cases": pending_cases})

    if not pending_blocks:
        elapsed = time.monotonic() - t0
        print(f"generate-refs: 0 generated, {cached_hits} cached in {elapsed:.2f}s -> {out_dir}")
        return 0

    needs_cuda = any(block["op"] != "randn" for block in pending_blocks) and torch.cuda.is_available()
    gpu_ids = _visible_gpu_ids() if needs_cuda else []
    if not worker and len(gpu_ids) > 1 and len(pending_blocks) > 1:
        rc = _run_sharded_ref_workers(
            pending_blocks,
            gpu_ids,
            out_dir=out_dir,
            bitwise_hashes_only=bitwise_hashes_only,
            lock_file=lock_file,
            cubins_dir=cubins_dir,
            cache_dir=cache_dir,
            force=force,
        )
        if rc == 0:
            elapsed = time.monotonic() - t0
            total_gen = sum(len(b["cases"]) for b in pending_blocks)
            print(
                f"generate-refs: {total_gen} generated across {min(len(gpu_ids), len(pending_blocks))} GPU(s), "
                f"{cached_hits} cached in {elapsed:.2f}s -> {out_dir}"
            )
        return rc

    lock_ctx = gpu_lock(lock_file) if needs_cuda else contextlib.nullcontext()
    generated = 0
    with lock_ctx, torch.no_grad():
        for block in pending_blocks:
            op_name = str(block["op"])
            family = str(block["family"])
            ref_mod = importlib.import_module(f"tests.torch.reference.{family}")
            ref_fn = getattr(ref_mod, f"ref_{op_name}")

            for case in block["cases"]:
                case_id = str(case["id"])
                cache_key = str(case["ref_cache_key"])
                out_specs = _normalize_out_specs(case.get("outputs"))
                tolerances = case.get("tolerances") or {}

                # `randn` runs on CPU (0-bit identical to GPU); other ops run on CUDA if available else CPU.
                exec_dev = "cpu" if (op_name == "randn" or not torch.cuda.is_available()) else "cuda"
                inputs = build_case_inputs(op_name, case, device=exec_dev)
                ref_outputs = _call_ref_fn(ref_fn, inputs, out_specs, case["schema"])

                case_dir = out_root / cache_key
                case_dir.mkdir(parents=True, exist_ok=True)
                entry_hash = entry_hashes.get((op_name, cache_key))
                cache_entry_dir = (cache_root / entry_hash) if (cache_root is not None and entry_hash) else None
                if cache_entry_dir is not None:
                    cache_entry_dir.mkdir(parents=True, exist_ok=True)

                meta_outputs: dict[str, dict[str, Any]] = {}
                for field_name, tensor in ref_outputs.items():
                    out_spec = case["schema"][field_name]
                    raw_bytes = _tensor_to_contiguous_bytes(tensor)
                    sha_hex = hashlib.sha256(raw_bytes).hexdigest()
                    skip_bin = bitwise_hashes_only and _is_strictly_bitwise_tolerance(tolerances.get(field_name))
                    if not skip_bin:
                        if cache_entry_dir is not None:
                            cache_bin = cache_entry_dir / f"{field_name}.bin"
                            _atomic_write_bytes(cache_bin, raw_bytes)
                            _atomic_link_or_copy(cache_bin, case_dir / f"{field_name}.bin")
                        else:
                            _atomic_write_bytes(case_dir / f"{field_name}.bin", raw_bytes)
                    meta_outputs[field_name] = {
                        "sha256": sha_hex,
                        "allocation_shape": case["schema"][field_name]["shape"],
                        "nbytes": len(raw_bytes),
                        "element_type": _element_type_for_output(tensor, out_spec),
                        "shape": [int(d) for d in tensor.shape],
                        "has_bin": not skip_bin,
                    }

                meta_payload = {
                    "op": op_name,
                    "case_id": case_id,
                    "ref_cache_key": cache_key,
                    "outputs": meta_outputs,
                }
                if cache_entry_dir is not None:
                    cache_meta = cache_entry_dir / "meta.json"
                    _atomic_write_json(cache_meta, meta_payload)
                    _atomic_link_or_copy(cache_meta, case_dir / "meta.json")
                else:
                    _atomic_write_json(case_dir / "meta.json", meta_payload)
                generated += 1

                # Free GPU tensors promptly between large cases.
                del inputs, ref_outputs

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    elapsed = time.monotonic() - t0
    print(f"generate-refs: {generated} generated, {cached_hits} cached in {elapsed:.2f}s -> {out_dir}")
    return 0


def _is_requested_output(out_specs: dict[str, dict[str, Any]], field_name: str) -> bool:
    spec = out_specs.get(field_name)
    if not isinstance(spec, dict):
        return False
    return str(spec.get("presence", "default")) == "requested"


def _requested_last_extent(out_specs: dict[str, dict[str, Any]], field_name: str) -> int | None:
    spec = out_specs.get(field_name)
    if not isinstance(spec, dict):
        return None
    le = spec.get("last_extent")
    return int(le) if le is not None else None


def _invoke_public_op(
    zigfa: Any,
    op_name: str,
    inputs: dict[str, Any],
    out_specs: dict[str, dict[str, Any]],
    *,
    for_aoti: bool = False,
) -> tuple[Tensor, ...]:
    if op_name == "axpby":
        return (zigfa.axpby(inputs["x"], inputs["y"], alpha=float(inputs["alpha"]), beta=float(inputs["beta"])),)

    if op_name == "randn":
        spec = out_specs["out"]
        shape = tuple(int(d) for d in spec["shape"])
        dt = _ELEMENT_TYPE_TO_TORCH[spec["element_type"]]
        dev = "cpu" if spec.get("is_cpu") else "cuda"
        return (
            zigfa.randn(
                shape,
                key=int(inputs["key"]),
                mean=float(inputs["mean"]),
                std=float(inputs["std_dev"]),
                dtype=dt,
                device=dev,
            ),
        )

    if op_name == "grouped_gemm_bf16":
        return (zigfa.grouped_gemm_bf16(**inputs),)
    if op_name == "grouped_gemm_bf16_gated":
        args = dict(inputs)
        args["activation"] = ("silu", "gelu_tanh")[inputs["activation"]]
        return (zigfa.grouped_gemm_bf16_gated(**args),)
    if op_name == "grouped_gemm_mxfp8":
        return (zigfa.grouped_gemm_mxfp8(**inputs, n=out_specs["out"]["last_extent"]),)
    if op_name == "grouped_gemm_mxfp8_glu_quantize":
        args = dict(inputs)
        args["activation"] = _INT_TO_GLU_ACT[inputs["activation"]]
        return zigfa.grouped_gemm_mxfp8_glu_quantize(**args)
    if op_name == "select_experts":
        args = dict(inputs)
        modes = ("softmax", "softmax_renorm", "sigmoid_renorm", "sqrtsoftplus_renorm")
        args["score_mode"] = modes[args["score_mode"]]
        return zigfa.select_experts(**args)
    if op_name == "sort_routing":
        if inputs["bias_rows"] is not None:
            return zigfa.sort_routing_with_row_counts(**inputs)
        args = dict(inputs)
        del args["bias_rows"], args["num_bias_rows"]
        return zigfa.sort_routing(**args)
    if op_name == "dispatch_tokens_bf16":
        return (zigfa.dispatch_tokens_bf16(**inputs),)
    if op_name == "dispatch_tokens_mxfp8":
        return zigfa.dispatch_tokens_mxfp8(**inputs)
    if op_name == "combine_tokens_bf16":
        return (zigfa.combine_tokens_bf16(**inputs),)
    if op_name == "rms_norm_varlen":
        args = dict(inputs)
        code = args.pop("fp8_scaling")
        if code == 0:
            return (zigfa.rms_norm_varlen(**args),)
        if code == 5:
            return zigfa.rms_norm_varlen_quantize_mxfp8(**args)
        return zigfa.rms_norm_varlen_quantize_fp8(**args,
            granularity="rowwise" if code in (2, 6) else "block128",
            scale_dtype=torch.uint8 if code in (4, 6) else torch.float32)

    if op_name == "pixel_shuffle_varlen":
        a = inputs["a"]
        image_sizes = inputs["image_sizes"]
        r = int(inputs["block_size"])
        uw = int(inputs["uniform_width"])
        grids = zigfa.PackedGrids.from_symbolic(image_sizes, a.shape[0], 0, 0, uw)
        return (zigfa.pixel_shuffle_varlen(a, grids, r),)

    if op_name == "pixel_unshuffle_varlen":
        a = inputs["a"]
        image_sizes = inputs["image_sizes"]
        r = int(inputs["block_size"])
        uw = int(inputs["uniform_width"])
        grids = zigfa.PackedGrids.from_symbolic(image_sizes, a.shape[0] // (r * r), 0, 0, uw)
        return (zigfa.pixel_unshuffle_varlen(a, grids, r),)

    if op_name == "conv2d_varlen":
        a = inputs["a"]
        weight = inputs["weight"]
        skip = inputs["skip"]
        image_sizes = inputs["image_sizes"]
        kernel = int(inputs["kernel"])
        a_layout = int(inputs["a_layout"])
        a_r = int(inputs["a_block_size"])
        out_layout = int(inputs["out_layout"])
        out_r = int(inputs["out_block_size"])
        act = "silu" if int(inputs["activation"]) == 1 else "none"
        uh = int(inputs["uniform_h"])
        uw = int(inputs["uniform_w"])
        want_pre = _is_requested_output(out_specs, "pre_act")
        if a_layout == 1:
            pixels = a.shape[0] * (a_r * a_r)
        elif a_layout == 2:
            pixels = a.shape[0] // (a_r * a_r)
        else:
            pixels = a.shape[0]
        if for_aoti or torch.compiler.is_compiling():
            n_imgs = image_sizes.shape[0]
            if uh > 0 and uw > 0:
                tile_count = n_imgs * ((uh * uw + 127) // 128)
            else:
                tile_count = pixels // 128 + n_imgs
            grids = zigfa.PackedGrids.from_symbolic(image_sizes, pixels, tile_count, uh, uw)
        else:
            sizes_cpu = [(int(h), int(w)) for h, w in image_sizes.detach().cpu().tolist()]
            replayable = uh == 0 and uw == 0 and int(inputs["tile_count"]) == int(pixels) // 128 + len(sizes_cpu)
            grids = zigfa.PackedGrids(image_sizes, sizes_cpu, replayable=replayable)
        res = zigfa.conv2d_varlen(
            a,
            weight,
            grids,
            kernel=kernel,
            a_layout=a_layout,
            a_block_size=a_r,
            skip=skip,
            out_layout=out_layout,
            out_block_size=out_r,
            activation=act,
            return_pre_act=want_pre,
        )
        return res if isinstance(res, tuple) else (res,)

    if op_name == "conv2d_varlen_bwd":
        from zigfa._output_allocators import allocate_conv2d_varlen_bwd_outputs

        grad_out = inputs["grad_out"]
        a = inputs["a"]
        skip = inputs["skip"]
        weight = inputs["weight"]
        image_sizes = inputs["image_sizes"]
        kernel = int(inputs["kernel"])
        a_layout = int(inputs["a_layout"])
        a_block_size = int(inputs["a_block_size"])
        out_layout = int(inputs["out_layout"])
        out_block_size = int(inputs["out_block_size"])
        pixels = int(inputs["pixels"])
        tile_count = int(inputs["tile_count"])
        uniform_h = int(inputs["uniform_h"])
        uniform_w = int(inputs["uniform_w"])
        grad_a, grad_skip, grad_weight, ws = allocate_conv2d_varlen_bwd_outputs(
            grad_out,
            a,
            weight,
            image_sizes,
            skip=skip,
            kernel=kernel,
            a_layout=a_layout,
            a_block_size=a_block_size,
            out_layout=out_layout,
            out_block_size=out_block_size,
            pixels=pixels,
            tile_count=tile_count,
            uniform_h=uniform_h,
            uniform_w=uniform_w,
        )
        torch.ops.zfa.zfa_conv2d_varlen_bwd.default(
            grad_out,
            a,
            skip,
            weight,
            image_sizes,
            kernel,
            a_layout,
            a_block_size,
            out_layout,
            out_block_size,
            pixels,
            tile_count,
            uniform_h,
            uniform_w,
            grad_a,
            grad_skip,
            grad_weight,
            ws,
        )
        return (grad_a, grad_skip, grad_weight) if skip is not None else (grad_a, grad_weight)

    if op_name == "rms_norm":
        scaling = int(inputs["fp8_scaling"])
        if scaling == 0:
            return (zigfa.rms_norm(inputs["x"], inputs["weight"], a=float(inputs["a"]), eps=float(inputs["eps"])),)
        if scaling == 5:
            return zigfa.rms_norm_quantize_mxfp8(inputs["x"], inputs["weight"], a=inputs["a"], eps=inputs["eps"])
        gran_map = {6: ("rowwise", torch.uint8), 1: ("tensorwise", torch.float32), 2: ("rowwise", torch.float32), 3: ("block128", torch.float32), 4: ("block128", torch.uint8)}
        gran, sdtype = gran_map[scaling]
        out, scale = zigfa.rms_norm_quantize_fp8(
            inputs["x"],
            inputs["weight"],
            a=float(inputs["a"]),
            granularity=gran,
            scale_dtype=sdtype,
            static_scale=inputs["fp8_scale_in"],
            eps=float(inputs["eps"]),
        )
        return (out,) if scaling == 1 else (out, scale)

    if op_name == "rms_norm_residual":
        scaling = int(inputs["fp8_scaling"])
        if scaling == 0:
            return (
                zigfa.rms_norm_residual(
                    inputs["x"], inputs["residual"], inputs["weight"], a=float(inputs["a"]), eps=float(inputs["eps"])
                ),
            )
        gran_map = {1: ("tensorwise", torch.float32), 2: ("rowwise", torch.float32), 3: ("block128", torch.float32), 4: ("block128", torch.uint8)}
        gran, sdtype = gran_map[scaling]
        out, scale = zigfa.rms_norm_residual_quantize_fp8(
            inputs["x"],
            inputs["residual"],
            inputs["weight"],
            a=float(inputs["a"]),
            granularity=gran,
            scale_dtype=sdtype,
            static_scale=inputs["fp8_scale_in"],
            eps=float(inputs["eps"]),
        )
        return (out,) if scaling == 1 else (out, scale)

    if op_name == "qk_rms_norm_rope":
        q_out, kv_out = zigfa.qk_rms_norm_rope(
            inputs["z"], inputs["qk_scales"], inputs["rope"], head_dim=int(inputs["head_dim"]), eps=float(inputs["eps"])
        )
        return (q_out, kv_out)

    if op_name == "quantize_fp8":
        gran_str = _INT_TO_GRANULARITY[int(inputs["granularity"])]
        layout_str = _INT_TO_SCALE_LAYOUT[int(inputs["scale_layout"])]
        scale_et = (out_specs.get("scale_out") or {}).get("element_type", "f32")
        sdtype = torch.uint8 if scale_et in ("e8m0", "u8") else torch.float32
        q_out, s_out = zigfa.quantize_fp8(
            inputs["x"],
            granularity=gran_str,
            scale_dtype=sdtype,
            scale_layout=layout_str,
            scale=inputs["static_scale"],
        )
        return (q_out,) if inputs["static_scale"] is not None else (q_out, s_out)

    if op_name == "quantize_mxfp8":
        mode = int(inputs["axis_mode"])
        if mode == 0:
            return tuple(zigfa.quantize_mxfp8(inputs["x"]))
        if mode == 1:
            return tuple(zigfa.quantize_mxfp8_col(inputs["x"]))
        return tuple(zigfa.quantize_mxfp8_dual(inputs["x"]))

    if op_name == "glu_quantize":
        fmt = int(inputs["format"])
        act_str = _INT_TO_GLU_ACT[int(inputs["activation"])]
        if fmt == 0:
            return tuple(
                zigfa.glu_quantize_mxfp8(
                    inputs["z"],
                    activation=act_str,
                    gate_first=bool(inputs["gate_first"]),
                    clamp_limit=float(inputs["clamp_limit"]),
                    hidden=int(inputs["hidden"]),
                )
            )
        gran, sdtype = {1: ("block128", torch.uint8), 2: ("block128", torch.float32), 3: ("rowwise", torch.float32)}[fmt]
        return tuple(
            zigfa.glu_quantize_fp8(
                inputs["z"],
                activation=act_str,
                granularity=gran,
                scale_dtype=sdtype,
                gate_first=bool(inputs["gate_first"]),
                clamp_limit=float(inputs["clamp_limit"]),
                hidden=int(inputs["hidden"]),
            )
        )

    if op_name == "glu_bwd":
        dh, z = inputs["dh"], inputs["z"]
        act_str = _INT_TO_GLU_ACT[int(inputs["activation"])]
        rows, hidden = dh.shape[0], dh.shape[1]
        out_dz_fp8 = None
        out_dz_scale = None
        out_h = None
        if _is_requested_output(out_specs, "out_dz_fp8") or _is_requested_output(out_specs, "out_dz_scale"):
            cw = ((2 * hidden + 127) // 128) * 128
            out_dz_fp8 = torch.empty((rows, cw), dtype=torch.float8_e4m3fn, device=dh.device)
            out_dz_scale = torch.empty(((rows + 127) // 128, cw // 128, 32, 16), dtype=torch.uint8, device=dh.device)
        if _is_requested_output(out_specs, "out_h"):
            out_h = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dh.device)
        dz = zigfa.glu_bwd(
            dh,
            z,
            activation=act_str,
            gate_first=bool(inputs["gate_first"]),
            clamp_limit=float(inputs["clamp_limit"]),
            out_dz_fp8=out_dz_fp8,
            out_dz_scale=out_dz_scale,
            out_h=out_h,
        )
        res = [dz]
        if out_dz_fp8 is not None:
            res.append(out_dz_fp8)
        if out_dz_scale is not None:
            res.append(out_dz_scale)
        if out_h is not None:
            res.append(out_h)
        return tuple(res)

    if op_name == "glu_quantize_mxfp8_bwd":
        act_str = _INT_TO_GLU_ACT[int(inputs["activation"])]
        return tuple(
            zigfa.glu_quantize_mxfp8_bwd(
                inputs["dh"],
                inputs["z"],
                activation=act_str,
                gate_first=bool(inputs["gate_first"]),
                clamp_limit=float(inputs["clamp_limit"]),
            )
        )

    if op_name == "gemm_bf16":
        act_str = _INT_TO_GEMM_ACT[int(inputs["activation"])]
        if inputs["b_up"] is not None:
            return (
                zigfa.gemm_bf16_gated(
                    inputs["a"],
                    inputs["b"],
                    inputs["b_up"],
                    bias_gate=inputs["bias"],
                    bias_up=inputs["bias_up"],
                    residual=inputs["residual"],
                    activation=act_str,
                ),
            )
        out_et = (out_specs.get("out") or {}).get("element_type", "bf16")
        out_dt = torch.float32 if out_et == "f32" else torch.bfloat16
        return (
            zigfa.gemm_bf16(
                inputs["a"],
                inputs["b"],
                bias=inputs["bias"],
                residual=inputs["residual"],
                activation=act_str,
                out_dtype=out_dt,
            ),
        )

    if op_name == "gemm_fp8":
        act_str = _INT_TO_GEMM_ACT[int(inputs["activation"])]
        fast = bool(inputs["fast_accum"])
        if inputs["b_up"] is not None:
            fn = zigfa.gemm_fp8_gated_fast_accum if fast else zigfa.gemm_fp8_gated
            return (
                fn(
                    inputs["a"],
                    inputs["b"],
                    inputs["b_up"],
                    inputs["a_scale"],
                    inputs["b_scale"],
                    inputs["up_scale"],
                    bias_gate=inputs["bias"],
                    bias_up=inputs["bias_up"],
                    residual=inputs["residual"],
                    activation=act_str,
                ),
            )
        n_override = _requested_last_extent(out_specs, "out")
        out_buf = (
            torch.empty((*inputs["a"].shape[:-1], n_override), dtype=torch.bfloat16, device=inputs["a"].device)
            if n_override is not None and n_override != inputs["b"].shape[0]
            else None
        )
        fn = zigfa.gemm_fp8_fast_accum if fast else zigfa.gemm_fp8
        return (
            fn(
                inputs["a"],
                inputs["b"],
                inputs["a_scale"],
                inputs["b_scale"],
                bias=inputs["bias"],
                residual=inputs["residual"],
                activation=act_str,
                out=out_buf,
            ),
        )

    if op_name == "gemm_mxfp8":
        if bool(inputs["transpose_a"]):
            return (zigfa.gemm_mxfp8_tn(inputs["a"], inputs["b"], inputs["a_scale"], inputs["b_scale"]),)
        n_override = _requested_last_extent(out_specs, "out")
        out_buf = (
            torch.empty((*inputs["a"].shape[:-1], n_override), dtype=torch.bfloat16, device=inputs["a"].device)
            if n_override is not None and n_override != inputs["b"].shape[0]
            else None
        )
        fn = zigfa.gemm_mxfp8_fast_accum if bool(inputs.get("fast_accum", False)) else zigfa.gemm_mxfp8
        return (
            fn(
                inputs["a"],
                inputs["b"],
                inputs["a_scale"],
                inputs["b_scale"],
                bias=inputs["bias"],
                residual=inputs["residual"],
                low=inputs["low"],
                up=inputs["up"],
                out=out_buf,
            ),
        )

    if op_name == "gemm_glu_quantize":
        fmt = int(inputs["format"])
        act_str = _INT_TO_GLU_ACT[int(inputs["activation"])]
        fast = bool(inputs.get("fast_accum", False))
        out_z = (
            torch.empty((inputs["a"].shape[0], inputs["w1"].shape[0]), dtype=torch.bfloat16, device=inputs["a"].device)
            if _is_requested_output(out_specs, "z_out")
            else None
        )
        if fmt == 0:
            fn = zigfa.gemm_mxfp8_glu_quantize_fast_accum if fast else zigfa.gemm_mxfp8_glu_quantize
        else:
            fn = zigfa.gemm_fp8_glu_quantize_fast_accum if fast else zigfa.gemm_fp8_glu_quantize
        h_out, s_out = fn(
            inputs["a"],
            inputs["w1"],
            inputs["a_scale"],
            inputs["w1_scale"],
            activation=act_str,
            gate_first=bool(inputs["gate_first"]),
            clamp_limit=float(inputs["clamp_limit"]),
            hidden=int(inputs["hidden"]),
            out_z=out_z,
        )
        return (h_out, s_out, out_z) if out_z is not None else (h_out, s_out)

    if op_name == "gemm_mxfp8_qk_rms_norm_rope":
        fast = bool(inputs.get("fast_accum", False))
        out_z = (
            torch.empty((inputs["a"].shape[0], inputs["b"].shape[0]), dtype=torch.bfloat16, device=inputs["a"].device)
            if _is_requested_output(out_specs, "z_out")
            else None
        )
        fn = zigfa.gemm_mxfp8_qk_rms_norm_rope_fast_accum if fast else zigfa.gemm_mxfp8_qk_rms_norm_rope
        q_out, kv_out = fn(
            inputs["a"],
            inputs["b"],
            inputs["a_scale"],
            inputs["b_scale"],
            inputs["qk_scales"],
            inputs["rope"],
            head_dim=int(inputs["head_dim"]),
            eps=float(inputs["eps"]),
            out_z=out_z,
        )
        return (q_out, kv_out, out_z) if out_z is not None else (q_out, kv_out)

    if op_name == "attn_fwd":
        wl, wr = int(inputs["window_left"]), int(inputs["window_right"])
        scale = float(inputs["softmax_scale"])
        if inputs["cu_seqlens_q"] is None:
            out, lse = zigfa.flash_attn_func(
                inputs["q"],
                inputs["k"],
                inputs["v"],
                softmax_scale=scale,
                causal=False,
                window_size=(wl, wr),
                return_attn_probs=True,
            )
        else:
            out, lse = zigfa.flash_attn_varlen_func(
                inputs["q"],
                inputs["k"],
                inputs["v"],
                inputs["cu_seqlens_q"],
                inputs["cu_seqlens_k"],
                int(inputs["max_seqlen_q"]),
                int(inputs["max_seqlen_k"]),
                softmax_scale=scale,
                causal=False,
                window_size=(wl, wr),
                return_attn_probs=True,
            )
        return (out, lse)

    if op_name == "attn_bwd":
        if for_aoti:
            # Direct backward kernel invocation for forward-only torch.export / AOTInductor graphs.
            from zigfa._output_allocators import allocate_attn_bwd_outputs

            q, k, v = inputs["q"], inputs["k"], inputs["v"]
            out, dout, lse = inputs["out"], inputs["dout"], inputs["lse"]
            cu_q, cu_k = inputs["cu_seqlens_q"], inputs["cu_seqlens_k"]
            wl, wr = int(inputs["window_left"]), int(inputs["window_right"])
            scale = float(inputs["softmax_scale"])
            varlen = cu_q is not None
            max_sq, max_sk = (int(inputs["max_seqlen_q"]), int(inputs["max_seqlen_k"])) if varlen else (0, 0)
            dq, dk, dv, ws = allocate_attn_bwd_outputs(
                q, k, v, out, dout, lse,
                cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                max_seqlen_q=max_sq, max_seqlen_k=max_sk,
                window_left=wl, window_right=wr,
            )
            torch.ops.zfa.zfa_attn_bwd.default(
                q, k, v, out, dout, lse, cu_q, cu_k, max_sq, max_sk, scale, wl, wr, dq, dk, dv, ws
            )
            return (dq, dk, dv)
        # Public autograd API path: forward + backward through flash_attn[_varlen]_func.
        wl, wr = int(inputs["window_left"]), int(inputs["window_right"])
        scale = float(inputs["softmax_scale"])
        q_r = inputs["q"].detach().requires_grad_(True)
        k_r = inputs["k"].detach().requires_grad_(True)
        v_r = inputs["v"].detach().requires_grad_(True)
        if inputs["cu_seqlens_q"] is None:
            o = zigfa.flash_attn_func(q_r, k_r, v_r, softmax_scale=scale, causal=False, window_size=(wl, wr))
        else:
            o = zigfa.flash_attn_varlen_func(
                q_r,
                k_r,
                v_r,
                inputs["cu_seqlens_q"],
                inputs["cu_seqlens_k"],
                int(inputs["max_seqlen_q"]),
                int(inputs["max_seqlen_k"]),
                softmax_scale=scale,
                causal=False,
                window_size=(wl, wr),
            )
        dq, dk, dv = torch.autograd.grad(o, (q_r, k_r, v_r), inputs["dout"])
        return (dq, dk, dv)

    if op_name == "prepare_inter_seq_meta":
        meta = zigfa.prepare_inter_sequence_metadata(
            inputs["cu_seqlens_q"], inputs["cu_seqlens_k"], inputs["visibility_bits"]
        )
        return tuple(meta._tensors)

    if op_name == "inter_seq_attn_fwd":
        cu_q, cu_k = inputs["cu_seqlens_q"], inputs["cu_seqlens_k"]
        max_sq = int((cu_q[1:] - cu_q[:-1]).max().item()) if cu_q.numel() > 1 else 0
        max_sk = int((cu_k[1:] - cu_k[:-1]).max().item()) if cu_k.numel() > 1 else 0
        win_sizes = inputs["window_sizes"]
        wl, wr = (-1, -1) if win_sizes is not None else (int(inputs["window_left"]), int(inputs["window_right"]))
        out, lse = zigfa.flash_attn_inter_sequence_func(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            cu_q,
            cu_k,
            max_sq,
            max_sk,
            inputs["visibility_bits"],
            softmax_scale=float(inputs["softmax_scale"]),
            causal=False,
            window_size=(wl, wr),
            window_sizes=win_sizes,
            return_attn_probs=True,
        )
        return (out, lse)

    if op_name == "inter_seq_attn_bwd":
        if for_aoti:
            from zigfa._output_allocators import allocate_inter_seq_attn_bwd_outputs

            q, k, v = inputs["q"], inputs["k"], inputs["v"]
            out, dout, lse = inputs["out"], inputs["dout"], inputs["lse"]
            cu_q, cu_k = inputs["cu_seqlens_q"], inputs["cu_seqlens_k"]
            vis_t, cvq = inputs["visibility_bits_t"], inputs["cu_visible_q"]
            win_sizes = inputs["window_sizes"]
            wl, wr = int(inputs["window_left"]), int(inputs["window_right"])
            scale = float(inputs["softmax_scale"])
            dq, dk, dv, ws = allocate_inter_seq_attn_bwd_outputs(
                q, k, v, out, dout, lse, cu_q, cu_k, vis_t, cvq,
                window_sizes=win_sizes, window_left=wl, window_right=wr,
            )
            torch.ops.zfa.zfa_inter_seq_attn_bwd.default(
                q, k, v, out, dout, lse, cu_q, cu_k, vis_t, cvq, win_sizes, scale, wl, wr, dq, dk, dv, ws
            )
            return (dq, dk, dv)
        # Public autograd API path: transpose visibility_bits_t back to visibility_bits and run fwd+bwd.
        cu_q, cu_k = inputs["cu_seqlens_q"], inputs["cu_seqlens_k"]
        max_sq = int((cu_q[1:] - cu_q[:-1]).max().item()) if cu_q.numel() > 1 else 0
        max_sk = int((cu_k[1:] - cu_k[:-1]).max().item()) if cu_k.numel() > 1 else 0
        meta_back = zigfa.prepare_inter_sequence_metadata(cu_q, cu_k, inputs["visibility_bits_t"])
        vis = meta_back._tensors[0]
        win_sizes = inputs["window_sizes"]
        wl, wr = (-1, -1) if win_sizes is not None else (int(inputs["window_left"]), int(inputs["window_right"]))
        q_r = inputs["q"].detach().requires_grad_(True)
        k_r = inputs["k"].detach().requires_grad_(True)
        v_r = inputs["v"].detach().requires_grad_(True)
        o = zigfa.flash_attn_inter_sequence_func(
            q_r,
            k_r,
            v_r,
            cu_q,
            cu_k,
            max_sq,
            max_sk,
            vis,
            softmax_scale=float(inputs["softmax_scale"]),
            causal=False,
            window_size=(wl, wr),
            window_sizes=win_sizes,
        )
        dq, dk, dv = torch.autograd.grad(o, (q_r, k_r, v_r), inputs["dout"])
        return (dq, dk, dv)

    raise ValueError(f"Unsupported op for test-bindings: {op_name!r}")


def _defined(outputs, case):
    if case.get("family") not in ("moe", "norm"):
        return outputs
    schema = case["schema"]
    if len(outputs) != len(schema):
        raise AssertionError(f"{case['id']} returned {len(outputs)} outputs, expected {len(schema)}")
    result = []
    for value, (name, spec) in zip(outputs, schema.items()):
        if list(value.shape) != spec["shape"] or value.dtype != _ELEMENT_TYPE_TO_TORCH[spec["element_type"]]:
            raise AssertionError(f"{case['id']}.{name} allocation differs from {spec}")
        rows = case["outputs"][name].get("compare_rows")
        result.append(value if rows is None else value[:rows])
    return tuple(result)


def _outputs_match(got: tuple[Tensor, ...], expected: tuple[Tensor, ...], label: str) -> None:
    if len(got) != len(expected):
        raise AssertionError(f"{label}: output count mismatch ({len(got)} != {len(expected)})")
    for idx, (a, b) in enumerate(zip(got, expected)):
        if a.shape != b.shape:
            raise AssertionError(f"{label}[{idx}]: shape mismatch {tuple(a.shape)} != {tuple(b.shape)}")
        a_u8 = a.dtype == torch.uint8 or (_E8M0_DTYPE is not None and a.dtype == _E8M0_DTYPE)
        b_u8 = b.dtype == torch.uint8 or (_E8M0_DTYPE is not None and b.dtype == _E8M0_DTYPE)
        if a.dtype != b.dtype and not (a_u8 and b_u8):
            raise AssertionError(f"{label}[{idx}]: dtype mismatch {a.dtype} != {b.dtype}")
        a_raw = a.detach().contiguous().reshape(-1).view(torch.uint8)
        b_raw = b.detach().contiguous().reshape(-1).view(torch.uint8)
        if torch.equal(a_raw, b_raw):
            continue
        if a.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn, torch.float8_e5m2):
            atol, rtol = {
                torch.float32: (1e-4, 1e-4),
                torch.bfloat16: (2e-2, 2e-2),
                torch.float16: (1e-2, 1e-2),
                torch.float8_e4m3fn: (1e-1, 1e-1),
                torch.float8_e5m2: (2e-1, 2e-1),
            }[a.dtype]
            if torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol, equal_nan=True):
                continue
            max_diff = (a.float() - b.float()).abs().max().item() if a.numel() > 0 else 0.0
            raise AssertionError(f"{label}[{idx}]: numerical mismatch vs eager (max_abs_diff={max_diff:.6g})")
        raise AssertionError(f"{label}[{idx}]: bitwise mismatch for non-float dtype {a.dtype}")


def _ws_outputs_match(
    got: tuple[Tensor, ...],
    expected: tuple[Tensor, ...],
    case: dict[str, Any],
    label: str,
) -> None:
    """Compare ws=0 and ws=32MiB outputs, honoring declared case tolerances across algorithms."""
    try:
        _outputs_match(got, expected, label)
        return
    except AssertionError:
        pass

    if len(got) != len(expected):
        raise AssertionError(f"{label}: output count mismatch ({len(got)} != {len(expected)})")
    tolerances = case.get("tolerances") or {}
    tol_list = [v for v in tolerances.values() if v is not None]
    for idx, (a, b) in enumerate(zip(got, expected)):
        if a.shape != b.shape:
            raise AssertionError(f"{label}[{idx}]: shape mismatch {tuple(a.shape)} != {tuple(b.shape)}")
        a_u8 = a.dtype == torch.uint8 or (_E8M0_DTYPE is not None and a.dtype == _E8M0_DTYPE)
        b_u8 = b.dtype == torch.uint8 or (_E8M0_DTYPE is not None and b.dtype == _E8M0_DTYPE)
        if a.dtype != b.dtype and not (a_u8 and b_u8):
            raise AssertionError(f"{label}[{idx}]: dtype mismatch {a.dtype} != {b.dtype}")
        a_raw = a.detach().contiguous().reshape(-1).view(torch.uint8)
        b_raw = b.detach().contiguous().reshape(-1).view(torch.uint8)
        if torch.equal(a_raw, b_raw):
            continue
        tol_spec = tol_list[idx] if idx < len(tol_list) else None
        tol_obj = None
        if isinstance(tol_spec, dict):
            tol_obj = tol_spec.get("on_split_k") or tol_spec.get("default") or tol_spec
        if isinstance(tol_obj, dict) and tol_obj.get("kind") == "atol_rtol":
            # Two valid algorithms each within (atol, rtol) of reference satisfy 2x triangle bound.
            atol = 2.0 * float(tol_obj.get("atol", 0.0))
            rtol = 2.0 * float(tol_obj.get("rtol", 0.0))
            max_out = float(tol_obj.get("max_outlier_fraction", 0.0))
            af = a.float()
            bf = b.float()
            diff = (af - bf).abs()
            ok = diff <= (atol + rtol * torch.maximum(af.abs(), bf.abs()))
            bad_frac = float((~ok).float().mean().item()) if ok.numel() > 0 else 0.0
            if bad_frac <= max_out:
                continue
            max_diff = diff.max().item() if diff.numel() > 0 else 0.0
            raise AssertionError(
                f"{label}[{idx}]: ws=0 vs ws=32MiB exceeded case tolerance "
                f"(bad_frac={bad_frac:.4g} > {max_out}, max_abs_diff={max_diff:.6g})"
            )
        if isinstance(tol_obj, dict) and tol_obj.get("kind") == "ulp" and a.element_size() == 1:
            max_ulp = max(2 * int(tol_obj.get("max_ulp", 1)), 1)
            ulp_diff = (a_raw.to(torch.int16) - b_raw.to(torch.int16)).abs().max().item() if a_raw.numel() > 0 else 0
            if ulp_diff <= max_ulp:
                continue
            raise AssertionError(f"{label}[{idx}]: ws=0 vs ws=32MiB exceeded ULP tolerance ({ulp_diff} > {max_ulp})")
        _outputs_match((a,), (b,), f"{label}[{idx}]")


def _check_outputs_finite(op_name: str, outputs: tuple[Tensor, ...], case: dict[str, Any]) -> None:
    tolerances = case.get("tolerances") or {}
    tol_list = [v for v in tolerances.values() if v is not None]
    for idx, t in enumerate(outputs):
        if t.numel() == 0:
            continue
        if t.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn, torch.float8_e5m2):
            continue
        # Attention `lse` legitimately uses +inf for fully masked rows.
        if op_name in ("attn_fwd", "inter_seq_attn_fwd") and idx == 1:
            continue
        if idx < len(tol_list) and isinstance(tol_list[idx], dict) and tol_list[idx].get("require_finite") is False:
            continue
        if not torch.isfinite(t.float()).all():
            raise AssertionError(f"{op_name}/{case['id']} output[{idx}] contains non-finite values")


def _select_compile_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select first case of each dynamic_group plus first non-grouped case."""
    selected: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    added_ungrouped = False
    for case in cases:
        grp = case.get("dynamic_group")
        if grp:
            if grp not in seen_groups:
                seen_groups.add(grp)
                selected.append(case)
        elif not added_ungrouped:
            added_ungrouped = True
            selected.append(case)
    return selected


def _split_tensor_inputs(inputs: dict[str, Any]) -> tuple[list[str], list[Tensor], dict[str, Any]]:
    tensor_names: list[str] = []
    tensor_vals: list[Tensor] = []
    static_inputs: dict[str, Any] = {}
    for k, v in inputs.items():
        if isinstance(v, Tensor):
            tensor_names.append(k)
            tensor_vals.append(v)
        else:
            static_inputs[k] = v
    return tensor_names, tensor_vals, static_inputs


def _run_compile_check(
    zigfa: Any,
    op_name: str,
    case: dict[str, Any],
    inputs: dict[str, Any],
    out_specs: dict[str, dict[str, Any]],
    eager_outputs: tuple[Tensor, ...],
) -> None:
    from torch._inductor.utils import run_and_get_code

    expected_cshim = f"aoti_torch_cuda_zfa_{op_name}"
    torch._dynamo.reset()

    inductor_patch: dict[str, Any] = {}
    if hasattr(torch._inductor.config, "fx_graph_cache"):
        inductor_patch["fx_graph_cache"] = False
    if hasattr(torch._inductor.config, "fx_graph_remote_cache"):
        inductor_patch["fx_graph_remote_cache"] = False

    with torch._inductor.config.patch(inductor_patch):
        if op_name in ("attn_bwd", "inter_seq_attn_bwd"):
            # Compile the public forward API and capture both fwd + bwd Inductor C++ wrappers.
            wl = int(inputs["window_left"])
            wr = int(inputs["window_right"])
            scale = float(inputs["softmax_scale"])
            if op_name == "attn_bwd":
                cu_q, cu_k = inputs["cu_seqlens_q"], inputs["cu_seqlens_k"]
                max_sq, max_sk = int(inputs["max_seqlen_q"]), int(inputs["max_seqlen_k"])
                if cu_q is None:
                    def _fwd_fn(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
                        return zigfa.flash_attn_func(q, k, v, softmax_scale=scale, causal=False, window_size=(wl, wr))
                    extra_args: tuple[Tensor, ...] = ()
                else:
                    def _fwd_fn(q: Tensor, k: Tensor, v: Tensor, cq: Tensor, ck: Tensor) -> Tensor:
                        return zigfa.flash_attn_varlen_func(
                            q, k, v, cq, ck, max_sq, max_sk, softmax_scale=scale, causal=False, window_size=(wl, wr)
                        )
                    extra_args = (cu_q, cu_k)
            else:
                cu_q, cu_k = inputs["cu_seqlens_q"], inputs["cu_seqlens_k"]
                max_sq = int((cu_q[1:] - cu_q[:-1]).max().item()) if cu_q.numel() > 1 else 0
                max_sk = int((cu_k[1:] - cu_k[:-1]).max().item()) if cu_k.numel() > 1 else 0
                meta_back = zigfa.prepare_inter_sequence_metadata(cu_q, cu_k, inputs["visibility_bits_t"])
                vis = meta_back._tensors[0]
                win_sizes = inputs["window_sizes"]
                eff_w = (-1, -1) if win_sizes is not None else (wl, wr)

                def _fwd_fn(q: Tensor, k: Tensor, v: Tensor, cq: Tensor, ck: Tensor, vb: Tensor) -> Tensor:
                    return zigfa.flash_attn_inter_sequence_func(
                        q, k, v, cq, ck, max_sq, max_sk, vb,
                        softmax_scale=scale, causal=False, window_size=eff_w, window_sizes=win_sizes,
                    )
                extra_args = (cu_q, cu_k, vis)

            compiled_fwd = torch.compile(_fwd_fn, fullgraph=True, dynamic=True, options={"cpp_wrapper": True})

            def _run_fwd_bwd() -> tuple[Tensor, Tensor, Tensor]:
                q_ = inputs["q"].detach().clone().requires_grad_(True)
                k_ = inputs["k"].detach().clone().requires_grad_(True)
                v_ = inputs["v"].detach().clone().requires_grad_(True)
                o = compiled_fwd(q_, k_, v_, *extra_args)
                o.backward(inputs["dout"])
                assert q_.grad is not None and k_.grad is not None and v_.grad is not None
                return q_.grad, k_.grad, v_.grad

            compiled_outputs, codes = run_and_get_code(_run_fwd_bwd)
        else:
            tensor_names, tensor_vals, static_inputs = _split_tensor_inputs(inputs)

            def _fn(*t_args: Tensor) -> tuple[Tensor, ...]:
                merged = dict(static_inputs)
                for name, val in zip(tensor_names, t_args):
                    merged[name] = val
                return _invoke_public_op(zigfa, op_name, merged, out_specs)

            compiled_fn = torch.compile(_fn, fullgraph=True, dynamic=True, options={"cpp_wrapper": True})
            compiled_outputs, codes = run_and_get_code(compiled_fn, *tensor_vals)

    combined_code = "\n".join(codes)
    if expected_cshim not in combined_code:
        raise AssertionError(
            f"compile({op_name}/{case['id']}): missing direct C-shim {expected_cshim!r} in generated C++ wrapper"
        )
    bad_match = _DISPATCH_FORBIDDEN_RE.search(combined_code)
    if bad_match is not None:
        raise AssertionError(
            f"compile({op_name}/{case['id']}): forbidden dispatcher/proxy call found: {bad_match.group(0)!r}"
        )
    _outputs_match(_defined(compiled_outputs, case), eager_outputs, f"compile({op_name}/{case['id']})")


def _collect_group_dynamic_dims(group_cases: list[dict[str, Any]], tensor_names: list[str]) -> dict[str, dict[int, Any]]:
    """Build shared `torch.export.Dim` constraints across all cases in a dynamic_group."""
    dim_stats: dict[str, dict[str, Any]] = {}
    tensor_axis_map: dict[str, dict[int, tuple[str, int, int]]] = {}

    for case in group_cases:
        raw_inputs = case.get("inputs", {})
        for tname in tensor_names:
            spec = raw_inputs.get(tname)
            if not _is_tensor_spec(spec):
                continue
            axes = spec.get("axes")
            if not isinstance(axes, list):
                continue
            for ax_idx, ax in enumerate(axes):
                if not isinstance(ax, dict):
                    continue
                dname = ax.get("dynamic_name")
                if not dname:
                    continue
                dname = str(dname)
                factor, offset = ax.get("factor", 1), ax.get("offset", 0)
                extent = (int(ax["extent"]) - offset) // factor
                bounds = ax.get("bounds") if isinstance(ax.get("bounds"), dict) else ax
                b_min = int(bounds.get("min", 1))
                b_max = int(bounds.get("max", 0))
                st = dim_stats.setdefault(dname, {"vals": [], "b_min": b_min, "b_max": b_max})
                st["vals"].append(extent)
                st["b_min"] = min(st["b_min"], b_min)
                st["b_max"] = max(st["b_max"], b_max)
                tensor_axis_map.setdefault(tname, {})[ax_idx] = (dname, factor, offset)

    dim_objects: dict[str, Any] = {}
    for dname, st in dim_stats.items():
        vals = st["vals"]
        min_v = max(1, min(st["b_min"], min(vals)))
        max_v = st["b_max"] if st["b_max"] > 0 else max(vals) * 2
        max_v = max(max_v, max(vals), min_v + 1)
        dim_objects[dname] = torch.export.Dim(dname, min=min_v, max=max_v)

    dynamic_shapes: dict[str, dict[int, Any]] = {}
    for tname in tensor_names:
        ax_spec: dict[int, Any] = {}
        for ax_idx, (dname, factor, offset) in tensor_axis_map.get(tname, {}).items():
            dim = dim_objects[dname]
            if factor != 1:
                dim = dim * factor
            ax_spec[ax_idx] = dim + offset if offset else dim
        dynamic_shapes[tname] = ax_spec
    return dynamic_shapes


def _case_has_all_dynamic_axes_ge2(case: dict[str, Any], tensor_names: list[str]) -> bool:
    raw_inputs = case.get("inputs", {})
    for tname in tensor_names:
        spec = raw_inputs.get(tname)
        if not _is_tensor_spec(spec):
            continue
        for ax in spec.get("axes") or []:
            if isinstance(ax, dict) and ax.get("dynamic_name") and int(ax["extent"]) < 2:
                return False
    return True


def _case_total_elements(case: dict[str, Any]) -> int:
    total = 0
    for raw in (case.get("inputs") or {}).values():
        if _is_tensor_spec(raw):
            shape = _spec_shape(raw)
            total += math.prod(shape) if shape else 1
    return total


def _run_grouped_aoti_check(
    zigfa: Any,
    op_name: str,
    group_name: str,
    group_cases: list[dict[str, Any]],
) -> dict[str, Any]:
    """Export ONCE on the smallest non-0/1 case, verify .pt2 C++ code, run on ALL other shapes."""
    expected_cshim = f"aoti_torch_cuda_zfa_{op_name}"

    # Determine tensor arg names from the first case.
    first_inputs = build_case_inputs(op_name, group_cases[0], device="cuda")
    tensor_names, _, _ = _split_tensor_inputs(first_inputs)
    del first_inputs

    if not tensor_names:
        return {"group": group_name, "status": "skipped", "reason": "no tensor inputs"}

    dynamic_shapes_by_name = _collect_group_dynamic_dims(group_cases, tensor_names)
    has_any_dyn = any(bool(v) for v in dynamic_shapes_by_name.values())
    if not has_any_dyn:
        return {"group": group_name, "status": "skipped", "reason": "no dynamic axes"}

    # Prefer smallest case where every dynamic axis >= 2 (avoids torch.export 0/1 specialization).
    ordered = sorted(
        group_cases,
        key=lambda c: (0 if _case_has_all_dynamic_axes_ge2(c, tensor_names) else 1, _case_total_elements(c)),
    )
    export_case = ordered[0]
    other_cases = ordered[1:]

    export_out_specs = _normalize_out_specs(export_case.get("outputs"))
    export_inputs = build_case_inputs(op_name, export_case, device="cuda")
    export_t_names, export_t_vals, export_static = _split_tensor_inputs(export_inputs)
    if export_t_names != tensor_names:
        raise AssertionError(
            f"aoti({op_name}/{group_name}): tensor argument set differs across group ({export_t_names} != {tensor_names})"
        )

    class _ExportMod(torch.nn.Module):
        def forward(self, *args: Tensor) -> tuple[Tensor, ...]:
            merged = dict(export_static)
            for name, val in zip(tensor_names, args):
                merged[name] = val
            return _invoke_public_op(zigfa, op_name, merged, export_out_specs, for_aoti=True)

    mod = _ExportMod().eval()
    dyn_tuple = tuple(dynamic_shapes_by_name[name] for name in tensor_names)

    with torch.no_grad():
        ep = torch.export.export(mod, tuple(export_t_vals), dynamic_shapes={"args": dyn_tuple})

        with _make_temp_dir(prefix=f"zigfa_aoti_{op_name}_{group_name}_") as td:
            pt2_path = os.path.join(td, f"{op_name}_{group_name}.pt2")
            torch._inductor.aoti_compile_and_package(ep, package_path=pt2_path)

            # Inspect generated C++ code inside the .pt2 archive.
            cpp_sources: list[str] = []
            with zipfile.ZipFile(pt2_path, "r") as zf:
                for member in zf.namelist():
                    if member.endswith((".cpp", ".h", ".cu")):
                        cpp_sources.append(zf.read(member).decode("utf-8", errors="replace"))
            combined_cpp = "\n".join(cpp_sources)
            if "aoti_torch_proxy_executor_call_function" in combined_cpp:
                raise AssertionError(
                    f"aoti({op_name}/{group_name}): found forbidden aoti_torch_proxy_executor_call_function in .pt2"
                )
            if expected_cshim not in combined_cpp:
                raise AssertionError(
                    f"aoti({op_name}/{group_name}): missing direct C-shim {expected_cshim!r} in .pt2"
                )

            compiled_pkg = torch._inductor.aoti_load_package(pt2_path)

            # Verify on the export case itself and EVERY unseen shape in the group.
            tested_ids: list[str] = []
            pkg_out = compiled_pkg(*export_t_vals)
            pkg_tuple = pkg_out if isinstance(pkg_out, tuple) else (pkg_out,)
            eager_tuple = mod(*export_t_vals)
            _outputs_match(_defined(pkg_tuple, export_case), _defined(eager_tuple, export_case), f"aoti({op_name}/{group_name}/{export_case['id']})")
            tested_ids.append(str(export_case["id"]))
            del export_inputs, export_t_vals, pkg_out, pkg_tuple, eager_tuple

            for unseen in other_cases:
                unseen_inputs = build_case_inputs(op_name, unseen, device="cuda")
                u_t_vals = [unseen_inputs[name] for name in tensor_names]
                pkg_out = compiled_pkg(*u_t_vals)
                pkg_tuple = pkg_out if isinstance(pkg_out, tuple) else (pkg_out,)
                eager_tuple = mod(*u_t_vals)
                _outputs_match(_defined(pkg_tuple, unseen), _defined(eager_tuple, unseen), f"aoti({op_name}/{group_name}/{unseen['id']})")
                tested_ids.append(str(unseen["id"]))
                del unseen_inputs, u_t_vals, pkg_out, pkg_tuple, eager_tuple

    return {
        "group": group_name,
        "status": "passed",
        "export_case": str(export_case["id"]),
        "tested_cases": tested_ids,
    }


def _bindings_op_cache_key(
    *,
    op_name: str,
    family: str,
    all_cases: list[dict[str, Any]],
    op_cubins_dir: str | None,
    gpu_stamp: str,
    case_filter: str | None,
    check_accuracy: bool,
    file_memo: dict[Path, str],
    dir_memo: dict[tuple[Path, str], str],
) -> str:
    h = hashlib.sha256()
    h.update(b"bindings-v1\n")
    h.update(f"op={op_name}\nfamily={family}\n".encode("utf-8"))
    h.update(f"gpu={gpu_stamp}\nfilter={case_filter or ''}\nacc={int(check_accuracy)}\n".encode("utf-8"))
    h.update(f"torch={torch.__version__}|cuda={torch.version.cuda or ''}\n".encode("utf-8"))
    h.update(json.dumps(all_cases, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    h.update(b"\n")
    deps: list[Path] = [
        _REPO_ROOT / "python" / "zigfa" / "_output_allocators.py",
        _REPO_ROOT / "python" / "zigfa" / "_ops.py",
        _REPO_ROOT / "python" / "zigfa" / "__init__.py",
        _REPO_ROOT / "python" / "zigfa" / f"{family}.py",
        _REPO_ROOT / "tests" / "torch" / "runner.py",
        _REPO_ROOT / "tests" / "torch" / "__main__.py",
    ]
    if op_name in ("combine_tokens_bf16", "rms_norm_varlen"):
        for extra_fam in ("moe", "gemm", "quantize", "activations", "norm"):
            deps.append(_REPO_ROOT / "python" / "zigfa" / f"{extra_fam}.py")
        deps.extend(
            [
                _REPO_ROOT / "tests" / "torch" / "compositions.py",
                _REPO_ROOT / "tests" / "torch" / "reference" / "_common.py",
                _REPO_ROOT / "tests" / "torch" / "reference" / "quantize.py",
                _REPO_ROOT / "tests" / "torch" / "reference" / "activations.py",
                _REPO_ROOT / "tests" / "torch" / "reference" / "moe.py",
            ]
        )
    if check_accuracy or family == "conv":
        deps.extend(_ref_family_files(family))

    seen: set[Path] = set()
    for path in deps:
        if path in seen:
            continue
        seen.add(path)
        h.update(str(path.relative_to(_REPO_ROOT)).encode("utf-8"))
        h.update(b"=")
        h.update(_file_sha256(path, file_memo).encode("ascii"))
        h.update(b"\n")
    h.update(b"lib=")
    h.update(_file_sha256(_resolve_libzigfa_path(), file_memo).encode("ascii"))
    h.update(b"\ncubins=")
    h.update(_dir_sha256(Path(op_cubins_dir) if op_cubins_dir else None, file_memo, dir_memo).encode("ascii"))
    h.update(b"\n")
    return h.hexdigest()


def _print_op_binding_summary(op_name: str, summary: dict[str, Any], *, cached: bool = False) -> None:
    n_eager_pass = sum(1 for r in summary["eager"] if r["status"] == "passed")
    n_eager_skip = sum(1 for r in summary["eager"] if r["status"] == "skipped")
    n_eager_fail = sum(1 for r in summary["eager"] if r["status"] == "failed")
    n_comp_pass = sum(1 for r in summary["compile"] if r["status"] == "passed")
    n_comp_fail = sum(1 for r in summary["compile"] if r["status"] == "failed")
    n_aoti_pass = sum(1 for r in summary["aoti"] if r["status"] == "passed")
    n_aoti_fail = sum(1 for r in summary["aoti"] if r["status"] == "failed")

    status_tag = "CACHED" if cached else ("PASS" if summary["passed"] else "FAIL")
    print(
        f"test-bindings({op_name}): {status_tag} "
        f"[eager: {n_eager_pass} pass/{n_eager_skip} skip/{n_eager_fail} fail | "
        f"compile: {n_comp_pass} pass/{n_comp_fail} fail | "
        f"aoti: {n_aoti_pass} pass/{n_aoti_fail} fail]",
        flush=True,
    )


def _run_single_op_bindings(
    *,
    zigfa: Any,
    sm_arch: int,
    op_name: str,
    family: str,
    all_cases: list[dict[str, Any]],
    gpu_stamp: str | None,
    check_accuracy: bool,
) -> dict[str, Any]:
    ref_fn = None
    if check_accuracy:
        ref_mod = importlib.import_module(f"tests.torch.reference.{family}")
        ref_fn = getattr(ref_mod, f"ref_{op_name}")

    for c in all_cases:
        c["family"] = family

    summary: dict[str, Any] = {
        "op": op_name,
        "family": family,
        "gpu_stamp": gpu_stamp,
        "sm_arch": sm_arch,
        "eager": [],
        "compile": [],
        "aoti": [],
        "passed": True,
    }

    if zigfa.workspace_bytes() != 0:
        raise AssertionError(f"default zigfa.workspace_bytes() must be 0, got {zigfa.workspace_bytes()}")

    eligible: list[dict[str, Any]] = []
    for case in all_cases:
        min_sm = int(case.get("min_sm_arch", 80))
        max_sm = int(case.get("max_sm_arch", 999))
        if sm_arch < min_sm or sm_arch > max_sm:
            summary["eager"].append(
                {"case_id": str(case["id"]), "status": "skipped", "reason": f"sm_{sm_arch} outside [{min_sm},{max_sm}]"}
            )
        else:
            eligible.append(case)

    compile_ids = {str(c["id"]) for c in _select_compile_cases(eligible)}

    def _may_require_ws_at_zero(op: str, inp: dict[str, Any], ospecs: dict[str, dict[str, Any]]) -> bool:
        if op == "gemm_glu_quantize":
            return True
        if op == "gemm_mxfp8_qk_rms_norm_rope":
            return not _is_requested_output(ospecs, "z_out")
        if op == "glu_quantize":
            return int(inp.get("format", 0)) == 3
        if op == "attn_fwd":
            return sm_arch == 90
        return False

    try:
        # 1. Eager (+ representative torch.compile(fullgraph=True, dynamic=True, cpp_wrapper=True)).
        for case in eligible:
            case_id = str(case["id"])
            out_specs = _normalize_out_specs(case.get("outputs"))
            is_cpu_case = op_name == "randn" and bool((out_specs.get("out") or {}).get("is_cpu", False))
            exec_dev = "cpu" if is_cpu_case else "cuda"
            try:
                zigfa.set_workspace(None)
                inputs = build_case_inputs(op_name, case, device=exec_dev)

                # First verify strict 0-byte workspace behavior.
                ws0_outputs: tuple[Tensor, ...] | None = None
                try:
                    ws0_outputs = _defined(_invoke_public_op(zigfa, op_name, inputs, out_specs), case)
                    _check_outputs_finite(op_name, ws0_outputs, case)
                except RuntimeError as ws0_exc:
                    if not (_may_require_ws_at_zero(op_name, inputs, out_specs) and "WorkspaceRequired" in str(ws0_exc)):
                        raise

                # Next verify with explicit 32 MiB cuBLAS-style workspace.
                if not is_cpu_case:
                    zigfa.allocate_workspace(32 * 1024 * 1024)
                eager_outputs = _defined(_invoke_public_op(zigfa, op_name, inputs, out_specs), case)
                _check_outputs_finite(op_name, eager_outputs, case)
                if ws0_outputs is not None:
                    _ws_outputs_match(ws0_outputs, eager_outputs, case, f"ws0_vs_ws32m({op_name}/{case_id})")

                if check_accuracy and ref_fn is not None and op_name not in ("attn_bwd", "inter_seq_attn_bwd"):
                    with torch.no_grad():
                        ref_dict = _call_ref_fn(ref_fn, inputs, out_specs, case["schema"])
                        ref_tensors = tuple(ref_dict[k] for k in case["schema"])
                    _outputs_match(eager_outputs, ref_tensors, f"accuracy({op_name}/{case_id})")

                summary["eager"].append(
                    {
                        "case_id": case_id,
                        "status": "passed",
                        "shapes": [list(t.shape) for t in eager_outputs],
                        "dtypes": [str(t.dtype) for t in eager_outputs],
                    }
                )

                if case_id in compile_ids and not is_cpu_case:
                    try:
                        if sm_arch == 89 and (
                            op_name in ("gemm_mxfp8", "gemm_mxfp8_qk_rms_norm_rope")
                            or (op_name == "gemm_glu_quantize" and int(inputs["format"]) == 0)
                        ):
                            _check_workspace_counters(zigfa, op_name, inputs, out_specs, eager_outputs)
                        if family in ("moe", "norm"):
                            stream = torch.cuda.Stream()
                            stream.wait_stream(torch.cuda.current_stream())
                            with torch.cuda.stream(stream):
                                warm = _invoke_public_op(zigfa, op_name, inputs, out_specs)
                                graph = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(graph, stream=stream):
                                    captured = _invoke_public_op(zigfa, op_name, inputs, out_specs)
                                graph.replay()
                            torch.cuda.current_stream().wait_stream(stream)
                            _outputs_match(_defined(warm, case), eager_outputs, f"stream({case_id})")
                            _outputs_match(_defined(captured, case), eager_outputs, f"graph({case_id})")
                        _run_compile_check(zigfa, op_name, case, inputs, out_specs, eager_outputs)
                        if ws0_outputs is not None:
                            zigfa.set_workspace(None)
                            _run_compile_check(zigfa, op_name, case, inputs, out_specs, ws0_outputs)
                        summary["compile"].append({"case_id": case_id, "status": "passed"})
                    except Exception as exc:
                        summary["passed"] = False
                        summary["compile"].append(
                            {"case_id": case_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                        )
                        print(f"  FAIL compile {op_name}/{case_id}: {exc}", file=sys.stderr, flush=True)
                        traceback.print_exc(file=sys.stderr)
            except Exception as exc:
                summary["passed"] = False
                summary["eager"].append(
                    {"case_id": case_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                )
                print(f"  FAIL eager {op_name}/{case_id}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc(file=sys.stderr)
            finally:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

        zigfa.allocate_workspace(32 * 1024 * 1024)
        try:
            if op_name == "combine_tokens_bf16":
                from .compositions import check_moe

                check_moe(zigfa, _routing, sm_arch >= 89)
            if op_name == "rms_norm_varlen" and sm_arch >= 89:
                from .compositions import check_norm

                check_norm(zigfa)
            if op_name in ("pixel_shuffle_varlen", "pixel_unshuffle_varlen"):
                _check_pixel_shuffle_autograd(zigfa)
            if op_name == "conv2d_varlen":
                _check_conv2d_replayable_cuda_graph(zigfa)
            if op_name == "conv2d_varlen_bwd":
                _check_conv2d_autograd_parity(zigfa)
        except Exception as exc:
            summary["passed"] = False
            summary["error"] = f"compositions({op_name}): {type(exc).__name__}: {exc}"
            print(f"  FAIL compositions {op_name}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)

        # 2. Grouped AOTInductor (`torch.export` + `aoti_compile_and_package` + `aoti_load_package`).
        groups: dict[str, list[dict[str, Any]]] = {}
        for case in eligible:
            grp = case.get("dynamic_group")
            if grp:
                groups.setdefault(str(grp), []).append(case)

        for grp_name, grp_cases in groups.items():
            if len(grp_cases) < 2:
                continue
            try:
                res = _run_grouped_aoti_check(zigfa, op_name, grp_name, grp_cases)
                summary["aoti"].append(res)
            except Exception as exc:
                summary["passed"] = False
                summary["aoti"].append(
                    {"group": grp_name, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                )
                print(f"  FAIL aoti {op_name}/{grp_name}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc(file=sys.stderr)
            finally:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
    finally:
        zigfa.set_workspace(None)

    return summary


def _run_sharded_binding_workers(
    pending_items: list[dict[str, Any]],
    gpu_ids: list[str],
    *,
    cubins_dir: str | None,
    lock_file: str | None,
    gpu_stamp: str | None,
    case_filter: str | None,
    check_accuracy: bool,
    cache_dir: str | None,
    force: bool,
) -> tuple[dict[str, dict[str, Any]], bool]:
    num_workers = min(len(gpu_ids), len(pending_items))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(num_workers)]
    for idx, item in enumerate(pending_items):
        shards[idx % num_workers].append(item)

    results_by_op: dict[str, dict[str, Any]] = {}
    all_ok = True
    with _make_temp_dir(prefix="zigfa_torch_shards_") as td:
        procs: list[tuple[str, Path, subprocess.Popen[bytes]]] = []
        for idx, shard_items in enumerate(shards):
            if not shard_items:
                continue
            shard_out = Path(td) / f"worker_{idx}.json"
            cmd = [sys.executable, "-m", "tests.torch", "test-bindings", "--worker", f"--out={shard_out}"]
            for item in shard_items:
                cmd.append(f"--op={item['op_name']}")
                cmd.append(f"--cases={item['cases_path']}")
                if item["op_cubins_dir"]:
                    cmd.append(f"--op-cubins={item['op_cubins_dir']}")
            if cubins_dir:
                cmd.append(f"--cubins={cubins_dir}")
            if lock_file:
                cmd.append(f"--lock-file={lock_file}.gpu{idx}")
            if gpu_stamp:
                cmd.append(f"--gpu-stamp={gpu_stamp}")
            if case_filter:
                cmd.append(f"--filter={case_filter}")
            if check_accuracy:
                cmd.append("--check-accuracy")
            if cache_dir:
                cmd.append(f"--cache-dir={cache_dir}")
            if force:
                cmd.append("--force")
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gpu_ids[idx]
            procs.append((gpu_ids[idx], shard_out, subprocess.Popen(cmd, env=env)))

        for gpu_id, shard_out, proc in procs:
            code = proc.wait()
            if code != 0:
                all_ok = False
                print(f"test-bindings worker on GPU {gpu_id} exited with {code}", file=sys.stderr, flush=True)
            if shard_out.is_file():
                with open(shard_out, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                if isinstance(payload, dict) and "ops" in payload and isinstance(payload["ops"], list):
                    for s in payload["ops"]:
                        results_by_op[str(s["op"])] = s
                elif isinstance(payload, dict) and "op" in payload:
                    results_by_op[str(payload["op"])] = payload
    return results_by_op, all_ok


def run_test_bindings(
    *,
    op_name: str | list[str],
    cases_path: str | list[str],
    out_path: str | None = None,
    cubins_dir: str | None = None,
    op_cubins_dirs: list[str] | None = None,
    lock_file: str | None = None,
    gpu_stamp: str | None = None,
    case_filter: str | None = None,
    check_accuracy: bool = False,
    cache_dir: str | None = None,
    force: bool = False,
    worker: bool = False,
) -> int:
    t0 = time.monotonic()
    configure_cubin_dir(cubins_dir)

    op_names = [op_name] if isinstance(op_name, str) else list(op_name)
    cases_paths = [cases_path] if isinstance(cases_path, str) else list(cases_path)
    if len(cases_paths) == 1 and len(op_names) > 1:
        cases_paths = cases_paths * len(op_names)
    elif len(cases_paths) != len(op_names):
        raise ValueError(f"--cases count ({len(cases_paths)}) must be 1 or match --op count ({len(op_names)})")

    if op_cubins_dirs is None:
        resolved_op_cubins: list[str | None] = [cubins_dir] * len(op_names)
    elif len(op_cubins_dirs) == len(op_names):
        resolved_op_cubins = list(op_cubins_dirs)
    else:
        raise ValueError(
            f"--op-cubins count ({len(op_cubins_dirs)}) must match --op count ({len(op_names)})"
        )

    loaded_files: dict[str, list[dict[str, Any]]] = {}
    items: list[dict[str, Any]] = []
    for name, cpath, op_cdir in zip(op_names, cases_paths, resolved_op_cubins):
        blocks = loaded_files.get(cpath)
        if blocks is None:
            blocks = _load_cases_payload(cpath)
            loaded_files[cpath] = blocks
        block = next((b for b in blocks if str(b["op"]) == name), None)
        if block is None:
            raise ValueError(f"Op {name!r} not found in {cpath!r}")
        family = str(block["family"])
        all_cases = [
            c for c in block.get("cases", [])
            if not case_filter or case_filter in str(c["id"]) or case_filter in name
        ]
        items.append(
            {
                "op_name": name,
                "family": family,
                "cases_path": cpath,
                "op_cubins_dir": op_cdir,
                "all_cases": all_cases,
            }
        )

    cache_root = Path(cache_dir) if cache_dir else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)
    effective_stamp = gpu_stamp or _default_gpu_stamp()

    file_memo: dict[Path, str] = {}
    dir_memo: dict[tuple[Path, str], str] = {}
    results_by_op: dict[str, dict[str, Any]] = {}
    pending_items: list[dict[str, Any]] = []
    n_cached = 0

    for item in items:
        cache_key = None
        if cache_root is not None:
            cache_key = _bindings_op_cache_key(
                op_name=item["op_name"],
                family=item["family"],
                all_cases=item["all_cases"],
                op_cubins_dir=item["op_cubins_dir"],
                gpu_stamp=effective_stamp,
                case_filter=case_filter,
                check_accuracy=check_accuracy,
                file_memo=file_memo,
                dir_memo=dir_memo,
            )
            item["cache_key"] = cache_key
            cache_file = cache_root / f"{cache_key}.json"
            if not force and cache_file.is_file():
                try:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        cached_summary = json.load(f)
                    if isinstance(cached_summary, dict) and cached_summary.get("passed") is True:
                        results_by_op[item["op_name"]] = cached_summary
                        n_cached += 1
                        _print_op_binding_summary(item["op_name"], cached_summary, cached=True)
                        continue
                except (OSError, ValueError):
                    pass
        pending_items.append(item)

    workers_ok = True
    if pending_items:
        gpu_ids = _visible_gpu_ids()
        if not worker and len(gpu_ids) > 1 and len(pending_items) > 1:
            worker_results, workers_ok = _run_sharded_binding_workers(
                pending_items,
                gpu_ids,
                cubins_dir=cubins_dir,
                lock_file=lock_file,
                gpu_stamp=gpu_stamp,
                case_filter=case_filter,
                check_accuracy=check_accuracy,
                cache_dir=cache_dir,
                force=force,
            )
            results_by_op.update(worker_results)
        else:
            with gpu_lock(lock_file):
                sm_arch = _cuda_sm_arch()
                if sm_arch is None:
                    for item in pending_items:
                        summary = {
                            "op": item["op_name"],
                            "family": item["family"],
                            "gpu_stamp": gpu_stamp,
                            "sm_arch": None,
                            "eager": [],
                            "compile": [],
                            "aoti": [],
                            "passed": False,
                            "error": "CUDA device unavailable",
                        }
                        results_by_op[item["op_name"]] = summary
                        print(f"test-bindings({item['op_name']}): FAIL (CUDA unavailable)", file=sys.stderr, flush=True)
                    workers_ok = False
                else:
                    zigfa = _import_zigfa()
                    for item in pending_items:
                        summary = _run_single_op_bindings(
                            zigfa=zigfa,
                            sm_arch=sm_arch,
                            op_name=item["op_name"],
                            family=item["family"],
                            all_cases=item["all_cases"],
                            gpu_stamp=gpu_stamp,
                            check_accuracy=check_accuracy,
                        )
                        results_by_op[item["op_name"]] = summary
                        if summary["passed"] and cache_root is not None and item.get("cache_key"):
                            _atomic_write_json(cache_root / f"{item['cache_key']}.json", summary)
                        _print_op_binding_summary(item["op_name"], summary, cached=False)
                        torch._dynamo.reset()
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()

    ordered_summaries: list[dict[str, Any]] = []
    for item in items:
        s = results_by_op.get(item["op_name"])
        if s is None:
            s = {
                "op": item["op_name"],
                "family": item["family"],
                "gpu_stamp": gpu_stamp,
                "sm_arch": None,
                "eager": [],
                "compile": [],
                "aoti": [],
                "passed": False,
                "error": "missing worker summary",
            }
        ordered_summaries.append(s)

    all_passed = workers_ok and all(bool(s.get("passed")) for s in ordered_summaries)

    if out_path:
        if len(ordered_summaries) == 1:
            _atomic_write_json(Path(out_path), ordered_summaries[0])
        else:
            _atomic_write_json(
                Path(out_path),
                {
                    "gpu_stamp": gpu_stamp,
                    "passed": all_passed,
                    "ops": ordered_summaries,
                },
            )

    if len(ordered_summaries) > 1:
        elapsed = time.monotonic() - t0
        n_pass = sum(1 for s in ordered_summaries if s.get("passed"))
        n_fail = len(ordered_summaries) - n_pass
        print(
            f"test-bindings batch: {n_pass}/{len(ordered_summaries)} passed "
            f"({n_cached} cached, {len(pending_items)} ran, {n_fail} failed) in {elapsed:.1f}s",
            flush=True,
        )

    return 0 if all_passed else 1


# ============================================================================
# Subcommand 3: bench-baselines (PyTorch baselines -> compare JSONL)
# ============================================================================


def _check_pixel_shuffle_autograd(zigfa: Any) -> None:
    """Verify bitwise autograd round-trip for `pixel_shuffle_varlen` and `pixel_unshuffle_varlen`."""
    for sizes_list, r_val, cf_val in (
        ([(16, 24), (16, 24)], 2, 3),
        ([(32, 32), (16, 32), (24, 16), (8, 8)], 2, 64),
        ([(16, 16)], 4, 16),
    ):
        sizes_dev = torch.tensor(sizes_list, dtype=torch.int32, device="cuda")
        grids = zigfa.PackedGrids(sizes_dev, sizes_list)
        m_coarse = grids.pixels
        a_coarse = torch.randn((m_coarse, cf_val * r_val * r_val), dtype=torch.bfloat16, device="cuda", requires_grad=True)
        y_fine = zigfa.pixel_shuffle_varlen(a_coarse, grids, r_val)
        g_fine = torch.randn_like(y_fine)
        (g_coarse,) = torch.autograd.grad(y_fine, a_coarse, g_fine)
        expected_g_coarse = zigfa.pixel_unshuffle_varlen(g_fine, grids, r_val)
        if not torch.equal(g_coarse.view(torch.uint16), expected_g_coarse.view(torch.uint16)):
            raise AssertionError(f"autograd round-trip mismatch in pixel_shuffle_varlen ({sizes_list}, r={r_val}, cf={cf_val})")

        a_fine = torch.randn((m_coarse * r_val * r_val, cf_val), dtype=torch.bfloat16, device="cuda", requires_grad=True)
        y_coarse = zigfa.pixel_unshuffle_varlen(a_fine, grids, r_val)
        g_c = torch.randn_like(y_coarse)
        (g_f,) = torch.autograd.grad(y_coarse, a_fine, g_c)
        expected_g_f = zigfa.pixel_shuffle_varlen(g_c, grids, r_val)
        if not torch.equal(g_f.view(torch.uint16), expected_g_f.view(torch.uint16)):
            raise AssertionError(f"autograd round-trip mismatch in pixel_unshuffle_varlen ({sizes_list}, r={r_val}, cf={cf_val})")


def _check_workspace_counters(
    zigfa: Any,
    op_name: str,
    inputs: dict[str, Any],
    out_specs: dict[str, Any],
    expected: tuple[Tensor, ...],
) -> None:
    def check(outputs):
        for value, ref in zip(outputs, expected, strict=True):
            torch.testing.assert_close(value.view(torch.uint8), ref.view(torch.uint8), atol=0, rtol=0)

    nbytes = zigfa.workspace_bytes()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            if zigfa.allocate_workspace(nbytes, stream=stream, reuse_counters=True) is not None:
                raise AssertionError("counter storage must stay private")
            if zigfa.workspace_bytes(stream=stream) != nbytes:
                raise AssertionError("counter storage changed the temporary storage budget")
            check(_invoke_public_op(zigfa, op_name, inputs, out_specs))
            with torch.cuda.graph(graph, stream=stream):
                outputs = _invoke_public_op(zigfa, op_name, inputs, out_specs)
            # A missing write must not pass by preserving a previous replay's result.
            for pattern in (0x55, 0xAA):
                for value in outputs:
                    value.view(torch.uint8).fill_(pattern)
                graph.replay()
                check(outputs)
    finally:
        stream.synchronize()
        graph.reset()
        zigfa.set_workspace(None, stream=stream)


def _check_conv2d_replayable_cuda_graph(zigfa: Any) -> None:
    """Verify `PackedGrids(..., replayable=True)` CUDA-graph replay with mutated `image_sizes`."""
    from .reference.conv import ref_conv2d_varlen

    torch.manual_seed(42)
    sizes_init = [(16, 16), (12, 16), (8, 8)]
    sizes_buf = torch.tensor(sizes_init, dtype=torch.int32, device="cuda")
    grids = zigfa.PackedGrids(sizes_buf, sizes_init, replayable=True)
    assert grids.uniform_h == 0 and grids.uniform_w == 0
    assert grids.tile_count == 512 // 128 + 3

    a_buf = torch.randn((512 // 4, 32 * 4), dtype=torch.bfloat16, device="cuda") * 0.25
    skip_buf = torch.randn((512, 32), dtype=torch.bfloat16, device="cuda") * 0.25
    w_buf = torch.randn((64, 64, 3, 3), dtype=torch.bfloat16, device="cuda") * 0.05
    out_buf = torch.empty((512, 64), dtype=torch.bfloat16, device="cuda")
    pre_buf = torch.empty((512, 64), dtype=torch.bfloat16, device="cuda")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        zigfa.conv2d_varlen(
            a_buf, w_buf, grids,
            kernel=3, a_layout=zigfa.LAYOUT_SPACE_TO_DEPTH, a_block_size=2,
            skip=skip_buf, out_layout=zigfa.LAYOUT_ROWS, out_block_size=1,
            activation="silu", out=out_buf, pre_act=pre_buf,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            zigfa.conv2d_varlen(
                a_buf, w_buf, grids,
                kernel=3, a_layout=zigfa.LAYOUT_SPACE_TO_DEPTH, a_block_size=2,
                skip=skip_buf, out_layout=zigfa.LAYOUT_ROWS, out_block_size=1,
                activation="silu", out=out_buf, pre_act=pre_buf,
            )
    torch.cuda.current_stream().wait_stream(stream)

    for variant_sizes in (
        [(16, 16), (12, 16), (8, 8)],
        [(8, 32), (16, 12), (8, 8)],
        [(24, 16), (8, 8), (8, 8)],
    ):
        sizes_buf.copy_(torch.tensor(variant_sizes, dtype=torch.int32, device="cuda"))
        a_buf.copy_(torch.randn_like(a_buf) * 0.25)
        skip_buf.copy_(torch.randn_like(skip_buf) * 0.25)
        graph.replay()
        torch.cuda.synchronize()
        ref = ref_conv2d_varlen(
            a_buf, w_buf, skip_buf, sizes_buf,
            kernel=3, a_layout=1, a_block_size=2, out_layout=0, out_block_size=1,
            activation=1, pixels=512, tile_count=grids.tile_count,
            uniform_h=0, uniform_w=0, out_specs={"out": {}, "pre_act": {}},
        )
        _outputs_match((out_buf, pre_buf), (ref["out"], ref["pre_act"]), f"conv2d_replayable({variant_sizes})")


def _check_conv2d_autograd_parity(zigfa: Any) -> None:
    """Verify end-to-end `conv2d_varlen` autograd (`grad_a`, `grad_skip`, `grad_weight`, narrow D2S fallback, reproducibility)."""
    from .reference.conv import _pack_image, _unpack_image

    torch.manual_seed(7)
    configs = (
        ("to16_silu", [(32, 32), (32, 32)], 3, 1, 2, 64, 64, 0, 1, 128, "silu"),
        ("to8_d2s_narrow", [(16, 16), (16, 16)], 3, 1, 2, 64, 64, 2, 8, 192, "none"),
        ("varlen_s2d_skip", [(32, 32), (16, 32), (24, 16), (8, 8)], 3, 1, 2, 64, 64, 0, 1, 128, "silu"),
    )
    for tag, sizes, k, a_lay, a_r, c_a_seen, c_b, out_lay, out_r, c_out, act in configs:
        sizes_dev = torch.tensor(sizes, dtype=torch.int32, device="cuda")
        grids = zigfa.PackedGrids(sizes_dev, sizes)
        px = grids.pixels
        a_rows = px // (a_r * a_r) if a_lay == 1 else (px * a_r * a_r if a_lay == 2 else px)
        a_cols = c_a_seen * (a_r * a_r) if a_lay == 1 else (c_a_seen // (a_r * a_r) if a_lay == 2 else c_a_seen)
        a0 = (torch.randn((a_rows, a_cols), dtype=torch.bfloat16, device="cuda") * 0.125).requires_grad_(True)
        w0 = (torch.randn((c_out, c_a_seen + c_b, k, k), dtype=torch.bfloat16, device="cuda") * 0.125).requires_grad_(True)
        s0 = (torch.randn((px, c_b), dtype=torch.bfloat16, device="cuda") * 0.125).requires_grad_(True) if c_b > 0 else None

        y = zigfa.conv2d_varlen(
            a0, w0, grids, kernel=k, a_layout=a_lay, a_block_size=a_r,
            skip=s0, out_layout=out_lay, out_block_size=out_r, activation=act,
        )
        dy = torch.randn_like(y) * 0.125
        grads = torch.autograd.grad(y, (a0, w0, s0) if s0 is not None else (a0, w0), dy)
        ga, gw = grads[0], grads[1]
        gs = grads[2] if s0 is not None else None

        # Second run to assert bitwise-identical `grad_weight`
        y2 = zigfa.conv2d_varlen(
            a0, w0, grids, kernel=k, a_layout=a_lay, a_block_size=a_r,
            skip=s0, out_layout=out_lay, out_block_size=out_r, activation=act,
        )
        gw2 = torch.autograd.grad(y2, (w0,), dy)[0]
        if not torch.equal(gw.view(torch.uint16), gw2.view(torch.uint16)):
            raise AssertionError(f"non-deterministic grad_weight on {tag}")

        # FP32 F.conv2d reference
        a_ref = a0.detach().float().requires_grad_(True)
        w_ref = w0.detach().float().requires_grad_(True)
        s_ref = s0.detach().float().requires_grad_(True) if s0 is not None else None
        out_parts = []
        r0 = a_off = 0
        for h, w_i in sizes:
            xa = _unpack_image(a_ref, a_off, h, w_i, a_lay, a_r)
            if s_ref is not None:
                xb = _unpack_image(s_ref, r0, h, w_i, 0, 1)
                xin = torch.cat([xa, xb], dim=1)
            else:
                xin = xa
            oy = F.conv2d(xin, w_ref, padding=k // 2)
            if act == "silu":
                oy = F.silu(oy)
            out_parts.append(_pack_image(oy, out_lay, out_r))
            r0 += h * w_i
            a_off += (h * w_i) // (a_r * a_r) if a_lay == 1 else (h * w_i * a_r * a_r if a_lay == 2 else h * w_i)
        y_ref = torch.cat(out_parts, dim=0)
        ref_grads = torch.autograd.grad(y_ref, (a_ref, w_ref, s_ref) if s_ref is not None else (a_ref, w_ref), dy.float())
        torch.testing.assert_close(ga.float(), ref_grads[0], atol=2e-2, rtol=2e-2, msg=f"grad_a {tag}")
        torch.testing.assert_close(gw.float(), ref_grads[1], atol=5e-2, rtol=3e-2, msg=f"grad_weight {tag}")
        if gs is not None:
            torch.testing.assert_close(gs.float(), ref_grads[2], atol=2e-2, rtol=2e-2, msg=f"grad_skip {tag}")


def _make_baseline_fn(
    op_name: str,
    inputs: dict[str, Any],
    out_specs: dict[str, dict[str, Any]],
) -> tuple[str, Callable[[], Any], float, float] | None:
    """Return `(impl_name, fn, flops, total_bytes)` for supported PyTorch baselines, or None."""
    if op_name == "axpby":
        x, y = inputs["x"], inputs["y"]
        alpha, beta = float(inputs["alpha"]), float(inputs["beta"])
        nbytes = float(x.numel() * x.element_size() * 3)
        return ("torch_axpby", lambda: alpha * x + beta * y, 0.0, nbytes)

    if op_name == "randn":
        spec = out_specs["out"]
        shape = tuple(int(d) for d in spec["shape"])
        dt = _ELEMENT_TYPE_TO_TORCH[spec["element_type"]]
        if dt in (torch.float8_e4m3fn, torch.float8_e5m2):
            return None
        nbytes = float(math.prod(shape) * torch.empty((), dtype=dt).element_size())
        return ("torch.randn", lambda: torch.randn(shape, dtype=dt, device="cuda"), 0.0, nbytes)

    if op_name == "rms_norm" and int(inputs["fp8_scaling"]) == 0:
        x, w = inputs["x"], inputs["weight"]
        a, eps = float(inputs["a"]), float(inputs["eps"])
        eff_w = (w.float() + a).to(x.dtype) if w is not None else None
        if eff_w is not None and eff_w.ndim == 1:
            nbytes = float(x.numel() * x.element_size() * 2 + eff_w.numel() * eff_w.element_size())
            return ("F.rms_norm", lambda: F.rms_norm(x, (x.shape[-1],), weight=eff_w, eps=eps), 0.0, nbytes)
        if w is None and a == 1.0:
            nbytes = float(x.numel() * x.element_size() * 2)
            return ("F.rms_norm", lambda: F.rms_norm(x, (x.shape[-1],), weight=None, eps=eps), 0.0, nbytes)
        return None

    if op_name == "rms_norm_residual" and int(inputs["fp8_scaling"]) == 0:
        x, res, w = inputs["x"], inputs["residual"], inputs["weight"]
        a, eps = float(inputs["a"]), float(inputs["eps"])
        eff_w = (w.float() + a).to(x.dtype) if (w is not None and w.ndim == 1) else None
        if w is not None and eff_w is None:
            return None
        nbytes = float(x.numel() * x.element_size() * 3)
        return ("F.rms_norm+add", lambda: F.rms_norm(x, (x.shape[-1],), weight=eff_w, eps=eps) + res, 0.0, nbytes)

    if op_name == "gemm_bf16" and inputs["b_up"] is None:
        a, b = inputs["a"], inputs["b"]
        bias, residual = inputs["bias"], inputs["residual"]
        act = int(inputs["activation"])
        m = math.prod(a.shape[:-1])
        n, k = b.shape[0], a.shape[-1]
        flops = float(2 * m * n * k)
        nbytes = float((m * k + n * k + m * n) * 2)

        def _run_bf16() -> Tensor:
            o = F.linear(a, b, bias)
            if act == 1:
                o = F.silu(o)
            elif act == 2:
                o = F.gelu(o, approximate="tanh")
            elif act == 3:
                o = F.gelu(o)
            if residual is not None:
                o = o + residual
            return o

        return ("F.linear", _run_bf16, flops, nbytes)

    if op_name == "gemm_fp8" and inputs["b_up"] is None:
        a, b = inputs["a"], inputs["b"]
        a_scale, b_scale = inputs["a_scale"], inputs["b_scale"]
        if a_scale.ndim <= 2 and b_scale.ndim <= 2 and a_scale.dtype == torch.float32 and b_scale.dtype == torch.float32:
            if a_scale.numel() == 1 or (a_scale.ndim == 2 and a_scale.shape[1] == 1):
                m, k = math.prod(a.shape[:-1]), a.shape[-1]
                n = b.shape[0]
                a_2d = a.reshape(m, k)
                b_t = b.t()
                s_b = b_scale.t() if b_scale.ndim == 2 else b_scale
                flops = float(2 * m * n * k)
                nbytes = float(m * k + n * k + m * n * 2)
                return (
                    "torch._scaled_mm",
                    lambda: torch._scaled_mm(
                        a_2d,
                        b_t,
                        scale_a=a_scale,
                        scale_b=s_b,
                        bias=inputs["bias"],
                        out_dtype=torch.bfloat16,
                        use_fast_accum=bool(inputs["fast_accum"]),
                    ),
                    flops,
                    nbytes,
                )
        return None

    if op_name == "attn_fwd" and inputs["cu_seqlens_q"] is None:
        wl, wr = int(inputs["window_left"]), int(inputs["window_right"])
        if wl >= 0 or wr not in (-1, 0):
            return None
        is_causal = wr == 0
        q = inputs["q"].transpose(1, 2).contiguous()
        k = inputs["k"].transpose(1, 2).contiguous()
        v = inputs["v"].transpose(1, 2).contiguous()
        b, hq, sq, d = q.shape
        hkv, sk = k.shape[1], k.shape[2]
        scale = float(inputs["softmax_scale"])
        flops = float(4 * b * hq * sq * sk * d * (0.5 if is_causal else 1.0))
        nbytes = float((b * sq * hq * d * 2 + b * sk * hkv * d * 2) * 2)
        return (
            "F.sdpa",
            lambda: F.scaled_dot_product_attention(
                q, k, v, is_causal=is_causal, scale=scale, enable_gqa=(hq != hkv)
            ),
            flops,
            nbytes,
        )

    return None


def _time_cuda_cold_l2(fn: Callable[[], Any], l2_flush: Tensor, warmup: int, iters: int) -> tuple[float, float]:
    for _ in range(max(1, warmup)):
        fn()
    torch.cuda.synchronize()

    trials_us: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(max(1, iters)):
        l2_flush.zero_()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        trials_us.append(float(start.elapsed_time(end)) * 1000.0)

    trials_us.sort()
    median_us = float(statistics.median(trials_us))
    p95_idx = min(len(trials_us) - 1, int(math.ceil(0.95 * len(trials_us))) - 1)
    p95_us = float(trials_us[p95_idx])
    return median_us, p95_us


def run_bench_baselines(
    *,
    cases_path: str,
    out_path: str,
    case_filter: str | None = None,
    lock_file: str | None = None,
    cubins_dir: str | None = None,
    warmup: int = 10,
    iters: int = 40,
) -> int:
    configure_cubin_dir(cubins_dir)
    op_blocks = _load_cases_payload(cases_path)
    records: list[str] = []

    with gpu_lock(lock_file), torch.no_grad():
        sm_arch = _cuda_sm_arch()
        if sm_arch is None:
            print("bench-baselines: FAIL (CUDA unavailable)", file=sys.stderr)
            return 1
        # Allocate 128 MiB L2 flush buffer matching `gpu_runner` cold-L2 timing.
        l2_flush = torch.empty((128 * 1024 * 1024,), dtype=torch.uint8, device="cuda")

        for block in op_blocks:
            op_name = str(block["op"])
            for case in block.get("cases", []):
                if not case.get("benchmark", False):
                    continue
                case_id = str(case["id"])
                if case_filter and case_filter not in case_id and case_filter not in op_name:
                    continue
                min_sm = int(case.get("min_sm_arch", 80))
                max_sm = int(case.get("max_sm_arch", 999))
                if sm_arch < min_sm or sm_arch > max_sm:
                    continue

                out_specs = _normalize_out_specs(case.get("outputs"))
                inputs = build_case_inputs(op_name, case, device="cuda")
                spec = _make_baseline_fn(op_name, inputs, out_specs)
                if spec is None:
                    del inputs
                    continue
                impl_name, fn, flops, total_bytes = spec
                try:
                    median_us, p95_us = _time_cuda_cold_l2(fn, l2_flush, warmup, iters)
                except Exception as exc:
                    print(f"  skip baseline {op_name}/{case_id} ({impl_name}): {exc}", file=sys.stderr)
                    continue
                finally:
                    del inputs

                tflops = (flops / (median_us * 1e6)) if (flops > 0.0 and median_us > 0.0) else 0.0
                gbps = (total_bytes / (median_us * 1e3)) if (total_bytes > 0.0 and median_us > 0.0) else 0.0
                rec = {
                    "kind": "baseline",
                    "op": op_name,
                    "case_id": case_id,
                    "baseline_impl": impl_name,
                    "median_us": median_us,
                    "p95_us": p95_us,
                    "achieved_tflops": tflops,
                    "achieved_gbps": gbps,
                }
                records.append(json.dumps(rec))

    out_file = Path(out_path)
    payload = ("\n".join(records) + ("\n" if records else "")).encode("utf-8")
    _atomic_write_bytes(out_file, payload)
    print(f"bench-baselines: wrote {len(records)} baseline record(s) to {out_path}")
    return 0
