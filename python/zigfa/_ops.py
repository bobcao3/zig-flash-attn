"""Generic PyTorch Stable C ABI, AOTInductor C-shim, and workspace query bootstrap for libzigfa.so."""

from __future__ import annotations

from contextvars import ContextVar
import ctypes
import functools
import os
import threading
from pathlib import Path
from typing import Callable

import torch

_FAKE_VALIDATORS: dict[str, Callable[..., None]] = {}


def _find_library() -> Path:
    if env := os.environ.get("ZIGFA_LIB_PATH"):
        if (p := Path(env)).is_file():
            return p
    here = Path(__file__).resolve().parent
    for c in (here / "libzigfa.so", here.parent.parent / "zig-out" / "lib" / "libzigfa.so"):
        if c.is_file():
            return c
    raise FileNotFoundError("libzigfa.so not found; build with `zig build host` or set ZIGFA_LIB_PATH")


_DLL = ctypes.CDLL(str(_find_library()), mode=ctypes.RTLD_GLOBAL)
_DLL.zig_ops_manifest.restype = ctypes.c_char_p
_DLL.zig_register_all_ops.argtypes = [ctypes.c_char_p]
_DLL.zig_register_all_ops.restype = ctypes.c_int
_DLL.zig_set_cubin_dir.argtypes = [ctypes.c_char_p]
_DLL.zig_set_cubin_dir.restype = ctypes.c_int
_DLL.zig_set_workspace.argtypes = [ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint64]
_DLL.zig_set_workspace.restype = ctypes.c_int
_DLL.zig_set_workspace_with_counters.argtypes = [
    ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
]
_DLL.zig_set_workspace_with_counters.restype = ctypes.c_int
_DLL.zig_set_stream_workspace.argtypes = [ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
_DLL.zig_set_stream_workspace.restype = ctypes.c_int
_DLL.zig_clear_stream_workspace.argtypes = [ctypes.c_int32, ctypes.c_void_p]
_DLL.zig_clear_stream_workspace.restype = ctypes.c_int
_DLL.zig_get_workspace_bytes.argtypes = [ctypes.c_int32, ctypes.c_void_p]
_DLL.zig_get_workspace_bytes.restype = ctypes.c_uint64
_DLL.zig_op_workspace_bytes.argtypes = [
    ctypes.c_uint32,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_uint32,
]
_DLL.zig_op_workspace_bytes.restype = ctypes.c_uint64
_DLL.zig_last_error.argtypes = []
_DLL.zig_last_error.restype = ctypes.c_char_p
_DLL.zig_device_props.argtypes = [
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32),
]
_DLL.zig_device_props.restype = ctypes.c_int

if _cubin_env := os.environ.get("ZIGFA_CUBIN_DIR"):
    if _DLL.zig_set_cubin_dir(_cubin_env.encode()) != 0:
        raise RuntimeError(f"zig_set_cubin_dir failed for {_cubin_env!r}")

_ENTRIES = [line.split("\t") for line in _DLL.zig_ops_manifest().decode().splitlines() if line]

# 1. Define schemas and fake kernels from the Zig comptime manifest.
_LIB = torch.library.Library("zfa", "DEF")
for _full_name, _schema, _ in _ENTRIES:
    _LIB.define(_schema, tags=[torch.Tag.pt2_compliant_tag])
    torch.library.register_fake(f"zfa::{_full_name}")(_FAKE_VALIDATORS.get(_full_name, lambda *args: None))

# 2. Register CUDA Stable C ABI kernels in Zig.
_LIBTORCH_PATH = Path(torch.__file__).parent / "lib" / "libtorch.so"
if (_rc := _DLL.zig_register_all_ops(str(_LIBTORCH_PATH).encode())) != 0:
    raise RuntimeError(f"zig_register_all_ops failed with code {_rc}")

# 3. Register direct C-shim prototypes once for cpp_wrapper=True and AOTInductor.
_CSHIM_CONFIG_KEY = "aot_inductor.custom_ops_to_c_shims"
_CSHIM_LOCK = threading.Lock()
_C_SHIMS: dict[object, list[str]] = {
    getattr(torch.ops.zfa, _full_name).default: [_cshim_decl]
    for _full_name, _, _cshim_decl in _ENTRIES
}


def _invalidate_inductor_config_caches(cfg: object, key: str) -> None:
    hash_dirty_var = getattr(cfg, "_hash_dirty_var", None)
    if isinstance(hash_dirty_var, ContextVar):
        hash_dirty_var.set(True)
    else:
        bypass_keys = getattr(cfg, "_bypass_keys", ())
        if "_is_dirty" in bypass_keys:
            setattr(cfg, "_is_dirty", True)
        if "_hash_digest" in bypass_keys:
            setattr(cfg, "_hash_digest", None)
    mark_dirty = getattr(cfg, "_mark_get_dict_dirty", None)
    if callable(mark_dirty):
        mark_dirty(key)


def register_c_shims(shims: dict[object, list[str]] | None = None) -> None:
    """Register AOTInductor C-shim prototypes on Inductor's default config for all threads.

    PyTorch's `ConfigModule` stores `user_override` in a per-context `ContextVar` and
    materializes a copy of `entry.default` on first read. Updating `entry.default` makes
    the shims visible in every thread and fresh `contextvars.Context` without forcing a
    context-local override; if the current context already materialized `user_override`,
    it is updated in place as well.
    """
    entries = _C_SHIMS if shims is None else shims
    cfg = torch._inductor.config
    config_map = getattr(cfg, "_config", None)
    entry = config_map.get(_CSHIM_CONFIG_KEY) if isinstance(config_map, dict) else None
    if entry is not None and isinstance(getattr(entry, "default", None), dict):
        with _CSHIM_LOCK:
            default = entry.default
            if isinstance(default, dict):
                entry.default = {**default, **{op: list(decls) for op, decls in entries.items()}}
            override_slot = getattr(entry, "user_override", None)
            override = override_slot.get() if isinstance(override_slot, ContextVar) else override_slot
            if isinstance(override, dict):
                for op, decls in entries.items():
                    override[op] = list(decls)
        _invalidate_inductor_config_caches(cfg, _CSHIM_CONFIG_KEY)
        return

    target = cfg.aot_inductor.custom_ops_to_c_shims
    for op, decls in entries.items():
        target[op] = list(decls)
    _invalidate_inductor_config_caches(cfg, _CSHIM_CONFIG_KEY)


register_c_shims(_C_SHIMS)

# Matches `ElementType` in `src/host/runtime/layout.zig`.
_DTYPE_TO_ELEMENT_ID: dict[torch.dtype, int] = {
    torch.bfloat16: 1,
    torch.float16: 2,
    torch.float32: 3,
    torch.float8_e4m3fn: 4,
    torch.float8_e5m2: 5,
    torch.uint8: 7,
    torch.int32: 8,
    torch.int64: 9,
    torch.bool: 10,
}
if (_E8M0_DTYPE := getattr(torch, "float8_e8m0fnu", None)) is not None:
    _DTYPE_TO_ELEMENT_ID[_E8M0_DTYPE] = 6


def dtype_id(dtype: torch.dtype) -> int:
    eid = _DTYPE_TO_ELEMENT_ID.get(dtype)
    if eid is None:
        raise TypeError(f"unsupported dtype: {dtype}")
    return eid


def dev_index(device: torch.device) -> int:
    return int(device.index) if device.index is not None else 0


@functools.lru_cache(maxsize=4096)
def query_ws_bytes(op_index: int, dev_id: int, *flat_args: int) -> int:
    n = len(flat_args)
    arr = (ctypes.c_int64 * n)(*flat_args) if n else None
    nbytes = int(_DLL.zig_op_workspace_bytes(op_index, dev_id, arr, n))
    if nbytes == 0xFFFF_FFFF_FFFF_FFFF:
        msg = _DLL.zig_last_error()
        raise RuntimeError(msg.decode() if msg else "zig_op_workspace_bytes failed")
    return nbytes


@functools.lru_cache(maxsize=32)
def _device_cc_and_sm(dev_id: int) -> tuple[int, int]:
    sm_arch = ctypes.c_uint32()
    sm_count = ctypes.c_uint32()
    l2_bytes = ctypes.c_uint32()
    max_smem = ctypes.c_uint32()
    rc = _DLL.zig_device_props(
        dev_id,
        ctypes.byref(sm_arch),
        ctypes.byref(sm_count),
        ctypes.byref(l2_bytes),
        ctypes.byref(max_smem),
    )
    if rc != 0:
        raise RuntimeError(f"zig_device_props failed for device {dev_id} with code {rc}")
    return int(sm_arch.value) // 10, int(sm_count.value)


@torch.compiler.assume_constant_result
def device_cc_and_sm(dev_id: int) -> tuple[int, int]:
    return _device_cc_and_sm(dev_id)


_DTYPE_TO_DL: dict[torch.dtype, tuple[int, int]] = {
    torch.float32: (2, 32),
    torch.bfloat16: (4, 16),
    torch.float16: (2, 16),
    torch.float8_e4m3fn: (10, 8),
    torch.float8_e5m2: (12, 8),
}
_DLL.zig_randn_cpu.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint8,
    ctypes.c_uint8,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_uint64,
    ctypes.c_float,
    ctypes.c_float,
]
_DLL.zig_randn_cpu.restype = ctypes.c_int


def randn_cpu(out: torch.Tensor, key: int, mean: float, std: float) -> None:
    if out.device.type != "cpu":
        raise ValueError(f"expected CPU tensor, got {out.device}")
    if not out.is_contiguous():
        raise ValueError("expected contiguous tensor")
    spec = _DTYPE_TO_DL.get(out.dtype)
    if spec is None:
        raise TypeError(f"unsupported dtype for randn: {out.dtype}")
    ndim = out.ndim
    shape_arr = (ctypes.c_int64 * ndim)(*out.shape) if ndim > 0 else None
    ptr = ctypes.c_void_p(out.data_ptr()) if out.numel() > 0 else None
    rc = _DLL.zig_randn_cpu(
        ptr,
        spec[0],
        spec[1],
        ndim,
        shape_arr,
        int(key) & 0xFFFF_FFFF_FFFF_FFFF,
        float(mean),
        float(std),
    )
    if rc != 0:
        raise RuntimeError(f"zig_randn_cpu failed with code {rc}")


_WORKSPACE_LOCK = threading.Lock()
_DEVICE_WORKSPACES: dict[int, torch.Tensor] = {}
_STREAM_WORKSPACES: dict[tuple[int, int], torch.Tensor] = {}


def _last_error_str(fallback: str) -> str:
    msg = _DLL.zig_last_error()
    return msg.decode() if msg else fallback


def _resolve_cuda_device(device: int | str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    if isinstance(device, int):
        return torch.device("cuda", device)
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"workspace requires a CUDA device, got {dev}")
    idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    return torch.device("cuda", idx)


def _stream_handle(stream: torch.cuda.Stream | None) -> int:
    if stream is None:
        return 0
    return int(stream.cuda_stream)


def set_workspace(
    buffer: torch.Tensor | None,
    *,
    device: int | str | torch.device | None = None,
    stream: torch.cuda.Stream | None = None,
) -> None:
    """Bind an explicit cuBLAS-style scratch workspace tensor (or `None` to unbind).

    By default zigfa uses a 0-byte workspace and performs no per-op workspace allocation.
    When `stream is None`, updates the per-device default workspace (default 0 B).
    When `stream` is given, sets a per-stream override (`buffer=None` clears the override
    so the stream falls back to the device default; pass an empty 0-byte CUDA tensor or
    call `allocate_workspace(0, stream=s)` to explicitly cap a stream to 0 bytes).
    """
    stream_id = _stream_handle(stream)
    if buffer is None:
        dev = _resolve_cuda_device(device)
        dev_id = int(dev.index)
        with _WORKSPACE_LOCK:
            if stream_id == 0:
                if _DLL.zig_set_workspace(dev_id, 0, 0) != 0:
                    raise RuntimeError(_last_error_str("zig_set_workspace failed"))
                _DEVICE_WORKSPACES.pop(dev_id, None)
            else:
                if _DLL.zig_clear_stream_workspace(dev_id, ctypes.c_void_p(stream_id)) != 0:
                    raise RuntimeError(_last_error_str("zig_clear_stream_workspace failed"))
                _STREAM_WORKSPACES.pop((dev_id, stream_id), None)
        return

    if not isinstance(buffer, torch.Tensor):
        raise TypeError(f"workspace buffer must be a torch.Tensor or None, got {type(buffer).__name__}")
    if not buffer.is_cuda:
        raise ValueError(f"workspace buffer must be a CUDA tensor, got {buffer.device}")
    if not buffer.is_contiguous():
        raise ValueError("workspace buffer must be contiguous")

    buf_dev_id = 0 if buffer.device.index is None else int(buffer.device.index)
    if device is not None:
        req_dev = _resolve_cuda_device(device)
        if int(req_dev.index) != buf_dev_id:
            raise ValueError(f"workspace buffer is on cuda:{buf_dev_id}, expected {req_dev}")

    nbytes = int(buffer.numel() * buffer.element_size())
    ptr = int(buffer.data_ptr()) if nbytes > 0 else 0
    if nbytes > 0 and (ptr % 16) != 0:
        raise ValueError(f"workspace buffer data_ptr must be 16-byte aligned, got 0x{ptr:x}")

    with _WORKSPACE_LOCK:
        if stream_id == 0:
            if _DLL.zig_set_workspace(buf_dev_id, ptr, nbytes) != 0:
                raise RuntimeError(_last_error_str("zig_set_workspace failed"))
            if nbytes > 0:
                _DEVICE_WORKSPACES[buf_dev_id] = buffer
            else:
                _DEVICE_WORKSPACES.pop(buf_dev_id, None)
        else:
            if _DLL.zig_set_stream_workspace(buf_dev_id, ctypes.c_void_p(stream_id), ptr, nbytes) != 0:
                raise RuntimeError(_last_error_str("zig_set_stream_workspace failed"))
            if nbytes > 0:
                _STREAM_WORKSPACES[(buf_dev_id, stream_id)] = buffer
            else:
                _STREAM_WORKSPACES.pop((buf_dev_id, stream_id), None)


def _allocate_with_counters(nbytes: int, dev: torch.device, stream: torch.cuda.Stream | None) -> None:
    owner = stream if stream is not None else torch.cuda.current_stream(dev)
    if owner.device != dev:
        raise ValueError(f"workspace stream is on {owner.device}, expected {dev}")
    stream_id = _stream_handle(stream)
    owner_id = _stream_handle(owner)
    # CU_STREAM_PER_THREAD (2) can denote different streams on different threads.
    with torch.cuda.stream(owner):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("allocate the workspace before CUDA graph capture")
        if owner_id == 2 or torch.cuda.get_device_capability(dev) != (8, 9):
            allocate_workspace(nbytes, device=dev, stream=stream)
            return
        offset = (nbytes + 15) & ~15
        buf = torch.empty(offset + 4096, dtype=torch.uint8, device=dev)
        buf[offset:].zero_()

    # A tensor slice exposes the whole allocation through its storage. Keep it
    # internal and retain the old tensor until native registration succeeds.
    dev_id = int(dev.index)
    entries, key = (_STREAM_WORKSPACES, (dev_id, stream_id)) if stream_id else (_DEVICE_WORKSPACES, dev_id)
    with _WORKSPACE_LOCK:
        old = entries.get(key)
        entries[key] = buf
        try:
            rc = _DLL.zig_set_workspace_with_counters(
                dev_id, stream_id, owner_id, buf.data_ptr(), nbytes, buf.numel(),
            )
            if rc != 0:
                raise RuntimeError(_last_error_str("zig_set_workspace_with_counters failed"))
        except Exception:
            if old is None:
                del entries[key]
            else:
                entries[key] = old
            raise


def allocate_workspace(
    nbytes: int,
    *,
    device: int | str | torch.device | None = None,
    stream: torch.cuda.Stream | None = None,
    reuse_counters: bool = False,
) -> torch.Tensor | None:
    """Allocate and bind an explicit CUDA uint8 workspace buffer of `nbytes` bytes.

    `nbytes == 0` binds a 0-byte workspace and releases any previously held buffer.
    Returns the bound buffer (or `None` when `nbytes == 0`).

    With `reuse_counters=True`, returns `None` and keeps the allocation private.
    On SM89, reserve 4 KiB after the aligned temporary storage for Stream-K
    counters. Only the specified stream (or the stream current at allocation)
    can reuse them. Allocate before capture. Serialize all uses and keep the
    stream and workspace unchanged until work finishes and graphs are destroyed.
    """
    nbytes = int(nbytes)
    if nbytes < 0:
        raise ValueError(f"workspace nbytes must be >= 0, got {nbytes}")
    dev = _resolve_cuda_device(device)
    if nbytes == 0:
        if stream is None:
            set_workspace(None, device=dev)
        else:
            empty = torch.empty((0,), dtype=torch.uint8, device=dev)
            set_workspace(empty, device=dev, stream=stream)
        return None
    if reuse_counters:
        _allocate_with_counters(nbytes, dev, stream)
        return None
    buf = torch.empty((nbytes,), dtype=torch.uint8, device=dev)
    set_workspace(buf, device=dev, stream=stream)
    return buf


def workspace_bytes(
    *,
    device: int | str | torch.device | None = None,
    stream: torch.cuda.Stream | None = None,
) -> int:
    """Return the effective configured scratch workspace size in bytes (default 0)."""
    dev = _resolve_cuda_device(device)
    stream_id = _stream_handle(stream)
    return int(_DLL.zig_get_workspace_bytes(int(dev.index), ctypes.c_void_p(stream_id) if stream_id else None))
