"""PyTorch reference implementations for elementwise ops (`axpby`, `randn`)."""

from __future__ import annotations

import torch
import zigfa._ops
from torch import Tensor

_ELEMENT_TYPE_TO_TORCH: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "f16": torch.float16,
    "f32": torch.float32,
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}


def ref_axpby(x: Tensor, y: Tensor, alpha: float, beta: float) -> dict[str, Tensor]:
    """Reference for `axpby`: `fma.rn.f32(alpha, x, mul.rn.f32(beta, y))` rounded to `x.dtype`."""
    alpha_f32 = float(torch.tensor(float(alpha), dtype=torch.float32).item())
    beta_f32 = float(torch.tensor(float(beta), dtype=torch.float32).item())
    if beta_f32 == 0.0:
        by = torch.zeros_like(x, dtype=torch.float32)
    else:
        by = y.to(torch.float32) * beta_f32
    if alpha_f32 == 0.0:
        out_f32 = by
    else:
        alpha_t = torch.tensor(alpha_f32, dtype=torch.float32, device=x.device)
        out_f32 = torch.addcmul(by, x.to(torch.float32), alpha_t)
    return {"out": out_f32.to(x.dtype)}


def ref_randn(
    key: int,
    mean: float,
    std_dev: float,
    *,
    out_specs: dict[str, dict],
) -> dict[str, Tensor]:
    """Bitwise CPU reference for `randn` via `zigfa._ops.randn_cpu`."""
    spec = out_specs["out"]
    shape = tuple(int(d) for d in spec["shape"])
    dtype_key = spec.get("element_type") or spec["dtype"]
    dtype = _ELEMENT_TYPE_TO_TORCH[dtype_key] if isinstance(dtype_key, str) else dtype_key
    out = torch.empty(shape, dtype=dtype, device="cpu")
    zigfa._ops.randn_cpu(out, int(key), float(mean), float(std_dev))
    return {"out": out}
