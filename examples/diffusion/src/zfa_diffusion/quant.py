"""Shared zigfa primitives, FP8/MXFP8 linear & SwiGLU modules, attention dispatch, and checkpoint I/O."""

from __future__ import annotations

import enum
import json
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, overload

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import zigfa

Precision = Literal["bf16", "fp8", "mxfp8"]
Fp8Recipe = Literal["rowwise", "block128"]


class Scheme(enum.StrEnum):
    """Execution quantization scheme for a zigfa projection."""

    BF16 = "bf16"
    FP8_ROWWISE = "fp8_rowwise"
    FP8_BLOCK128 = "fp8_block128"
    MXFP8 = "mxfp8"


LinearMode = Scheme | Literal["bf16", "fp8_rowwise", "fp8_block128", "mxfp8"]

def device_supports_mxfp8(device: torch.device) -> bool:
    major, minor = torch.cuda.get_device_capability(device)
    return (major == 8 and minor == 9) or major in (10, 12)


def require_mxfp8_support(device: torch.device) -> None:
    if device_supports_mxfp8(device):
        return
    try:
        major, minor = torch.cuda.get_device_capability(device)
        arch = f" (SM{major}{minor})"
    except Exception:
        arch = ""
    raise RuntimeError(
        f"MXFP8 is not supported on {device}{arch}; "
        "MXFP8 requires SM89 (Ada) or SM100/SM120 (Blackwell), not SM90 (Hopper)."
    )


def _fp8_supports_fused_residual(device: torch.device) -> bool:
    dev_idx = int(device.index) if device.index is not None else 0
    return zigfa._ops.device_cc_and_sm(dev_idx)[0] != 9


class TypedModuleList[T: nn.Module](nn.ModuleList):
    """Typed `nn.ModuleList`."""

    def __init__(self, modules: Iterable[T]) -> None:
        super().__init__(modules)

    @overload
    def __getitem__(self, idx: int) -> T: ...

    @overload
    def __getitem__(self, idx: slice) -> nn.ModuleList: ...

    def __getitem__(self, idx: int | slice):
        return super().__getitem__(idx)

    def __iter__(self) -> Iterator[T]:
        return super().__iter__()


class KeepDtypeModule(nn.Module):
    """Preserve quantized weights or FP32 frequency buffers across `.to(dtype=...)`."""

    _keep_dtype_buffers: tuple[str, ...] = ()

    def _keep_all_dtypes(self) -> bool:
        return False

    def _apply(self, fn, recurse: bool = True):
        probe_u8, probe_f32 = torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.float32)
        out_u8, out_f32 = fn(probe_u8), fn(probe_f32)
        if out_f32.dtype == probe_f32.dtype:
            return super()._apply(fn, recurse=recurse)
        dev = out_u8.device if out_u8.device != probe_u8.device else None
        if self._keep_all_dtypes():
            if recurse:
                for child in self.children():
                    child._apply(fn)
            if dev is not None:
                self._buffers = {k: (b.to(device=dev) if b is not None else None) for k, b in self._buffers.items()}
            return self
        saved = {k: b for k in self._keep_dtype_buffers if (b := getattr(self, k, None)) is not None}
        super()._apply(fn, recurse=recurse)
        for k, buf in saved.items():
            setattr(self, k, buf.to(device=dev) if dev is not None else buf)
        return self


def module_memory_footprint(module: nn.Module, *, return_buffers: bool = True) -> int:
    seen: set[int] = set()
    tensors: list[Tensor] = list(module.parameters()) + (list(module.buffers()) if return_buffers else [])
    total = 0
    for t in tensors:
        ptr = t.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += t.numel() * t.element_size()
    return total


@dataclass(frozen=True)
class QuantConfig:
    """Precision and post-quantization policy for zigfa diffusion models."""

    precision: Precision = "bf16"
    fp8_recipe: Fp8Recipe = "rowwise"
    fast_accum: bool = False
    min_quant_features: int = 512
    quantize_vit: bool = False
    skip_first_last_layers: bool | None = None

    @property
    def keep_boundary_layers_bf16(self) -> bool:
        if self.skip_first_last_layers is not None:
            return self.skip_first_last_layers
        return self.precision == "mxfp8"

    def layer_config(self, layer_idx: int, num_layers: int) -> QuantConfig:
        if self.keep_boundary_layers_bf16 and layer_idx in (0, num_layers - 1):
            return QuantConfig(precision="bf16")
        return self

    def target_scheme(self, out_features: int, in_features: int, *, is_vit: bool = False) -> Scheme:
        if self.precision == "bf16" or (is_vit and not self.quantize_vit):
            return Scheme.BF16
        if min(out_features, in_features) < self.min_quant_features:
            return Scheme.BF16
        if in_features % 128 != 0 or out_features % 16 != 0:
            return Scheme.BF16
        if self.precision == "mxfp8":
            return Scheme.MXFP8
        if self.fp8_recipe == "block128":
            return Scheme.FP8_BLOCK128 if out_features % 128 == 0 else Scheme.BF16
        return Scheme.FP8_ROWWISE


class ZfaRMSNorm(nn.Module):
    """RMSNorm backed by `zigfa.rms_norm`, supporting optional zero-centered `offset`."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, *, offset: float = 0.0) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.variance_epsilon = float(eps)
        self.offset = float(offset)
        init = torch.zeros if offset != 0.0 else torch.ones
        self.weight = nn.Parameter(init(hidden_size, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:
        return zigfa.rms_norm(x, self.weight, a=self.offset, eps=self.variance_epsilon)


@dataclass(frozen=True)
class AttnConfig:
    """Unified attention metadata."""

    causal: bool = False
    cu_seqlens_q: Tensor | None = None
    cu_seqlens_k: Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    valid_q_idx: Tensor | None = None
    valid_k_idx: Tensor | None = None
    visibility_bits: Tensor | None = None
    window_sizes: Tensor | None = None
    inter_seq_meta: tuple[Tensor, Tensor, Tensor] | None = None


def dot_product_attention(q: Tensor, k: Tensor, v: Tensor, attn: AttnConfig = AttnConfig()) -> Tensor:
    """Dispatch zigfa inter-sequence, varlen (packed or masked), or dense FlashAttention."""
    if attn.inter_seq_meta is not None:
        bsz, seq_len, heads, head_dim = q.shape
        return zigfa.flash_attn_inter_sequence_func(
            q.reshape(bsz * seq_len, heads, head_dim),
            k.reshape(bsz * seq_len, k.shape[2], head_dim),
            v.reshape(bsz * seq_len, v.shape[2], head_dim),
            attn.cu_seqlens_q,
            attn.cu_seqlens_q,
            attn.max_seqlen_q,
            attn.max_seqlen_q,
            attn.visibility_bits,
            window_sizes=attn.window_sizes,
            metadata=zigfa.InterSequenceMetadata(attn.inter_seq_meta),
        ).reshape(bsz, seq_len, heads, head_dim)

    if attn.valid_q_idx is not None:
        bsz, seq_len, heads, head_dim = q.shape
        out_valid = zigfa.flash_attn_varlen_func(
            q.reshape(bsz * seq_len, heads, head_dim).index_select(0, attn.valid_q_idx),
            k.reshape(bsz * seq_len, k.shape[2], head_dim).index_select(0, attn.valid_q_idx),
            v.reshape(bsz * seq_len, v.shape[2], head_dim).index_select(0, attn.valid_q_idx),
            attn.cu_seqlens_q,
            attn.cu_seqlens_q,
            attn.max_seqlen_q,
            attn.max_seqlen_q,
            causal=attn.causal,
        )
        flat = out_valid.new_zeros((bsz * seq_len, heads, head_dim))
        flat.index_copy_(0, attn.valid_q_idx, out_valid)
        return flat.reshape(bsz, seq_len, heads, head_dim)

    if attn.valid_k_idx is not None:
        bsz, seq_len_q, heads, head_dim = q.shape
        sk = k.shape[1]
        return zigfa.flash_attn_varlen_func(
            q.reshape(bsz * seq_len_q, heads, head_dim),
            k.reshape(bsz * sk, k.shape[2], head_dim).index_select(0, attn.valid_k_idx),
            v.reshape(bsz * sk, v.shape[2], head_dim).index_select(0, attn.valid_k_idx),
            attn.cu_seqlens_q,
            attn.cu_seqlens_k,
            attn.max_seqlen_q,
            attn.max_seqlen_k,
            causal=attn.causal,
        ).reshape(bsz, seq_len_q, heads, head_dim)

    if attn.cu_seqlens_q is not None:
        cu_k = attn.cu_seqlens_k if attn.cu_seqlens_k is not None else attn.cu_seqlens_q
        max_k = attn.max_seqlen_k or attn.max_seqlen_q
        return zigfa.flash_attn_varlen_func(
            q, k, v, attn.cu_seqlens_q, cu_k, attn.max_seqlen_q, max_k, causal=attn.causal
        )

    return zigfa.flash_attn_func(q, k, v, causal=attn.causal)


def _apply_activation(x: Tensor, activation: str) -> Tensor:
    if activation == "none":
        return x
    if activation == "silu":
        return F.silu(x)
    if activation == "gelu_tanh":
        return F.gelu(x, approximate="tanh")
    if activation == "gelu":
        return F.gelu(x, approximate="none")
    raise ValueError(f"Unsupported activation: {activation!r}")


def _pad_block128_scale(scale: Tensor, out_features: int, in_features: int) -> Tensor:
    scale = scale.to(dtype=torch.float32).contiguous()
    exp_n, exp_k = math.ceil(out_features / 128), math.ceil(in_features / 128)
    if scale.shape != (exp_n, exp_k):
        raise ValueError(f"Expected block128 scale {(exp_n, exp_k)}, got {tuple(scale.shape)}")
    pad_k = 4 * math.ceil(exp_k / 4)
    return F.pad(scale, (0, pad_k - exp_k)) if pad_k != exp_k else scale


def _as_bf16_2d(x: Tensor, cols: int) -> Tensor:
    x2 = x.reshape(-1, cols)
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)
    return x2 if x2.is_contiguous() else x2.contiguous()


def quantize_activation(x_2d: Tensor, scheme: Scheme) -> tuple[Tensor, Tensor]:
    if scheme == Scheme.FP8_ROWWISE:
        return zigfa.quantize_fp8(x_2d, granularity="rowwise", scale_dtype=torch.float32)
    if scheme == Scheme.FP8_BLOCK128:
        return zigfa.quantize_fp8(x_2d, granularity="block128", scale_dtype=torch.float32, scale_layout="swizzled_128x4")
    if scheme == Scheme.MXFP8:
        return zigfa.quantize_mxfp8(x_2d)
    raise RuntimeError(f"quantize_activation called for unquantized scheme {scheme!r}")


def quantize_weight(weight: Tensor, scheme: Scheme, quant_device: torch.device) -> tuple[Tensor, Tensor]:
    n, k = weight.shape
    if scheme == Scheme.MXFP8:
        require_mxfp8_support(quant_device)
        w = weight.to(device=quant_device, dtype=torch.bfloat16).contiguous()
        pad_n = math.ceil(n / 128) * 128
        if pad_n != n:
            w = F.pad(w, (0, 0, 0, pad_n - n))
        return zigfa.quantize_mxfp8(w)
    w = weight.to(device=quant_device, dtype=torch.bfloat16).contiguous()
    if scheme == Scheme.FP8_BLOCK128:
        q, s = zigfa.quantize_fp8(w, granularity="tile128", scale_dtype=torch.float32, scale_layout="linear")
        return q, _pad_block128_scale(s, n, k)
    if scheme == Scheme.FP8_ROWWISE:
        return zigfa.quantize_fp8(w, granularity="rowwise", scale_dtype=torch.float32)
    raise ValueError(f"Unsupported weight quantization scheme: {scheme!r}")


class ZfaLinear(KeepDtypeModule):
    """Linear projection backed by zigfa BF16, FP8 (rowwise / block128), or MXFP8."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        mode: LinearMode = Scheme.BF16,
        fast_accum: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.has_bias = bool(bias)
        self.mode: Scheme = Scheme(mode)
        self.fast_accum = bool(fast_accum)
        self.register_buffer("weight", None, persistent=True)
        self.register_buffer("weight_scale", None, persistent=True)
        self.register_buffer("bias", None, persistent=True)

    def _keep_all_dtypes(self) -> bool:
        return self.mode != Scheme.BF16

    def set_weights(
        self,
        weight: Tensor,
        *,
        scale: Tensor | None = None,
        bias: Tensor | None = None,
        mode: LinearMode = Scheme.BF16,
        fast_accum: bool = False,
    ) -> None:
        scheme = Scheme(mode)
        self.mode = scheme
        self.fast_accum = bool(fast_accum)
        self.bias = bias.to(dtype=torch.bfloat16).contiguous() if bias is not None else None
        if scheme == Scheme.BF16:
            self.weight = weight.to(dtype=torch.bfloat16).contiguous()
            self.weight_scale = None
            return
        assert scale is not None, f"{scheme} requires weight_scale"
        self.weight = weight.to(dtype=torch.float8_e4m3fn).contiguous()
        if scheme == Scheme.FP8_ROWWISE:
            s = scale.to(dtype=torch.float32)
            self.weight_scale = (
                s.reshape(1, 1).expand(self.out_features, 1).contiguous()
                if s.numel() == 1
                else s.reshape(self.out_features, 1).contiguous()
            )
        elif scheme == Scheme.FP8_BLOCK128:
            self.weight_scale = _pad_block128_scale(scale, self.out_features, self.in_features)
        else:
            self.weight_scale = scale.contiguous()

    def forward_quantized(
        self,
        x_q: Tensor,
        x_s: Tensor,
        *,
        out_shape_prefix: tuple[int, ...] | None = None,
        residual: Tensor | None = None,
        activation: str = "none",
    ) -> Tensor:
        prefix = tuple(x_q.shape[:-1]) if out_shape_prefix is None else out_shape_prefix
        xq = x_q.reshape(-1, self.in_features).contiguous()
        res = _as_bf16_2d(residual, self.out_features) if residual is not None else None

        if self.mode == Scheme.MXFP8:
            out_buf = (
                torch.empty((xq.shape[0], self.out_features), dtype=torch.bfloat16, device=xq.device)
                if self.weight.shape[0] != self.out_features
                else None
            )
            fuse_res = res is not None and activation == "none"
            fn = zigfa.gemm_mxfp8_fast_accum if self.fast_accum else zigfa.gemm_mxfp8
            out = fn(xq, self.weight, x_s, self.weight_scale, bias=self.bias, residual=res if fuse_res else None, out=out_buf)
            out = _apply_activation(out, activation)
        else:
            fuse_res = res is not None and _fp8_supports_fused_residual(xq.device)
            out = zigfa.gemm_fp8(
                xq,
                self.weight,
                x_s,
                self.weight_scale,
                bias=self.bias,
                residual=res if fuse_res else None,
                activation=activation,
                fast_accum=self.fast_accum,
            )

        if res is not None and not fuse_res:
            zigfa.axpby(out, res, 1.0, 1.0, out=out)
        return out.reshape(*prefix, self.out_features)

    def forward(self, x: Tensor, *, residual: Tensor | None = None, activation: str = "none") -> Tensor:
        prefix = tuple(x.shape[:-1])
        x2 = _as_bf16_2d(x, self.in_features)
        if self.mode == Scheme.BF16:
            res = _as_bf16_2d(residual, self.out_features) if residual is not None else None
            return zigfa.gemm_bf16(x2, self.weight, bias=self.bias, residual=res, activation=activation).reshape(
                *prefix, self.out_features
            )
        xq, xs = quantize_activation(x2, self.mode)
        return self.forward_quantized(xq, xs, out_shape_prefix=prefix, residual=residual, activation=activation)


class ZfaSwiGLU(nn.Module):
    """Fused SwiGLU MLP composed of `fc1` (gate+up) and `fc2` (down) `ZfaLinear` modules."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        gate_first: bool = True,
        mode: LinearMode = Scheme.BF16,
        fast_accum: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_first = bool(gate_first)
        self.fc1 = ZfaLinear(hidden_size, 2 * intermediate_size, mode=mode, fast_accum=fast_accum)
        self.fc2 = ZfaLinear(intermediate_size, hidden_size, mode=mode, fast_accum=fast_accum)

    @property
    def mode(self) -> Scheme:
        return self.fc1.mode

    def forward_quantized(
        self,
        x_q: Tensor,
        x_s: Tensor,
        *,
        out_shape_prefix: tuple[int, ...] | None = None,
        residual: Tensor | None = None,
    ) -> Tensor:
        prefix = tuple(x_q.shape[:-1]) if out_shape_prefix is None else out_shape_prefix
        xq = x_q.reshape(-1, self.hidden_size)
        if not xq.is_contiguous():
            xq = xq.contiguous()
        if self.mode == Scheme.MXFP8:
            fn = zigfa.gemm_mxfp8_glu_quantize_fast_accum if self.fc1.fast_accum else zigfa.gemm_mxfp8_glu_quantize
        else:
            fn = zigfa.gemm_fp8_glu_quantize_fast_accum if self.fc1.fast_accum else zigfa.gemm_fp8_glu_quantize
        h_q, h_s = fn(
            xq,
            self.fc1.weight,
            x_s,
            self.fc1.weight_scale,
            activation="swiglu",
            gate_first=self.gate_first,
            hidden=self.intermediate_size,
        )
        return self.fc2.forward_quantized(h_q, h_s, out_shape_prefix=prefix, residual=residual)

    def forward(self, x: Tensor, *, residual: Tensor | None = None) -> Tensor:
        prefix = tuple(x.shape[:-1])
        x2 = _as_bf16_2d(x, self.hidden_size)
        if self.mode == Scheme.BF16:
            w0, w1 = self.fc1.weight.chunk(2, dim=0)
            w_gate, w_up = (w0, w1) if self.gate_first else (w1, w0)
            h = zigfa.gemm_bf16_gated(x2, w_gate, w_up, activation="silu")
            res = _as_bf16_2d(residual, self.hidden_size) if residual is not None else None
            return zigfa.gemm_bf16(h, self.fc2.weight, residual=res).reshape(*prefix, self.hidden_size)
        xq, xs = quantize_activation(x2, self.mode)
        return self.forward_quantized(xq, xs, out_shape_prefix=prefix, residual=residual)


# ---------------------------------------------------------------------------
# Checkpoint I/O & unified weight loading
# ---------------------------------------------------------------------------


def load_json(
    source: str | Path,
    filename: str = "config.json",
    *,
    subfolder: str | None = None,
    revision: str | None = None,
) -> dict[str, Any]:
    path = Path(source)
    if path.is_dir():
        cfg_path = (path / subfolder / filename) if subfolder else (path / filename)
    else:
        from huggingface_hub import hf_hub_download

        cfg_path = Path(hf_hub_download(repo_id=str(source), filename=filename, subfolder=subfolder, revision=revision))
    return json.loads(cfg_path.read_text(encoding="utf-8"))


class CheckpointReader:
    """Lazy, shard-streaming tensor reader for safetensors files, sharded dirs, or state dicts."""

    def __init__(
        self, *, state_dict: Mapping[str, Tensor] | None = None, files: Iterable[str | Path] | None = None
    ) -> None:
        self._state_dict = state_dict
        self._handles: list[Any] = []
        self._key_to_file: dict[str, int] = {}
        self._keys: set[str] = set(state_dict.keys()) if state_dict is not None else set()
        if files:
            from safetensors import safe_open

            for idx, path in enumerate(files):
                handle = safe_open(str(path), framework="pt", device="cpu")
                self._handles.append(handle)
                for k in handle.keys():
                    self._key_to_file[k] = idx
                    self._keys.add(k)

    def __enter__(self) -> CheckpointReader:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    @classmethod
    def from_source(
        cls,
        source: str | Path | Mapping[str, Tensor],
        *,
        subfolder: str | None = None,
        filename: str | None = None,
        revision: str | None = None,
    ) -> CheckpointReader:
        if isinstance(source, Mapping):
            return cls(state_dict=source)
        path = Path(source)
        if path.is_file():
            return cls(files=[path])
        if path.is_dir():
            base = path / subfolder if subfolder else path
            return cls(files=[base / filename] if filename else _discover_safetensors(base))

        from huggingface_hub import hf_hub_download, snapshot_download

        if filename is not None:
            return cls(files=[hf_hub_download(repo_id=str(source), filename=filename, subfolder=subfolder, revision=revision)])
        prefix = f"{subfolder}/" if subfolder else ""
        snap = Path(snapshot_download(repo_id=str(source), allow_patterns=[f"{prefix}*.safetensors", f"{prefix}*.safetensors.index.json"], revision=revision))
        return cls(files=_discover_safetensors(snap / subfolder if subfolder else snap))

    def has(self, key: str) -> bool:
        return key in self._keys

    def get(self, key: str) -> Tensor:
        if self._state_dict is not None and key in self._state_dict:
            return self._state_dict[key]
        return self._handles[self._key_to_file[key]].get_tensor(key)

    def get_optional(self, key: str) -> Tensor | None:
        return self.get(key) if key in self._keys else None

    def close(self) -> None:
        self._handles.clear()
        self._key_to_file.clear()


def _discover_safetensors(directory: Path) -> list[Path]:
    index_files = sorted(directory.glob("*.safetensors.index.json"))
    if index_files:
        wmap = json.loads(index_files[0].read_text(encoding="utf-8"))["weight_map"]
        return [directory / name for name in sorted(set(wmap.values()))]
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {directory}")
    return files


def load_param(reader: CheckpointReader, key: str, dst: torch.device) -> nn.Parameter:
    return nn.Parameter(reader.get(key).to(device=dst, dtype=torch.bfloat16), requires_grad=False)


def _read_one_linear(reader: CheckpointReader, prefix: str) -> tuple[Scheme, Tensor, Tensor | None, Tensor | None]:
    """Auto-detect TorchAO rowwise FP8, Qwen block128 FP8, pre-cast FP8, or dense BF16/FP32."""
    bias = reader.get_optional(f"{prefix}.bias")
    if reader.has(f"{prefix}._weight_qdata"):
        return Scheme.FP8_ROWWISE, reader.get(f"{prefix}._weight_qdata"), reader.get(f"{prefix}._weight_scale"), bias
    weight = reader.get(f"{prefix}.weight")
    if weight.dtype != torch.float8_e4m3fn:
        return Scheme.BF16, weight, None, bias
    scale_inv = reader.get_optional(f"{prefix}.weight_scale_inv")
    if scale_inv is not None:
        is_block128 = scale_inv.ndim == 2 and (
            scale_inv.shape[1] > 1 or (scale_inv.shape[0] != weight.shape[0] and scale_inv.numel() > 1)
        )
        scheme = Scheme.FP8_BLOCK128 if is_block128 else Scheme.FP8_ROWWISE
        return scheme, weight, scale_inv, bias
    for suffix in ("weight_scale", "scale_weight", "_weight_scale"):
        if (sc := reader.get_optional(f"{prefix}.{suffix}")) is not None:
            return Scheme.FP8_ROWWISE, weight, sc, bias
    return Scheme.FP8_ROWWISE, weight, torch.ones((weight.shape[0], 1), dtype=torch.float32), bias


def _cat_rowwise_scales(parts: list[tuple[Scheme, Tensor, Tensor | None, Tensor | None]]) -> Tensor:
    rows = []
    for _, wt, sc, _ in parts:
        sf = sc.to(torch.float32)
        rows.append(sf.reshape(1, 1).expand(wt.shape[0], 1) if sf.numel() == 1 else sf.reshape(wt.shape[0], 1))
    return torch.cat(rows, dim=0)


def _dequantize_block128_part(weight: Tensor, scale: Tensor, device: torch.device) -> Tensor:
    n, k = weight.shape
    exp_n, exp_k = math.ceil(n / 128), math.ceil(k / 128)
    s = scale.to(device=device, dtype=torch.float32)
    if s.shape != (exp_n, exp_k):
        raise ValueError(f"Expected block128 scale {(exp_n, exp_k)}, got {tuple(s.shape)}")
    s_full = s.repeat_interleave(128, dim=0)[:n].repeat_interleave(128, dim=1)[:, :k]
    return (weight.to(device=device, dtype=torch.float32) * s_full).to(torch.bfloat16)


def load_linear(
    module: ZfaLinear,
    reader: CheckpointReader,
    prefixes: str | tuple[str, ...],
    quant_config: QuantConfig,
    *,
    quant_device: torch.device,
    target_device: torch.device | None = None,
    is_vit: bool = False,
) -> None:
    """Load a single or row-concatenated (QKV / gate+up) `ZfaLinear` from `reader`."""
    if quant_config.precision == "mxfp8":
        require_mxfp8_support(quant_device)
    dst = target_device or quant_device
    names = (prefixes,) if isinstance(prefixes, str) else prefixes
    parts = [_read_one_linear(reader, p) for p in names]
    schemes = {p[0] for p in parts}
    if len(schemes) != 1:
        raise ValueError(f"Mixed quantization formats across {names}: {schemes}")
    stored = next(iter(schemes))
    w = torch.cat([p[1] for p in parts], dim=0)
    biases = [p[3] for p in parts]
    bias = torch.cat(biases, dim=0).to(dst) if all(b is not None for b in biases) else None

    if stored == Scheme.FP8_ROWWISE:
        s = _cat_rowwise_scales(parts)
        if w.shape[1] % 128 != 0 or w.shape[0] % 16 != 0:
            # Unaligned pre-cast FP8 weights (e.g. ViT MLP K=4304) fall back to BF16.
            deq = (w.to(quant_device, torch.float32) * s.to(quant_device, torch.float32)).to(torch.bfloat16)
            module.set_weights(deq.to(dst), bias=bias, mode=Scheme.BF16)
            return
        module.set_weights(w.to(dst), scale=s.to(dst), bias=bias, mode=stored, fast_accum=quant_config.fast_accum)
    elif stored == Scheme.FP8_BLOCK128:
        if w.shape[1] % 128 != 0 or w.shape[0] % 128 != 0 or any(p[1].shape[0] % 128 != 0 for p in parts):
            deq = torch.cat([_dequantize_block128_part(p[1], p[2], quant_device) for p in parts], dim=0)
            module.set_weights(deq.to(dst), bias=bias, mode=Scheme.BF16)
            return
        s = torch.cat([p[2].to(torch.float32) for p in parts], dim=0)
        module.set_weights(w.to(dst), scale=s.to(dst), bias=bias, mode=stored, fast_accum=quant_config.fast_accum)
    else:
        scheme = quant_config.target_scheme(module.out_features, module.in_features, is_vit=is_vit)
        if scheme == Scheme.BF16:
            module.set_weights(w.to(dst), bias=bias, mode=Scheme.BF16)
            return
        q, s = quantize_weight(w, scheme, quant_device)
        module.set_weights(q.to(dst), scale=s.to(dst), bias=bias, mode=scheme, fast_accum=quant_config.fast_accum)


def load_swiglu(
    module: ZfaSwiGLU,
    reader: CheckpointReader,
    *,
    gate_prefix: str,
    up_prefix: str,
    down_prefix: str,
    quant_config: QuantConfig,
    quant_device: torch.device,
    target_device: torch.device | None = None,
) -> None:
    """Load `ZfaSwiGLU` from `(gate, up, down)` prefixes, keeping `fc1` and `fc2` scheme-matched."""
    cfg = quant_config
    if (
        module.intermediate_size % 128 != 0
        or cfg.target_scheme(module.intermediate_size, module.hidden_size) == Scheme.BF16
        or cfg.target_scheme(module.hidden_size, module.intermediate_size) == Scheme.BF16
    ):
        cfg = QuantConfig(precision="bf16")
    load_linear(module.fc1, reader, (gate_prefix, up_prefix), cfg, quant_device=quant_device, target_device=target_device)
    load_linear(module.fc2, reader, down_prefix, cfg, quant_device=quant_device, target_device=target_device)
    if module.fc1.mode != module.fc2.mode:
        raise ValueError(f"Mismatched SwiGLU schemes: fc1={module.fc1.mode}, fc2={module.fc2.mode}")
